"""定时任务（到点执行一个请求）的到点执行一侧：调度器的拆分与上限、在用户锁外执行、授权复查、隔离、发送与改发、失败与
关停、重启、记账。数据库是真的；发送、时钟、模型与决策都是替身。"""

import asyncio
import dataclasses
import sqlite3
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import datetime
from pathlib import Path

import pytest
from tests.test_conversation import FakeDecider, ScriptedModel, answer, chances
from tests.test_reminders import (
    ADMIN,
    ALICE,
    BOB,
    HANG_GUARD,
    T0,
    TZ,
    Clock,
    Sender,
    at,
    failures,
    invited,
    summary,
)

from qtalk_bot import access, journal, profiles, texts
from qtalk_bot.access import User, UserStatus
from qtalk_bot.config import (
    ChatSettings,
    DecisionSettings,
    MemorySettings,
    ModelSettings,
    ReminderSettings,
    TopicSettings,
)
from qtalk_bot.conversation import MAX_REQUEST_PARTS, Conversation
from qtalk_bot.gate import Delivery
from qtalk_bot.journal import Ending, ReplyDelivery
from qtalk_bot.llm import (
    ChatRequest,
    Citation,
    ErrorKind,
    Finished,
    FinishReason,
    ModelError,
    Provider,
    TextDelta,
    TextPart,
    Usage,
)
from qtalk_bot.llm.decisions import DecisionRequest
from qtalk_bot.memory import Summarizer
from qtalk_bot.prompt import (
    ATTACHMENT_GUIDE,
    MEMORY_GUIDE,
    PROCESS_GUIDE,
    PROFILE_NOTICE,
    REMINDER_GUIDE,
    REQUEST_GUIDE,
    SENT_TIME_GUIDE,
)
from qtalk_bot.reminder_state import PushState, get_user_state, record_friend, record_push
from qtalk_bot.reminders import (
    REQUEST_CONCURRENCY,
    Admitted,
    Candidate,
    Created,
    FailureReason,
    FailureRecord,
    RateExceeded,
    ReminderAction,
    ReminderScheduler,
    RequestAccess,
    RequestAnswer,
    RequestCheck,
    RequestFailed,
    RequestOutcome,
    RequestPart,
    RequestStopped,
    RequestTask,
    UserLocks,
    check_admission,
    compose_notice,
    create_reminder,
    get_reminder,
    purge_reminders,
    request_access,
)
from qtalk_bot.routing import PROFILE_QUESTION, QUESTION, TOPIC_QUESTION, Router
from qtalk_bot.splitting import (
    SPLIT_HARD_BYTES,
    Limited,
    Piece,
    StreamSplitter,
    split_limited,
    split_message,
)
from qtalk_bot.storage import DATABASE_FILENAME, Database
from qtalk_bot.triggers import parse_trigger


@pytest.fixture
async def db(tmp_path: Path) -> AsyncIterator[Database]:
    async with await Database.open(tmp_path / DATABASE_FILENAME) as database:
        yield database


DUE = at("2026-11-20T16:00")
"""测试里的定时任务默认在这一刻到期（设好的时刻是 `T0`）。"""

MD = "**定时任务**：查一下今天的天气\n\n**晴**，最高 12 度。"
PLAIN = "定时任务：查一下今天的天气\n\n晴，最高 12 度。"
ANSWER = RequestAnswer((RequestPart(MD, PLAIN),))


def pieces(count: int) -> RequestAnswer:
    """切成 `count` 片的回答：第 n 片的两种写法是「md-n」「plain-n」。"""
    return RequestAnswer(tuple(RequestPart(f"md-{n}", f"plain-{n}") for n in range(count)))


async def add_request(
    db: Database,
    user: User,
    content: str = "查一下今天的天气",
    *,
    when: str = "2026-11-20T16:00",
    anchor: int = T0,
    action: ReminderAction = ReminderAction.REQUEST,
    settings: ReminderSettings | None = None,
) -> int:
    trigger = parse_trigger({"kind": "once", "at": when}, now=anchor, timezone=TZ)
    candidate = Candidate(content=content, trigger=trigger, anchor=anchor, action=action)
    created = await db.transaction(
        create_reminder,
        user.id,
        candidate,
        settings=ReminderSettings() if settings is None else settings,
        timezone=TZ,
        now=anchor,
    )
    assert isinstance(created, Created), created
    return created.reminder.id


class Executor:
    """执行方的替身：先 `check()`，不通过就停下；依次给出 `outcomes`（用完后是 `ANSWER`）。`gate` 不为空时等它。"""

    def __init__(self, *outcomes: RequestOutcome, gate: asyncio.Event | None = None) -> None:
        self.outcomes = list(outcomes)
        self.gate = gate
        self.tasks: list[RequestTask] = []
        self.calls = 0  # 被调用的次数（含复查不通过、停下的）
        self.running = 0
        self.peak = 0
        self.started = asyncio.Event()

    async def __call__(self, task: RequestTask, check: RequestCheck) -> RequestOutcome:
        self.calls += 1
        if not await check():
            return RequestStopped()
        self.tasks.append(task)
        self.running += 1
        self.peak = max(self.peak, self.running)
        self.started.set()
        try:
            if self.gate is not None:
                await self.gate.wait()
            if not await check():
                return RequestStopped()
            return self.outcomes.pop(0) if self.outcomes else ANSWER
        finally:
            self.running -= 1


def scheduler_for(
    db: Database,
    clock: Clock,
    execute: Callable[[RequestTask, RequestCheck], Awaitable[RequestOutcome]] | None,
    *,
    plain: Sender | None = None,
    markdown: Sender | None = None,
    settings: ReminderSettings | None = None,
    lock: Callable[[int], AbstractAsyncContextManager[None]] | None = None,
    timeout: float = 5.0,
) -> tuple[ReminderScheduler, Sender, Sender]:
    plain = Sender() if plain is None else plain
    markdown = Sender() if markdown is None else markdown
    scheduler = ReminderScheduler(
        db,
        send=plain,
        send_markdown=markdown,
        settings=ReminderSettings() if settings is None else settings,
        timezone=TZ,
        admin_openid=ADMIN,
        lock=lock,
        clock=clock,
        send_timeout=timeout,
        execute=execute,
    )
    return scheduler, plain, markdown


async def run_at(scheduler: ReminderScheduler, clock: Clock, moment: int) -> None:
    clock.now = moment
    async with asyncio.timeout(HANG_GUARD):
        await scheduler.tick()
        await scheduler.settle()


async def sends(db: Database) -> list[tuple[object, ...]]:
    rows = await db.fetch_all(
        "SELECT s.action, s.status, i.content, i.result FROM reminder_sends AS s"
        " JOIN reminder_send_items AS i ON i.send_id = s.id ORDER BY s.id, i.position"
    )
    return [tuple(row) for row in rows]


async def finished(db: Database, user: User, reminder_id: int) -> bool:
    reminder = await db.transaction(get_reminder, user.id, reminder_id)
    assert reminder is not None
    return reminder.next is None


async def wait_for(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(HANG_GUARD):
        while not condition():  # noqa: ASYNC110  测试里轮询替身记下的状态
            await asyncio.sleep(0)


def lock_users(locks: UserLocks, user_id: int) -> int:
    """持有与在等这个用户的锁的共有几个（等后台的发送走到锁前面）。"""
    entry = locks._locks.get(user_id)  # pyright: ignore[reportPrivateUsage]  测试里看锁前排着几个
    return 0 if entry is None else entry[1]


def queued(scheduler: ReminderScheduler) -> int:
    """在等执行名额的定时任务有几个（等后台派发的任务真正排上队）。"""
    slots = scheduler._slots  # pyright: ignore[reportPrivateUsage]  测试里看排队的有几个
    waiters = slots._waiters  # pyright: ignore[reportPrivateUsage]  asyncio.Semaphore 没有公开的等待数
    return 0 if waiters is None else sum(not waiter.done() for waiter in waiters)


def free_slots(scheduler: ReminderScheduler) -> int:
    """现在空着的执行名额（都还回来时等于 `REQUEST_CONCURRENCY`）。"""
    return scheduler._slots._value  # pyright: ignore[reportPrivateUsage]  asyncio.Semaphore 没有公开的剩余数


def header(content: str = "查一下今天的天气") -> str:
    return f"**定时任务**：{texts.escape_markdown(content)}\n\n"


# ---- 调度器：执行、发送与拆分 ----


async def test_due_request_runs_once_and_sends_the_answer_as_markdown(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    rid = await add_request(db, alice)
    clock, executor = Clock(T0), Executor()
    scheduler, plain, markdown = scheduler_for(db, clock, executor)

    await run_at(scheduler, clock, DUE + 1)
    await run_at(scheduler, clock, DUE + 61)

    (task,) = executor.tasks
    assert (task.user.id, task.content, task.set_at) == (alice.id, "查一下今天的天气", T0)
    assert markdown.sent == [(ALICE, MD)]
    assert plain.sent == []
    assert await sends(db) == [("request", "sent", "查一下今天的天气", MD)]
    assert await finished(db, alice, rid)
    assert await failures(db, alice) == []


async def test_message_and_request_due_together_are_sent_separately(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice, action=ReminderAction.MESSAGE, content="吃药")
    await add_request(db, alice, action=ReminderAction.MESSAGE, content="喝水")
    await add_request(db, alice)
    clock = Clock(T0)
    scheduler, plain, markdown = scheduler_for(db, clock, Executor())

    await run_at(scheduler, clock, DUE + 1)

    # 普通提醒照旧合成一条纯文本，定时任务单独一条；各占一行发出记录。
    assert plain.sent == [(ALICE, "提醒：\n- 吃药\n- 喝水\n16:00")]
    assert markdown.sent == [(ALICE, MD)]
    rows = await db.fetch_all("SELECT action, status FROM reminder_sends ORDER BY id")
    assert [tuple(row) for row in rows] == [("message", "sent"), ("request", "sent")]


async def test_all_pieces_are_sent_in_order_and_recorded(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    clock = Clock(T0)
    scheduler, plain, markdown = scheduler_for(db, clock, Executor(pieces(3)))

    await run_at(scheduler, clock, DUE + 1)

    assert [text for _, text in markdown.sent] == ["md-0", "md-1", "md-2"]
    assert plain.sent == []
    # 一次定时任务只算一条消息，存的是各片连起来。
    assert await sends(db) == [("request", "sent", "查一下今天的天气", "md-0md-1md-2")]


async def test_rejected_markdown_falls_back_to_plain_from_that_piece_on(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    clock = Clock(T0)
    scheduler, plain, markdown = scheduler_for(
        db, clock, Executor(pieces(3)), markdown=Sender(Delivery.SENT, Delivery.NOT_SENT)
    )

    await run_at(scheduler, clock, DUE + 1)

    # 第一片的 Markdown 已经送达，不重发；从被拒的第二片起改发纯文本。
    assert [text for _, text in markdown.sent] == ["md-0", "md-1"]
    assert [text for _, text in plain.sent] == ["plain-1", "plain-2"]
    assert await sends(db) == [("request", "sent", "查一下今天的天气", "md-0plain-1plain-2")]
    assert await failures(db, alice) == []


async def test_rejected_single_piece_is_resent_as_plain_text(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    clock = Clock(T0)
    scheduler, plain, markdown = scheduler_for(
        db, clock, Executor(), markdown=Sender(Delivery.NOT_SENT)
    )

    await run_at(scheduler, clock, DUE + 1)

    assert len(markdown.sent) == 1
    assert plain.sent == [(ALICE, PLAIN)]
    assert await sends(db) == [("request", "sent", "查一下今天的天气", PLAIN)]


async def test_uncertain_piece_stops_and_only_attempted_pieces_are_recorded(
    db: Database,
) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    clock = Clock(T0)
    scheduler, plain, markdown = scheduler_for(
        db, clock, Executor(pieces(3)), markdown=Sender(Delivery.SENT, Delivery.UNKNOWN)
    )

    await run_at(scheduler, clock, DUE + 1)

    assert [text for _, text in markdown.sent] == ["md-0", "md-1"]
    assert plain.sent == []
    assert summary(await failures(db, alice)) == [(FailureReason.MAYBE_LOST, 1)]
    # 从没发过的第三片不记。
    assert await sends(db) == [("request", "unknown", "查一下今天的天气", "md-0md-1")]


async def test_plain_text_also_rejected_is_a_send_error(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    clock = Clock(T0)
    scheduler, _, _ = scheduler_for(
        db,
        clock,
        Executor(),
        plain=Sender(Delivery.NOT_SENT),
        markdown=Sender(Delivery.NOT_SENT),
    )

    await run_at(scheduler, clock, DUE + 1)

    (failure,) = await failures(db, alice)
    assert failure.reason is FailureReason.SEND_ERROR
    assert failure.content == "定时任务：查一下今天的天气"
    assert await sends(db) == [("request", "rejected", "查一下今天的天气", None)]


class Hooked(Sender):
    """每发完一条调用 `after(已发的条数)`。"""

    def __init__(self, after: Callable[[int], Awaitable[None]], *results: Delivery) -> None:
        super().__init__(*results)
        self.after = after
        self.count = [0]

    async def __call__(self, openid: str, text: str) -> Delivery:
        delivery = await super().__call__(openid, text)
        self.count[0] += 1
        await self.after(self.count[0])
        return delivery


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("pause", FailureReason.PAUSED),
        ("disable", None),
        ("unfriend", None),
    ],
)
async def test_every_piece_is_rechecked_before_it_is_sent(
    db: Database, change: str, reason: FailureReason | None
) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)

    async def after(count: int) -> None:
        if count != 1:
            return
        match change:
            case "pause":
                await db.transaction(access.set_paused, True, DUE)
            case "disable":
                await db.transaction(access.set_user_status, alice.id, UserStatus.DISABLED)
            case _:
                await db.transaction(
                    lambda conn: record_friend(conn, alice.id, present=False, at=DUE)
                )

    clock = Clock(T0)
    scheduler, plain, markdown = scheduler_for(
        db, clock, Executor(pieces(3)), markdown=Hooked(after)
    )

    await run_at(scheduler, clock, DUE + 1)

    # 第一片发出之后变成不能发：剩下的不发，已发出的照常入账。
    assert [text for _, text in markdown.sent] == ["md-0"]
    assert plain.sent == []
    assert [r.reason for r in await failures(db, alice)] == ([] if reason is None else [reason])
    assert await sends(db) == [("request", "sent", "查一下今天的天气", "md-0")]


async def test_plain_fallback_pieces_are_rechecked_too(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    paused = False

    async def after(count: int) -> None:
        nonlocal paused
        if count == 2 and not paused:  # 第二片的 Markdown 被拒之后
            paused = True
            await db.transaction(access.set_paused, True, DUE)

    clock = Clock(T0)
    markdown = Hooked(after, Delivery.SENT, Delivery.NOT_SENT)
    scheduler, plain, _ = scheduler_for(db, clock, Executor(pieces(3)), markdown=markdown)

    await run_at(scheduler, clock, DUE + 1)

    assert [text for _, text in markdown.sent] == ["md-0", "md-1"]
    assert plain.sent == []  # 改发纯文本之前复查不通过
    assert summary(await failures(db, alice)) == [(FailureReason.PAUSED, 1)]
    assert await sends(db) == [("request", "sent", "查一下今天的天气", "md-0")]


async def test_pause_before_the_first_plain_fallback_sends_nothing(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)

    async def after(count: int) -> None:
        if count == 1:
            await db.transaction(access.set_paused, True, DUE)

    clock = Clock(T0)
    markdown = Hooked(after, Delivery.NOT_SENT)
    scheduler, plain, _ = scheduler_for(db, clock, Executor(), markdown=markdown)

    await run_at(scheduler, clock, DUE + 1)

    assert plain.sent == []
    assert summary(await failures(db, alice)) == [(FailureReason.PAUSED, 1)]
    assert await sends(db) == []  # 什么都没发出


async def test_model_failure_tells_the_user_at_once_without_recording_a_failure(
    db: Database,
) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    clock = Clock(T0)
    scheduler, plain, markdown = scheduler_for(db, clock, Executor(RequestFailed()))

    await run_at(scheduler, clock, DUE + 1)

    notice = "定时任务「查一下今天的天气」这次没能完成，模型那边出了问题。需要的话可以直接问我。"
    assert plain.sent == [(ALICE, notice)]
    assert markdown.sent == []
    assert await failures(db, alice) == []
    assert await sends(db) == [("request", "sent", "查一下今天的天气", notice)]


@pytest.mark.parametrize("delivery", [Delivery.NOT_SENT, Delivery.UNKNOWN])
async def test_model_failure_whose_notice_is_not_confirmed_is_recorded(
    db: Database, delivery: Delivery
) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    clock = Clock(T0)
    scheduler, _, _ = scheduler_for(db, clock, Executor(RequestFailed()), plain=Sender(delivery))

    await run_at(scheduler, clock, DUE + 1)

    (failure,) = await failures(db, alice)
    assert failure.reason is FailureReason.REQUEST_FAILED
    assert failure.content == "定时任务：查一下今天的天气"


async def test_failure_notice_lists_the_new_reasons_and_marks_tasks() -> None:
    records = [
        FailureRecord(
            id=1,
            reminder_id=1,
            reason=FailureReason.PAUSED,
            content="定时任务：查天气",
            rule="一次：11 月 20 日 星期五 16:00",
            times=1,
            first_at=DUE,
            last_at=DUE,
        ),
        FailureRecord(
            id=2,
            reminder_id=2,
            reason=FailureReason.REQUEST_FAILED,
            content="定时任务：看新闻",
            rule="一次：11 月 20 日 星期五 16:10",
            times=1,
            first_at=DUE + 600,
            last_at=DUE + 600,
        ),
    ]

    notice = compose_notice(records, timezone=TZ, now=DUE + 3600)

    assert notice is not None
    assert notice.text.splitlines()[:5] == [
        "有 2 条提醒没能按时发出，原因是服务暂停中、没能完成：",
        "- 定时任务：查天气",
        "    原定今天 16:00，服务暂停中",
        "- 定时任务：看新闻",
        "    原定今天 16:10，没能完成",
    ]
    assert "原因是服务暂停中、没能完成" in notice.brief


# ---- 不挡住用户自己的东西；并发 ----


async def test_running_task_does_not_hold_the_users_lock_or_block_message_reminders(
    db: Database,
) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    await add_request(
        db, alice, action=ReminderAction.MESSAGE, content="吃药", when="2026-11-20T16:01"
    )
    gate = asyncio.Event()
    locks, clock, executor = UserLocks(), Clock(T0), Executor(gate=gate)
    scheduler, plain, markdown = scheduler_for(db, clock, executor, lock=locks.hold)

    clock.now = DUE + 1
    await scheduler.tick()
    await asyncio.wait_for(executor.started.wait(), HANG_GUARD)
    # 模型还在跑：用户自己的锁拿得到（他的聊天不受影响），下一分钟同一个用户的普通提醒照常派发、发出。
    async with asyncio.timeout(HANG_GUARD), locks.hold(alice.id):
        pass
    clock.now = DUE + 61
    assert await scheduler.tick() == 1
    await wait_for(lambda: len(plain.sent) == 1)
    assert plain.sent == [(ALICE, "提醒：吃药\n16:01")]
    assert markdown.sent == []

    gate.set()
    async with asyncio.timeout(HANG_GUARD):
        await scheduler.settle()
    assert len(markdown.sent) == 1


async def finish_while_locked(
    scheduler: ReminderScheduler,
    clock: Clock,
    executor: Executor,
    locks: UserLocks,
    user: User,
    meanwhile: Callable[[], Awaitable[None]],
) -> None:
    """模型那一步开始之后拿着这个用户的锁（他正在进行的一轮）放模型做完：结果要等这把锁，期间先 `meanwhile()`；
    最后放开锁，等定时任务结束。`executor` 要带着没置位的 `gate`。"""
    assert executor.gate is not None
    clock.now = DUE + 1
    await scheduler.tick()
    await asyncio.wait_for(executor.started.wait(), HANG_GUARD)
    async with locks.hold(user.id):
        executor.gate.set()
        await wait_for(lambda: lock_users(locks, user.id) == 2)  # 定时任务排到了这把锁前面
        await meanwhile()
    async with asyncio.timeout(HANG_GUARD):
        await scheduler.settle()


async def test_result_is_sent_inside_the_users_lock(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    locks, clock, executor = UserLocks(), Clock(T0), Executor(gate=asyncio.Event())
    scheduler, _, markdown = scheduler_for(db, clock, executor, lock=locks.hold)

    async def nothing_sent_yet() -> None:
        assert markdown.sent == []  # 模型做完了，发送要等这一轮结束

    await finish_while_locked(scheduler, clock, executor, locks, alice, nothing_sent_yet)

    assert len(markdown.sent) == 1


async def test_at_most_two_tasks_run_at_once(db: Database) -> None:
    users = [await invited(db, f"FAKE-OPENID-{n}", f"用户{n}") for n in range(4)]
    for user in users:
        await add_request(db, user)
    gate = asyncio.Event()
    clock, executor = Clock(T0), Executor(gate=gate)
    scheduler, _, markdown = scheduler_for(db, clock, executor)

    clock.now = DUE + 1
    assert await scheduler.tick() == 4
    # 两个在执行、另外两个排上了队：并发不受限的话，排队的那两个永远不会出现，这里超时失败。
    await wait_for(lambda: executor.running == 2 and queued(scheduler) == 2)
    gate.set()
    async with asyncio.timeout(HANG_GUARD):
        await scheduler.settle()
    assert executor.peak == 2
    assert len(markdown.sent) == 4


# ---- 上限 ----


async def test_daily_task_limit_counts_tasks_that_were_started(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice, when="2026-11-20T16:00")
    await add_request(db, alice, when="2026-11-20T16:10")
    clock = Clock(T0)
    settings = ReminderSettings(request_daily_limit=1)
    scheduler, _, markdown = scheduler_for(db, clock, Executor(), settings=settings)

    await run_at(scheduler, clock, DUE + 1)
    await run_at(scheduler, clock, DUE + 601)

    assert len(markdown.sent) == 1
    (failure,) = await failures(db, alice)
    assert (failure.reason, failure.content) == (
        FailureReason.RATE_LIMITED,
        "定时任务：查一下今天的天气",
    )


async def test_zero_daily_task_limit_leaves_only_the_admin(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    admin = await db.transaction(access.ensure_user, ADMIN, texts.ADMIN_NAME, 0)
    await add_request(db, alice)
    await add_request(db, admin)
    clock, executor = Clock(T0), Executor()
    settings = ReminderSettings(request_daily_limit=0)
    scheduler, _, markdown = scheduler_for(db, clock, executor, settings=settings)

    await run_at(scheduler, clock, DUE + 1)

    assert [task.user.id for task in executor.tasks] == [admin.id]
    assert [openid for openid, _ in markdown.sent] == [ADMIN]
    assert summary(await failures(db, alice)) == [(FailureReason.RATE_LIMITED, 1)]


async def test_each_task_counts_as_one_reminder_message_toward_the_hourly_limit(
    db: Database,
) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice, action=ReminderAction.MESSAGE, content="吃药")
    await add_request(db, alice, content="甲")
    await add_request(db, alice, content="乙")
    clock = Clock(T0)
    settings = ReminderSettings(hourly_limit=2)
    scheduler, plain, markdown = scheduler_for(db, clock, Executor(), settings=settings)

    await run_at(scheduler, clock, DUE + 1)

    # 合并的普通提醒算一条，第一个定时任务算一条，第二个超过每小时 2 条的上限。
    assert len(plain.sent) == 1
    assert [text for _, text in markdown.sent] == [MD]
    (failure,) = await failures(db, alice)
    assert (failure.reason, failure.content) == (FailureReason.RATE_LIMITED, "定时任务：乙")


async def test_admission_counts_each_due_task_as_its_own_message(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice, action=ReminderAction.MESSAGE, content="吃药")
    await add_request(db, alice)
    now = DUE + 1  # 两条都已到期、还没派发
    trigger = parse_trigger({"kind": "once", "at": "2026-11-20T16:30"}, now=now, timezone=TZ)
    candidate = Candidate(content="喝水", trigger=trigger, anchor=now)

    async def admit(hourly: int) -> object:
        return await db.transaction(
            check_admission,
            alice.id,
            candidate,
            settings=ReminderSettings(hourly_limit=hourly),
            timezone=TZ,
            now=now,
        )

    # 到期的普通提醒合成一条，定时任务单独一条：这个小时里连同新的一共 3 条。
    exceeded = await admit(2)
    assert isinstance(exceeded, RateExceeded)
    assert exceeded.count == 3
    assert isinstance(await admit(3), Admitted)


async def test_late_task_beyond_grace_is_recorded_and_not_run(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    clock, executor = Clock(T0), Executor()
    scheduler, _, markdown = scheduler_for(db, clock, executor)

    await run_at(scheduler, clock, DUE + 31 * 60)

    assert executor.tasks == []
    assert markdown.sent == []
    (failure,) = await failures(db, alice)
    assert (failure.reason, failure.content) == (FailureReason.LATE, "定时任务：查一下今天的天气")


# ---- /pause ----


async def test_service_pause_skips_tasks_but_still_sends_message_reminders(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    rid = await add_request(db, alice)
    await add_request(db, alice, action=ReminderAction.MESSAGE, content="吃药")
    await db.transaction(access.set_paused, True, T0)
    clock, executor = Clock(T0), Executor()
    scheduler, plain, markdown = scheduler_for(db, clock, executor)

    await run_at(scheduler, clock, DUE + 1)

    assert executor.calls == 0  # 派发时就不执行
    assert markdown.sent == []
    assert plain.sent == [(ALICE, "提醒：吃药\n16:00")]
    (failure,) = await failures(db, alice)
    assert (failure.reason, failure.content) == (FailureReason.PAUSED, "定时任务：查一下今天的天气")
    assert await finished(db, alice, rid)  # 照常推进


async def test_admin_tasks_are_not_affected_by_the_service_pause(db: Database) -> None:
    admin = await db.transaction(access.ensure_user, ADMIN, texts.ADMIN_NAME, 0)
    await add_request(db, admin)
    await db.transaction(access.set_paused, True, T0)
    clock, executor = Clock(T0), Executor()
    scheduler, _, markdown = scheduler_for(db, clock, executor)

    await run_at(scheduler, clock, DUE + 1)

    assert len(executor.tasks) == 1
    assert len(markdown.sent) == 1


async def test_pause_while_the_model_runs_stops_the_task(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    gate = asyncio.Event()
    clock, executor = Clock(T0), Executor(gate=gate)
    scheduler, plain, markdown = scheduler_for(db, clock, executor)

    clock.now = DUE + 1
    await scheduler.tick()
    await asyncio.wait_for(executor.started.wait(), HANG_GUARD)
    await db.transaction(access.set_paused, True, DUE + 2)
    gate.set()
    async with asyncio.timeout(HANG_GUARD):
        await scheduler.settle()

    assert plain.sent == markdown.sent == []
    assert summary(await failures(db, alice)) == [(FailureReason.PAUSED, 1)]
    assert await sends(db) == []  # 什么都没发，不计入频率


async def test_pause_before_sending_stops_the_task(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    locks, clock, executor = UserLocks(), Clock(T0), Executor(gate=asyncio.Event())
    scheduler, plain, markdown = scheduler_for(db, clock, executor, lock=locks.hold)

    async def pause() -> None:
        await db.transaction(access.set_paused, True, DUE + 2)

    await finish_while_locked(scheduler, clock, executor, locks, alice, pause)

    assert plain.sent == markdown.sent == []
    assert summary(await failures(db, alice)) == [(FailureReason.PAUSED, 1)]


# ---- 停用、删好友、没有授权（中途） ----


async def test_disabled_before_sending_gets_nothing_and_no_failure(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    locks, clock, executor = UserLocks(), Clock(T0), Executor(gate=asyncio.Event())
    scheduler, plain, markdown = scheduler_for(db, clock, executor, lock=locks.hold)

    async def disable() -> None:
        await db.transaction(access.set_user_status, alice.id, UserStatus.DISABLED)

    await finish_while_locked(scheduler, clock, executor, locks, alice, disable)

    assert plain.sent == markdown.sent == []
    assert await failures(db, alice) == []
    assert await sends(db) == []


# ---- 关停与重启 ----


async def test_stopping_while_the_model_runs_records_late(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    gate = asyncio.Event()
    clock, executor = Clock(T0), Executor(gate=gate)
    scheduler, plain, markdown = scheduler_for(db, clock, executor)

    clock.now = DUE + 1
    running = asyncio.create_task(scheduler.run())
    await asyncio.wait_for(executor.started.wait(), HANG_GUARD)
    scheduler.stop()
    running.cancel()
    async with asyncio.timeout(HANG_GUARD):
        await asyncio.wait([running])

    assert plain.sent == markdown.sent == []
    (failure,) = await failures(db, alice)
    assert (failure.reason, failure.content) == (FailureReason.LATE, "定时任务：查一下今天的天气")
    assert await sends(db) == []


async def test_stopping_while_sending_records_maybe_lost(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    clock = Clock(T0)
    blocked = Sender()
    blocked.gate = asyncio.Event()
    scheduler, _, _ = scheduler_for(db, clock, Executor(), markdown=blocked)

    clock.now = DUE + 1
    running = asyncio.create_task(scheduler.run())
    await asyncio.wait_for(blocked.started.wait(), HANG_GUARD)
    scheduler.stop()
    running.cancel()
    async with asyncio.timeout(HANG_GUARD):
        await asyncio.wait([running])

    assert summary(await failures(db, alice)) == [(FailureReason.MAYBE_LOST, 1)]
    assert [row[:2] for row in await sends(db)] == [("request", "unknown")]


async def test_restart_tells_unstarted_tasks_from_started_ones(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    first = await add_request(db, alice, content="甲")
    second = await add_request(db, alice, content="乙")

    def leftovers(conn: sqlite3.Connection) -> None:
        for reminder_id, content, delivery_at in ((first, "甲", None), (second, "乙", DUE + 30)):
            send_id = conn.execute(
                "INSERT INTO reminder_sends (user_id, status, started_at, action, delivery_at)"
                " VALUES (?, 'sending', ?, 'request', ?) RETURNING id",
                (alice.id, DUE, delivery_at),
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO reminder_send_items (send_id, position, reminder_id, content, rule,"
                " fire_at) VALUES (?, 0, ?, ?, '一次', ?)",
                (send_id, reminder_id, content, DUE),
            )

    await db.transaction(leftovers)
    clock = Clock(DUE + 3600)
    scheduler, _, _ = scheduler_for(db, clock, Executor())

    await scheduler.recover()

    assert sorted((f.reason, f.content) for f in await failures(db, alice)) == [
        (FailureReason.LATE, "定时任务：甲"),
        (FailureReason.MAYBE_LOST, "定时任务：乙"),
    ]
    assert [row[:3] for row in await sends(db)] == [("request", "unknown", "乙")]


# ---- 真实的对话：授权、隔离、上下文、选模型与记账 ----


def chat_for(
    db: Database,
    clock: Clock,
    *models: ScriptedModel,
    decider: FakeDecider | None = None,
    fallbacks: dict[str, str] | None = None,
    topics: bool = False,
    memory: bool = False,
    history_turns: int = 10,
    persona_extras: Sequence[str] = (),
) -> Conversation:
    """第一个模型是默认模型。`decider` 不为空时配置 `[decisions]`；`topics` 与 `memory` 再启用话题线与档案（只为
    确认定时任务不问那两道题、带上档案）。"""
    fallbacks = fallbacks or {}
    settings = [
        ModelSettings(
            name=model.name,
            provider=model.provider,
            model=model.model,
            default=index == 0,
            fallback=fallbacks.get(model.name),
            description=f"{model.name} 的描述",
            persona_extra=persona_extras[index] if index < len(persona_extras) else "",
        )
        for index, model in enumerate(models)
    ]
    decisions = (
        None
        if decider is None
        else DecisionSettings(provider=Provider.GEMINI, model="decision-fake", history_turns=3)
    )
    writer = ScriptedModel("memory", answer("不变"))
    summarizer = (
        Summarizer(
            db,
            writer,
            MemorySettings(provider=writer.provider, model=writer.model),
            admin_openid=ADMIN,
            timezone=TZ,
            clock=clock,
        )
        if memory
        else None
    )
    return Conversation(
        db,
        admin_openid=ADMIN,
        models={model.name: model for model in models},
        router=Router(
            settings,
            decisions,
            decider,
            topics=TopicSettings() if topics else None,
            profile_threshold=0.5 if memory else None,
        ),
        settings=ChatSettings(history_turns=history_turns),
        timezone=TZ,
        summarizer=summarizer,
        clock=clock,
    )


def wired(
    db: Database, clock: Clock, chat: Conversation
) -> tuple[ReminderScheduler, Sender, Sender]:
    plain, markdown = Sender(), Sender()
    scheduler = ReminderScheduler(
        db,
        send=plain,
        send_markdown=markdown,
        settings=ReminderSettings(),
        timezone=TZ,
        admin_openid=ADMIN,
        lock=chat.user_lock,
        clock=clock,
        execute=chat.run_request,
    )
    return scheduler, plain, markdown


async def chatted(db: Database, user: User, *turns: tuple[str, str], start: int = T0) -> None:
    """往这个用户的流水里写几轮完整的对话。"""

    def write(conn: sqlite3.Connection) -> None:
        for number, (question, reply) in enumerate(turns):
            now = start + number * 60
            message = journal.add_user_message(
                conn, user.id, question, f"qq-{user.id}-{number}", now
            )
            journal.add_reply(
                conn,
                user_id=user.id,
                reply_to=message,
                content=reply,
                model="main",
                ending=Ending.COMPLETED,
                delivery=ReplyDelivery.STREAMED,
                now=now,
            )

    await db.transaction(write)


def everything(request: ChatRequest | DecisionRequest) -> str:
    return str(dataclasses.asdict(request))


async def usage_rows(db: Database) -> list[tuple[object, ...]]:
    rows = await db.fetch_all(
        "SELECT user_id, message_id, purpose, model, input_tokens, output_tokens, searches"
        " FROM usage ORDER BY id"
    )
    return [tuple(row) for row in rows]


async def unauthorized(db: Database) -> User:
    return await db.transaction(access.ensure_user, ALICE, "陌生人", 0)


async def disabled(db: Database) -> User:
    user = await invited(db, ALICE, "小王")
    await db.transaction(access.set_user_status, user.id, UserStatus.DISABLED)
    return user


async def unfriended(db: Database) -> User:
    user = await invited(db, ALICE, "小王")
    await db.transaction(lambda conn: record_friend(conn, user.id, present=False, at=T0))
    return user


async def service_paused(db: Database) -> User:
    user = await invited(db, ALICE, "小王")
    await db.transaction(access.set_paused, True, T0)
    return user


@pytest.mark.parametrize(
    ("make", "reason"),
    [
        (unauthorized, None),
        (disabled, None),
        (unfriended, None),
        (service_paused, FailureReason.PAUSED),
    ],
)
async def test_users_who_cannot_chat_trigger_no_model_or_decision_call(
    db: Database, make: Callable[[Database], Awaitable[User]], reason: FailureReason | None
) -> None:
    user = await make(db)
    await add_request(db, user)
    clock = Clock(T0)
    first, second = ScriptedModel("main", answer("好")), ScriptedModel("other", answer("好"))
    decider = FakeDecider(chances(main=0.9, other=0.1))
    chat = chat_for(db, clock, first, second, decider=decider)
    scheduler, plain, markdown = wired(db, clock, chat)

    await run_at(scheduler, clock, DUE + 1)

    assert decider.requests == []
    assert first.requests == second.requests == []
    assert plain.sent == markdown.sent == []
    assert await usage_rows(db) == []
    assert [r.reason for r in await failures(db, user)] == ([] if reason is None else [reason])


@pytest.mark.parametrize("make", [unauthorized, disabled, unfriended, service_paused])
async def test_scheduler_never_hands_tasks_of_users_who_cannot_chat_to_the_executor(
    db: Database, make: Callable[[Database], Awaitable[User]]
) -> None:
    user = await make(db)
    await add_request(db, user)
    clock, executor = Clock(T0), Executor()
    scheduler, plain, markdown = scheduler_for(db, clock, executor)

    await run_at(scheduler, clock, DUE + 1)

    assert executor.calls == 0
    assert plain.sent == markdown.sent == []


@pytest.mark.parametrize("make", [unauthorized, disabled, unfriended, service_paused])
async def test_run_request_checks_before_anything_else(
    db: Database, make: Callable[[Database], Awaitable[User]]
) -> None:
    # 派发之后、开始执行之前（排队等名额时）变成不能用的：执行方开头的复查拦住，决策与模型都不调用。
    user = await make(db)
    clock = Clock(T0)
    main, other = ScriptedModel("main", answer("好")), ScriptedModel("other", answer("好"))
    decider = FakeDecider(chances(main=0.9, other=0.1))
    chat = chat_for(db, clock, main, other, decider=decider)

    async def check() -> bool:
        return await db.transaction(request_access, user.id, ADMIN) is RequestAccess.OK

    task = RequestTask(user=user, content="查一下今天的天气", set_at=T0)
    async with asyncio.timeout(HANG_GUARD):
        outcome = await chat.run_request(task, check)

    assert isinstance(outcome, RequestStopped)
    assert decider.requests == []
    assert main.requests == other.requests == []
    assert await usage_rows(db) == []


async def test_disabled_while_deciding_calls_no_chat_model(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    clock, gate = Clock(T0), asyncio.Event()
    main, other = ScriptedModel("main", answer("好")), ScriptedModel("other", answer("好"))
    decider = FakeDecider(chances(main=0.9, other=0.1), gate=gate)
    scheduler, plain, markdown = wired(db, clock, chat_for(db, clock, main, other, decider=decider))

    clock.now = DUE + 1
    await scheduler.tick()
    await asyncio.wait_for(decider.started.wait(), HANG_GUARD)
    await db.transaction(access.set_user_status, alice.id, UserStatus.DISABLED)
    gate.set()
    async with asyncio.timeout(HANG_GUARD):
        await scheduler.settle()

    assert main.requests == other.requests == []
    assert plain.sent == markdown.sent == []
    assert await failures(db, alice) == []
    # 已经发生的决策照常记账，不挂用户消息。
    assert [row[1:4] for row in await usage_rows(db)] == [(None, "decision", "decisions")]
    rows = await db.fetch_all("SELECT message_id, question, chosen FROM decisions")
    assert [tuple(row) for row in rows] == [(None, QUESTION, "main")]


async def test_disabled_before_the_fallback_calls_no_fallback(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    clock = Clock(T0)

    async def disable() -> None:
        await db.transaction(access.set_user_status, alice.id, UserStatus.DISABLED)

    main = ScriptedModel("main", [disable, ModelError(Provider.OPENAI, ErrorKind.SERVER)])
    backup = ScriptedModel("backup", answer("好"))
    chat = chat_for(db, clock, main, backup, fallbacks={"main": "backup"})
    scheduler, plain, markdown = wired(db, clock, chat)

    await run_at(scheduler, clock, DUE + 1)

    assert len(main.requests) == 1
    assert backup.requests == []
    assert plain.sent == markdown.sent == []
    assert await failures(db, alice) == []


async def test_disabled_while_the_model_answers_gets_nothing(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    clock = Clock(T0)

    async def disable() -> None:
        await db.transaction(access.set_user_status, alice.id, UserStatus.DISABLED)

    main = ScriptedModel(
        "main", [TextDelta("晴"), disable, Usage(5, 6), Finished(FinishReason.COMPLETED)]
    )
    scheduler, plain, markdown = wired(db, clock, chat_for(db, clock, main))

    await run_at(scheduler, clock, DUE + 1)

    assert plain.sent == markdown.sent == []
    assert await failures(db, alice) == []
    assert [row[1:3] for row in await usage_rows(db)] == [(None, "request")]


async def test_task_sees_only_its_own_users_history_and_profile(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    bob = await invited(db, BOB, "小李")
    await chatted(db, alice, ("爱丽丝问的事", "爱丽丝得到的回答"))
    await chatted(db, bob, ("鲍勃的秘密问题", "鲍勃的秘密回答"))
    await db.transaction(profiles.set_profile, alice.id, "爱丽丝喜欢猫", now=T0)
    await db.transaction(profiles.set_profile, bob.id, "鲍勃住在火星", now=T0)
    await add_request(db, alice, content="爱丽丝的定时任务")
    await add_request(db, bob, content="鲍勃的定时任务", when="2026-11-20T16:05")
    clock = Clock(T0)
    main, other = ScriptedModel("main", answer("好")), ScriptedModel("other", answer("好"))
    decider = FakeDecider(chances(main=0.9, other=0.1))
    chat = chat_for(db, clock, main, other, decider=decider, topics=True, memory=True)
    scheduler, _, markdown = wired(db, clock, chat)

    await run_at(scheduler, clock, DUE + 1)

    (request,) = main.requests
    (decision,) = decider.requests
    for given in (everything(request), everything(decision)):
        for secret in ("鲍勃", "火星", "BOB"):
            assert secret not in given
    seen = everything(request)
    for mine in ("爱丽丝问的事", "爱丽丝得到的回答", "爱丽丝喜欢猫", "爱丽丝的定时任务"):
        assert mine in seen
    assert [openid for openid, _ in markdown.sent] == [ALICE]


async def test_request_context_prompt_and_tools(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await chatted(
        db,
        alice,
        *((f"第{n}问", f"第{n}答") for n in range(4)),
        start=at("2026-11-19T21:40"),
    )
    await db.transaction(profiles.set_profile, alice.id, "称呼：小王", now=T0)
    await add_request(db, alice, anchor=at("2026-11-20T15:30"))
    clock = Clock(T0)
    main = ScriptedModel("main", answer("好"))
    chat = chat_for(
        db,
        clock,
        main,
        decider=FakeDecider(),
        topics=True,
        history_turns=2,
        persona_extras=("只给主模型的补充",),
    )
    scheduler, _, _ = wired(db, clock, chat)

    await run_at(scheduler, clock, DUE + 1)

    (request,) = main.requests
    system = request.system
    for part in (
        ATTACHMENT_GUIDE,
        REQUEST_GUIDE,
        SENT_TIME_GUIDE,
        "只给主模型的补充",
        PROFILE_NOTICE,
        "称呼：小王",
    ):
        assert part in system
    assert system.index(ATTACHMENT_GUIDE) < system.index(SENT_TIME_GUIDE)
    for absent in (REMINDER_GUIDE, MEMORY_GUIDE, PROCESS_GUIDE, "需要确认的操作", "可以引用的图片"):
        assert absent not in system
    assert system.endswith("当前时间：2026-11-20 16:00（星期五，Asia/Shanghai）。")
    assert request.tools == ()
    assert request.tool_runner is None
    # 不分话题的最近 2 轮，历史里的用户消息带发送时间；最后一条是定时任务的标记加任务文字。
    texts_in = [
        "".join(part.text for part in message.parts if isinstance(part, TextPart))
        for message in request.messages
    ]
    assert texts_in == [
        "[发送时间：2026-11-19 21:42 星期四]\n第2问",
        "第2答",
        "[发送时间：2026-11-19 21:43 星期四]\n第3问",
        "第3答",
        "[定时任务：用户在 2026-11-20 15:30 设好、到点由系统代为发出]\n查一下今天的天气",
    ]


async def test_decision_asks_only_the_model_question_and_ignores_the_previous_model(
    db: Database,
) -> None:
    alice = await invited(db, ALICE, "小王")

    def answered_by_other(conn: sqlite3.Connection) -> None:
        message = journal.add_user_message(conn, alice.id, "之前的问题", "qq-1", T0)
        journal.add_reply(
            conn,
            user_id=alice.id,
            reply_to=message,
            content="之前的回答",
            model="other",
            ending=Ending.COMPLETED,
            delivery=ReplyDelivery.STREAMED,
            now=T0,
        )

    await db.transaction(answered_by_other)
    await add_request(db, alice)
    clock = Clock(T0)
    main, other = ScriptedModel("main", answer("主")), ScriptedModel("other", answer("副"))
    # 只高出 0.1，不到 switch_margin（0.2）：平时会沿用上一轮的 other，定时任务不考虑沿用。
    decider = FakeDecider(chances(main=0.55, other=0.45))
    chat = chat_for(db, clock, main, other, decider=decider, topics=True, memory=True)
    scheduler, _, markdown = wired(db, clock, chat)

    await run_at(scheduler, clock, DUE + 1)

    (decision,) = decider.requests
    names = [question.name for question in decision.questions]
    assert names == [QUESTION]
    assert TOPIC_QUESTION not in names
    assert PROFILE_QUESTION not in names
    assert "查一下今天的天气" in decision.input
    assert "之前的问题" in decision.input
    assert len(main.requests) == 1
    assert other.requests == []
    assert [text for _, text in markdown.sent] == [header() + "主"]


async def test_failed_decision_uses_the_default_model(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    clock = Clock(T0)
    main, other = ScriptedModel("main", answer("主")), ScriptedModel("other", answer("副"))
    decider = FakeDecider(ModelError(Provider.OPENAI, ErrorKind.SERVER))
    scheduler, _, _ = wired(db, clock, chat_for(db, clock, main, other, decider=decider))

    await run_at(scheduler, clock, DUE + 1)

    assert len(main.requests) == 1
    assert other.requests == []


async def test_failed_model_falls_back_and_everything_is_booked_as_request_usage(
    db: Database,
) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    clock = Clock(T0)
    main = ScriptedModel("main", [Usage(3, 0), ModelError(Provider.OPENAI, ErrorKind.SERVER)])
    backup = ScriptedModel(
        "backup",
        [
            TextDelta("晴，"),
            Citation(url="https://example.com/a", title="天气网"),
            TextDelta("最高 12 度。"),
            Usage(10, 20, searches=1),
            Finished(FinishReason.COMPLETED),
        ],
    )
    chat = chat_for(db, clock, main, backup, fallbacks={"main": "backup"})
    scheduler, _, markdown = wired(db, clock, chat)

    await run_at(scheduler, clock, DUE + 1)

    ((_, text),) = markdown.sent
    assert text.startswith(header() + "晴，最高 12 度。")
    assert "来源" in text
    assert "https://example.com/a" in text
    assert await usage_rows(db) == [
        (alice.id, None, "request", "main", 3, 0, None),
        (alice.id, None, "request", "backup", 10, 20, 1),
    ]


async def test_both_models_failing_tells_the_user(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    clock = Clock(T0)
    main = ScriptedModel("main", [ModelError(Provider.OPENAI, ErrorKind.SERVER)])
    backup = ScriptedModel("backup", answer("   "))  # 只有空白
    chat = chat_for(db, clock, main, backup, fallbacks={"main": "backup"})
    scheduler, plain, markdown = wired(db, clock, chat)

    await run_at(scheduler, clock, DUE + 1)

    assert markdown.sent == []
    assert plain.sent == [(ALICE, texts.request_failed("查一下今天的天气"))]
    assert await failures(db, alice) == []


async def test_cut_short_answer_gets_the_notice_and_web_images_become_text(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    clock = Clock(T0)
    main = ScriptedModel(
        "main",
        [
            TextDelta("看图：![雷达图](https://example.com/radar.png)\n```\n代码"),
            Usage(1, 2),
            Finished(FinishReason.MAX_TOKENS),
        ],
    )
    scheduler, _, markdown = wired(db, clock, chat_for(db, clock, main))

    await run_at(scheduler, clock, DUE + 1)

    ((_, text),) = markdown.sent
    assert "![" not in text
    assert "［图片：雷达图］" in text
    assert text.endswith(f"代码\n```\n\n{texts.REPLY_CUT_SHORT}")


async def test_shutdown_while_the_model_runs_books_its_usage_and_records_late(
    db: Database,
) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    clock, gate = Clock(T0), asyncio.Event()
    main = ScriptedModel("main", [Usage(7, 1), gate, *answer("好")])
    scheduler, plain, markdown = wired(db, clock, chat_for(db, clock, main))

    clock.now = DUE + 1
    running = asyncio.create_task(scheduler.run())
    await asyncio.wait_for(main.started.wait(), HANG_GUARD)
    for _ in range(20):
        await asyncio.sleep(0)
    scheduler.stop()
    running.cancel()
    async with asyncio.timeout(HANG_GUARD):
        await asyncio.wait([running])

    assert plain.sent == markdown.sent == []
    assert summary(await failures(db, alice)) == [(FailureReason.LATE, 1)]
    assert [row[1:5] for row in await usage_rows(db)] == [(None, "request", "main", 7)]


def test_usage_detail_names_the_request_purpose() -> None:
    month = datetime(2026, 11, 20, tzinfo=TZ).month
    summary_ = journal.UsageSummary(
        user_id=1,
        name="小王",
        period={journal.UsagePurpose.REQUEST: journal.UsageTotals(calls=2, input_tokens=10)},
        total={journal.UsagePurpose.REQUEST: journal.UsageTotals(calls=2, input_tokens=10)},
    )

    rendered = texts.usage_detail(summary_, month)

    assert "定时任务：2 次" in rendered.plain
    assert "定时任务：2 次" in rendered.markdown


async def test_profile_is_left_out_without_topics_like_a_normal_turn(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await db.transaction(profiles.set_profile, alice.id, "称呼：小王", now=T0)
    await add_request(db, alice)
    clock = Clock(T0)
    main = ScriptedModel("main", answer("好"))
    scheduler, _, _ = wired(db, clock, chat_for(db, clock, main, memory=True))

    await run_at(scheduler, clock, DUE + 1)

    (request,) = main.requests
    assert PROFILE_NOTICE not in request.system
    assert "称呼：小王" not in request.system


# ---- 评审后补的：每次调用前复查、分片与长度、清理、说明被打断 ----


def pausing_check(db: Database, user: User, *, after: int) -> Callable[[], Awaitable[bool]]:
    """真实的复查；第 `after` 次复查（照常通过）之后立即生效 `/pause`，模拟复查与下一步之间的空当。"""
    calls = 0

    async def check() -> bool:
        nonlocal calls
        calls += 1
        allowed = await db.transaction(request_access, user.id, ADMIN) is RequestAccess.OK
        if calls == after:
            await db.transaction(access.set_paused, True, T0)
        return allowed

    return check


async def test_pause_right_after_the_first_check_stops_before_the_decision(
    db: Database,
) -> None:
    alice = await invited(db, ALICE, "小王")
    clock = Clock(T0)
    main, other = ScriptedModel("main", answer("好")), ScriptedModel("other", answer("好"))
    decider = FakeDecider(chances(main=0.9, other=0.1))
    chat = chat_for(db, clock, main, other, decider=decider)
    task = RequestTask(user=alice, content="查一下今天的天气", set_at=T0)

    async with asyncio.timeout(HANG_GUARD):
        outcome = await chat.run_request(task, pausing_check(db, alice, after=1))

    assert isinstance(outcome, RequestStopped)
    assert decider.requests == []
    assert main.requests == other.requests == []


async def test_pause_before_the_first_chat_model_without_decisions_stops_it(
    db: Database,
) -> None:
    alice = await invited(db, ALICE, "小王")
    clock = Clock(T0)
    main = ScriptedModel("main", answer("好"))
    chat = chat_for(db, clock, main)
    task = RequestTask(user=alice, content="查一下今天的天气", set_at=T0)

    async with asyncio.timeout(HANG_GUARD):
        outcome = await chat.run_request(task, pausing_check(db, alice, after=1))

    assert isinstance(outcome, RequestStopped)
    assert main.requests == []


async def test_pause_after_the_decision_stops_the_first_chat_model(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    clock = Clock(T0)
    main, other = ScriptedModel("main", answer("好")), ScriptedModel("other", answer("好"))
    decider = FakeDecider(chances(main=0.9, other=0.1))
    chat = chat_for(db, clock, main, other, decider=decider)
    task = RequestTask(user=alice, content="查一下今天的天气", set_at=T0)

    async with asyncio.timeout(HANG_GUARD):
        outcome = await chat.run_request(task, pausing_check(db, alice, after=2))

    assert isinstance(outcome, RequestStopped)
    assert len(decider.requests) == 1
    assert main.requests == other.requests == []


async def test_task_text_is_escaped_and_folded_into_one_line(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice, content="看看 *新闻*\n和 [天气](x)")
    clock = Clock(T0)
    scheduler, plain, markdown = wired(
        db, clock, chat_for(db, clock, ScriptedModel("main", answer("好")))
    )
    markdown.results = [Delivery.NOT_SENT]

    await run_at(scheduler, clock, DUE + 1)

    ((_, shown),) = markdown.sent
    assert shown == "**定时任务**：看看 \\*新闻\\* 和 ［天气］（x）\n\n好"
    assert plain.sent == [(ALICE, "定时任务：看看 *新闻* 和 [天气](x)\n\n好")]  # 纯文本版不转义


def answer_parts(db: Database, text: str) -> Callable[[], Awaitable[RequestAnswer]]:
    async def run() -> RequestAnswer:
        alice = await invited(db, ALICE, "小王")
        chat = chat_for(db, Clock(T0), ScriptedModel("main", answer(text)))
        task = RequestTask(user=alice, content="查一下今天的天气", set_at=T0)

        async def allowed() -> bool:
            return True

        async with asyncio.timeout(HANG_GUARD):
            outcome = await chat.run_request(task, allowed)
        assert isinstance(outcome, RequestAnswer)
        return outcome

    return run


def within_limit(answer_: RequestAnswer) -> bool:
    return all(
        len(part.markdown.encode()) <= SPLIT_HARD_BYTES
        and len(part.plain.encode()) <= SPLIT_HARD_BYTES
        for part in answer_.parts
    )


async def test_long_answer_is_cut_into_pieces_with_the_same_boundaries(db: Database) -> None:
    paragraph = "很长的一段话 (括号) 与 *强调*。" * 50 + "\n\n"
    body = paragraph * 20

    result = await answer_parts(db, body)()

    assert len(result.parts) >= 2
    assert within_limit(result)
    head_md, head_plain = header(), "定时任务：查一下今天的天气\n\n"
    assert result.parts[0].markdown.startswith(head_md)
    assert result.parts[0].plain.startswith(head_plain)
    # 两种写法按同一段原文切：纯文本各片连起来就是原文。
    assert "".join(part.plain for part in result.parts) == head_plain + body
    # Markdown 版各片连起来也是原文（这段原文里没有 guard 要改写的东西）。
    assert "".join(part.markdown for part in result.parts) == head_md + body


async def test_one_huge_line_is_cut_at_character_boundaries(db: Database) -> None:
    body = "字" * 5000 + "完"  # 一整行，约 15000 字节

    result = await answer_parts(db, body)()

    assert len(result.parts) >= 2
    assert within_limit(result)
    assert "".join(part.plain for part in result.parts).endswith("字字完")
    assert "".join(part.plain for part in result.parts) == "定时任务：查一下今天的天气\n\n" + body


async def test_a_huge_line_inside_a_code_block_closes_and_reopens_the_fence(
    db: Database,
) -> None:
    body = "代码：\n\n```text\n" + "x" * 20000 + "\n```\n后记"

    result = await answer_parts(db, body)()

    assert len(result.parts) >= 2
    assert within_limit(result)
    first, *rest = [part.markdown for part in result.parts]
    assert first.endswith("\n```")
    assert all(part.startswith("```text\n") for part in rest)
    assert rest[-1].endswith("后记")


def test_split_message_never_breaks_a_multibyte_character() -> None:
    text = "汉" * 6000  # 18000 字节，没有换行

    parts = split_message(text, hard=1000, soft=800)

    assert "".join(parts) == text
    assert all(len(part.encode()) <= 1000 for part in parts)


async def test_cleanup_keeps_a_finished_reminder_that_a_queued_task_still_needs(
    db: Database,
) -> None:
    alice = await invited(db, ALICE, "小王")
    rid = await add_request(db, alice)
    gate = asyncio.Event()
    clock = Clock(T0)
    scheduler, plain, _ = scheduler_for(
        db, clock, Executor(RequestFailed(), gate=gate), plain=Sender(Delivery.NOT_SENT)
    )

    clock.now = DUE + 1
    await scheduler.tick()
    await asyncio.wait_for(scheduler_started(scheduler), HANG_GUARD)
    # 一次性的派发时就已发完；排队超过保留期时清理照常跑，这条提醒不能删。
    removed = await db.transaction(purge_reminders, DUE + 3 * 86400, 1)
    assert removed == 0
    gate.set()
    clock.now = DUE + 3 * 86400
    async with asyncio.timeout(HANG_GUARD):
        await scheduler.settle()

    assert len(plain.sent) == 1
    (failure,) = await failures(db, alice)
    assert (failure.reason, failure.reminder_id) == (FailureReason.REQUEST_FAILED, rid)
    assert [row[:2] for row in await sends(db)] == [("request", "rejected")]
    # 收尾之后，没有告知的失败还引用它，仍然留着；告知之后照常能删。
    await db.execute("UPDATE reminder_failures SET notified_at = ?", (DUE,))
    assert await db.transaction(purge_reminders, DUE + 5 * 86400, 1) == 3


async def scheduler_started(scheduler: ReminderScheduler) -> None:
    while not scheduler._jobs:  # pyright: ignore[reportPrivateUsage]  # noqa: ASYNC110  等定时任务派出去
        await asyncio.sleep(0)


async def test_stopping_while_the_failure_notice_is_sent_records_request_failed(
    db: Database,
) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    clock = Clock(T0)
    blocked = Sender()
    blocked.gate = asyncio.Event()
    scheduler, _, _ = scheduler_for(db, clock, Executor(RequestFailed()), plain=blocked)

    clock.now = DUE + 1
    running = asyncio.create_task(scheduler.run())
    await asyncio.wait_for(blocked.started.wait(), HANG_GUARD)
    outcome = await db.fetch_one("SELECT outcome FROM reminder_sends")
    assert outcome is not None
    assert outcome["outcome"] == "failed"  # 开始发送之前就记下了发的是说明
    scheduler.stop()
    running.cancel()
    async with asyncio.timeout(HANG_GUARD):
        await asyncio.wait([running])

    assert summary(await failures(db, alice)) == [(FailureReason.REQUEST_FAILED, 1)]
    assert [row[:2] for row in await sends(db)] == [("request", "unknown")]


async def test_restart_records_an_interrupted_failure_notice_as_request_failed(
    db: Database,
) -> None:
    alice = await invited(db, ALICE, "小王")
    rid = await add_request(db, alice)

    def leftover(conn: sqlite3.Connection) -> None:
        send_id = conn.execute(
            "INSERT INTO reminder_sends (user_id, status, started_at, action, delivery_at,"
            " outcome) VALUES (?, 'sending', ?, 'request', ?, 'failed') RETURNING id",
            (alice.id, DUE, DUE + 30),
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO reminder_send_items (send_id, position, reminder_id, content, rule,"
            " fire_at) VALUES (?, 0, ?, '查天气', '一次', ?)",
            (send_id, rid, DUE),
        )

    await db.transaction(leftover)
    clock = Clock(DUE + 3600)
    scheduler, _, _ = scheduler_for(db, clock, Executor())

    await scheduler.recover()

    (failure,) = await failures(db, alice)
    assert (failure.reason, failure.content) == (FailureReason.REQUEST_FAILED, "定时任务：查天气")


# ---- 第 2 轮评审后补的：超长围栏不卡住、发到中途被取消、没做成之后等锁时关停 ----


async def test_split_message_with_huge_fences_finishes_within_the_limit() -> None:
    fence = "~" * 7100  # 重开加闭合的围栏就超过上限
    text = f"开头\n\n{fence}\n" + "代码" * 5000 + "\n" + "x" * 20000 + f"\n{fence}\n后记"

    async with asyncio.timeout(HANG_GUARD):
        parts = await asyncio.to_thread(split_message, text)

    assert 2 <= len(parts) < 50
    assert all(len(part.encode()) <= SPLIT_HARD_BYTES for part in parts)
    assert parts[0].startswith("开头")
    assert parts[-1].endswith("后记")
    joined = "".join(parts)
    assert joined.count("代码") == 5000  # 多字节字符没有被切坏
    assert joined.count("x") >= 20000


class StopAfter(Sender):
    """发完第 `count` 条之后调用 `stop()`（模拟关停：取消在下一次等待时送达）；`hold` 为真时从第 `count + 1` 条起一直
    等着不返回（在途的那一次）。"""

    def __init__(self, scheduler: list[ReminderScheduler], count: int, *results: Delivery) -> None:
        super().__init__(*results)
        self.scheduler = scheduler
        self.count = count
        self.hold = False

    async def __call__(self, openid: str, text: str) -> Delivery:
        if self.hold and len(self.sent) >= self.count:
            self.sent.append((openid, text))
            self.scheduler[0].stop()
            await asyncio.Event().wait()
        delivery = await super().__call__(openid, text)
        if not self.hold and len(self.sent) == self.count:
            self.scheduler[0].stop()
        return delivery


async def test_stopping_while_a_later_piece_is_in_flight_keeps_what_was_delivered(
    db: Database,
) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    holder: list[ReminderScheduler] = []
    markdown = StopAfter(holder, 1)
    markdown.hold = True
    clock = Clock(T0)
    scheduler, _, _ = scheduler_for(db, clock, Executor(pieces(3)), markdown=markdown)
    holder.append(scheduler)

    await run_at(scheduler, clock, DUE + 1)

    assert [text for _, text in markdown.sent] == ["md-0", "md-1"]
    # 第一片确认送达，第二片在途时关停：结果不明，两片都记下。
    assert await sends(db) == [("request", "unknown", "查一下今天的天气", "md-0md-1")]
    assert summary(await failures(db, alice)) == [(FailureReason.MAYBE_LOST, 1)]


async def test_stopping_between_pieces_records_the_delivered_ones_as_sent(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    holder: list[ReminderScheduler] = []
    markdown = StopAfter(holder, 1)
    clock = Clock(T0)
    scheduler, _, _ = scheduler_for(db, clock, Executor(pieces(3)), markdown=markdown)
    holder.append(scheduler)

    await run_at(scheduler, clock, DUE + 1)

    # 第一片确认送达后、发第二片之前关停：记发出，存第一片；剩下的没发，记迟到。
    assert [text for _, text in markdown.sent] == ["md-0"]
    assert await sends(db) == [("request", "sent", "查一下今天的天气", "md-0")]
    assert summary(await failures(db, alice)) == [(FailureReason.LATE, 1)]


async def test_stopping_after_a_rejected_first_piece_counts_as_nothing_sent(
    db: Database,
) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    holder: list[ReminderScheduler] = []
    markdown = StopAfter(holder, 1, Delivery.NOT_SENT)
    clock = Clock(T0)
    scheduler, plain, _ = scheduler_for(db, clock, Executor(pieces(2)), markdown=markdown)
    holder.append(scheduler)

    await run_at(scheduler, clock, DUE + 1)

    # 第一片被明确拒绝，改发纯文本之前的复查处关停：什么都没发出，不计入频率。
    assert plain.sent == []
    assert await sends(db) == []
    assert summary(await failures(db, alice)) == [(FailureReason.LATE, 1)]


async def test_stopping_while_a_failed_task_waits_for_the_users_lock_is_request_failed(
    db: Database,
) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    locks, clock = UserLocks(), Clock(T0)
    executor = Executor(RequestFailed(), gate=asyncio.Event())
    scheduler, plain, _ = scheduler_for(db, clock, executor, lock=locks.hold)

    clock.now = DUE + 1
    await scheduler.tick()
    await asyncio.wait_for(executor.started.wait(), HANG_GUARD)
    async with locks.hold(alice.id):  # 用户正在进行一轮
        assert executor.gate is not None
        executor.gate.set()
        await wait_for(lambda: lock_users(locks, alice.id) == 2)  # 记下说明之后才去等锁
        row = await db.fetch_one("SELECT outcome, delivery_at FROM reminder_sends")
        assert row is not None
        assert tuple(row) == ("failed", None)  # 还没开始发，已经记下是说明
        scheduler.stop()
        async with asyncio.timeout(HANG_GUARD):
            await scheduler.settle()

    assert plain.sent == []
    assert summary(await failures(db, alice)) == [(FailureReason.REQUEST_FAILED, 1)]
    assert await sends(db) == []


async def test_restart_classifies_a_failed_task_that_never_started_sending(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    rid = await add_request(db, alice)

    def leftover(conn: sqlite3.Connection) -> None:
        send_id = conn.execute(
            "INSERT INTO reminder_sends (user_id, status, started_at, action, outcome)"
            " VALUES (?, 'sending', ?, 'request', 'failed') RETURNING id",
            (alice.id, DUE),
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO reminder_send_items (send_id, position, reminder_id, content, rule,"
            " fire_at) VALUES (?, 0, ?, '查天气', '一次', ?)",
            (send_id, rid, DUE),
        )

    await db.transaction(leftover)
    scheduler, _, _ = scheduler_for(db, Clock(DUE + 3600), Executor())

    await scheduler.recover()

    assert summary(await failures(db, alice)) == [(FailureReason.REQUEST_FAILED, 1)]
    assert await sends(db) == []


# ---- 第 3 轮评审后补的：片数上限、围栏按实际空间去留、发送成功的证据用确认的时刻 ----


async def test_huge_fences_are_capped_at_six_pieces_quickly(db: Database) -> None:
    fence = "~" * 13000
    body = f"{fence}\n" + "a\n" * 100 + f"{fence}\n"

    started = time.perf_counter()
    result = await answer_parts(db, body)()
    elapsed = time.perf_counter() - started

    assert elapsed < 1.0
    assert len(result.parts) <= MAX_REQUEST_PARTS
    assert within_limit(result)
    last = result.parts[-1]
    assert last.markdown.endswith(f"\n\n{texts.REQUEST_TRUNCATED}")
    assert last.plain.endswith(f"\n\n{texts.REQUEST_TRUNCATED}")


async def test_long_answers_beyond_six_pieces_end_with_the_notice(db: Database) -> None:
    body = ("一段话。" * 125 + "\n\n") * 100  # 约 150 KB

    result = await answer_parts(db, body)()

    assert len(result.parts) == MAX_REQUEST_PARTS
    assert within_limit(result)
    for text in (result.parts[-1].markdown, result.parts[-1].plain):
        assert text.endswith(f"\n\n{texts.REQUEST_TRUNCATED}")
    assert not result.parts[0].plain.endswith(texts.REQUEST_TRUNCATED)


def test_split_limited_work_does_not_grow_with_the_input(monkeypatch: pytest.MonkeyPatch) -> None:
    text = "~" * 13000 + "\n" + "a" * 10_000_000
    fed = 0
    feed = StreamSplitter.feed

    def counting(self: StreamSplitter, chunk: str) -> list[Piece]:
        nonlocal fed
        fed += len(chunk)
        return feed(self, chunk)

    monkeypatch.setattr(StreamSplitter, "feed", counting)
    started = time.perf_counter()
    split = split_limited(text, max_parts=MAX_REQUEST_PARTS)
    elapsed = time.perf_counter() - started

    assert elapsed < 1.0
    assert fed <= MAX_REQUEST_PARTS * SPLIT_HARD_BYTES  # 只处理装得下的那么多原文
    assert split.truncated
    assert len(split.parts) == MAX_REQUEST_PARTS
    assert all(len(part.encode()) <= SPLIT_HARD_BYTES for part in split.parts)


def test_split_limited_keeps_short_text_whole() -> None:
    assert split_limited("晴", max_parts=MAX_REQUEST_PARTS) == Limited(["晴"], False)


async def test_fences_that_still_leave_room_are_kept(db: Database) -> None:
    fence = "~" * 4000
    line = 'x = "[item](literal)" ' + "y" * 5000
    body = f"代码：\n\n{fence}\n{line}\n{line}\n{fence}\n"

    result = await answer_parts(db, body)()

    assert within_limit(result)
    with_code = [part.markdown for part in result.parts if "[item](literal)" in part.markdown]
    assert len(with_code) == 2  # 代码里的字面量没有被改成全角括号
    for part in with_code:
        assert part.count(fence) == 2  # 每片都在补上的（或原有的）围栏里
    assert "［item］" not in "".join(part.markdown for part in result.parts)


async def test_proof_of_the_switch_uses_the_moment_a_piece_was_confirmed(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    holder: list[ReminderScheduler] = []
    markdown = StopAfter(holder, 1)
    markdown.hold = True
    clock = Clock(T0)
    scheduler, _, _ = scheduler_for(db, clock, Executor(pieces(3)), markdown=markdown)
    holder.append(scheduler)
    clock.now = DUE + 1
    await scheduler.tick()
    await wait_for(lambda: len(markdown.sent) == 2)  # 第一片确认送达，第二片在途
    state = await db.transaction(get_user_state, alice.id)
    assert state.push is PushState.ON  # 第一片确认送达时当场记下
    # 第二片在途时用户关掉了开关（平台时间在第一片之后）；关停发生在很久以后。
    applied = await db.transaction(
        record_push, alice.id, PushState.OFF, DUE + 120, event_at=DUE + 100
    )
    assert applied
    clock.now = DUE + 3600
    async with asyncio.timeout(HANG_GUARD):
        await scheduler.settle()

    # 关停收尾不再拿收尾时刻把开关记回「开」；更晚的授权互动照样能改。
    assert (await db.transaction(get_user_state, alice.id)).push is PushState.OFF
    assert await db.transaction(record_push, alice.id, PushState.ON, DUE + 200, event_at=DUE + 150)


# ---- 第 4 轮评审后补的：行边界只认 \n、原有的闭合行、发完后关停、开关证据的时刻 ----


def test_lone_carriage_returns_do_not_make_lines_look_unfinished() -> None:
    # 单独的 \r 不是行尾：之前按 splitlines() 切出的「一行」没写完，被当作可能的围栏开头反复判断（指数级回溯）。
    line = "- " + "-  " * 24 + "x\r 继续写\n"

    started = time.perf_counter()
    split = split_limited(line * 3, max_parts=MAX_REQUEST_PARTS)
    elapsed = time.perf_counter() - started

    assert elapsed < 1.0
    assert split.parts == [line * 3]
    assert not split.truncated


async def test_carriage_returns_in_an_answer_are_handled_quickly(db: Database) -> None:
    body = ("- " + "-  " * 24 + "x\r 继续写\n") * 3 + "结尾"

    started = time.perf_counter()
    result = await answer_parts(db, body)()

    assert time.perf_counter() - started < 1.0
    assert "".join(part.plain for part in result.parts).endswith("结尾")


async def test_original_closing_fence_closes_the_piece_without_wasting_pieces(
    db: Database,
) -> None:
    fence = "~" * 6000
    body = f"{fence}\n" + ("代码行 " * 10 + "\n") * 30 + f"{fence}\n后记"  # 代码约 3 KB

    result = await answer_parts(db, body)()

    assert within_limit(result)
    assert len(result.parts) <= MAX_REQUEST_PARTS
    last = result.parts[-1]
    assert last.markdown.endswith("后记")
    assert last.plain.endswith("后记")
    assert all(texts.REQUEST_TRUNCATED not in part.plain for part in result.parts)


@pytest.mark.parametrize("ending", ["\n", ""])
def test_closing_fence_at_the_very_end_is_recognized_with_or_without_a_newline(
    ending: str,
) -> None:
    fence = "~" * 6000
    text = f"{fence}\n" + ("c" * 99 + "\n") * 37 + fence + ending  # 一片放不下，以闭合围栏结尾

    split = split_limited(text, max_parts=MAX_REQUEST_PARTS)

    assert not split.truncated
    assert len(split.parts) <= 3
    assert all(len(part.encode()) <= SPLIT_HARD_BYTES for part in split.parts)
    assert split.parts[-1].endswith(fence + ending)


async def test_stopping_after_the_last_piece_was_confirmed_records_no_failure(
    db: Database,
) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    holder: list[ReminderScheduler] = []
    markdown = StopAfter(holder, 2)  # 最后一片确认送达后立即关停，取消落在写开关证据的等待上
    clock = Clock(T0)
    scheduler, _, _ = scheduler_for(db, clock, Executor(pieces(2)), markdown=markdown)
    holder.append(scheduler)

    await run_at(scheduler, clock, DUE + 1)

    assert [text for _, text in markdown.sent] == ["md-0", "md-1"]
    assert await sends(db) == [("request", "sent", "查一下今天的天气", "md-0md-1")]
    assert await failures(db, alice) == []


async def test_proof_of_the_switch_is_timed_when_the_piece_was_confirmed(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    started, release = threading.Event(), threading.Event()

    def busy(conn: sqlite3.Connection) -> None:  # 数据库线程正忙（如在做备份）
        started.set()
        release.wait(HANG_GUARD)

    blocking: list[asyncio.Future[None]] = []

    async def occupy(count: int) -> None:
        blocking.append(asyncio.ensure_future(db.transaction(busy)))

    clock = Clock(T0)
    markdown = Hooked(occupy)
    scheduler, _, _ = scheduler_for(db, clock, Executor(), markdown=markdown)
    clock.now = DUE + 1
    await scheduler.tick()
    await wait_for(started.is_set)
    clock.now = DUE + 91  # 证据要等 90 秒才写得进去
    release.set()
    async with asyncio.timeout(HANG_GUARD):
        await scheduler.settle()
        await asyncio.gather(*blocking)

    state = await db.transaction(get_user_state, alice.id)
    assert state.push is PushState.ON
    assert state.push_event_at == DUE + 1 - 60  # 按确认送达的时刻算水位
    # 确认送达 10 秒后用户打开开关的授权互动不会被当作过期。
    assert await db.transaction(record_push, alice.id, PushState.ON, DUE + 92, event_at=DUE + 11)


async def test_result_is_recorded_before_the_users_lock_is_released(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await add_request(db, alice)
    locks, clock = UserLocks(), Clock(T0)
    seen: list[tuple[object, ...]] = []
    waiting: list[asyncio.Task[None]] = []

    async def next_turn() -> None:  # 用户在结果发出时追问：那一轮等着他的锁，开轮时读提醒资料
        async with locks.hold(alice.id):
            row = await db.fetch_one(
                "SELECT s.status, i.result FROM reminder_sends AS s"
                " JOIN reminder_send_items AS i ON i.send_id = s.id"
            )
            assert row is not None
            seen.append(tuple(row))

    async def asked(count: int) -> None:
        waiting.append(asyncio.create_task(next_turn()))

    scheduler, _, _ = scheduler_for(db, clock, Executor(), markdown=Hooked(asked), lock=locks.hold)

    await run_at(scheduler, clock, DUE + 1)
    async with asyncio.timeout(HANG_GUARD):
        await asyncio.gather(*waiting)

    assert seen == [("sent", MD)]


# ---- 排队太久按迟到处理（第 2 段第 3 轮评审） ----


async def queue_behind_two(db: Database, minutes: int) -> tuple[Executor, Sender, list[User]]:
    """三个用户的定时任务同一分钟到期：前两个占着两个名额（等 `gate`），第三个排队；放行前把时钟往后拨 `minutes`
    分钟。返回执行方、Markdown 发送的替身与三个用户。"""
    users = [await invited(db, f"FAKE-OPENID-Q{n}", f"用户{n}") for n in range(3)]
    for user in users:
        await add_request(db, user)
    gate = asyncio.Event()
    clock, executor = Clock(T0), Executor(gate=gate)
    scheduler, _, markdown = scheduler_for(db, clock, executor)

    clock.now = DUE + 1
    assert await scheduler.tick() == 3
    await wait_for(lambda: executor.running == 2)
    clock.now = DUE + 1 + minutes * 60
    gate.set()
    async with asyncio.timeout(HANG_GUARD):
        await scheduler.settle()
    return executor, markdown, users


async def test_task_queued_past_the_grace_is_not_run(db: Database) -> None:
    executor, markdown, users = await queue_behind_two(db, 31)  # 宽限默认 30 分钟

    assert executor.calls == 2  # 第三个没交给模型
    assert len(markdown.sent) == 2
    assert summary(await failures(db, users[2])) == [(FailureReason.LATE, 1)]
    rows = await db.fetch_all("SELECT user_id FROM reminder_sends ORDER BY id")
    assert [row["user_id"] for row in rows] == [users[0].id, users[1].id]  # 第三个的发出记录删掉了


async def test_task_queued_within_the_grace_still_runs(db: Database) -> None:
    executor, markdown, users = await queue_behind_two(db, 10)

    assert executor.calls == 3
    assert len(markdown.sent) == 3
    for user in users:
        assert await failures(db, user) == []


class Slow(Executor):
    """每次执行都让替身时钟往后走 `minutes` 分钟（主、备调用合计的耗时），同时执行的几个各从自己开始的时刻算。"""

    def __init__(self, clock: Clock, minutes: int) -> None:
        super().__init__()
        self.clock = clock
        self.minutes = minutes

    async def __call__(self, task: RequestTask, check: RequestCheck) -> RequestOutcome:
        started = self.clock.now
        await asyncio.sleep(0)
        self.clock.now = max(self.clock.now, started + self.minutes * 60)
        return await super().__call__(task, check)


async def test_long_queues_do_not_hide_fresh_results_from_recently_sent(db: Database) -> None:
    from qtalk_bot.reminders import recent_deliveries

    alice = await invited(db, ALICE, "小王")
    settings = ReminderSettings(
        max_active=100, hourly_limit=60, daily_limit=1440, request_daily_limit=1000
    )
    for n in range(30):
        await add_request(db, alice, content=f"任务{n}", settings=settings)
    clock = Clock(T0)
    scheduler, _, markdown = scheduler_for(db, clock, Slow(clock, 239), settings=settings)

    await run_at(scheduler, clock, DUE + 1)

    sent = await db.fetch_all(
        "SELECT i.content, s.delivery_at FROM reminder_sends AS s"
        " JOIN reminder_send_items AS i ON i.send_id = s.id WHERE s.status = 'sent'"
    )
    now = int(clock.now)
    fresh = {row["content"] for row in sent if row["delivery_at"] >= now - 86400}
    assert fresh
    recent = await db.transaction(recent_deliveries, alice.id, now - 86400, 30)
    assert fresh <= {r.content for r in recent}  # 最近 24 小时内实际发出的都在
    assert len(markdown.sent) == len(sent)


# ---- 排队到宽限到期就放弃、过期时复查授权（第 2 段第 4 轮评审） ----


class Blocker(Executor):
    """`holders` 里的用户的任务一直占着名额（等 `hold`），别的照常。"""

    def __init__(self, holders: set[int], hold: asyncio.Event) -> None:
        super().__init__()
        self.holders = holders
        self.hold = hold
        self.held = 0

    async def __call__(self, task: RequestTask, check: RequestCheck) -> RequestOutcome:
        if task.user.id in self.holders:
            self.held += 1
            await self.hold.wait()
        return await super().__call__(task, check)


class Timer:
    """替身的 sleep：记下每次要睡的秒数（`calls`），不真等，`fire()` 时叫醒正在睡的（像单调时钟上的计时器到点，
    与墙钟 `Clock` 无关）。"""

    def __init__(self) -> None:
        self.calls: list[float] = []
        self._waiting: list[asyncio.Event] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)
        woken = asyncio.Event()
        self._waiting.append(woken)
        await woken.wait()

    def fire(self) -> None:
        for woken in self._waiting:
            woken.set()
        self._waiting.clear()


@dataclasses.dataclass
class Queue:
    scheduler: ReminderScheduler
    clock: Clock
    executor: Blocker
    hold: asyncio.Event  # 置位时占着名额的两个放开
    timer: Timer  # 排队等名额的计时器
    plain: Sender


async def two_slots_taken(db: Database, settings: ReminderSettings) -> Queue:
    """两个别的用户的定时任务原定 `DUE`，派发后一直占着两个名额。之后到期的定时任务都要排队；等待到期用替身的
    sleep（`Timer`），不真等。"""
    holders = [await invited(db, f"FAKE-OPENID-H{n}", f"占位{n}") for n in range(2)]
    for user in holders:
        await add_request(db, user, settings=settings)
    hold, timer = asyncio.Event(), Timer()
    clock, plain = Clock(T0), Sender()
    executor = Blocker({user.id for user in holders}, hold)
    scheduler = ReminderScheduler(
        db,
        send=plain,
        send_markdown=Sender(),
        settings=settings,
        timezone=TZ,
        admin_openid=ADMIN,
        clock=clock,
        sleep=timer,
        execute=executor,
    )
    clock.now = DUE + 1
    await scheduler.tick()
    await wait_for(lambda: executor.held == 2)
    return Queue(scheduler, clock, executor, hold, timer, plain)


async def settled(queue: Queue) -> None:
    """放开占位的两个、等都结束，再确认名额都还回来了（放弃排队的没有留下等待去拿走一个不还）。"""
    queue.hold.set()
    async with asyncio.timeout(HANG_GUARD):
        await queue.scheduler.settle()
    assert queued(queue.scheduler) == 0
    assert free_slots(queue.scheduler) == REQUEST_CONCURRENCY


async def test_a_task_waiting_past_the_grace_frees_its_rate_slot(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    settings = ReminderSettings(hourly_limit=1, daily_limit=50, grace_minutes=2)
    queue = await two_slots_taken(db, settings)
    # 原定 15:59 的定时任务 16:00 补派发后排队；原定 16:02 的普通提醒要用这一小时的名额。
    await add_request(db, alice, when="2026-11-20T15:59", settings=settings)
    await add_request(
        db,
        alice,
        when="2026-11-20T16:02",
        action=ReminderAction.MESSAGE,
        content="吃药",
        settings=settings,
    )
    waits = len(queue.timer.calls)
    assert await queue.scheduler.tick() == 1
    await wait_for(lambda: len(queue.timer.calls) > waits)  # 排队的计时器登记上了
    assert queue.timer.calls[waits:] == [
        60
    ]  # 16:00:01 起排队，等到 15:59 + 2 分钟的宽限过完（16:01:01）

    queue.clock.now = at("2026-11-20T16:02") + 1  # 宽限到期：等名额的那一方放弃
    queue.timer.fire()
    await wait_for(lambda: len(queue.scheduler._jobs) == 2)  # pyright: ignore[reportPrivateUsage]  只剩占位的两个
    assert queued(queue.scheduler) == 0  # 放弃时连名额的等待一起撤掉
    assert await queue.scheduler.tick() == 1
    await wait_for(lambda: bool(queue.plain.sent))
    await settled(queue)

    assert queue.plain.sent == [(ALICE, "提醒：吃药\n16:02")]  # 名额没被排队的定时任务占着
    assert summary(await failures(db, alice)) == [(FailureReason.LATE, 1)]
    assert alice.id not in {task.user.id for task in queue.executor.tasks}


async def test_a_wall_clock_set_back_while_waiting_does_not_drop_the_task_early(
    db: Database,
) -> None:
    alice = await invited(db, ALICE, "小王")
    settings = ReminderSettings(grace_minutes=2)
    queue = await two_slots_taken(db, settings)
    await add_request(db, alice, when="2026-11-20T16:00", settings=settings)
    waits = len(queue.timer.calls)
    assert await queue.scheduler.tick() == 1
    await wait_for(lambda: len(queue.timer.calls) > waits)  # 排队的计时器登记上了
    assert queue.timer.calls[waits:] == [120]  # 16:00:01 起排队，宽限 16:02:01 过完
    waits = len(queue.timer.calls)

    # 计时器按单调时钟睡满了 120 秒，墙钟却在这期间回拨了一分钟：按墙钟还在宽限内，接着等剩下的 60 秒。
    queue.clock.now = DUE + 61
    queue.timer.fire()
    await wait_for(lambda: len(queue.timer.calls) > waits)
    assert queue.timer.calls[-1] == 60
    assert len(queue.scheduler._jobs) == 3  # pyright: ignore[reportPrivateUsage]  还在排队
    await settled(queue)

    assert alice.id in {task.user.id for task in queue.executor.tasks}
    assert await failures(db, alice) == []


async def test_a_task_still_queued_after_waiting_again_gives_up_at_the_grace(
    db: Database,
) -> None:
    alice = await invited(db, ALICE, "小王")
    settings = ReminderSettings(grace_minutes=2)
    queue = await two_slots_taken(db, settings)
    await add_request(db, alice, when="2026-11-20T16:00", settings=settings)
    waits = len(queue.timer.calls)
    assert await queue.scheduler.tick() == 1
    await wait_for(lambda: len(queue.timer.calls) > waits)
    waits = len(queue.timer.calls)
    queue.clock.now = DUE + 61  # 墙钟回拨过：醒来时还在宽限内，接着等
    queue.timer.fire()
    await wait_for(lambda: len(queue.timer.calls) > waits)

    queue.clock.now = DUE + 2 * 60 + 1  # 续等到宽限截止，名额仍被占着
    queue.timer.fire()
    await wait_for(lambda: len(queue.scheduler._jobs) == 2)  # pyright: ignore[reportPrivateUsage]  只剩占位的两个
    assert queued(queue.scheduler) == 0  # 放弃时连名额的等待一起撤掉
    rows = await db.fetch_all("SELECT id FROM reminder_sends WHERE user_id = ?", (alice.id,))
    await settled(queue)

    assert rows == []  # 发出记录删掉了，不再占着额度
    assert summary(await failures(db, alice)) == [(FailureReason.LATE, 1)]
    assert alice.id not in {task.user.id for task in queue.executor.tasks}


@pytest.mark.parametrize(
    ("change", "reason"),
    [("disable", None), ("unfriend", None), ("pause", FailureReason.PAUSED)],
)
async def test_expiring_rechecks_who_may_still_use_it(
    db: Database, change: str, reason: FailureReason | None
) -> None:
    alice = await invited(db, ALICE, "小王")
    settings = ReminderSettings(grace_minutes=2)
    queue = await two_slots_taken(db, settings)
    await add_request(db, alice, when="2026-11-20T16:00", settings=settings)
    waits = len(queue.timer.calls)
    assert await queue.scheduler.tick() == 1
    await wait_for(lambda: len(queue.timer.calls) > waits)  # 排上了队
    match change:
        case "disable":
            await db.transaction(access.set_user_status, alice.id, UserStatus.DISABLED)
        case "unfriend":
            await db.transaction(lambda conn: record_friend(conn, alice.id, present=False, at=DUE))
        case _:
            await db.transaction(access.set_paused, True, DUE)

    queue.clock.now = DUE + 3 * 60 + 1
    queue.timer.fire()
    await wait_for(lambda: len(queue.scheduler._jobs) == 2)  # pyright: ignore[reportPrivateUsage]
    assert queued(queue.scheduler) == 0  # 放弃时连名额的等待一起撤掉
    rows = await db.fetch_all("SELECT id FROM reminder_sends WHERE user_id = ?", (alice.id,))
    await settled(queue)

    assert rows == []
    assert [r.reason for r in await failures(db, alice)] == ([] if reason is None else [reason])
    assert alice.id not in {task.user.id for task in queue.executor.tasks}


async def test_results_sent_more_than_a_day_after_dispatch_stay_in_recently_sent(
    db: Database,
) -> None:
    from qtalk_bot.reminders import recent_deliveries

    alice = await invited(db, ALICE, "小王")
    settings = ReminderSettings(grace_minutes=1440)  # 合法配置里最长的宽限
    holders = [await invited(db, f"FAKE-OPENID-L{n}", f"占位{n}") for n in range(2)]
    for user in holders:
        await add_request(db, user, settings=settings)
    hold = asyncio.Event()
    clock = Clock(T0)

    class Slow(Blocker):
        async def __call__(self, task: RequestTask, check: RequestCheck) -> RequestOutcome:
            if task.user.id == alice.id:
                clock.now += 120 * 60  # 主、备调用合计 2 小时
            return await super().__call__(task, check)

    executor = Slow({user.id for user in holders}, hold)
    scheduler, _, _ = scheduler_for(db, clock, executor, settings=settings)
    clock.now = DUE + 1
    await scheduler.tick()
    await wait_for(lambda: executor.held == 2)
    await add_request(db, alice, when="2026-11-20T16:01", settings=settings)
    clock.now = DUE + 61
    assert await scheduler.tick() == 1
    await wait_for(lambda: queued(scheduler) == 1)  # 派发过了、排上了队，再拨时钟
    clock.now = DUE + 60 + 1439 * 60  # 排队将近一天，还在宽限之内
    hold.set()
    async with asyncio.timeout(HANG_GUARD):
        await scheduler.settle()

    row = await db.fetch_one(
        "SELECT started_at, delivery_at FROM reminder_sends WHERE user_id = ? AND status = 'sent'",
        (alice.id,),
    )
    assert row is not None
    assert row["delivery_at"] - row["started_at"] > 86400  # 派发到发送超过一天
    now = row["delivery_at"] + 23 * 3600  # 发出之后 23 小时，仍在最近 24 小时里
    recent = await db.transaction(recent_deliveries, alice.id, now - 86400, 5)
    assert [r.content for r in recent] == ["查一下今天的天气"]

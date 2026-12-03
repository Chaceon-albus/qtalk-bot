"""定时任务的设置一侧（第 2 段）：`set_reminder` 的 action、卡片与列表的写法、只有管理员能用、准入检查里定时任务的计法、
提醒资料里的 action 与 result，以及两条不变量。不碰网络，替身同 `test_reminder_tools.py`，数据库是真的。"""

import json
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from tests.test_conversation import ADMIN, ALICE, BOB, SHANGHAI, START, invited
from tests.test_conversation_images import Call
from tests.test_conversation_topics import say
from tests.test_memory_tools import QueueModel, answer
from tests.test_reminder_tools import (
    LIST,
    MINUTES,
    ask_set,
    buttons,
    cancel_call,
    last_reply,
    listing_of,
    markdown_of,
    press,
    reminder_chat,
    result,
    set_call,
    silent,
    system_of,
)

from qtalk_bot import access, texts
from qtalk_bot.access import User, UserStatus
from qtalk_bot.config import ReminderSettings
from qtalk_bot.llm import TextPart
from qtalk_bot.reminder_tools import parse_set
from qtalk_bot.reminders import (
    Admitted,
    Candidate,
    Created,
    RateExceeded,
    ReminderAction,
    RequestsAdminOnly,
    RequestsExceeded,
    active_reminders,
    check_admission,
    create_reminder,
)
from qtalk_bot.storage import DATABASE_FILENAME, Database
from qtalk_bot.triggers import parse_trigger

# START 是上海时间 2027-01-15 16:00 星期五。
TOMORROW_8 = "2027-01-16T08:00"
TASK = "告诉我今天上海的天气，要不要带伞"


@pytest.fixture
async def db(tmp_path: Path) -> AsyncIterator[Database]:
    async with await Database.open(tmp_path / DATABASE_FILENAME) as database:
        yield database


def request_once(at: str = TOMORROW_8, text: str = TASK, **fields: object) -> Call:
    return set_call(text, action="request", kind="once", at=at, **fields)


async def plant(
    db: Database,
    user: User,
    text: str,
    *,
    action: ReminderAction = ReminderAction.MESSAGE,
    **fields: object,
) -> int:
    trigger = parse_trigger(fields, now=START, timezone=SHANGHAI)
    created = await db.transaction(
        create_reminder,
        user.id,
        Candidate(content=text, trigger=trigger, anchor=START, action=action),
        settings=ReminderSettings(),
        timezone=SHANGHAI,
        now=START,
        exempt=True,
    )
    assert isinstance(created, Created)
    return created.reminder.id


async def actions(db: Database, user: User) -> list[tuple[str, str]]:
    found = await db.transaction(active_reminders, user.id)
    return [(r.content, r.action.value) for r in found]


async def admin_user(db: Database) -> User:
    return await db.transaction(access.ensure_user, ADMIN, texts.ADMIN_NAME, 0)


# ---- 参数 ----


@pytest.mark.parametrize("action", [None, "", "remind", 1, ["request"], {"request": True}])
def test_action_is_required_and_checked(action: object) -> None:
    values: dict[str, object] = {
        "action": action,
        "text": "吃药",
        "kind": "once",
        "at": TOMORROW_8,
        "delay_minutes": 0,
        "every": 0,
        "unit": "none",
        "start": "",
        "times": [],
        "weekdays": [],
        "monthdays": [],
        "months": [],
        "end": "",
        "count": 0,
        "replaces": 0,
    }
    if action is None:
        del values["action"]
    parsed = parse_set(json.dumps(values), now=START, timezone=SHANGHAI)
    assert parsed == "action：应为 message（普通提醒）或 request（定时任务）"


def test_action_is_parsed() -> None:
    values: dict[str, object] = {
        "action": "request",
        "text": TASK,
        "kind": "once",
        "at": TOMORROW_8,
        "delay_minutes": 0,
        "every": 0,
        "unit": "none",
        "start": "",
        "times": [],
        "weekdays": [],
        "monthdays": [],
        "months": [],
        "end": "",
        "count": 0,
        "replaces": 0,
    }
    parsed = parse_set(json.dumps(values), now=START, timezone=SHANGHAI)
    assert not isinstance(parsed, str)
    assert parsed.action is ReminderAction.REQUEST


# ---- 设置、修改、取消、列表 ----


async def test_setting_a_task_shows_its_own_card_and_is_stored_as_a_request(
    db: Database, tmp_path: Path
) -> None:
    alice = await invited(db, ALICE, "小王")
    model = QueueModel()
    chat = reminder_chat(db, tmp_path, model)

    channel = await silent(chat, model, alice, request_once(text="看看 *新闻*"))

    error, text = result(model)
    assert not error
    assert '"action": "request"' in text
    assert markdown_of(channel) == (
        "要设这个定时任务吗？\n\n- **到点执行**：看看 \\*新闻\\*\n    - **时间**：明天 08:00\n\n"
        f"按钮 {MINUTES} 分钟内有效。"
    )
    note, _ = await last_reply(db)
    assert note == "[发了设置提醒的确认卡片：定时任务：看看 *新闻*；一次：1 月 16 日 星期六 08:00]"

    reply = await press(chat, ALICE, buttons(channel)[0])

    assert reply == "设置好了，我会在明天 08:00 执行。"
    assert await actions(db, alice) == [("看看 *新闻*", "request")]


async def test_periodic_task_reply_says_execute(db: Database, tmp_path: Path) -> None:
    alice = await invited(db, ALICE, "小王")
    model = QueueModel()
    chat = reminder_chat(db, tmp_path, model)
    channel = await ask_set(
        chat,
        model,
        alice,
        set_call(TASK, action="request", kind="calendar", times=["08:00"], count=3),
    )

    assert await press(chat, ALICE, buttons(channel)[0]) == (
        "设置好了，下次在明天 08:00 执行，还剩 3 次。"
    )
    endless = await ask_set(
        chat, model, alice, set_call("看新闻", action="request", kind="calendar", times=["09:00"])
    )
    assert await press(chat, ALICE, buttons(endless)[0]) == "设置好了，下次在明天 09:00 执行。"


@pytest.mark.parametrize(
    ("old", "new", "title", "replaced"),
    [
        (ReminderAction.MESSAGE, "request", "要把这个定时任务改成下面这样吗？", "喝水"),
        (ReminderAction.REQUEST, "message", "要把这条提醒改成下面这样吗？", "定时任务：喝水"),
        (ReminderAction.REQUEST, "request", "要把这个定时任务改成下面这样吗？", "定时任务：喝水"),
    ],
)
async def test_modifying_can_switch_between_message_and_task(
    db: Database,
    tmp_path: Path,
    old: ReminderAction,
    new: str,
    title: str,
    replaced: str,
) -> None:
    alice = await invited(db, ALICE, "小王")
    mine = await plant(db, alice, "喝水", action=old, kind="calendar", times=["08:00"])
    model = QueueModel()
    chat = reminder_chat(db, tmp_path, model)

    channel = await ask_set(
        chat,
        model,
        alice,
        set_call("喝温水", action=new, kind="calendar", times=["09:00"], replaces=mine),
    )

    markdown = markdown_of(channel)
    assert markdown.startswith(f"{title}\n\n")
    assert f"    - **替换**：{replaced}\n" in markdown
    reply = await press(chat, ALICE, buttons(channel)[0])
    verb = "执行" if new == "request" else "提醒你"
    assert reply == f"改好了，下次在明天 09:00 {verb}。"
    assert await actions(db, alice) == [("喝温水", new)]


async def test_cancel_card_and_list_mark_tasks(db: Database, tmp_path: Path) -> None:
    alice = await invited(db, ALICE, "小王")
    task = await plant(
        db, alice, TASK, action=ReminderAction.REQUEST, kind="calendar", times=["08:00"]
    )
    plain = await plant(db, alice, "喝水", kind="calendar", times=["09:00"])
    model = QueueModel()
    chat = reminder_chat(db, tmp_path, model)

    channel = await silent(chat, model, alice, cancel_call(task, plain))
    markdown = markdown_of(channel)
    assert markdown.startswith(
        "要取消这 2 条提醒吗？\n\n- 定时任务：告诉我今天上海的天气，要不要带伞\n"
    )
    assert "\n- 喝水\n" in markdown
    note, _ = await last_reply(db)
    assert note == "[发了取消提醒的确认卡片：定时任务：告诉我今天上海的天气，要不要带伞、喝水]"
    _, text = result(model)
    assert '"action": "request"' in text

    # 还没点确认的定时任务在列表里同样写明。
    await ask_set(chat, model, alice, request_once(text="看新闻"))
    model.then(LIST, *answer(""))
    listed = await say(chat, alice, "我有哪些提醒")

    shown = listing_of(listed)
    assert shown.startswith("你现在有 2 条提醒：\n")
    assert "- 定时任务：告诉我今天上海的天气，要不要带伞\n" in shown
    assert "- 喝水\n" in shown
    assert shown.endswith("待确认，点过「确认」才会生效的：\n\n- 定时任务：看新闻")
    _, text = result(model)
    data = json.loads(text[text.index("{") :])
    assert [(r["text"], r["action"]) for r in data["reminders"]] == [
        (TASK, "request"),
        ("喝水", "message"),
    ]
    assert data["waiting_confirmation"] == [{"action": "request", "text": "看新闻"}]


# ---- 只有管理员能用 ----


async def test_zero_daily_limit_leaves_tasks_to_the_admin(db: Database, tmp_path: Path) -> None:
    alice = await invited(db, ALICE, "小王")
    admin = await admin_user(db)
    model = QueueModel()
    chat = reminder_chat(db, tmp_path, model, settings=ReminderSettings(request_daily_limit=0))

    channel = await ask_set(chat, model, alice, request_once())

    error, text = result(model)
    assert error
    assert "定时任务现在只有管理员能用" in text
    assert channel.buttons == []
    # 普通提醒照常能设。
    plain = await ask_set(chat, model, alice, set_call("吃药", kind="once", at=TOMORROW_8))
    assert await press(chat, ALICE, buttons(plain)[0]) is not None
    # 管理员不受限。
    mine = await ask_set(chat, model, admin, request_once())
    assert await press(chat, ADMIN, buttons(mine)[0]) == "设置好了，我会在明天 08:00 执行。"
    assert await actions(db, admin) == [(TASK, "request")]


async def test_admin_only_is_checked_again_when_confirming(db: Database, tmp_path: Path) -> None:
    alice = await invited(db, ALICE, "小王")
    model = QueueModel()
    chat = reminder_chat(db, tmp_path, model)
    channel = await ask_set(chat, model, alice, request_once())
    # 配置改成只有管理员能用（重启之前按钮已经发出去了的情形）。
    chat._reminder_settings = ReminderSettings(request_daily_limit=0)  # pyright: ignore[reportPrivateUsage]  模拟配置变了

    assert await press(chat, ALICE, buttons(channel)[0]) == texts.REQUEST_ADMIN_ONLY
    assert await actions(db, alice) == []


# ---- 准入检查 ----


async def admit(
    db: Database,
    user: User,
    action: ReminderAction,
    settings: ReminderSettings,
    *,
    exempt: bool = False,
    replaces: int | None = None,
    **fields: object,
) -> object:
    trigger = parse_trigger(fields, now=START, timezone=SHANGHAI)
    return await db.transaction(
        check_admission,
        user.id,
        Candidate(content="新的", trigger=trigger, anchor=START, action=action),
        settings=settings,
        timezone=SHANGHAI,
        now=START,
        replaces=replaces,
        exempt=exempt,
    )


async def test_tasks_count_one_message_each_in_the_same_minute(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await plant(db, alice, "喝水", kind="calendar", times=["08:00"])
    one_per_hour = ReminderSettings(hourly_limit=1, daily_limit=50)

    # 普通提醒同一分钟的合并成一条；定时任务各算一条。
    merged = await admit(
        db, alice, ReminderAction.MESSAGE, one_per_hour, kind="calendar", times=["08:00"]
    )
    assert isinstance(merged, Admitted)
    separate = await admit(
        db, alice, ReminderAction.REQUEST, one_per_hour, kind="calendar", times=["08:00"]
    )
    assert isinstance(separate, RateExceeded)
    assert separate.count == 2
    # 已有的是定时任务时，新的普通提醒同一分钟也不合并。
    bob = await invited(db, BOB, "小李")
    await plant(db, bob, "看新闻", action=ReminderAction.REQUEST, kind="calendar", times=["08:00"])
    message = await admit(
        db, bob, ReminderAction.MESSAGE, one_per_hour, kind="calendar", times=["08:00"]
    )
    assert isinstance(message, RateExceeded)
    assert message.count == 2


async def test_daily_task_limit_is_simulated(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    await plant(
        db, alice, "看新闻", action=ReminderAction.REQUEST, kind="calendar", times=["08:00"]
    )
    one_a_day = ReminderSettings(request_daily_limit=1)

    exceeded = await admit(
        db, alice, ReminderAction.REQUEST, one_a_day, kind="calendar", times=["09:00"]
    )
    assert isinstance(exceeded, RequestsExceeded)
    assert (exceeded.count, exceeded.limit) == (2, 1)
    # 普通提醒不计入；管理员不受限。
    plain = await admit(
        db, alice, ReminderAction.MESSAGE, one_a_day, kind="calendar", times=["09:00"]
    )
    assert isinstance(plain, Admitted)
    exempt = await admit(
        db,
        alice,
        ReminderAction.REQUEST,
        one_a_day,
        exempt=True,
        kind="calendar",
        times=["09:00"],
    )
    assert isinstance(exempt, Admitted)
    # 上限为 0 时只有管理员能用。
    zero = ReminderSettings(request_daily_limit=0)
    assert isinstance(
        await admit(db, alice, ReminderAction.REQUEST, zero, kind="once", at=TOMORROW_8),
        RequestsAdminOnly,
    )
    assert isinstance(
        await admit(
            db, alice, ReminderAction.REQUEST, zero, exempt=True, kind="once", at=TOMORROW_8
        ),
        Admitted,
    )


async def test_daily_task_limit_leaves_out_the_one_being_replaced(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")
    old = await plant(
        db, alice, "看新闻", action=ReminderAction.REQUEST, kind="calendar", times=["08:00"]
    )
    one_a_day = ReminderSettings(request_daily_limit=1)

    replaced = await admit(
        db,
        alice,
        ReminderAction.REQUEST,
        one_a_day,
        replaces=old,
        kind="calendar",
        times=["09:00"],
    )

    assert isinstance(replaced, Admitted)


async def test_tasks_already_started_today_count(db: Database) -> None:
    alice = await invited(db, ALICE, "小王")

    def started(conn: sqlite3.Connection) -> None:
        conn.execute(
            "INSERT INTO reminder_sends (user_id, status, started_at, action) VALUES (?, ?, ?, ?)",
            (alice.id, "sent", START - 3600, "request"),
        )
        conn.execute(
            "INSERT INTO reminder_sends (user_id, status, started_at, action) VALUES (?, ?, ?, ?)",
            (alice.id, "rejected", START - 1800, "request"),  # 被拒的不算
        )

    await db.transaction(started)
    one_a_day = ReminderSettings(request_daily_limit=1)

    today = await admit(
        db, alice, ReminderAction.REQUEST, one_a_day, kind="once", at="2027-01-15T20:00"
    )
    tomorrow = await admit(db, alice, ReminderAction.REQUEST, one_a_day, kind="once", at=TOMORROW_8)

    assert isinstance(today, RequestsExceeded)
    assert today.count == 2
    assert isinstance(tomorrow, Admitted)


async def test_daily_task_limit_is_told_to_the_model_and_on_confirming(
    db: Database, tmp_path: Path
) -> None:
    alice = await invited(db, ALICE, "小王")
    await plant(
        db, alice, "看新闻", action=ReminderAction.REQUEST, kind="calendar", times=["08:00"]
    )
    model = QueueModel()
    settings = ReminderSettings(request_daily_limit=2)
    chat = reminder_chat(db, tmp_path, model, settings=settings)

    first = await ask_set(
        chat, model, alice, set_call("看股市", action="request", kind="calendar", times=["09:00"])
    )
    second = await ask_set(
        chat, model, alice, set_call("看天气", action="request", kind="calendar", times=["10:00"])
    )
    assert await press(chat, ALICE, buttons(first)[0]) is not None
    # 第二个卡片发出时还没超限，点确认时第一个已经建好：每天 3 次，超过上限 2 次。
    assert await press(chat, ALICE, buttons(second)[0]) == (
        "设了这个定时任务的话，明天你会执行 3 次定时任务，超过每天最多 2 次的上限，所以没有设。"
        "可以把间隔放宽一些，或先取消别的提醒。"
    )
    # 交给模型的说明同理。
    await ask_set(
        chat, model, alice, set_call("看路况", action="request", kind="calendar", times=["11:00"])
    )
    error, text = result(model)
    assert error
    assert "明天这个用户会执行 3 次定时任务，超过每天最多 2 次的上限" in text


# ---- 提醒资料 ----


async def test_brief_marks_tasks_and_carries_the_shortened_result(
    db: Database, tmp_path: Path
) -> None:
    alice = await invited(db, ALICE, "小王")
    await plant(db, alice, TASK, action=ReminderAction.REQUEST, kind="calendar", times=["08:00"])
    long_result = "晴" * 1500

    def sent(conn: sqlite3.Connection) -> None:
        for action, content, output in (
            ("message", "吃药", None),
            ("request", "看新闻", long_result),
            ("request", "看股市", None),
        ):
            send_id = conn.execute(
                "INSERT INTO reminder_sends (user_id, status, started_at, action)"
                " VALUES (?, 'sent', ?, ?) RETURNING id",
                (alice.id, START - 600, action),
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO reminder_send_items (send_id, position, reminder_id, content, rule,"
                " fire_at, result) VALUES (?, 0, NULL, ?, '一次', ?, ?)",
                (send_id, content, START - 600, output),
            )

    await db.transaction(sent)
    model = QueueModel()

    await say(reminder_chat(db, tmp_path, model), alice, "刚才那个天气怎么说")

    system = system_of(model.requests[0])
    block = json.loads(system.split("提醒资料：\n", 1)[1].split("\n", 1)[0])
    assert [r["action"] for r in block["reminders"]] == ["request"]
    recent = {item["text"]: item for item in block["recently_sent"]}
    assert recent["吃药"] == {
        "action": "message",
        "text": "吃药",
        "scheduled": "今天 15:50",
        "delivery": "已发出",
    }
    assert recent["看新闻"]["action"] == "request"
    assert recent["看新闻"]["result"] == "晴" * 999 + "…"
    assert recent["看股市"]["result"] is None


# ---- 不变量 ----


@pytest.mark.parametrize("why", ["disabled", "paused", "no invite", "unfriended"])
async def test_users_who_cannot_chat_cannot_confirm_a_task(
    db: Database, tmp_path: Path, why: str
) -> None:
    from qtalk_bot.reminder_state import record_friend

    alice = await invited(db, ALICE, "小王")
    model = QueueModel()
    chat = reminder_chat(db, tmp_path, model)
    channel = await ask_set(chat, model, alice, request_once())
    match why:
        case "disabled":
            await db.transaction(access.set_user_status, alice.id, UserStatus.DISABLED)
        case "paused":
            await db.transaction(access.set_paused, True, START)
        case "unfriended":
            await db.transaction(
                lambda conn: record_friend(conn, alice.id, present=False, at=START)
            )
        case _:
            await db.execute("UPDATE users SET invite_id = NULL WHERE id = ?", (alice.id,))
    calls = len(model.requests)

    assert await press(chat, ALICE, buttons(channel)[0]) is None
    assert await db.fetch_all("SELECT id FROM reminders") == []
    assert len(model.requests) == calls  # 点确认不调用模型


async def test_one_users_task_data_never_reaches_another_users_prompt(
    db: Database, tmp_path: Path
) -> None:
    alice = await invited(db, ALICE, "小王")
    bob = await invited(db, BOB, "小李")
    await plant(
        db,
        alice,
        "爱丽丝的定时任务",
        action=ReminderAction.REQUEST,
        kind="calendar",
        times=["08:00"],
    )

    def sent(conn: sqlite3.Connection) -> None:
        send_id = conn.execute(
            "INSERT INTO reminder_sends (user_id, status, started_at, action)"
            " VALUES (?, 'sent', ?, 'request') RETURNING id",
            (alice.id, START - 600),
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO reminder_send_items (send_id, position, reminder_id, content, rule,"
            " fire_at, result) VALUES (?, 0, NULL, '爱丽丝的请求', '一次', ?, '爱丽丝的结果')",
            (send_id, START - 600),
        )

    await db.transaction(sent)
    model = QueueModel()
    chat = reminder_chat(db, tmp_path, model)

    await say(chat, bob, "我有什么提醒")
    await say(chat, alice, "我有什么提醒")

    bob_system, alice_system = (system_of(request) for request in model.requests)
    for secret in ("爱丽丝的定时任务", "爱丽丝的请求", "爱丽丝的结果"):
        assert secret not in bob_system
        assert secret in alice_system
    assert bob.id != alice.id


async def test_action_of_the_wrong_type_is_an_argument_error(db: Database, tmp_path: Path) -> None:
    alice = await invited(db, ALICE, "小王")
    model = QueueModel()
    chat = reminder_chat(db, tmp_path, model)

    channel = await ask_set(
        chat, model, alice, set_call(TASK, action=["request"], kind="once", at=TOMORROW_8)
    )

    error, text = result(model)
    assert error
    assert "action：应为 message（普通提醒）或 request（定时任务）" in text
    assert "['request']" not in text
    assert channel.buttons == []


def test_waiting_items_keep_the_kind_apart_from_the_text() -> None:
    from qtalk_bot.reminder_tools import WaitingItem, listed

    found = listed(
        [],
        waiting=[
            WaitingItem(ReminderAction.MESSAGE, "定时任务：查天气"),
            WaitingItem(ReminderAction.REQUEST, "查天气"),
        ],
        paused=None,
        unnotified=0,
    )

    text = "".join(part.text for part in found.parts if isinstance(part, TextPart))
    data = json.loads(text[text.index("{") :])
    assert data["waiting_confirmation"] == [
        {"action": "message", "text": "定时任务：查天气"},
        {"action": "request", "text": "查天气"},
    ]


async def test_recently_sent_follows_the_moment_it_was_actually_sent(db: Database) -> None:
    from qtalk_bot.reminders import recent_deliveries

    alice = await invited(db, ALICE, "小王")

    def sends(conn: sqlite3.Connection) -> None:
        rows = [
            # 定时任务：派发得早（跑了一阵模型），发得晚；最早的派发还在 24 小时以外。
            ("request", START - 90000, START - 60, "看新闻"),
            *(
                ("message", START - 3000 + n * 100, START - 3000 + n * 100, f"提醒{n}")
                for n in range(5)
            ),
        ]
        for action, started, delivered, content in rows:
            send_id = conn.execute(
                "INSERT INTO reminder_sends (user_id, status, started_at, action, delivery_at)"
                " VALUES (?, 'sent', ?, ?, ?) RETURNING id",
                (alice.id, started, action, delivered),
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO reminder_send_items (send_id, position, reminder_id, content, rule,"
                " fire_at) VALUES (?, 0, NULL, ?, '一次', ?)",
                (send_id, content, started),
            )

    await db.transaction(sends)

    recent = await db.transaction(recent_deliveries, alice.id, START - 86400, 5)

    assert [r.content for r in recent] == ["看新闻", "提醒4", "提醒3", "提醒2", "提醒1"]
    assert recent[0].sent_at == START - 60


async def test_recently_sent_only_scans_recent_send_records(db: Database) -> None:
    from qtalk_bot.reminders import MAX_DELIVERY_LAG_SECONDS, recent_deliveries

    alice = await invited(db, ALICE, "小王")
    since = START - 86400

    def sends(conn: sqlite3.Connection) -> None:
        for started, delivered, content in (
            # 派发与发送隔了超过上界（实际不会出现）：在下界之外，不扫。
            (since - MAX_DELIVERY_LAG_SECONDS - 1, START - 60, "很早以前派发的"),
            (since - MAX_DELIVERY_LAG_SECONDS, START - 120, "下界上的"),
        ):
            send_id = conn.execute(
                "INSERT INTO reminder_sends (user_id, status, started_at, action, delivery_at)"
                " VALUES (?, 'sent', ?, 'request', ?) RETURNING id",
                (alice.id, started, delivered),
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO reminder_send_items (send_id, position, reminder_id, content, rule,"
                " fire_at) VALUES (?, 0, NULL, ?, '一次', ?)",
                (send_id, content, started),
            )

    await db.transaction(sends)

    recent = await db.transaction(recent_deliveries, alice.id, since, 5)

    assert [r.content for r in recent] == ["下界上的"]
    plan = await db.fetch_all(
        "EXPLAIN QUERY PLAN SELECT i.content FROM reminder_sends AS s"
        " JOIN reminder_send_items AS i ON i.send_id = s.id"
        " WHERE s.user_id = ? AND s.started_at >= ? AND coalesce(s.delivery_at, s.started_at) >= ?"
        " AND s.status IN ('sent', 'unknown')"
        " ORDER BY coalesce(s.delivery_at, s.started_at) DESC, s.id DESC, i.position LIMIT ?",
        (alice.id, since - MAX_DELIVERY_LAG_SECONDS, since, 5),
    )
    details = " ".join(str(row["detail"]) for row in plan)
    assert "reminder_sends_by_user (user_id=? AND started_at>?)" in details

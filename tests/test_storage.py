import asyncio
import gc
import os
import shutil
import sqlite3
import stat
import sys
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import closing, suppress
from pathlib import Path

import pytest

from qtalk_bot.storage import (
    MIGRATIONS,
    THREAD_NAME_PREFIX,
    Database,
    DatabaseClosedError,
    Migration,
    StorageError,
)

HANG_GUARD = 5  # 秒：并发相关的测试回归时应失败而不是挂起


CREATE_PARENTS = "CREATE TABLE parents (id INTEGER PRIMARY KEY, name TEXT NOT NULL);"
CREATE_CHILDREN = """
CREATE TABLE children (
    id INTEGER PRIMARY KEY,
    parent_id INTEGER NOT NULL REFERENCES parents (id)
);
"""


def add_note_column(conn: sqlite3.Connection) -> None:
    conn.execute("ALTER TABLE parents ADD COLUMN note TEXT NOT NULL DEFAULT ''")


TEST_MIGRATIONS: tuple[Migration, ...] = (CREATE_PARENTS, CREATE_CHILDREN, add_note_column)


def user_version(path: Path) -> int:
    with sqlite3.connect(path) as conn:
        version: int = conn.execute("PRAGMA user_version").fetchone()[0]
    conn.close()
    return version


def table_names(path: Path) -> set[str]:
    with sqlite3.connect(path) as conn:
        rows: list[tuple[str]] = conn.execute(
            "SELECT name FROM sqlite_schema WHERE type = 'table'"
        ).fetchall()
    conn.close()
    return {name for (name,) in rows}


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "data" / "test.db"


@pytest.fixture
async def db(db_path: Path) -> AsyncIterator[Database]:
    async with await Database.open(db_path, migrations=TEST_MIGRATIONS) as database:
        yield database


def wait_for_db_threads_to_exit() -> None:
    # 线程退出没有可等待的事件，只能轮询。
    deadline = time.monotonic() + HANG_GUARD
    while any(t.name.startswith(THREAD_NAME_PREFIX) for t in threading.enumerate()):
        assert time.monotonic() < deadline, "数据库线程没有退出"
        time.sleep(0.01)


def journal_mode(path: Path) -> str:
    with sqlite3.connect(path) as conn:
        mode: str = conn.execute("PRAGMA journal_mode").fetchone()[0]
    conn.close()
    return mode


def file_names(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if p.is_file())


def file_mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


posix_only = pytest.mark.skipif(sys.platform == "win32", reason="Windows 没有 POSIX 文件权限")


@pytest.fixture
def loose_umask() -> Iterator[None]:
    # 新建文件的权限不能依赖调用方的 umask：故意放宽它。
    previous = os.umask(0o002)
    try:
        yield
    finally:
        os.umask(previous)


# ---- 打开与连接参数 ----


async def test_open_creates_file_and_parent_directories(db_path: Path) -> None:
    async with await Database.open(db_path) as database:
        assert database.path == db_path
        assert await asyncio.to_thread(db_path.is_file)


async def test_connection_settings(db: Database) -> None:
    async def pragma(name: str) -> object:
        row = await db.fetch_one(f"PRAGMA {name}")
        assert row is not None
        return row[0]

    assert await pragma("journal_mode") == "wal"
    assert await pragma("foreign_keys") == 1
    assert await pragma("busy_timeout") == 5000
    assert await pragma("synchronous") == 1  # NORMAL


async def test_in_memory_database_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(StorageError, match="内存数据库"):
        await Database.open(":memory:")
    assert not await asyncio.to_thread((tmp_path / ":memory:").exists)


async def test_relative_path_is_fixed_when_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    async with await Database.open("test.db", migrations=TEST_MIGRATIONS) as database:
        assert database.path == tmp_path / "test.db"
        elsewhere = tmp_path / "elsewhere"
        await asyncio.to_thread(elsewhere.mkdir)
        monkeypatch.chdir(elsewhere)
        # 当前目录变了，备份仍认得出主库本身。
        with pytest.raises(ValueError, match="数据库文件本身"):
            await database.backup(tmp_path / "test.db")


@posix_only
@pytest.mark.usefixtures("loose_umask")
async def test_new_database_files_are_private(db_path: Path) -> None:
    async with await Database.open(db_path, migrations=TEST_MIGRATIONS) as database:
        await database.execute("INSERT INTO parents (name) VALUES ('a')")
        assert file_mode(db_path) == 0o600
        assert file_mode(Path(f"{db_path}-wal")) == 0o600  # SQLite 沿用主库的权限


@posix_only
@pytest.mark.usefixtures("loose_umask")
async def test_existing_database_permissions_are_kept(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True)
    sqlite3.connect(db_path).close()
    await asyncio.to_thread(db_path.chmod, 0o640)
    async with await Database.open(db_path):
        pass
    assert file_mode(db_path) == 0o640


# ---- 迁移 ----


async def test_migrations_apply_from_scratch(db_path: Path) -> None:
    async with await Database.open(db_path, migrations=TEST_MIGRATIONS) as database:
        await database.execute("INSERT INTO parents (name, note) VALUES ('a', 'n')")
    assert user_version(db_path) == 3
    assert {"parents", "children"} <= table_names(db_path)


async def test_migrations_upgrade_step_by_step(db_path: Path) -> None:
    calls: list[int] = []

    def tracked(index: int, migration: Migration) -> Migration:
        def run(conn: sqlite3.Connection) -> None:
            calls.append(index)
            if isinstance(migration, str):
                conn.executescript(migration)
            else:
                migration(conn)

        return run

    migrations = [tracked(i, m) for i, m in enumerate(TEST_MIGRATIONS)]
    async with await Database.open(db_path, migrations=migrations[:1]) as database:
        await database.execute("INSERT INTO parents (name) VALUES ('kept')")
    assert user_version(db_path) == 1
    assert calls == [0]

    async with await Database.open(db_path, migrations=migrations) as database:
        rows = await database.fetch_all("SELECT name, note FROM parents")
    assert [tuple(row) for row in rows] == [("kept", "")]
    assert user_version(db_path) == 3
    assert calls == [0, 1, 2]

    async with await Database.open(db_path, migrations=migrations):
        pass
    assert calls == [0, 1, 2]  # 已是最新，不再执行


async def test_failed_migration_rolls_back_and_keeps_version(db_path: Path) -> None:
    # 脚本前半段成功、后半段失败：前半段也必须回滚。
    broken = "CREATE TABLE half (id INTEGER); INSERT INTO missing_table VALUES (1);"
    with pytest.raises(StorageError, match="迁移到版本 2 失败") as info:
        await Database.open(db_path, migrations=[CREATE_PARENTS, broken])
    assert isinstance(info.value.__cause__, sqlite3.OperationalError)
    assert user_version(db_path) == 1
    assert "half" not in table_names(db_path)

    # 修好之后可以接着迁移。
    async with await Database.open(db_path, migrations=TEST_MIGRATIONS):
        pass
    assert user_version(db_path) == 3


async def test_failed_callable_migration_rolls_back(db_path: Path) -> None:
    def broken(conn: sqlite3.Connection) -> None:
        conn.execute("INSERT INTO parents (name) VALUES ('partial')")
        raise RuntimeError("迁移代码出错")

    with pytest.raises(StorageError, match="RuntimeError: 迁移代码出错"):
        await Database.open(db_path, migrations=[CREATE_PARENTS, broken])
    assert user_version(db_path) == 1
    async with await Database.open(db_path, migrations=[CREATE_PARENTS]) as database:
        assert await database.fetch_all("SELECT * FROM parents") == []


async def test_migration_leaving_foreign_key_violations_is_rejected(db_path: Path) -> None:
    orphan = "INSERT INTO children (parent_id) VALUES (42);"
    with pytest.raises(StorageError, match="违反外键约束"):
        await Database.open(db_path, migrations=[CREATE_PARENTS, CREATE_CHILDREN, orphan])
    assert user_version(db_path) == 2


async def test_migration_that_ends_its_own_transaction_is_rejected(db_path: Path) -> None:
    def rolls_back(conn: sqlite3.Connection) -> None:
        conn.execute("ROLLBACK")

    for migration in ("CREATE TABLE early (id INTEGER); COMMIT;", rolls_back):
        with pytest.raises(StorageError, match="迁移到版本 1 失败：迁移不得自行提交或回滚事务"):
            await Database.open(db_path, migrations=[migration])
        assert user_version(db_path) == 0
        assert "early" not in table_names(db_path)


async def test_foreign_key_check_error_is_wrapped(db_path: Path) -> None:
    # 引用的列不是主键也没有唯一约束：foreign_key_check 自身会报 foreign key mismatch。
    bad_reference = """
    CREATE TABLE p (x INTEGER);
    CREATE TABLE ch (y INTEGER REFERENCES p (x));
    """
    with pytest.raises(StorageError, match="迁移到版本 1 失败") as info:
        await Database.open(db_path, migrations=[bad_reference])
    assert isinstance(info.value.__cause__, sqlite3.OperationalError)
    assert user_version(db_path) == 0
    assert table_names(db_path) == set()


@pytest.mark.parametrize(("version", "message"), [(5, "高于程序支持的最高版本 3"), (-1, "无效")])
async def test_unsupported_database_version_is_refused_untouched(
    db_path: Path, version: int, message: str
) -> None:
    db_path.parent.mkdir(parents=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(f"PRAGMA user_version = {version}")
    conn.close()
    with pytest.raises(StorageError, match=f"数据库版本 {version} {message}"):
        await Database.open(db_path, migrations=TEST_MIGRATIONS)
    assert user_version(db_path) == version
    assert table_names(db_path) == set()
    assert journal_mode(db_path) == "delete"  # 没有被切换成 WAL
    assert not await asyncio.to_thread(Path(f"{db_path}-wal").exists)


async def test_cancelled_open_finishes_started_migration_and_cleans_up(db_path: Path) -> None:
    started, release = threading.Event(), threading.Event()

    def slow(conn: sqlite3.Connection) -> None:
        started.set()
        release.wait(HANG_GUARD)

    task = asyncio.create_task(Database.open(db_path, migrations=[slow]))
    await asyncio.to_thread(started.wait, HANG_GUARD)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    await asyncio.to_thread(wait_for_db_threads_to_exit)
    assert user_version(db_path) == 1  # 取消不是「没有发生」：已开始的迁移执行完并提交


def test_cancelled_open_cleans_up_after_event_loop_has_exited(db_path: Path) -> None:
    started, release = threading.Event(), threading.Event()

    def slow(conn: sqlite3.Connection) -> None:
        started.set()
        release.wait(HANG_GUARD)

    async def cancel_open() -> None:
        task = asyncio.create_task(Database.open(db_path, migrations=[slow]))
        await asyncio.to_thread(started.wait, HANG_GUARD)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_open())  # 事件循环在打开完成之前就已关闭
    release.set()
    wait_for_db_threads_to_exit()  # 连接被关闭、线程退出，不靠事件循环
    assert user_version(db_path) == 1


# ---- 读写与事务 ----


async def test_execute_and_fetch(db: Database) -> None:
    assert await db.execute("INSERT INTO parents (name) VALUES (?), (?)", ("a", "b")) == 2
    row = await db.fetch_one(
        "INSERT INTO parents (name) VALUES (:name) RETURNING id", {"name": "c"}
    )
    assert row is not None
    assert row["id"] == 3
    assert await db.fetch_one("SELECT * FROM parents WHERE name = 'missing'") is None
    rows = await db.fetch_all("SELECT name FROM parents ORDER BY id")
    assert [row["name"] for row in rows] == ["a", "b", "c"]


async def test_execute_counts_all_rows_of_insert_returning(db: Database) -> None:
    sql = "INSERT INTO parents (name) VALUES ('a'), ('b'), ('c') RETURNING id"
    assert await db.execute(sql) == 3


async def test_fetch_one_reports_errors_raised_at_statement_end(db_path: Path) -> None:
    deferred = """
    CREATE TABLE deferred_children (
        id INTEGER PRIMARY KEY,
        parent_id INTEGER REFERENCES parents (id) DEFERRABLE INITIALLY DEFERRED
    );
    """
    async with await Database.open(db_path, migrations=[CREATE_PARENTS, deferred]) as database:
        # 延迟的外键约束在语句结束时才检查：首行已经返回，错误不能被吞掉。
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            await database.fetch_one(
                "INSERT INTO deferred_children (parent_id) VALUES (42), (43) RETURNING id"
            )
        assert await database.fetch_all("SELECT * FROM deferred_children") == []


@pytest.mark.parametrize("sql", ["BEGIN", "BEGIN IMMEDIATE", "SAVEPOINT s"])
async def test_single_statement_interfaces_refuse_to_open_transactions(
    db: Database, db_path: Path, sql: str
) -> None:
    for method in (db.execute, db.fetch_one, db.fetch_all):
        with pytest.raises(StorageError, match=r"transaction\(\)"):
            await method(sql)
    # 没有留下事务：之后的写入立刻提交，别的连接看得到。
    await db.execute("INSERT INTO parents (name) VALUES ('visible')")
    with sqlite3.connect(db_path) as conn:
        count = conn.execute("SELECT count(*) FROM parents").fetchone()[0]
    conn.close()
    assert count == 1


async def test_insert_returning_via_fetch_one_is_committed(db: Database, db_path: Path) -> None:
    await db.fetch_one("INSERT INTO parents (name) VALUES ('x') RETURNING id")
    with sqlite3.connect(db_path) as conn:
        count = conn.execute("SELECT count(*) FROM parents").fetchone()[0]
    conn.close()
    assert count == 1


async def test_foreign_keys_are_enforced(db: Database) -> None:
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        await db.execute("INSERT INTO children (parent_id) VALUES (42)")


async def test_transaction_commits_and_returns_value(db: Database) -> None:
    def add_family(conn: sqlite3.Connection, name: str, *, children: int) -> int:
        parent_id: int = conn.execute(
            "INSERT INTO parents (name) VALUES (?) RETURNING id", (name,)
        ).fetchone()[0]
        conn.executemany("INSERT INTO children (parent_id) VALUES (?)", [(parent_id,)] * children)
        return parent_id

    parent_id = await db.transaction(add_family, "p", children=2)
    rows = await db.fetch_all("SELECT parent_id FROM children")
    assert [row[0] for row in rows] == [parent_id, parent_id]


async def test_transaction_rolls_back_on_error(db: Database) -> None:
    class InjectedError(Exception):
        pass

    def fails(conn: sqlite3.Connection) -> None:
        conn.execute("INSERT INTO parents (name) VALUES ('gone')")
        raise InjectedError

    with pytest.raises(InjectedError):
        await db.transaction(fails)

    def violates(conn: sqlite3.Connection) -> None:
        conn.execute("INSERT INTO parents (name) VALUES ('gone too')")
        conn.execute("INSERT INTO children (parent_id) VALUES (42)")

    with pytest.raises(sqlite3.IntegrityError):
        await db.transaction(violates)
    assert await db.fetch_all("SELECT * FROM parents") == []
    # 回滚后连接仍可正常使用
    assert await db.transaction(lambda conn: conn.in_transaction) is True


async def test_transaction_rejects_awaitable_result_and_rolls_back(db: Database) -> None:
    def writes_then_returns_coroutine(conn: sqlite3.Connection) -> object:
        conn.execute("INSERT INTO parents (name) VALUES ('gone')")
        return asyncio.sleep(0)

    async def mistaken(conn: sqlite3.Connection) -> None:
        conn.execute("INSERT INTO parents (name) VALUES ('never')")

    with pytest.raises(TypeError, match="同步函数"):
        await db.transaction(writes_then_returns_coroutine)
    with pytest.raises(TypeError, match="同步函数"):
        await db.transaction(mistaken)
    assert await db.fetch_all("SELECT * FROM parents") == []


async def test_concurrent_operations_are_serialized(db: Database) -> None:
    await asyncio.gather(
        *(db.execute("INSERT INTO parents (name) VALUES (?)", (str(i),)) for i in range(50))
    )
    row = await db.fetch_one("SELECT count(*) FROM parents")
    assert row is not None
    assert row[0] == 50


# ---- 线程 ----


async def test_database_work_runs_off_the_event_loop_thread(db: Database) -> None:
    loop_thread = threading.get_ident()
    db_thread = await db.transaction(lambda conn: threading.get_ident())
    assert db_thread != loop_thread

    # 单条语句也在同一个数据库线程里执行：用自定义函数在 SQL 执行时记下线程。
    await db.transaction(lambda conn: conn.create_function("thread_id", 0, threading.get_ident))
    row = await db.fetch_one("SELECT thread_id()")
    assert row is not None
    assert row[0] == db_thread


async def test_event_loop_stays_responsive_while_database_is_busy(db: Database) -> None:
    # 数据库操作若在事件循环线程里执行，下面的 set() 永远轮不到，wait 会超时返回 False。
    release = threading.Event()

    async def release_soon() -> None:
        await asyncio.sleep(0.01)
        release.set()

    async with asyncio.timeout(HANG_GUARD):
        waited, _ = await asyncio.gather(
            db.transaction(lambda conn: release.wait(HANG_GUARD)), release_soon()
        )
    assert waited is True


# ---- 备份 ----


async def test_backup_produces_identical_openable_copy(db: Database, tmp_path: Path) -> None:
    await db.execute("INSERT INTO parents (name, note) VALUES ('a', '甲'), ('b', '乙')")
    await db.execute("INSERT INTO children (parent_id) VALUES (1)")
    target = tmp_path / "backups" / "copy.db"
    target.parent.mkdir()
    target.write_bytes(b"stale file to be replaced")

    await db.backup(target)

    assert sorted(p.name for p in target.parent.iterdir()) == ["copy.db"]
    async with await Database.open(target, migrations=TEST_MIGRATIONS) as copy:
        assert (await copy.fetch_one("PRAGMA integrity_check") or [None])[0] == "ok"
        for sql in ("SELECT * FROM parents ORDER BY id", "SELECT * FROM children ORDER BY id"):
            original = [tuple(row) for row in await db.fetch_all(sql)]
            copied = [tuple(row) for row in await copy.fetch_all(sql)]
            assert copied == original
            assert copied
    assert user_version(target) == 3


async def test_backup_creates_parent_directories(db: Database, tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "copy.db"
    await db.backup(target)
    assert user_version(target) == 3


@pytest.mark.parametrize("suffix", ["", "-wal", "-shm"])
async def test_backup_onto_database_files_is_refused(
    db: Database, db_path: Path, suffix: str
) -> None:
    with pytest.raises(ValueError, match="数据库文件本身或它的 -wal、-shm 文件"):
        await db.backup(db_path.parent / "." / (db_path.name + suffix))


async def test_backup_leaves_unrelated_partial_file_alone(db: Database, tmp_path: Path) -> None:
    target = tmp_path / "backup.db"
    neighbour = tmp_path / "backup.db.partial"
    neighbour.write_bytes(b"not ours")
    await db.backup(target)
    assert neighbour.read_bytes() == b"not ours"
    assert await asyncio.to_thread(file_names, tmp_path) == [
        "backup.db",
        "backup.db.partial",
    ]  # 自己的临时文件也已清理


@posix_only
@pytest.mark.usefixtures("loose_umask")
async def test_backup_file_is_private(db: Database, tmp_path: Path) -> None:
    target = tmp_path / "backup.db"
    await db.backup(target)
    assert file_mode(target) == 0o600


# ---- 生命周期 ----


async def test_use_after_close_raises(db_path: Path) -> None:
    database = await Database.open(db_path, migrations=TEST_MIGRATIONS)
    await database.close()
    assert database.closed
    operations = [
        database.execute("SELECT 1"),
        database.fetch_one("SELECT 1"),
        database.fetch_all("SELECT 1"),
        database.transaction(lambda conn: None),
        database.backup(db_path.parent / "copy.db"),
    ]
    for operation in operations:
        with pytest.raises(DatabaseClosedError, match="数据库已关闭"):
            await operation
    with pytest.raises(DatabaseClosedError):
        async with database:
            pass


async def test_close_waits_for_running_work_and_is_idempotent(db_path: Path) -> None:
    database = await Database.open(db_path, migrations=TEST_MIGRATIONS)
    started, release = threading.Event(), threading.Event()

    def blocked(conn: sqlite3.Connection) -> int:
        started.set()
        release.wait(HANG_GUARD)
        return conn.execute("INSERT INTO parents (name) VALUES ('q')").rowcount

    pending = asyncio.ensure_future(database.transaction(blocked))
    await asyncio.to_thread(started.wait, HANG_GUARD)
    closing = asyncio.gather(database.close(), database.close())
    await asyncio.sleep(0.05)
    assert not closing.done()  # 操作还被挡着，close() 不能先完成
    release.set()
    async with asyncio.timeout(HANG_GUARD):
        await closing
    await database.close()
    assert await pending == 1
    await asyncio.to_thread(wait_for_db_threads_to_exit)


async def test_async_with_closes(db_path: Path) -> None:
    async with await Database.open(db_path) as database:
        assert not database.closed
    assert database.closed


# ---- 复审修正：迁移里的事务控制语句在生效之前被拦截 ----


async def test_early_commit_in_script_is_blocked_before_it_takes_effect(db_path: Path) -> None:
    script = "CREATE TABLE early (id INTEGER); COMMIT; CREATE TABLE late (id INTEGER);"
    with pytest.raises(StorageError, match="迁移到版本 2 失败：迁移不得自行提交或回滚事务"):
        await Database.open(db_path, migrations=[CREATE_PARENTS, script])
    assert user_version(db_path) == 1
    assert table_names(db_path) == {"parents"}  # COMMIT 之前建的表也回滚了

    fixed = "CREATE TABLE early (id INTEGER); CREATE TABLE late (id INTEGER);"
    async with await Database.open(db_path, migrations=[CREATE_PARENTS, fixed]):
        pass
    assert user_version(db_path) == 2
    assert {"early", "late"} <= table_names(db_path)


async def test_cached_commit_statement_is_still_blocked(db_path: Path) -> None:
    # 第一个迁移结束时本模块执行过 "COMMIT"，它在语句缓存里；迁移再执行同样的文字也要被拦截。
    def commits(conn: sqlite3.Connection) -> None:
        conn.execute("CREATE TABLE cached (id INTEGER)")
        conn.execute("COMMIT")

    with pytest.raises(StorageError, match="迁移不得自行提交或回滚事务"):
        await Database.open(db_path, migrations=[CREATE_PARENTS, commits])
    assert user_version(db_path) == 1
    assert "cached" not in table_names(db_path)


async def test_migration_swallowing_the_blocked_commit_is_still_rejected(db_path: Path) -> None:
    def swallows(conn: sqlite3.Connection) -> None:
        conn.execute("CREATE TABLE sneaky (id INTEGER)")
        with suppress(sqlite3.DatabaseError):
            conn.execute("COMMIT")

    with pytest.raises(StorageError, match="迁移不得自行提交或回滚事务"):
        await Database.open(db_path, migrations=[swallows])
    assert user_version(db_path) == 0
    assert "sneaky" not in table_names(db_path)


async def test_transaction_control_is_allowed_again_after_migrations(db: Database) -> None:
    # 授权回调只在迁移期间生效：之后本模块自己的事务照常工作。
    await db.transaction(lambda conn: conn.execute("INSERT INTO parents (name) VALUES ('a')"))
    assert len(await db.fetch_all("SELECT * FROM parents")) == 1


# ---- 复审修正：打开阶段的错误包装成 StorageError ----


async def test_parent_path_that_is_a_file_is_a_storage_error(tmp_path: Path) -> None:
    blocker = tmp_path / "data"
    await asyncio.to_thread(blocker.write_text, "not a directory")
    with pytest.raises(StorageError, match="无法打开数据库") as info:
        await Database.open(blocker / "qtalk.db")
    assert isinstance(info.value.__cause__, OSError)


async def test_file_that_is_not_a_database_is_a_storage_error(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True)
    content = "secret-looking content that must not be echoed " * 20
    await asyncio.to_thread(db_path.write_text, content)
    with pytest.raises(StorageError, match="无法打开数据库") as info:
        await Database.open(db_path)
    assert isinstance(info.value.__cause__, sqlite3.DatabaseError)
    assert "secret-looking" not in str(info.value)


# ---- 复审修正：取消打开之后迁移失败，不留下没人取的异常 ----


async def test_cancelled_open_whose_migration_fails_leaves_no_unretrieved_exception(
    db_path: Path,
) -> None:
    loop = asyncio.get_running_loop()
    reported: list[object] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: reported.append(context.get("message")))
    started, release = threading.Event(), threading.Event()

    def fails_late(conn: sqlite3.Connection) -> None:
        started.set()
        release.wait(HANG_GUARD)
        raise RuntimeError("迁移失败")

    try:
        task = asyncio.create_task(Database.open(db_path, migrations=[fails_late]))
        await asyncio.to_thread(started.wait, HANG_GUARD)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        del task
        release.set()
        await asyncio.to_thread(wait_for_db_threads_to_exit)
        for _ in range(5):  # 让线程那边转交过来的回调都跑完
            await asyncio.sleep(0.01)
        gc.collect()  # 「never retrieved」在 Future 被回收时报告
        await asyncio.sleep(0.01)
    finally:
        loop.set_exception_handler(previous)
    assert reported == []
    assert user_version(db_path) == 0


# ---- 复审修正：备份目标按文件身份比较、不留旧的 WAL ----


async def test_backup_onto_database_reached_through_symlink_is_refused(tmp_path: Path) -> None:
    real = tmp_path / "real" / "qtalk.db"
    link_dir = tmp_path / "link"
    async with await Database.open(real, migrations=TEST_MIGRATIONS):
        pass
    link_dir.mkdir()
    (link_dir / "qtalk.db").symlink_to(real)
    async with await Database.open(link_dir / "qtalk.db", migrations=TEST_MIGRATIONS) as database:
        assert database.path == real.resolve()
        for suffix in ("", "-wal", "-shm"):
            with pytest.raises(ValueError, match="数据库文件本身"):
                await database.backup(Path(f"{real}{suffix}"))
        # 反过来：经符号链接指向主库的目标也认得出。
        alias = tmp_path / "alias.db"
        alias.symlink_to(real)
        with pytest.raises(ValueError, match="数据库文件本身"):
            await database.backup(alias)


def case_insensitive(directory: Path) -> bool:
    probe = directory / "CaseProbe"
    probe.write_text("")
    try:
        return (directory / "caseprobe").exists()
    finally:
        probe.unlink()


async def test_backup_onto_database_with_other_case_is_refused(db: Database, db_path: Path) -> None:
    if not case_insensitive(db_path.parent):
        pytest.skip("文件系统区分大小写")
    with pytest.raises(ValueError, match="数据库文件本身"):
        await db.backup(db_path.parent / db_path.name.upper())


async def test_backup_ignores_stale_wal_left_next_to_target(db: Database, tmp_path: Path) -> None:
    target = tmp_path / "backup.db"
    # 造一个旧备份：数据还在 WAL 里没有检查点，像是被打开写过、进程异常退出。
    scratch = tmp_path / "scratch.db"
    stale = sqlite3.connect(scratch, autocommit=True)
    stale.execute("PRAGMA journal_mode = WAL")
    stale.execute("PRAGMA wal_autocheckpoint = 0")
    stale.executescript(CREATE_PARENTS)
    stale.execute("INSERT INTO parents (name) VALUES ('stale')")
    shutil.copyfile(scratch, target)
    shutil.copyfile(f"{scratch}-wal", f"{target}-wal")
    stale.close()

    await db.execute("INSERT INTO parents (name) VALUES ('fresh')")
    await db.backup(target)

    assert not await asyncio.to_thread(Path(f"{target}-wal").exists)
    assert journal_mode(target) == "delete"
    with closing(sqlite3.connect(target)) as conn:
        names = [row[0] for row in conn.execute("SELECT name FROM parents")]
    assert names == ["fresh"]


# ---- 业务表结构（迁移列表的第 1 项） ----


EXPECTED_COLUMNS = {
    "invites": [
        "id",
        "code",
        "note",
        "max_uses",
        "used_count",
        "expires_at",
        "revoked_at",
        "created_at",
    ],
    "users": [
        "id",
        "openid",
        "name",
        "invite_id",
        "status",
        "disabled_notice_sent",
        "welcomed_at",
        "joined_at",
        "media_dir",
    ],
    "refusals": ["openid", "refused_at"],
    "service_state": ["id", "paused", "updated_at"],
    "processed_events": ["key", "processed_at"],
    "messages": [
        "id",
        "user_id",
        "role",
        "content",
        "qq_message_id",
        "reply_to",
        "model",
        "finish",
        "delivery",
        "created_at",
        "msg_idx",
        "faces_only",
        "process",
        "ref_msg_idx",
    ],
    "usage": [
        "id",
        "user_id",
        "message_id",
        "model",
        "provider",
        "provider_model",
        "input_tokens",
        "output_tokens",
        "created_at",
        "purpose",
        "searches",
        "cached_input_tokens",
    ],
    "decisions": [
        "id",
        "user_id",
        "message_id",
        "question",
        "provider",
        "provider_model",
        "probabilities",
        "chosen",
        "kept_previous",
        "latency_ms",
        "error",
        "created_at",
    ],
    "attachments": [
        "id",
        "user_id",
        "message_id",
        "position",
        "quoted",
        "kind",
        "status",
        "mime_type",
        "size",
        "path",
        "filename",
        "text",
        "describe_status",
        "created_at",
        "description",
        "given",
        "duration_ms",
    ],
    "topics": [
        "id",
        "user_id",
        "provisional_title",
        "title",
        "summary",
        "summarized_through",
        "created_at",
        "active_at",
        "last_message_id",
    ],
    "topic_messages": ["message_id", "topic_id", "user_id"],
    "profiles": ["user_id", "content", "version", "updated_at"],
    "reminders": [
        "id",
        "user_id",
        "action",
        "content",
        "trigger",
        "timezone",
        "anchor_at",
        "next_index",
        "next_fire_at",
        "status",
        "created_at",
        "ended_at",
    ],
    "reminder_failures": [
        "id",
        "user_id",
        "reminder_id",
        "reason",
        "content",
        "rule",
        "times",
        "first_at",
        "last_at",
        "notified_at",
        "updated_at",
    ],
    "reminder_user_state": [
        "user_id",
        "push",
        "push_updated_at",
        "friend_removed",
        "friend_updated_at",
        "push_event_at",
        "paused_since",
    ],
    "reminder_sends": [
        "id",
        "user_id",
        "status",
        "started_at",
        "finished_at",
        "action",
        "delivery_at",
        "outcome",
    ],
    "reminder_send_items": [
        "send_id",
        "position",
        "reminder_id",
        "content",
        "rule",
        "fire_at",
        "result",
    ],
    "sends": ["reply_id", "seq", "user_id", "kind", "status", "content", "ref_idx"],
}

EXPECTED_AUTOINCREMENT = {
    "users",
    "messages",
    "attachments",
    "topics",
    "reminders",
    "reminder_failures",
    "reminder_sends",
}

EXPECTED_INDEXES = {
    "processed_events_by_time",
    "messages_by_user",
    "messages_replies",
    "messages_by_msg_idx",
    "messages_by_reply_to",
    "usage_by_user",
    "usage_images_by_time",
    "usage_by_message",
    "decisions_by_user",
    "decisions_by_message",
    "attachments_by_user",
    "attachments_by_time",
    "topics_by_activity",
    "topics_by_summarized_through",
    "topic_messages_by_topic",
    "reminders_due",
    "reminders_by_user",
    "reminders_ended",
    "reminder_failures_open",
    "reminder_failures_by_user",
    "reminder_failures_by_reminder",
    "reminder_failures_notified",
    "reminder_sends_by_user",
    "reminder_sends_in_flight",
    "reminder_sends_by_time",
    "reminder_send_items_by_reminder",
    "sends_by_user_ref",
}

# （表，列，指向的表，删除时的行为）
EXPECTED_FOREIGN_KEYS = {
    ("users", "invite_id", "invites", "NO ACTION"),
    ("messages", "user_id", "users", "NO ACTION"),
    ("messages", "reply_to", "messages", "CASCADE"),
    ("usage", "user_id", "users", "NO ACTION"),
    ("usage", "message_id", "messages", "SET NULL"),
    ("decisions", "user_id", "users", "NO ACTION"),
    ("decisions", "message_id", "messages", "SET NULL"),
    ("attachments", "user_id", "users", "NO ACTION"),
    ("attachments", "message_id", "messages", "CASCADE"),
    ("topics", "user_id", "users", "NO ACTION"),
    ("topics", "summarized_through", "messages", "SET NULL"),
    ("topic_messages", "message_id", "messages", "CASCADE"),
    ("topic_messages", "topic_id", "topics", "CASCADE"),
    ("topic_messages", "user_id", "users", "NO ACTION"),
    ("profiles", "user_id", "users", "NO ACTION"),
    ("reminders", "user_id", "users", "CASCADE"),
    ("reminder_failures", "user_id", "users", "CASCADE"),
    ("reminder_failures", "reminder_id", "reminders", "SET NULL"),
    ("reminder_user_state", "user_id", "users", "CASCADE"),
    ("reminder_sends", "user_id", "users", "CASCADE"),
    ("reminder_send_items", "send_id", "reminder_sends", "CASCADE"),
    ("reminder_send_items", "reminder_id", "reminders", "SET NULL"),
    ("sends", "reply_id", "messages", "CASCADE"),
    ("sends", "user_id", "users", "NO ACTION"),
}


def test_there_are_exactly_three_migrations() -> None:
    # 已发布的迁移只能在末尾追加：改表结构要加下一项，不能改已有的。改了这里的数字，也要相应地补上从上一版升级的测试
    # （第 2 版的见 `test_v1_database_is_upgraded_to_v2_keeping_every_row`，第 3 版的见
    # `test_v2_database_is_upgraded_to_v3_keeping_every_attachment`）。
    assert len(MIGRATIONS) == 3


async def test_default_migrations_open_a_fresh_database(db_path: Path) -> None:
    async with await Database.open(db_path):
        pass
    assert user_version(db_path) == 3


async def test_fresh_database_has_exactly_the_expected_schema(db_path: Path) -> None:
    async with await Database.open(db_path) as db:
        tables = {
            row["name"]: row["sql"]
            for row in await db.fetch_all(
                "SELECT name, sql FROM sqlite_schema WHERE type = 'table'"
            )
        }
        indexes = {
            row["name"]
            for row in await db.fetch_all(
                "SELECT name FROM sqlite_schema WHERE type = 'index' AND sql IS NOT NULL"
            )
        }
        columns: dict[str, list[str]] = {}
        foreign_keys: set[tuple[str, str, str, str]] = set()
        strict: dict[str, bool] = {}
        for table in EXPECTED_COLUMNS:
            info = await db.fetch_all("SELECT name FROM pragma_table_info(?)", (table,))
            columns[table] = [row["name"] for row in info]
            for row in await db.fetch_all(
                'SELECT "from", "table", on_delete FROM pragma_foreign_key_list(?)', (table,)
            ):
                foreign_keys.add((table, row["from"], row["table"], row["on_delete"]))
            listed = await db.fetch_one("SELECT strict FROM pragma_table_list(?)", (table,))
            assert listed is not None
            strict[table] = bool(listed["strict"])
        service = await db.fetch_all("SELECT id, paused FROM service_state")
        assert await db.fetch_all("PRAGMA foreign_key_check") == []

    assert set(tables) == set(EXPECTED_COLUMNS) | {"sqlite_sequence"}
    assert columns == EXPECTED_COLUMNS
    assert {
        name for name, sql in tables.items() if sql is not None and "AUTOINCREMENT" in sql
    } == EXPECTED_AUTOINCREMENT
    assert indexes == EXPECTED_INDEXES
    assert foreign_keys == EXPECTED_FOREIGN_KEYS
    assert all(strict.values())
    assert [tuple(row) for row in service] == [(1, 0)]


async def test_schema_checks_reject_rows_the_code_never_writes(db_path: Path) -> None:
    from qtalk_bot import access, journal
    from qtalk_bot.journal import Ending, ReplyDelivery

    async with await Database.open(db_path) as db:
        user = await db.transaction(access.ensure_user, "FAKE-OPENID-A", "小王", 0)

        def write(conn: sqlite3.Connection) -> tuple[int, int]:
            question = journal.add_user_message(
                conn, user.id, "问", "qq-1", 0, msg_idx="REFIDX_q", ref_msg_idx="REFIDX_old"
            )
            reply = journal.add_reply(
                conn,
                user_id=user.id,
                reply_to=question,
                content="答",
                model="main",
                ending=Ending.COMPLETED,
                delivery=ReplyDelivery.STREAMED,
                now=0,
            )
            return question, reply

        question, reply = await db.transaction(write)
        stored = await db.fetch_one(
            "SELECT msg_idx, ref_msg_idx FROM messages WHERE id = ?", (question,)
        )
        assert stored is not None
        assert tuple(stored) == ("REFIDX_q", "REFIDX_old")
        # 回复行的引用索引在发送记录里，流水里回复的 msg_idx 与 ref_msg_idx 总是空的。
        for column in ("msg_idx", "ref_msg_idx"):
            with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
                await db.execute(
                    f"UPDATE messages SET {column} = 'REFIDX_r' WHERE id = ?",  # noqa: S608  列名是常量
                    (reply,),
                )
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            await db.execute(
                "INSERT INTO reminder_failures (user_id, reason, content, rule, times, first_at,"
                " last_at, updated_at) VALUES (?, 'push_off', '喝水', '每天', 1, 0, 0, 0)",
                (user.id,),
            )
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            await db.execute(
                "INSERT INTO users (openid, name, joined_at, media_dir) VALUES ('x', 'x', 0, ?)",
                ("../" + "a" * 29,),
            )


async def test_user_ids_are_not_reused_after_deleting_the_largest(db_path: Path) -> None:
    from qtalk_bot import access

    async with await Database.open(db_path) as db:
        first = await db.transaction(access.ensure_user, "FAKE-OPENID-A", "小王", 0)
        second = await db.transaction(access.ensure_user, "FAKE-OPENID-B", "小李", 0)
        await db.execute("DELETE FROM users WHERE id = ?", (second.id,))
        newcomer = await db.transaction(access.ensure_user, "FAKE-OPENID-C", "小张", 0)
        again = await db.transaction(access.ensure_user, "FAKE-OPENID-C", "小张", 0)

    assert (first.id, second.id) == (1, 2)
    assert newcomer.id == 3
    assert again == newcomer  # 已有的不再插入，也不消耗编号
    assert newcomer.media_dir not in (first.media_dir, second.media_dir)


async def test_database_with_a_higher_version_is_refused_untouched(
    db_path: Path,
) -> None:
    # 例如开发阶段合并迁移之前的库与备份（版本号大于 1）。
    db_path.parent.mkdir(parents=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE media_relocations (user_id INTEGER PRIMARY KEY) STRICT")
        conn.execute("PRAGMA user_version = 19")
    conn.close()
    with pytest.raises(StorageError, match="数据库版本 19 高于程序支持的最高版本 3"):
        await Database.open(db_path)
    assert user_version(db_path) == 19
    assert table_names(db_path) == {"media_relocations"}
    assert journal_mode(db_path) == "delete"
    assert not await asyncio.to_thread(Path(f"{db_path}-wal").exists)


LATER_PROBE = "CREATE TABLE later_probe (id INTEGER PRIMARY KEY) STRICT;"
"""测试用的「以后的下一版」：迁移前备份的钩子只在已有的库要升级时调用，新建的库已是最新，要靠它才走得到。"""


async def test_before_migration_hook_runs_once_when_a_later_version_is_added(
    tmp_path: Path,
) -> None:
    later = (*MIGRATIONS, LATER_PROBE)
    calls: list[tuple[Path, int, bool]] = []

    def hook(conn: sqlite3.Connection, path: Path, version: int, abort: threading.Event) -> None:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_schema")}
        calls.append((path, version, "later_probe" in tables))

    existing = tmp_path / "existing.db"
    async with await Database.open(existing) as old:
        await old.execute("INSERT INTO refusals (openid, refused_at) VALUES ('FAKE-OPENID', 1)")
    async with await Database.open(existing, migrations=later, before_migration=hook) as db:
        kept = await db.fetch_all("SELECT openid FROM refusals")
    assert calls == [(existing.resolve(), 3, False)]  # 在升级之前、拿到的是真实路径与旧版本
    assert [row["openid"] for row in kept] == ["FAKE-OPENID"]
    assert user_version(existing) == 4

    calls.clear()
    async with await Database.open(existing, migrations=later, before_migration=hook):
        pass  # 已是最新
    async with await Database.open(tmp_path / "fresh.db", migrations=later, before_migration=hook):
        pass  # 新建的空库
    assert calls == []
    assert user_version(tmp_path / "fresh.db") == 4


async def test_send_records_reject_bad_rows_and_follow_their_reply(db_path: Path) -> None:
    async with await Database.open(db_path) as db:
        await _check_send_rows(db)


async def _check_send_rows(db: Database) -> None:
    from qtalk_bot import access, journal
    from qtalk_bot.journal import Ending, ReplyDelivery

    user = await db.transaction(access.ensure_user, "FAKE-OPENID-A", "小王", 0)

    def write(conn: sqlite3.Connection) -> tuple[int, int]:
        question = journal.add_user_message(conn, user.id, "问", "qq-1", 0)
        reply = journal.add_reply(
            conn,
            user_id=user.id,
            reply_to=question,
            content="答",
            model="main",
            ending=Ending.COMPLETED,
            delivery=ReplyDelivery.STREAMED,
            now=0,
        )
        return question, reply

    question, reply = await db.transaction(write)
    insert = (
        "INSERT INTO sends (reply_id, seq, user_id, kind, status, content, ref_idx)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)"
    )
    bad = [
        (reply, 0, user.id, "video", "delivered", "", None),  # 种类不在取值里
        (reply, 0, user.id, "answer", "lost", "", None),  # 状态不在取值里
        (reply, 0, user.id, "image", "delivered", "图", None),  # 图片有正文
        (reply, 0, user.id, "answer", "delivered", None, None),  # 文字类没有正文
        (reply, 0, user.id, "answer", "delivered", "", "x" * 513),  # 引用索引太长
        (reply, -1, user.id, "answer", "delivered", "", None),  # 顺序为负
    ]
    for row in bad:
        with pytest.raises(sqlite3.IntegrityError):
            await db.execute(insert, row)
    await db.execute(insert, (reply, 0, user.id, "answer", "delivered", "答", "REFIDX_a"))
    with pytest.raises(sqlite3.IntegrityError):  # 同一条回复里顺序不能重复
        await db.execute(insert, (reply, 0, user.id, "notice", "delivered", "说明", None))

    # 删掉回复回答的那条用户消息：回复经 reply_to 级联删掉，发送记录再随回复删掉。
    await db.execute("DELETE FROM messages WHERE id = ?", (question,))
    assert await db.fetch_all("SELECT * FROM sends") == []


# ---- 第 2 版：定时任务 ----


def _schema(conn: sqlite3.Connection) -> set[tuple[str, str, str | None]]:
    rows: list[tuple[str, str, str | None]] = conn.execute(
        "SELECT type, name, sql FROM sqlite_schema WHERE name != 'sqlite_sequence'"
    ).fetchall()
    return set(rows)


def _rows(conn: sqlite3.Connection, table: str, columns: str) -> list[tuple[object, ...]]:
    return [
        tuple(row)
        for row in conn.execute(f"SELECT {columns} FROM {table} ORDER BY 1, 2")  # noqa: S608  测试里的常量
    ]


_V1_USAGE = (
    "id, user_id, message_id, model, provider, provider_model, input_tokens, output_tokens,"
    " created_at, purpose, searches, cached_input_tokens"
)
_V1_FAILURES = (
    "id, user_id, reminder_id, reason, content, rule, times, first_at, last_at, notified_at,"
    " updated_at"
)


def _fill_v1(conn: sqlite3.Connection) -> None:
    """一个第 1 版的库里各种现有数据：用户、流水、各种用途的用量、决策、提醒、失败（已告知与没告知的，删掉过编号最大
    的一行）、发出记录。"""
    conn.executescript(
        """
        INSERT INTO users (id, openid, name, joined_at, media_dir)
            VALUES (1, 'FAKE-OPENID-A', '小王', 0, '0123456789abcdef0123456789abcdef'),
                   (2, 'FAKE-OPENID-B', '小李', 0, 'fedcba9876543210fedcba9876543210');
        INSERT INTO messages (id, user_id, role, content, created_at) VALUES (1, 1, 'user', '问', 10);
        INSERT INTO usage (user_id, message_id, model, provider, provider_model, input_tokens,
            output_tokens, created_at, purpose, searches, cached_input_tokens) VALUES
            (1, 1, 'main', 'openai', 'gpt', 10, 20, 11, 'chat', 2, 5),
            (1, 1, 'decisions', 'gemini', 'dec', 3, NULL, 11, 'decision', NULL, NULL),
            (1, NULL, 'describe', 'gemini', 'g', NULL, NULL, 12, 'describe', NULL, NULL),
            (2, NULL, 'memory', 'openai', 'm', 1, 1, 13, 'memory', NULL, 0),
            (2, NULL, 'image', 'openai', 'img', NULL, NULL, 14, 'image', NULL, NULL);
        INSERT INTO decisions (user_id, message_id, question, provider, provider_model,
            probabilities, chosen, kept_previous, latency_ms, error, created_at)
            VALUES (1, 1, 'model', 'gemini', 'dec', '{"main": 1.0}', 'main', 0, 30, NULL, 11);
        INSERT INTO reminders (id, user_id, content, trigger, timezone, anchor_at, next_index,
            next_fire_at, created_at) VALUES (1, 1, '吃药', '{}', 'Asia/Shanghai', 0, 0, 100, 0);
        INSERT INTO reminder_failures (user_id, reminder_id, reason, content, rule, times, first_at,
            last_at, notified_at, updated_at) VALUES
            (1, 1, 'late', '吃药', '每天', 2, 50, 60, NULL, 61),
            (1, 1, 'send_error', '吃药', '每天', 1, 70, 70, 80, 81),
            (2, NULL, 'rate_limited', '喝水', '每天', 1, 90, 90, NULL, 91),
            (2, NULL, 'maybe_lost', '喝水', '每天', 1, 95, 95, NULL, 96);
        DELETE FROM reminder_failures WHERE id = 4;
        INSERT INTO reminder_sends (id, user_id, status, started_at, finished_at)
            VALUES (1, 1, 'sent', 100, 101), (2, 1, 'sending', 160, NULL);
        INSERT INTO reminder_send_items (send_id, position, reminder_id, content, rule, fire_at)
            VALUES (1, 0, 1, '吃药', '每天', 100), (2, 0, 1, '吃药', '每天', 160);
        """
    )


async def test_v1_database_is_upgraded_to_v2_keeping_every_row(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    async with await Database.open(path, migrations=MIGRATIONS[:1]) as old:
        await old.transaction(_fill_v1)
    with closing(sqlite3.connect(path)) as conn:
        usage_before = _rows(conn, "usage", _V1_USAGE)
        failures_before = _rows(conn, "reminder_failures", _V1_FAILURES)
        sends_before = _rows(conn, "reminder_sends", "id, user_id, status, started_at, finished_at")
        items_before = _rows(
            conn, "reminder_send_items", "send_id, position, reminder_id, content, rule, fire_at"
        )
        indexes_before = {
            (name, sql)
            for name, sql in conn.execute(
                "SELECT name, sql FROM sqlite_schema WHERE type = 'index'"
                " AND tbl_name IN ('usage', 'reminder_failures')"
            )
        }
        keys_before = {
            table: conn.execute(f"PRAGMA foreign_key_list({table})").fetchall()
            for table in ("usage", "reminder_failures")
        }
    assert user_version(path) == 1

    async with await Database.open(path, migrations=MIGRATIONS[:2]) as db:
        assert await db.fetch_all("PRAGMA foreign_key_check") == []
    assert user_version(path) == 2

    fresh = tmp_path / "fresh.db"
    async with await Database.open(fresh, migrations=MIGRATIONS[:2]):
        pass
    with closing(sqlite3.connect(path)) as conn, closing(sqlite3.connect(fresh)) as new:
        # 升级上来的库与新建的库结构一模一样（含索引与部分索引的原文）。
        assert _schema(conn) == _schema(new)
        assert _rows(conn, "usage", _V1_USAGE) == usage_before
        assert _rows(conn, "reminder_failures", _V1_FAILURES) == failures_before
        assert {
            (name, sql)
            for name, sql in conn.execute(
                "SELECT name, sql FROM sqlite_schema WHERE type = 'index'"
                " AND tbl_name IN ('usage', 'reminder_failures')"
            )
        } == indexes_before
        assert {
            table: conn.execute(f"PRAGMA foreign_key_list({table})").fetchall()
            for table in ("usage", "reminder_failures")
        } == keys_before
        # 发出记录照旧，旧行都是合并的普通提醒，开始发送的时刻按 started_at 补上；结果为空。
        assert _rows(conn, "reminder_sends", "id, user_id, status, started_at, finished_at") == (
            sends_before
        )
        assert _rows(conn, "reminder_sends", "id, action, delivery_at, outcome") == [
            (1, "message", 100, None),
            (2, "message", 160, None),
        ]
        assert (
            _rows(
                conn,
                "reminder_send_items",
                "send_id, position, reminder_id, content, rule, fire_at",
            )
            == items_before
        )
        assert _rows(conn, "reminder_send_items", "send_id, result") == [(1, None), (2, None)]
        # 失败表的编号不复用：删掉过的第 4 号不会再分出去。
        (sequence,) = conn.execute(
            "SELECT seq FROM sqlite_sequence WHERE name = 'reminder_failures'"
        ).fetchone()
        assert sequence == 4

    async with await Database.open(path, migrations=MIGRATIONS[:2]) as db:
        # 新的取值写得进去。
        await db.execute(
            "INSERT INTO usage (user_id, model, provider, provider_model, created_at, purpose)"
            " VALUES (1, 'main', 'openai', 'gpt', 20, 'request')"
        )
        for reason in ("paused", "request_failed"):
            await db.execute(
                "INSERT INTO reminder_failures (user_id, reminder_id, reason, content, rule, times,"
                " first_at, last_at, updated_at) VALUES (1, 1, ?, '定时任务：查天气', '一次', 1, 0, 0, 0)",
                (reason,),
            )
        added = await db.fetch_one("SELECT max(id) AS id FROM reminder_failures")
        assert added is not None
        assert added["id"] == 6  # 接着第 4 号往后编
        await db.execute(
            "INSERT INTO reminder_sends (user_id, status, started_at, action)"
            " VALUES (1, 'sending', 30, 'request')"
        )
        await db.execute("UPDATE reminder_send_items SET result = '结果' WHERE send_id = 1")
        # 旧约束照样拦住不合法的值。
        bad = [
            (
                "INSERT INTO usage (user_id, model, provider, provider_model, created_at, purpose)"
                " VALUES (1, 'main', 'openai', 'gpt', 20, 'chatty')"
            ),
            (
                "INSERT INTO usage (user_id, model, provider, provider_model, created_at, input_tokens)"
                " VALUES (1, 'main', 'openai', 'gpt', 20, -1)"
            ),
            (
                "INSERT INTO reminder_failures (user_id, reason, content, rule, times, first_at,"
                " last_at, updated_at) VALUES (1, 'push_off', '喝水', '每天', 1, 0, 0, 0)"
            ),
            (
                "INSERT INTO reminder_failures (user_id, reason, content, rule, times, first_at,"
                " last_at, updated_at) VALUES (1, 'late', '喝水', '每天', 1, 10, 0, 0)"
            ),
            (
                "INSERT INTO reminder_sends (user_id, status, started_at, action)"
                " VALUES (1, 'sending', 30, 'later')"
            ),
            (
                "INSERT INTO reminder_sends (user_id, status, started_at, action, outcome)"
                " VALUES (1, 'sending', 30, 'request', 'maybe')"
            ),
        ]
        for statement in bad:
            with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
                await db.execute(statement)
        # 唯一的部分索引：同一条提醒、同一个原因还没告知的只能有一行。
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
            await db.execute(
                "INSERT INTO reminder_failures (user_id, reminder_id, reason, content, rule, times,"
                " first_at, last_at, updated_at) VALUES (1, 1, 'late', '吃药', '每天', 1, 0, 0, 0)"
            )
        # 外键照旧：删掉消息时用量只断开引用，删掉提醒时失败记录只断开引用，删掉用户时失败记录随之删掉。
        await db.execute("DELETE FROM decisions")
        await db.execute("DELETE FROM attachments")
        await db.execute("DELETE FROM messages WHERE id = 1")
        assert await db.fetch_all("SELECT id FROM usage WHERE message_id IS NOT NULL") == []
        await db.execute("DELETE FROM reminders WHERE id = 1")
        assert (
            await db.fetch_all("SELECT id FROM reminder_failures WHERE reminder_id IS NOT NULL")
            == []
        )
        await db.execute("DELETE FROM usage WHERE user_id = 2")
        await db.execute("DELETE FROM users WHERE id = 2")
        left = await db.fetch_all("SELECT DISTINCT user_id FROM reminder_failures")
        assert [row["user_id"] for row in left] == [1]


# ---- 第 3 版：音频文件的时长与 too_long ----

_V2_ATTACHMENTS = (
    "id, user_id, message_id, position, quoted, kind, status, mime_type, size, path, filename,"
    " text, describe_status, created_at, description, given"
)


def _fill_v2_attachments(conn: sqlite3.Connection) -> None:
    """一个第 2 版的库里各种附件：存下的图片（有描述、给过原件）、过期的 PDF、太大的、不支持的、语音，以及挂在回复上的
    生成的图；删掉过编号最大的一行，`AUTOINCREMENT` 的计数停在它上面。"""
    conn.executescript(
        """
        INSERT INTO users (id, openid, name, joined_at, media_dir)
            VALUES (1, 'FAKE-OPENID-A', '小王', 0, '0123456789abcdef0123456789abcdef');
        INSERT INTO messages (id, user_id, role, content, created_at) VALUES (1, 1, 'user', '看看', 10);
        INSERT INTO messages (id, user_id, role, content, reply_to, model, finish, delivery,
            created_at) VALUES (2, 1, 'assistant', '好', 1, 'main', 'completed', 'streamed', 11);
        INSERT INTO attachments (user_id, message_id, position, quoted, kind, status, mime_type,
            size, path, filename, text, describe_status, created_at, description, given) VALUES
            (1, 1, 0, 0, 'image', 'stored', 'image/png', 10, 'a.png', NULL, '[图片：猫]', 'done',
                10, '猫', 1),
            (1, 1, 1, 1, 'image', 'too_large', NULL, 99, NULL, NULL, '[被引用的图片，文件太大]',
                NULL, 10, NULL, 0),
            (1, 1, 2, 0, 'file', 'expired', 'application/pdf', 20, NULL, '报告.pdf', '[文件]',
                'pending', 10, NULL, 0),
            (1, 1, 3, 0, 'file', 'unsupported', NULL, 5, NULL, 'a.docx', '[文件]', NULL, 10, NULL, 0),
            (1, 1, 4, 0, 'voice', 'skipped', NULL, NULL, NULL, NULL, '[语音] 你好', NULL, 10, NULL, 0),
            (1, 2, 0, 0, 'image', 'stored', 'image/png', 30, 'b.png', NULL, '[生成的图片：狗]', 'done',
                11, '狗', 0),
            (1, 1, 5, 0, 'video', 'unsupported', NULL, NULL, NULL, NULL, '[视频]', NULL, 10, NULL, 0);
        DELETE FROM attachments WHERE id = 7;
        """
    )


def _attachment_indexes(conn: sqlite3.Connection) -> set[tuple[str, str | None]]:
    return set(
        conn.execute(
            "SELECT name, sql FROM sqlite_schema WHERE type = 'index' AND tbl_name = 'attachments'"
        ).fetchall()
    )


async def test_v2_database_is_upgraded_to_v3_keeping_every_attachment(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    async with await Database.open(path, migrations=MIGRATIONS[:2]) as old:
        await old.transaction(_fill_v2_attachments)
    with closing(sqlite3.connect(path)) as conn:
        rows_before = _rows(conn, "attachments", _V2_ATTACHMENTS)
        indexes_before = _attachment_indexes(conn)
        keys_before = conn.execute("PRAGMA foreign_key_list(attachments)").fetchall()
    assert user_version(path) == 2
    assert len(rows_before) == 6
    assert {name for name, _ in indexes_before} == {
        "attachments_by_user",
        "attachments_by_time",
        "sqlite_autoindex_attachments_1",  # UNIQUE (message_id, position)
    }

    async with await Database.open(path) as db:
        assert await db.fetch_all("PRAGMA foreign_key_check") == []
    assert user_version(path) == 3

    fresh = tmp_path / "fresh.db"
    async with await Database.open(fresh):
        pass
    with closing(sqlite3.connect(path)) as conn, closing(sqlite3.connect(fresh)) as new:
        # 升级上来的库与新建的库结构一模一样（含索引与部分索引的原文）。
        assert _schema(conn) == _schema(new)
        # 行与编号照旧，旧行的时长为空。
        assert _rows(conn, "attachments", _V2_ATTACHMENTS) == rows_before
        assert _rows(conn, "attachments", "id, duration_ms") == [
            (number, None) for number in (1, 2, 3, 4, 5, 6)
        ]
        assert _attachment_indexes(conn) == indexes_before
        assert conn.execute("PRAGMA foreign_key_list(attachments)").fetchall() == keys_before
        # 编号不复用：删掉过的第 7 号不会再分出去。
        (sequence,) = conn.execute(
            "SELECT seq FROM sqlite_sequence WHERE name = 'attachments'"
        ).fetchone()
        assert sequence == 7

    insert = (
        "INSERT INTO attachments (user_id, message_id, position, quoted, kind, status, mime_type,"
        " size, path, text, created_at, duration_ms) VALUES (1, 1, ?, 0, 'file', ?, 'audio/mpeg',"
        " 100, ?, '[文件]', 20, ?)"
    )
    async with await Database.open(path) as db:
        # 新的取值与新列写得进去，接着第 7 号往后编。
        await db.execute(insert, (6, "too_long", None, 700_000))
        await db.execute(insert, (7, "stored", "c.mp3", 3_000))
        await db.execute(insert, (8, "unsupported", None, None))
        added = await db.fetch_all(
            "SELECT id, status, duration_ms FROM attachments WHERE id > 6 ORDER BY id"
        )
        assert [tuple(row) for row in added] == [
            (8, "too_long", 700_000),
            (9, "stored", 3_000),
            (10, "unsupported", None),
        ]
        # 约束照样拦住不合法的值：未知的状态、负的时长、存下了却没有文件、没存却有文件。
        bad = [
            (9, "too_short", None, 1),
            (9, "too_long", None, -1),
            (9, "stored", None, 1),
            (9, "too_long", "d.mp3", 1),
        ]
        for row in bad:
            with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
                await db.execute(insert, row)
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):  # 同一条消息里位置不能重复
            await db.execute(insert, (0, "too_long", None, 1))
        with pytest.raises(sqlite3.IntegrityError):  # STRICT：时长只能是整数
            await db.execute(insert, (9, "too_long", None, "长"))
        # 外键照旧：删掉消息时它的附件随之删掉。
        await db.execute("DELETE FROM messages WHERE id = 2")
        left = await db.fetch_all("SELECT DISTINCT message_id FROM attachments")
        assert [row["message_id"] for row in left] == [1]

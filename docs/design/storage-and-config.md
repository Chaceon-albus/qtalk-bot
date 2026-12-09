# 存储与配置

配置文件与密钥的读取、校验，SQLite 存储与迁移（里程碑 1）。部署时的数据保护见 [deployment.md](deployment.md)，各模块自己的配置项写在各自的文件里，完整的示例见 `config.example.toml` 与 `.env.example`。

## 配置

配置的读取与校验在 `src/qtalk_bot/config.py`。

- 只用标准库：`tomllib` 加冻结的 dataclass，手写校验。唯一的例外是地址（各处的 `base_url` 与 `proxy`）：协议与有没有主机名自己查，之后再交给 HTTP 客户端（`httpx2.URL`）解析一遍，解析不了的算非法。主机名合不合法（国际化域名、IP 地址、方括号里的 IPv6）以实际发请求的那个客户端为准，自己另写一套规则会与它有出入。
- 密钥的环境变量：`APP_ID`、`APP_SECRET`、`ADMIN_OPENID` 必填，`OPENAI_API_KEY`、`GEMINI_API_KEY` 可选。持有它们的对象在 `repr` 里只显示是否已设置。
- 配置文件的路径由环境变量 `QTALK_CONFIG` 指定，默认是当前目录下的 `config.toml`；文件不存在时报错，不静默用默认值。
- 根上的两个字段：`timezone`（默认 `Asia/Shanghai`）和 `data_dir`（默认 `data`，相对路径按配置文件所在目录解析）。其它设置都在各自的表里（`[invites]`、`[chat]`、`[[models]]` 等），写在对应模块的文件里。
- 未知的键、类型不符、取值非法都报错，一次列出全部；报错只说键名和原因，不回显任何取值。

`zoneinfo` 依赖系统的时区数据：镜像里装系统的 tzdata，不加 `tzdata` 这个 Python 依赖（见[「部署」](deployment.md#镜像与-compose)）。

## 存储

SQLite 存储在 `src/qtalk_bot/storage.py`。

- 标准库 `sqlite3`，数据库文件是 `data_dir` 下的 `qtalk.db`。只有一个连接，所有访问都在一个专用线程里执行，对外是 async 接口。
- 多条语句要原子执行时用 `db.transaction(fn)`：`fn` 是同步函数，在数据库线程里整体执行，中间没有 `await`。
- 表结构由有序的迁移列表维护，版本记在 `PRAGMA user_version`。第 1 项（`storage.py` 的 `_V1`）是全部表的初始结构（开发阶段合并过一次迁移，合并前的库没有升级路径）。已发布的迁移只能在末尾追加，从这个 V1 算起；迁移不得自行提交或回滚事务；版本高于程序已知的数据库拒绝打开。合并前的库与备份都已清掉，现有的库与备份都从这个 V1 开始。现在有三项：第 2 项（`_v2()`）为定时任务按 SQLite 官方的重建表做法放宽了用量的用途与提醒失败原因的取值约束（列、外键、索引与数据照旧），给发出记录加了几列，见[「提醒事项」的「存储」](reminders.md#存储)；第 3 项（`_v3()`）为音频文件用同样的做法重建 `attachments`：`status` 加 `too_long`，末尾加列 `duration_ms`（索引与数据照旧），见[「附件」的「音频文件」](attachments.md#音频文件)。
- 表的列与约束以 `storage.py` 里的建表语句与注释为准，各设计文件只讲用法：`invites`、`users`、`refusals`、`service_state`、`processed_events` 见[「接入与授权」](access.md)；`messages` 见[「流水与送达状态」](conversation.md#流水与送达状态)，`usage` 见[「用量」](conversation.md#用量)，`sends` 见[「发送记录」](conversation.md#发送记录)，`decisions` 见[「选模型」的「记录」](model-routing.md#记录)；`attachments` 见[「附件」](attachments.md#表与配置)；`topics`、`topic_messages`、`profiles` 见[「记忆」](memory.md)；`reminders`、`reminder_failures`、`reminder_user_state`、`reminder_sends`、`reminder_send_items` 见[「提醒事项」的「存储」](reminders.md#存储)。
- 迁移前备份：`Database.open(before_migration=...)` 在打开已有的库、要升级表结构时，先在数据库线程里调用钩子 `BeforeMigration`（拿到连接、真实路径、旧版本与放弃信号），钩子可以用 `backup_connection()` 把库备份到别处；钩子失败就不迁移。新建的空库不调用。存储层不知道备份放在哪里、留几份，这些见[「部署」的「备份」](deployment.md#备份)。
- WAL 模式，`synchronous=NORMAL`：断电时可能丢最后几个事务，但不会损坏数据库。连接打开 `secure_delete`，理由见[「记忆」](memory.md#删干净)。
- 新建的数据库和备份文件权限是 `0600`。数据目录在启动时收紧（`__main__.private_data_dir()`）：不存在时以 `0700` 新建，已有的去掉组与其他人的权限；收紧失败（例如 docker 挂进来的目录属于别的账户）只记警告、照常启动。
- 取消是尽力而为：被取消的数据库操作可能已经执行并提交，调用方不能把取消当作没有发生。

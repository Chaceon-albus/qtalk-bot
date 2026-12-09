"""以文件发来的音频（WAV、MP3、M4A、FLAC、Ogg Vorbis、Ogg Opus）交给 Gemini 的实测：访问真实网络、会计费，默认
不运行。

征得同意后这样运行（密钥从 `.env` 读，不会被打印；`-s` 才看得到记录）：

    uv run --env-file .env pytest -m live -s tests/live/test_live_audio_files.py
    uv run --env-file .env pytest -m live -s tests/live/test_live_audio_files.py -k conversation

模型名同 `test_live_media.py`，可以用 `QTALK_LIVE_GEMINI_MODEL` 改；没有 `GEMINI_API_KEY` 时跳过。素材是
`tests/data/audio/` 里用 ffmpeg 生成的 1.5 秒 440 Hz 正弦波（生成命令见那里的 README），没有用户数据，所以打印回答
的开头。

两组用例：

- 适配器：每种格式各发一次「文字版标签 + 原声 + 一个短问题」，和对话时本轮的样子一样（标签由
  `text_version()` 按实际读出的时长生成）。共 7 次 Gemini 请求。
- 完整的一轮：真实的 Gemini 接进 `Conversation`，只有 QQ 的收发与下载是替身，发一个 MP3 文件加一个问题，再追问
  一句（第二轮只有文字版历史）。共 2 次 Gemini 请求。

断言只守「流程走通」：正常结束（`completed`）、有回答、用量记了输入与输出。打印每次的 MIME、回答的前几十个字、
输入与输出的 token 数，供人工判断效果。
"""

import asyncio
import os
import secrets
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from google import genai
from tests.test_conversation import ADMIN, ALICE, SHANGHAI, FakeChannel, FakeDownloader, invited

from qtalk_bot.config import AttachmentSettings, ChatSettings, ModelSettings
from qtalk_bot.conversation import ChatInput, Conversation
from qtalk_bot.llm import (
    AudioPart,
    ChatRequest,
    Finished,
    FinishReason,
    Message,
    Modality,
    Provider,
    Role,
    TextDelta,
    TextPart,
    Usage,
)
from qtalk_bot.llm.gemini_interactions import GeminiChatModel, create_client
from qtalk_bot.media import (
    AUDIO_TYPES,
    AttachmentKind,
    AttachmentStatus,
    Fetcher,
    IncomingAttachment,
    MediaStore,
    audio_duration,
    detect_format,
    text_version,
)
from qtalk_bot.routing import Router
from qtalk_bot.storage import DATABASE_FILENAME, Database

pytestmark = pytest.mark.live

AUDIO = Path(__file__).parent.parent / "data" / "audio"
SAMPLES = [
    ("sine.wav", "wav"),
    ("plain.mp3", "mp3"),  # 没有 ID3 标签
    ("tagged.mp3", "mp3"),  # 带 ID3v2 标签
    ("sine.m4a", "m4a"),
    ("sine.flac", "flac"),
    ("vorbis.ogg", "ogg"),
    ("opus.ogg", "ogg"),
]
QUESTION = "这段音频里是什么声音？大概多长？用一句话回答。"
GEMINI = "gemini"  # 配置里的内部名字
MP3_URL = "https://grouptalk.c2c.qq.com/f/live-recording"
TURN_TIMEOUT = 300  # 秒：回归时失败而不是挂起
PREVIEW_CHARS = 40
# 思考的 token 也算在输出里：一句话的回答实测用到 186–702 个（docs/design/live-tests.md 的「音频文件的实测」），
# 512 可能被思考占满而拿不到正文。
MAX_OUTPUT_TOKENS = 2048


@pytest.fixture
async def gemini() -> AsyncIterator[tuple[genai.Client, str]]:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        pytest.skip("没有设置 GEMINI_API_KEY")
    client = create_client(key)
    try:
        yield client, os.environ.get("QTALK_LIVE_GEMINI_MODEL", "gemini-4-hydrogen")
    finally:
        await client.aio.aclose()
        client.close()


def label_of(name: str, data: bytes, mime: str) -> str:
    """和对话时一样的文字版标签（文件名、时长、大小），时长按实际读出的算。"""
    seconds = audio_duration(AUDIO / name, mime)
    assert seconds is not None
    return text_version(
        kind=AttachmentKind.FILE,
        status=AttachmentStatus.STORED,
        quoted=False,
        mime_type=mime,
        size=len(data),
        filename=name,
        duration_ms=round(seconds * 1000),
    )


@pytest.mark.parametrize(("name", "extension"), SAMPLES, ids=[name for name, _ in SAMPLES])
async def test_gemini_hears_each_audio_file_format(
    gemini: tuple[genai.Client, str], name: str, extension: str
) -> None:
    client, model_name = gemini
    data = (AUDIO / name).read_bytes()
    mime = detect_format(data, extension=extension)
    assert mime in AUDIO_TYPES
    model = GeminiChatModel(client, name=f"gemini:{model_name}", model=model_name)
    request = ChatRequest(
        system="你是一个简洁的助手。",
        messages=(
            Message(
                Role.USER,
                (TextPart(label_of(name, data, mime)), AudioPart(data, mime), TextPart(QUESTION)),
            ),
        ),
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )

    pieces: list[str] = []
    usage: Usage | None = None
    finished: Finished | None = None
    async with asyncio.timeout(TURN_TIMEOUT):
        async for event in model.stream(request):
            match event:
                case TextDelta(text=text):
                    pieces.append(text)
                case Usage():
                    usage = event
                case Finished():
                    finished = event
                case _:
                    pass
    answer = "".join(pieces)
    print(  # noqa: T201  实测的产出：素材是生成的正弦波，没有用户数据
        f"\n{name}（{mime}）：输入 {usage and usage.input_tokens}，输出 {usage and usage.output_tokens}，"
        f"{finished}\n  回答开头：{answer[:PREVIEW_CHARS]}"
    )
    assert answer.strip()
    assert finished is not None
    assert finished.reason is FinishReason.COMPLETED
    assert usage is not None
    assert usage.input_tokens is not None
    assert usage.output_tokens is not None


# ---- 完整的一轮 ----


@pytest.fixture
async def db(tmp_path: Path) -> AsyncIterator[Database]:
    async with await Database.open(tmp_path / DATABASE_FILENAME) as database:
        yield database


def live_chat(db: Database, tmp_path: Path, client: genai.Client, model_name: str) -> Conversation:
    """真实的 Gemini 收音频（`inputs` 声明 `audio`），默认人设，下载与 QQ 是替身。"""
    settings = ModelSettings(
        name=GEMINI,
        provider=Provider.GEMINI,
        model=model_name,
        default=True,
        description="解决问题、闲聊与陪伴都由它回答",
        inputs=frozenset({Modality.IMAGE, Modality.AUDIO, Modality.FILE}),
        persona_extra="",
    )
    model = GeminiChatModel(client, name=GEMINI, model=model_name)
    attachments = AttachmentSettings()
    downloads = FakeDownloader({MP3_URL: (AUDIO / "tagged.mp3").read_bytes()})
    return Conversation(
        db,
        admin_openid=ADMIN,
        models={GEMINI: model},
        router=Router([settings], None, None),
        settings=ChatSettings(),
        timezone=SHANGHAI,
        attachments=attachments,
        fetcher=Fetcher(MediaStore.under(tmp_path), downloads, attachments),
    )


async def test_conversation_with_an_audio_file(
    db: Database, tmp_path: Path, gemini: tuple[genai.Client, str]
) -> None:
    client, model_name = gemini
    alice = await invited(db, ALICE, "小王")
    chat = live_chat(db, tmp_path, client, model_name)
    recording = IncomingAttachment(
        kind=AttachmentKind.FILE,
        declared_type="file",
        url=MP3_URL,
        filename="录音.mp3",
        extension="mp3",
    )

    for text, attachments in ((QUESTION, (recording,)), ("刚才那段音频是什么格式的文件？", ())):
        channel = FakeChannel()
        message = ChatInput(
            message_id=f"qq-{secrets.token_hex(4)}", text=text, attachments=attachments
        )
        async with asyncio.timeout(TURN_TIMEOUT):
            await chat.handle(alice, [message], channel)
        shown = "".join(piece for kind, piece in channel.log if kind == "stream")
        print(f"\n用户：{text}\n  回答开头：{shown[:PREVIEW_CHARS]}")  # noqa: T201  同上
        if not shown.strip():
            pytest.fail("这一轮没有回答")

    rows = await db.fetch_all(
        "SELECT kind, status, mime_type, given, duration_ms FROM attachments ORDER BY id"
    )
    print(f"附件：{[tuple(row) for row in rows]}")  # noqa: T201  同上
    assert [(r["kind"], r["status"], r["given"]) for r in rows] == [("file", "stored", 1)]
    endings = await db.fetch_all(
        "SELECT finish, delivery FROM messages WHERE role = 'assistant' ORDER BY id"
    )
    assert [(r["finish"], r["delivery"]) for r in endings] == [("completed", "streamed")] * 2
    usage = await db.fetch_all(
        "SELECT input_tokens, output_tokens FROM usage WHERE purpose = 'chat' ORDER BY id"
    )
    for row in usage:
        print(f"用量：输入 {row['input_tokens']}，输出 {row['output_tokens']}")  # noqa: T201  同上
    assert len(usage) == 2
    assert all(r["input_tokens"] is not None and r["output_tokens"] is not None for r in usage)

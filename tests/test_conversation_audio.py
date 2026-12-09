"""以文件发来的音频（MP3、M4A 等）走完整的一轮：下载、保存、候选、请求、记账、历史与说明。替身同 test_conversation。"""

import io
import wave
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from tests.test_conversation import (
    ALICE,
    BLIND,
    BOB,
    SENT,
    WAV_BYTES,
    WAV_URL,
    FakeDecider,
    FakeDownloader,
    GeminiScriptedModel,
    ScriptedModel,
    answer,
    attachment_rows,
    call_input,
    chances,
    describer_of,
    invited,
    media_chat,
    send,
    text_of,
    voice_attachment,
)

from qtalk_bot import access, texts
from qtalk_bot.access import UserStatus
from qtalk_bot.llm import AudioPart, ChatRequest, Message, Modality, Role
from qtalk_bot.media import MP3, WAV, AttachmentKind, IncomingAttachment, MediaStore
from qtalk_bot.storage import DATABASE_FILENAME, Database

AUDIO = Path(__file__).parent / "data" / "audio"
MP3_BYTES = (AUDIO / "plain.mp3").read_bytes()  # 1.5 秒的 440 Hz 正弦波
OTHER_MP3 = (AUDIO / "tagged.mp3").read_bytes()
MP3_URL = "https://grouptalk.c2c.qq.com/f/recording"
OTHER_URL = "https://grouptalk.c2c.qq.com/f/bobs-recording"
HEARS = frozenset({Modality.AUDIO})
LABEL = f"[文件：录音.mp3，音频，2 秒，{len(MP3_BYTES) / 1024:.0f} KB]"
GIVEN_TEXT = (
    "[音频文件：录音.mp3，2 秒。原声在当时那一轮已经给过你，这里只保留这条说明，"
    "细节记不清时如实告诉用户、请对方重新发送]"
)


@pytest.fixture
async def db(tmp_path: Path) -> AsyncIterator[Database]:
    async with await Database.open(tmp_path / DATABASE_FILENAME) as database:
        yield database


def audio_attachment(url: str = MP3_URL, name: str = "录音.mp3") -> IncomingAttachment:
    return IncomingAttachment(
        kind=AttachmentKind.FILE,
        declared_type="file",
        url=url,
        filename=name,
        extension=name.rsplit(".", 1)[1],
    )


def has_audio(request: ChatRequest) -> bool:
    return any(isinstance(p, AudioPart) for m in request.messages for p in m.parts)


async def test_audio_file_goes_to_the_model_that_hears_then_stays_as_text(
    db: Database, tmp_path: Path
) -> None:
    alice = await invited(db, ALICE, "小王")
    downloader = FakeDownloader({MP3_URL: MP3_BYTES})
    deaf = ScriptedModel("deaf", answer("两秒左右"))
    hearing = GeminiScriptedModel("hearing", answer("是一段正弦波"))
    chat = media_chat(db, tmp_path, downloader, (deaf, BLIND), (hearing, HEARS))

    await send(chat, alice, None, audio_attachment())
    await send(chat, alice, "这段是什么")
    await send(chat, alice, "刚才那段多长")

    assert downloader.fetched == [MP3_URL]
    ((user_id, kind, status, mime, path, text, describe_status),) = await attachment_rows(db)
    assert (user_id, kind, status, mime, text, describe_status) == (
        alice.id,
        "file",
        "stored",
        MP3,
        LABEL,
        None,
    )
    assert MediaStore.under(tmp_path).read(alice.media_dir, str(path)) == MP3_BYTES
    # 只有能听的模型是候选：只发音频的一轮不调用收不了音频的模型。
    first, *_ = hearing.requests
    ((label, audio),) = (m.parts for m in first.messages)
    assert (text_of(label), audio) == (LABEL, AudioPart(MP3_BYTES, MP3))
    ((given, duration_ms),) = await db.fetch_all("SELECT given, duration_ms FROM attachments")
    assert given == 1
    assert abs(duration_ms - 1500) <= 200
    # 之后的轮次：历史里只有文字，写清楚原声当时给过，不再带音频。
    later = [*hearing.requests[1:], *deaf.requests]
    assert later
    for request in later:
        assert not has_audio(request)
        assert request.messages[0] == Message.text(Role.USER, f"{SENT}{GIVEN_TEXT}")


async def test_audio_file_is_kept_out_of_the_decision_while_voice_still_goes(
    db: Database, tmp_path: Path
) -> None:
    alice = await invited(db, ALICE, "小王")
    # 以文件发来的 WAV 和决策接口收的 QQ 语音同一种格式，也不给决策。
    wav_file = (AUDIO / "sine.wav").read_bytes()
    downloader = FakeDownloader({MP3_URL: MP3_BYTES, WAV_URL: WAV_BYTES, OTHER_URL: wav_file})
    decider = FakeDecider(chances(first=0.9, second=0.1))
    first = GeminiScriptedModel("first", answer("好"))
    second = GeminiScriptedModel("second", answer("不该出现"))
    chat = media_chat(db, tmp_path, downloader, (first, HEARS), (second, HEARS), decider=decider)

    await send(
        chat,
        alice,
        "听听",
        audio_attachment(),
        audio_attachment(OTHER_URL, "录音.wav"),
        voice_attachment(),
    )

    (decision,) = decider.requests
    assert decision.media == (AudioPart(WAV_BYTES, "audio/wav"),)  # QQ 语音照旧给决策
    assert LABEL in decision.input  # 音频文件只有标签
    assert "录音.wav，音频" in decision.input
    (request,) = first.requests
    parts = request.messages[-1].parts
    assert AudioPart(MP3_BYTES, MP3) in parts
    assert AudioPart(wav_file, "audio/wav") in parts
    assert AudioPart(WAV_BYTES, "audio/wav") in parts


async def test_without_a_model_that_hears_the_audio_file_is_not_kept(
    db: Database, tmp_path: Path
) -> None:
    alice = await invited(db, ALICE, "小王")
    downloader = FakeDownloader({MP3_URL: MP3_BYTES})
    model = ScriptedModel("main", answer("好的"))
    # 只有决策能听：音频文件不交给决策，也就不保存。
    decider = FakeDecider(chances(main=0.9, other=0.1))
    other = ScriptedModel("other", answer("不该出现"))
    chat = media_chat(
        db,
        tmp_path,
        downloader,
        (model, frozenset({Modality.IMAGE, Modality.FILE})),
        (other, BLIND),
        decider=decider,
    )

    channel = await send(chat, alice, None, audio_attachment())

    assert model.requests == other.requests == []
    assert ("send", texts.AUDIO_UNSUPPORTED) in channel.log
    rows = await attachment_rows(db)
    assert [row[1:5] for row in rows] == [("file", "unsupported", MP3, None)]
    assert not any(MediaStore.under(tmp_path).user_dir(alice.media_dir).iterdir())

    # 有文字时照常回答，并说明听不了。
    channel = await send(chat, alice, "这段说了什么", audio_attachment())
    assert len(model.requests) + len(other.requests) == 1
    assert ("send", texts.AUDIO_UNSUPPORTED) in channel.log
    request = [*model.requests, *other.requests][0]
    assert not has_audio(request)


async def test_audio_over_the_length_limit_is_not_kept_and_is_told(
    db: Database, tmp_path: Path
) -> None:
    alice = await invited(db, ALICE, "小王")
    hearing = GeminiScriptedModel("hearing", answer("不该出现"))
    chat = media_chat(
        db, tmp_path, FakeDownloader({MP3_URL: MP3_BYTES}), (hearing, HEARS), max_audio_seconds=1
    )

    channel = await send(chat, alice, None, audio_attachment())

    assert hearing.requests == []
    assert ("send", texts.audio_too_long(1)) in channel.log
    assert texts.audio_too_long(1) == "有音频超过了 1 秒，太长了，没能收听。"
    rows = await attachment_rows(db)
    assert [row[1:5] for row in rows] == [("file", "too_long", MP3, None)]
    assert not any(MediaStore.under(tmp_path).user_dir(alice.media_dir).iterdir())


def silent_wav(data_bytes: int) -> bytes:
    """44.1 kHz、16 位立体声的静音 WAV，数据块 `data_bytes` 字节。"""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(2)
        writer.setsampwidth(2)
        writer.setframerate(44_100)
        writer.writeframes(bytes(data_bytes))
    return buffer.getvalue()


async def test_audio_too_large_for_the_model_that_hears_is_told_as_too_large_when_another_is_chosen(
    db: Database, tmp_path: Path
) -> None:
    alice = await invited(db, ALICE, "小王")
    # 16 MiB、约 95 秒的 WAV：没超过下载上限，存下了，但 base64 后放不进能听的 Gemini 的内联预算。
    big = silent_wav(16 * 1024 * 1024)
    downloader = FakeDownloader({MP3_URL: big})
    deaf = ScriptedModel("deaf", answer("听不了，但可以聊聊"))
    hearing = GeminiScriptedModel("hearing", answer("不该出现"))
    decider = FakeDecider(chances(deaf=0.9, hearing=0.1))
    chat = media_chat(db, tmp_path, downloader, (deaf, BLIND), (hearing, HEARS), decider=decider)

    channel = await send(chat, alice, "这段说了什么", audio_attachment(name="录音.wav"))

    rows = await attachment_rows(db)
    assert [row[1:4] for row in rows] == [("file", "stored", WAV)]
    assert hearing.requests == []
    (request,) = deaf.requests
    assert not has_audio(request)
    assert ("send", texts.attachment_too_large_for_model(14)) in channel.log
    assert ("send", texts.AUDIO_UNSUPPORTED) not in channel.log


async def test_audio_file_is_never_queued_for_a_summary(db: Database, tmp_path: Path) -> None:
    alice = await invited(db, ALICE, "小王")
    describing = ScriptedModel("describe", answer("不该出现"))
    describer = describer_of(db, tmp_path, describing)
    hearing = GeminiScriptedModel("hearing", answer("好"))
    chat = media_chat(
        db,
        tmp_path,
        FakeDownloader({MP3_URL: MP3_BYTES}),
        (hearing, HEARS),
        describer=describer,
    )

    await send(chat, alice, "听听", audio_attachment())
    await describer.wait_idle()
    await describer.aclose()

    assert describing.requests == []
    ((*_, describe_status),) = await attachment_rows(db)
    assert describe_status is None


async def test_unauthorized_users_audio_file_is_not_downloaded_and_calls_no_model(
    db: Database, tmp_path: Path
) -> None:
    # AGENTS.md 的第一条不变量。
    alice = await invited(db, ALICE, "小王")
    await db.transaction(access.set_user_status, alice.id, UserStatus.DISABLED)
    downloader = FakeDownloader({MP3_URL: MP3_BYTES})
    hearing = GeminiScriptedModel("hearing", answer("不该出现"))
    chat = media_chat(db, tmp_path, downloader, (hearing, HEARS))

    channel = await send(chat, alice, "听听", audio_attachment())

    assert downloader.fetched == []
    assert hearing.requests == []
    assert channel.log == []


async def test_audio_file_of_a_user_who_lost_access_while_downloading_is_removed(
    db: Database, tmp_path: Path
) -> None:
    alice = await invited(db, ALICE, "小王")

    async def disable() -> None:
        await db.transaction(access.set_user_status, alice.id, UserStatus.DISABLED)

    hearing = GeminiScriptedModel("hearing", answer("不该出现"))
    chat = media_chat(db, tmp_path, FakeDownloader({MP3_URL: MP3_BYTES}, disable), (hearing, HEARS))

    channel = await send(chat, alice, None, audio_attachment())

    assert hearing.requests == []
    assert channel.log == []
    assert not any(MediaStore.under(tmp_path).user_dir(alice.media_dir).iterdir())


async def test_one_users_audio_file_never_reaches_another_users_request(
    db: Database, tmp_path: Path
) -> None:
    # AGENTS.md 的第二条不变量：原声和文字版都不会进入别人的请求。
    alice = await invited(db, ALICE, "小王")
    bob = await invited(db, BOB, "小李")
    hearing = GeminiScriptedModel("hearing", answer("好"))
    downloader = FakeDownloader({MP3_URL: MP3_BYTES, OTHER_URL: OTHER_MP3})
    chat = media_chat(db, tmp_path, downloader, (hearing, HEARS))

    await send(chat, alice, "我的录音", audio_attachment(MP3_URL, "小王的录音.mp3"))
    await send(chat, bob, "我的录音", audio_attachment(OTHER_URL, "小李的录音.mp3"))
    await send(chat, alice, "还记得我的录音吗")
    await send(chat, bob, "还记得我的录音吗")

    own_names = ("小王的录音", "小李的录音", "小王的录音", "小李的录音")
    own_data = (MP3_BYTES, OTHER_MP3, None, None)
    for request, name, data in zip(hearing.requests, own_names, own_data, strict=True):
        other = "小李的录音" if name == "小王的录音" else "小王的录音"
        other_data = OTHER_MP3 if name == "小王的录音" else MP3_BYTES
        text = call_input(request)
        assert name in text
        assert other not in text
        audio = [p.data for m in request.messages for p in m.parts if isinstance(p, AudioPart)]
        assert audio == ([] if data is None else [data])
        assert other_data not in audio

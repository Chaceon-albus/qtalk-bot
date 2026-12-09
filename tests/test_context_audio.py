"""以文件发来的音频（MP3、M4A 等）：候选、要告诉用户的说明、请求与历史里的样子。纯逻辑，文件是真的（临时目录）。"""

from dataclasses import replace
from pathlib import Path

import pytest
from tests.test_context import (
    ALL,
    D1,
    FILE,
    IMAGE,
    PNG_BYTES,
    READS,
    SEES,
    SEES_READS,
    TEXT_ONLY,
    VOICE,
    builder,
    candidates,
    kinds,
    record,
    reply,
    stored_image,
    user,
)

from qtalk_bot import texts
from qtalk_bot.config import ModelSettings
from qtalk_bot.context import (
    decision_text,
    explain,
    fallback_allowed,
    input_modality,
    plan_turn,
)
from qtalk_bot.llm import AudioPart, ImagePart, Message, Modality, Provider, Role, TextPart
from qtalk_bot.media import (
    FLAC,
    M4A,
    MP3,
    OGG,
    PDF,
    WAV,
    AttachmentKind,
    AttachmentRecord,
    AttachmentStatus,
    MediaStore,
    human_duration,
    text_version,
)

MP3_BYTES = b"ID3\x04\x00\x00\x00\x00\x00\x00-mp3-"
MIB = 1024 * 1024

HEARS = ModelSettings(
    name="hears",
    provider=Provider.GEMINI,
    model="h",
    inputs=frozenset({Modality.AUDIO}),
)
SEES_HEARS = replace(HEARS, name="sees_hears", inputs=frozenset({Modality.IMAGE, Modality.AUDIO}))
GEMINI_SEES = replace(HEARS, name="gemini_sees", inputs=frozenset({Modality.IMAGE}))


def audio_file(
    status: AttachmentStatus = AttachmentStatus.STORED,
    *,
    mime: str = MP3,
    path: str | None = None,
    size: int = 4_800_000,
    filename: str | None = "会议录音.mp3",
    duration_ms: int | None = 200_000,
    given: bool = False,
) -> AttachmentRecord:
    item = record(FILE, status, mime=mime, path=path, size=size, filename=filename, given=given)
    return replace(
        item,
        duration_ms=duration_ms,
        text=text_version(
            kind=FILE,
            status=status,
            quoted=False,
            mime_type=mime,
            size=size,
            filename=filename,
            duration_ms=duration_ms,
        ),
    )


def stored_audio(
    store: MediaStore, *, data: bytes = MP3_BYTES, mime: str = MP3, given: bool = False
) -> AttachmentRecord:
    return audio_file(path=store.save(D1, data, mime), size=len(data), mime=mime, given=given)


# ---- 算哪种输入 ----


@pytest.mark.parametrize("mime", [WAV, MP3, M4A, FLAC, OGG])
def test_audio_files_are_audio_input_and_pdf_stays_a_file(mime: str) -> None:
    assert input_modality(audio_file(mime=mime)) is Modality.AUDIO
    assert input_modality(record(FILE, mime=PDF)) is Modality.FILE
    assert input_modality(record(VOICE)) is Modality.AUDIO
    assert input_modality(record(IMAGE)) is Modality.IMAGE
    # 不认识的文件仍算文件（只是没人收），视频、卡片等不算任何输入。
    # `record()` 把种类是文件、没给 MIME 的换成 PDF，这里要的是真的没有 MIME 的。
    assert input_modality(replace(record(FILE), mime_type=None)) is Modality.FILE
    assert input_modality(record(FILE, mime="video/mp4")) is Modality.FILE
    assert input_modality(record(AttachmentKind.VIDEO)) is None


# ---- 候选 ----


def test_an_audio_file_needs_a_model_that_hears() -> None:
    models = [TEXT_ONLY, SEES, READS, SEES_READS, HEARS, ALL]
    assert candidates(models, audio_file()) == ("hears", "all")
    assert candidates(models, audio_file(), text="帮我总结一下") == ("hears", "all")
    # 收 PDF 的模型不因为音频「也是文件」就算能处理。
    assert candidates([READS, HEARS], audio_file()) == ("hears",)


def test_audio_file_with_an_image_prefers_a_model_that_handles_both() -> None:
    image, audio = record(IMAGE), audio_file()
    assert candidates([SEES, HEARS, SEES_HEARS], image, audio) == ("sees_hears",)
    # 没有两样都能处理的：取能处理得最多的（并列时都留下）。
    assert candidates([GEMINI_SEES, HEARS], image, audio) == ("gemini_sees", "hears")
    assert candidates([GEMINI_SEES, HEARS], image, audio, audio_file()) == ("hears",)


def test_no_model_hears_keeps_every_model_and_says_so() -> None:
    plan = plan_turn([TEXT_ONLY, SEES_READS], [user("", audio_file())], max_size_mb=20)
    assert plan.candidates == ("text", "sees_reads")
    assert plan.notices == (texts.AUDIO_UNSUPPORTED,)
    assert not plan.answerable  # 只有一个听不了的音频

    plan = plan_turn([TEXT_ONLY], [user("这段说了什么", audio_file())], max_size_mb=20)
    assert plan.notices == (texts.AUDIO_UNSUPPORTED,)
    assert plan.answerable  # 还有文字


def test_an_audio_file_over_the_inline_budget_is_too_large_for_the_model() -> None:
    # 15 MiB 的 MP3 通过了下载上限，base64 后超过 Gemini 19 MiB 的内联预算。
    big = audio_file(size=15 * MIB)
    plan = plan_turn([HEARS], [user("", big)], max_size_mb=20)
    assert plan.notices == (texts.attachment_too_large_for_model(14),)
    assert not plan.answerable

    # 两个 8 MiB 的：只放得下一个，另一个说「只看了一部分」。
    first, second = audio_file(size=8 * MIB), audio_file(size=8 * MIB)
    plan = plan_turn([HEARS], [user("比较一下", first, second)], max_size_mb=20)
    assert plan.notices == (texts.ATTACHMENTS_OVER_BUDGET,)


def test_fallback_must_hear_the_audio_file_the_chosen_model_hears() -> None:
    current = [user("这段说了什么", audio_file())]
    assert not fallback_allowed(SEES_READS, HEARS, current)
    assert not fallback_allowed(GEMINI_SEES, HEARS, current)
    assert fallback_allowed(ALL, HEARS, current)
    assert fallback_allowed(SEES_HEARS, ALL, current)


def test_decision_input_shows_the_audio_file_only_as_its_label() -> None:
    entry = user("这段说了什么", audio_file())
    assert decision_text(entry) == "这段说了什么\n[文件：会议录音.mp3，音频，3 分 20 秒，4.6 MB]"


# ---- 要告诉用户的说明 ----


def notices_for(
    item: AttachmentRecord, models: list[ModelSettings], *, max_audio_seconds: int = 600
) -> tuple[str, ...]:
    return explain(
        [item],
        models=models,
        viewers=models,
        given=(),
        max_size_mb=20,
        max_audio_seconds=max_audio_seconds,
    )


@pytest.mark.parametrize("models", [[TEXT_ONLY], [TEXT_ONLY, HEARS]])
def test_too_long_audio_is_told_with_the_configured_limit(models: list[ModelSettings]) -> None:
    item = audio_file(AttachmentStatus.TOO_LONG, duration_ms=700_000)
    assert item.text == "[文件：会议录音.mp3，音频，11 分 40 秒，4.6 MB，音频太长，没能收听]"

    assert notices_for(item, models) == ("有音频超过了 10 分钟，太长了，没能收听。",)
    assert notices_for(item, models, max_audio_seconds=90) == (
        "有音频超过了 1 分 30 秒，太长了，没能收听。",
    )
    assert notices_for(item, models, max_audio_seconds=3600) == (
        "有音频超过了 1 小时，太长了，没能收听。",
    )
    assert texts.audio_too_long(34_200) == "有音频超过了 9 小时 30 分钟，太长了，没能收听。"
    assert texts.audio_too_long(45) == "有音频超过了 45 秒，太长了，没能收听。"


def test_an_unsupported_audio_file_depends_on_whether_any_model_hears() -> None:
    unreadable = audio_file(AttachmentStatus.UNSUPPORTED, duration_ms=None)
    assert notices_for(unreadable, [TEXT_ONLY, HEARS]) == (texts.AUDIO_UNREADABLE,)
    assert notices_for(unreadable, [TEXT_ONLY, SEES_READS]) == (texts.AUDIO_UNSUPPORTED,)
    assert texts.AUDIO_UNSUPPORTED == "暂不支持收听音频文件。"
    assert texts.AUDIO_UNREADABLE == "这个音频文件没能读出来，可以换成 MP3 或 M4A 再发一次试试。"


def test_a_stored_audio_file_not_given_says_why() -> None:
    stored = audio_file()
    # 选中的模型听不了（也没有谁能听）：说不支持收听，不说 PDF。
    assert notices_for(stored, [TEXT_ONLY]) == (texts.AUDIO_UNSUPPORTED,)
    assert notices_for(stored, [SEES_READS]) == (texts.AUDIO_UNSUPPORTED,)
    # 能听但放不下：沿用「太大」「只看了一部分」。
    big = audio_file(size=15 * MIB)
    assert notices_for(big, [HEARS]) == (texts.attachment_too_large_for_model(14),)
    assert notices_for(stored, [HEARS]) == (texts.ATTACHMENTS_OVER_BUDGET,)


def test_an_audio_file_too_large_for_every_model_that_hears_is_too_large_even_if_not_chosen() -> (
    None
):
    def chosen(item: AttachmentRecord, models: list[ModelSettings]) -> tuple[str, ...]:
        return explain([item], models=models, viewers=[TEXT_ONLY], given=(), max_size_mb=20)

    # 选中的模型听不了，能听的那个也放不下这一件（16 MiB 的 WAV）：说太大，不说不支持收听。
    big = audio_file(mime=WAV, size=16 * MIB)
    assert chosen(big, [TEXT_ONLY, HEARS]) == (texts.attachment_too_large_for_model(14),)
    # 放得下、只是选中的模型听不了：照旧说不支持收听。
    assert chosen(audio_file(), [TEXT_ONLY, HEARS]) == (texts.AUDIO_UNSUPPORTED,)
    # 没有谁能听：照旧。
    assert chosen(big, [TEXT_ONLY, SEES_READS]) == (texts.AUDIO_UNSUPPORTED,)


def test_other_files_mention_audio_only_when_some_model_hears() -> None:
    # 同上，显式去掉 `record()` 补上的 PDF。
    unknown = replace(record(FILE, AttachmentStatus.UNSUPPORTED, filename="a.docx"), mime_type=None)
    assert unknown.mime_type is None
    assert notices_for(unknown, [TEXT_ONLY, SEES_READS]) == (texts.FILE_UNSUPPORTED,)
    assert notices_for(unknown, [TEXT_ONLY, HEARS]) == (texts.FILE_UNSUPPORTED_OR_AUDIO,)
    assert "MP3、M4A" in texts.FILE_UNSUPPORTED_OR_AUDIO
    assert texts.FILE_UNSUPPORTED == "暂不支持查看这个文件，目前只能看 PDF。"
    # 视频、卡片等照旧。
    video = record(AttachmentKind.VIDEO, AttachmentStatus.UNSUPPORTED)
    assert notices_for(video, [HEARS]) == (texts.UNSUPPORTED,)


def test_human_duration_reads_naturally_in_notices() -> None:
    assert human_duration(600_000) == "10 分钟"
    assert human_duration(200_000) == "3 分 20 秒"


# ---- 请求与历史 ----


async def test_current_audio_file_goes_as_label_then_audio_only_to_a_model_that_hears(
    tmp_path: Path,
) -> None:
    store = MediaStore.under(tmp_path)
    audio = stored_audio(store)
    label = "[文件：会议录音.mp3，音频，3 分 20 秒，15 B]"
    assert audio.text == label
    b = builder(store, [], [user("这段说了什么", audio)], models=[TEXT_ONLY, HEARS])

    heard = await b.build(HEARS)
    deaf = await b.build(TEXT_ONLY)

    assert heard.request.messages == (
        Message(Role.USER, (TextPart(f"这段说了什么\n{label}"), AudioPart(MP3_BYTES, MP3))),
    )
    assert heard.given == {audio.id}
    assert heard.notices == ()
    assert deaf.request.messages == (Message.text(Role.USER, f"这段说了什么\n{label}"),)
    assert deaf.given == frozenset()
    assert deaf.notices == (texts.AUDIO_UNSUPPORTED,)


@pytest.mark.parametrize("mime", [WAV, MP3, M4A, FLAC, OGG])
async def test_every_detected_audio_format_reaches_gemini(tmp_path: Path, mime: str) -> None:
    store = MediaStore.under(tmp_path)
    audio = stored_audio(store, mime=mime)

    built = await builder(store, [], [user("", audio)], models=[HEARS]).build(HEARS)

    assert kinds(built.request.messages[0]) == ["TextPart", "AudioPart"]
    assert built.request.messages[0].parts[1] == AudioPart(MP3_BYTES, mime)


async def test_audio_file_with_an_image_in_one_request(tmp_path: Path) -> None:
    store = MediaStore.under(tmp_path)
    image, audio = stored_image(store), stored_audio(store)

    built = await builder(store, [], [user("", image, audio)], models=[SEES_HEARS]).build(
        SEES_HEARS
    )

    assert built.request.messages[0].parts == (
        ImagePart(PNG_BYTES, "image/png"),
        TextPart(audio.text),
        AudioPart(MP3_BYTES, MP3),
    )
    assert built.given == {image.id, audio.id}


async def test_audio_file_in_history_is_text_only_and_says_it_was_given(tmp_path: Path) -> None:
    store = MediaStore.under(tmp_path)
    given = stored_audio(store, given=True)
    history = [user("听听这个", given), reply("听完了")]

    built = await builder(store, history, [user("刚才那段多长")], image_turns=3).build(HEARS)

    assert not any(isinstance(p, AudioPart) for m in built.request.messages for p in m.parts)
    assert built.request.messages[0] == Message.text(
        Role.USER,
        "听听这个\n[音频文件：会议录音.mp3，3 分 20 秒。原声在当时那一轮已经给过你，"
        "这里只保留这条说明，细节记不清时如实告诉用户、请对方重新发送]",
    )
    assert built.given == frozenset()


async def test_audio_file_in_history_not_given_keeps_its_plain_label(tmp_path: Path) -> None:
    store = MediaStore.under(tmp_path)
    not_given = stored_audio(store)
    nameless = replace(
        audio_file(AttachmentStatus.EXPIRED, filename=None, duration_ms=None), given=True
    )
    history = [user("", not_given, nameless), reply("好")]

    built = await builder(store, history, [user("然后呢")]).build(HEARS)

    assert built.request.messages[0] == Message.text(
        Role.USER,
        f"{not_given.text}\n[音频文件。原声在当时那一轮已经给过你，"
        "这里只保留这条说明，细节记不清时如实告诉用户、请对方重新发送]",
    )

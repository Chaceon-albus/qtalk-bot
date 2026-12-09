"""以文件发来的音频：按文件头识别格式、定种类、读时长、文字版、下载后的处理与写进附件表。不访问网络。

素材在 `tests/data/audio/`，是 ffmpeg 合成的 1.5 秒正弦波，生成命令见那里的 README。
"""

import asyncio
import io
import logging
import os
import sqlite3
import threading
import wave
from collections.abc import AsyncIterator, Awaitable
from dataclasses import replace
from pathlib import Path

import pytest
from tests.test_media import D7, SECRET_URL, FakeDownloader, leftovers

from qtalk_bot import journal, media
from qtalk_bot.access import ensure_user
from qtalk_bot.config import AttachmentSettings
from qtalk_bot.media import (
    DOWNLOAD_CONCURRENCY,
    FLAC,
    GIF,
    HEAD_BYTES,
    HEIC,
    HEIF,
    JPEG,
    KNOWN_TYPES,
    M4A,
    MP3,
    OGG,
    PDF,
    PNG,
    WAV,
    WEBP,
    Acquired,
    AttachmentKind,
    AttachmentStatus,
    Fetcher,
    IncomingAttachment,
    MediaStore,
    audio_duration,
    detect_format,
    effective_kind,
    file_text,
    human_duration,
    text_version,
)
from qtalk_bot.storage import DATABASE_FILENAME, Database

AUDIO = Path(__file__).parent / "data" / "audio"
TRUE_MS = 1500  # 素材的真实时长


def audio(name: str) -> bytes:
    return (AUDIO / name).read_bytes()


def head(name: str) -> bytes:
    return audio(name)[:HEAD_BYTES]


def duration_ms(path: Path, mime: str) -> int | None:
    """`audio_duration()` 读出的秒数换成毫秒，方便和素材的真实时长比。"""
    seconds = audio_duration(path, mime)
    return None if seconds is None else round(seconds * 1000)


# ---- 识别格式 ----


@pytest.mark.parametrize(
    ("name", "extension", "expected"),
    [
        ("plain.mp3", None, MP3),  # 以帧头开头，没有 ID3
        ("tagged.mp3", None, MP3),  # 以 ID3v2 标签开头
        ("sine.m4a", None, M4A),  # 主品牌 M4A，不需要扩展名提示
        ("sine.m4a", "mp4", M4A),
        ("sine.flac", None, FLAC),
        ("vorbis.ogg", None, OGG),
        ("opus.ogg", None, OGG),
        ("sine.wav", None, WAV),
        # 通用品牌的 MP4：只有扩展名提示是 m4a 时才认。
        ("generic.mp4", None, None),
        ("generic.mp4", "mp4", None),
        ("generic.mp4", "m4a", M4A),
        ("generic.mp4", ".M4A", M4A),
        # 反例：Ogg 里的 FLAC、ADTS 的 AAC（扩展名提示也不起作用）。
        ("flac_in.ogg", None, None),
        ("adts.aac", None, None),
        ("adts.aac", "mp3", None),
        ("adts.aac", "m4a", None),
    ],
)
def test_audio_files_are_recognized_by_their_header(
    name: str, extension: str | None, expected: str | None
) -> None:
    assert detect_format(head(name), extension=extension) == expected


def ogg_page(payload: bytes, *, version: int = 0, segments: int | None = None) -> bytes:
    """一页 Ogg：27 字节的页头、分段表，再接负载。"""
    count = 1 if segments is None else segments
    table = bytes([len(payload)] * count)
    return (
        b"OggS"
        + bytes([version, 2])
        + b"\x00" * 8  # 粒度位置
        + b"\x01\x00\x00\x00"  # 流编号
        + b"\x00" * 8  # 页序号与校验和
        + bytes([count])
        + table
        + payload
    )


OPUS_HEAD = b"OpusHead\x01\x01\x38\x01\x80\xbb\x00\x00\x00\x00\x00"


@pytest.mark.parametrize(
    ("data", "extension", "expected"),
    [
        # MPEG 音频帧头：只认 Layer III，版本、比特率与采样率的索引都要合法。
        (b"\xff\xfb\x90\x64", None, MP3),  # MPEG-1 Layer III，128 kbps，44.1 kHz
        (b"\xff\xf3\x90\x64", None, MP3),  # MPEG-2
        (b"\xff\xe3\x18\xc4", None, MP3),  # MPEG-2.5
        (b"\xff\xf1\x50\x80\x00\x1f\xfc", None, None),  # ADTS（MPEG-4 AAC）：层位是 00
        (b"\xff\xf9\x50\x80\x00\x1f\xfc", None, None),  # ADTS（MPEG-2 AAC）
        (b"\xff\xf1\x50\x80\x00\x1f\xfc", "mp3", None),
        (b"\xff\xeb\x90\x64", None, None),  # 版本是保留值
        (b"\xff\xfd\x90\x64", None, None),  # Layer II
        (b"\xff\xff\x90\x64", None, None),  # Layer I
        (b"\xff\xfb\x00\x64", None, None),  # 自由格式的比特率
        (b"\xff\xfb\xf0\x64", None, None),  # 非法的比特率索引
        (b"\xff\xfb\x9c\x64", None, None),  # 采样率索引是保留值
        (b"\xff\xfb\x90", None, None),  # 不满 4 字节
        (b"\xff\xfeh\x00i\x00", None, None),  # UTF-16 的 BOM
        # ID3v2 标签头：主版本 2 到 4、修订号不是 0xFF、长度是同步安全的。
        (b"ID3\x03\x00\x00\x00\x00\x02\x01", None, MP3),
        (b"ID3\x02\x00\x00\x00\x00\x00\x7f", None, MP3),
        (b"ID3\x05\x00\x00\x00\x00\x02\x01", None, None),
        (b"ID3\x01\x00\x00\x00\x00\x02\x01", None, None),
        (b"ID3\x04\xff\x00\x00\x00\x02\x01", None, None),
        (b"ID3\x04\x00\x00\x00\x80\x02\x01", None, None),
        (b"ID3\x04\x00\x00", None, None),
        # FLAC 与 Ogg：Ogg 只认第一页装的是 Vorbis 或 Opus 的。
        (b"fLaC\x00\x00\x00\x22", None, FLAC),
        (ogg_page(OPUS_HEAD), None, OGG),
        (ogg_page(b"\x01vorbis\x00\x00\x00\x00\x01"), None, OGG),
        (ogg_page(b"\x7fFLAC\x01\x00\x00\x01fLaC"), None, None),
        (ogg_page(b"Speex   1.2"), None, None),
        (ogg_page(b"\x80theora\x03\x02"), None, None),
        (ogg_page(OPUS_HEAD, version=1), None, None),
        (ogg_page(OPUS_HEAD, segments=0), None, None),
        (b"OggS\x00\x02", None, None),
        # ftyp：M4A 与 M4B 的主品牌直接认；通用品牌看扩展名提示；别的品牌（含视频）不认。
        (b"\x00\x00\x00\x1cftypM4B \x00\x00\x02\x00M4B isom", None, M4A),
        (b"\x00\x00\x00\x1cftypmp42\x00\x00\x00\x00mp42isom", "m4a", M4A),
        (b"\x00\x00\x00\x1cftypmp41\x00\x00\x00\x00mp41isom", "m4a", M4A),
        (b"\x00\x00\x00\x1cftypiso2\x00\x00\x00\x00iso2mp41", "m4a", M4A),
        (b"\x00\x00\x00\x1cftypmp42\x00\x00\x00\x00mp42isom", "mp4", None),
        (b"\x00\x00\x00\x1cftypM4V \x00\x00\x00\x00M4V isom", "m4a", None),
        (b"\x00\x00\x00\x14ftypqt  \x00\x00\x00\x00qt  ", "m4a", None),
        # 原有的格式不受影响，扩展名提示也改变不了它们。
        (b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic", "m4a", HEIC),
        (b"\x00\x00\x00\x18ftypmif1\x00\x00\x00\x00mif1heic", "m4a", HEIF),
        (b"\x00\x00\x00\x1cftypavif\x00\x00\x00\x00avifmif1", "m4a", None),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "m4a", WEBP),
        (b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 16, "mp3", WAV),
        (b"%PDF-1.4\n%fake", "mp3", PDF),
        (b"\xff\xd8\xff\xe0" + b"\x00" * 16, "mp3", JPEG),
        (b"\x89PNG\r\n\x1a\n" + b"\x00" * 16, "m4a", PNG),
        # 新加的音频分支只在确认是音频时返回，认不出就照旧往下判断：带前导杂字节的 PDF 仍认得出。
        (b"OggS\x00\x02junk\n%PDF-1.7\n", None, PDF),
        (ogg_page(b"Speex   1.2") + b"\n%PDF-1.4\n", None, PDF),
        (b"ID3\x09\x00\x00\x00\x00\x00\x00\n%PDF-1.4\n", None, PDF),
        (b"\xff\xf1\x50\x80\n%PDF-1.4\n", None, PDF),
        (b"fLa\n%PDF-1.4\n", None, PDF),
    ],
)
def test_audio_header_edge_cases(data: bytes, extension: str | None, expected: str | None) -> None:
    assert detect_format(data, extension=extension) == expected


# ---- 种类 ----

IMAGES = (PNG, JPEG, GIF, WEBP, HEIC, HEIF)
AUDIO_FILES = (MP3, M4A, FLAC, OGG, WAV)
IMAGE, VOICE, FILE = AttachmentKind.IMAGE, AttachmentKind.VOICE, AttachmentKind.FILE

KIND_CASES = [
    *((declared, mime, IMAGE) for declared in (IMAGE, FILE) for mime in IMAGES),
    *((VOICE, mime, None) for mime in IMAGES),
    (IMAGE, PDF, FILE),
    (FILE, PDF, FILE),
    (VOICE, PDF, None),
    # 声明不是语音的音频（含 WAV）都是文件；声明是语音的只认 WAV。
    *((declared, mime, FILE) for declared in (IMAGE, FILE) for mime in AUDIO_FILES),
    *((VOICE, mime, None) for mime in (MP3, M4A, FLAC, OGG)),
    (VOICE, WAV, VOICE),
]


def test_kind_cases_cover_every_known_format() -> None:
    assert {mime for _, mime, _ in KIND_CASES} == KNOWN_TYPES
    assert len({(declared, mime) for declared, mime, _ in KIND_CASES}) == 3 * len(KNOWN_TYPES)


@pytest.mark.parametrize(("declared", "mime", "expected"), KIND_CASES)
def test_effective_kind_for_every_declared_kind_and_format(
    declared: AttachmentKind, mime: str, expected: AttachmentKind | None
) -> None:
    assert effective_kind(declared, mime) is expected


# ---- 读时长 ----


@pytest.mark.parametrize(
    ("name", "mime", "tolerance"),
    [
        # MP3 读出的会长一点：编码器的延迟与补齐也算在帧里。
        ("plain.mp3", MP3, 200),
        ("tagged.mp3", MP3, 200),
        ("sine.m4a", M4A, 50),
        ("generic.mp4", M4A, 50),
        ("sine.flac", FLAC, 50),
        ("vorbis.ogg", OGG, 50),
        ("opus.ogg", OGG, 50),
        ("sine.wav", WAV, 50),
    ],
)
def test_duration_matches_the_real_length(name: str, mime: str, tolerance: int) -> None:
    duration = duration_ms(AUDIO / name, mime)

    assert duration is not None
    assert abs(duration - TRUE_MS) <= tolerance


@pytest.mark.parametrize(
    ("name", "mime", "cut"),
    [
        ("sine.flac", FLAC, 20),  # STREAMINFO 不完整
        ("sine.m4a", M4A, 200),  # 只剩 ftyp 与 mdat 的开头
        ("vorbis.ogg", OGG, 200),
        ("opus.ogg", OGG, 200),
        ("sine.wav", WAV, 44),  # 只有文件头，没有数据
        ("tagged.mp3", MP3, 60),  # ID3 标签声明的长度超出文件
    ],
)
def test_truncated_files_have_no_duration(tmp_path: Path, name: str, mime: str, cut: int) -> None:
    path = tmp_path / "cut"
    path.write_bytes(audio(name)[:cut])

    assert duration_ms(path, mime) is None


@pytest.mark.parametrize(
    ("name", "mime"), [("sine.flac", FLAC), ("sine.m4a", M4A), ("opus.ogg", OGG), ("sine.wav", WAV)]
)
def test_corrupted_files_have_no_duration(tmp_path: Path, name: str, mime: str) -> None:
    data = audio(name)
    path = tmp_path / "broken"
    path.write_bytes(data[:8] + b"\x00" * (len(data) - 8))  # 文件头之后全被抹掉

    assert duration_ms(path, mime) is None


def test_duration_uses_the_detected_format_and_logs_no_path(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    secret = tmp_path / "秘密的录音.m4a"
    secret.write_bytes(audio("sine.flac"))  # 文件名说是 m4a，内容其实是 FLAC
    link = tmp_path / "link.flac"
    link.symlink_to(secret)

    with caplog.at_level(logging.INFO):
        assert duration_ms(secret, FLAC) == TRUE_MS  # 按识别出的格式选解析器，不看文件名
        assert duration_ms(secret, OGG) is None  # 选错了解析器就读不出
        assert duration_ms(secret, PDF) is None  # 不是音频
        assert duration_ms(tmp_path / "missing.flac", FLAC) is None
        assert duration_ms(tmp_path, FLAC) is None  # 不是普通文件
        assert duration_ms(link, FLAC) is None  # 不跟随符号链接

    assert "秘密" not in caplog.text
    assert str(tmp_path) not in caplog.text


def test_reading_a_named_pipe_does_not_block(tmp_path: Path) -> None:
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)

    assert duration_ms(pipe, MP3) is None


# ---- 文字版 ----


@pytest.mark.parametrize(
    ("ms", "expected"),
    [
        (0, "1 秒"),
        (499, "1 秒"),
        (1_500, "2 秒"),
        (45_000, "45 秒"),
        (59_499, "59 秒"),
        (59_500, "1 分钟"),
        (180_000, "3 分钟"),
        (200_000, "3 分 20 秒"),
        (3_599_000, "59 分 59 秒"),
        (3_600_000, "1 小时"),
        (3_725_000, "1 小时 2 分钟"),
        (34_200_000, "9 小时 30 分钟"),
    ],
)
def test_human_duration(ms: int, expected: str) -> None:
    assert human_duration(ms) == expected


def test_audio_file_texts() -> None:
    size = 4_823_449  # 4.6 MB
    stored = file_text(
        filename="歌.mp3",
        mime_type=MP3,
        size=size,
        status=AttachmentStatus.STORED,
        duration_ms=200_000,
    )
    assert stored == "[文件：歌.mp3，音频，3 分 20 秒，4.6 MB]"
    expired = file_text(
        filename="歌.mp3",
        mime_type=MP3,
        size=size,
        status=AttachmentStatus.EXPIRED,
        duration_ms=200_000,
    )
    assert expired == stored
    assert (
        text_version(
            kind=AttachmentKind.FILE,
            status=AttachmentStatus.TOO_LONG,
            mime_type=M4A,
            size=size,
            filename="讲座.m4a",
            duration_ms=3_725_000,
        )
        == "[文件：讲座.m4a，音频，1 小时 2 分钟，4.6 MB，音频太长，没能收听]"
    )
    assert (
        text_version(
            kind=AttachmentKind.FILE,
            status=AttachmentStatus.UNSUPPORTED,
            mime_type=OGG,
            size=2048,
            filename="a.ogg",
        )
        == "[文件：a.ogg，音频，2 KB，暂不支持查看这种文件]"
    )
    # PDF 与认不出的文件照旧。
    assert (
        file_text(filename="报告.pdf", mime_type=PDF, size=1536, status=AttachmentStatus.STORED)
        == "[文件：报告.pdf，PDF，2 KB]"
    )
    assert (
        file_text(filename=None, mime_type=None, size=10, status=AttachmentStatus.UNSUPPORTED)
        == "[文件：10 B，暂不支持查看这种文件]"
    )


# ---- 下载之后 ----

ALL = frozenset((IMAGE, VOICE, FILE))


def audio_fetcher(
    tmp_path: Path, content: bytes, *, max_audio_seconds: int = 600, max_size_mb: int = 20
) -> tuple[Fetcher, FakeDownloader]:
    downloader = FakeDownloader({SECRET_URL: content})
    settings = AttachmentSettings(max_size_mb=max_size_mb, max_audio_seconds=max_audio_seconds)
    return Fetcher(MediaStore.under(tmp_path), downloader, settings), downloader


def sent_file(name: str, *, size: int | None = None) -> IncomingAttachment:
    return IncomingAttachment(
        kind=AttachmentKind.FILE,
        declared_type="file",
        url=SECRET_URL,
        filename=name,
        extension=name.rsplit(".", 1)[1],
        size=size,
    )


async def acquire(
    f: Fetcher,
    item: IncomingAttachment,
    *,
    audio_files: bool,
    wanted: frozenset[AttachmentKind] = ALL,
) -> Acquired:
    (result,) = await f.acquire(D7, [item], wanted=wanted, label="#7 小王", audio_files=audio_files)
    return result


async def test_audio_files_are_not_kept_when_nobody_listens(tmp_path: Path) -> None:
    data = audio("tagged.mp3")
    f, downloader = audio_fetcher(tmp_path, data)

    result = await acquire(f, sent_file("歌.mp3"), audio_files=False)

    assert downloader.fetched == [SECRET_URL]  # 有人用得上文件，照旧下载、识别
    assert (result.status, result.kind, result.mime_type, result.size) == (
        AttachmentStatus.UNSUPPORTED,
        AttachmentKind.FILE,
        MP3,
        len(data),
    )
    assert (result.path, result.duration_ms) == (None, None)
    assert result.text == "[文件：歌.mp3，音频，2 KB，暂不支持查看这种文件]"
    assert leftovers(f.store, D7) == []


async def test_audio_only_listeners_do_not_download_when_not_told(tmp_path: Path) -> None:
    f, downloader = audio_fetcher(tmp_path, audio("tagged.mp3"))

    result = await acquire(f, sent_file("歌.mp3"), audio_files=False, wanted=frozenset((VOICE,)))

    assert result.status is AttachmentStatus.SKIPPED
    assert downloader.fetched == []


@pytest.mark.parametrize(
    ("name", "mime"),
    [
        ("plain.mp3", MP3),
        ("tagged.mp3", MP3),
        ("sine.m4a", M4A),
        ("generic.m4a", M4A),  # 通用品牌，靠文件名的扩展名提示
        ("sine.flac", FLAC),
        ("vorbis.ogg", OGG),
        ("opus.ogg", OGG),
        ("sine.wav", WAV),
    ],
)
async def test_audio_files_are_kept_with_their_duration(
    tmp_path: Path, name: str, mime: str
) -> None:
    data = audio("generic.mp4" if name == "generic.m4a" else name)
    f, _ = audio_fetcher(tmp_path, data)

    # 只有音频文件用得上时（没有谁要图片或文件）也下载。
    result = await acquire(f, sent_file(name), audio_files=True, wanted=frozenset())

    assert (result.status, result.kind, result.mime_type, result.size) == (
        AttachmentStatus.STORED,
        AttachmentKind.FILE,
        mime,
        len(data),
    )
    assert result.duration_ms is not None
    assert abs(result.duration_ms - TRUE_MS) <= 200
    assert result.path is not None
    assert result.path.endswith(
        "." + {MP3: "mp3", M4A: "m4a", FLAC: "flac", OGG: "ogg", WAV: "wav"}[mime]
    )
    assert f.store.read(D7, result.path) == data
    assert leftovers(f.store, D7) == [result.path]  # 临时文件已改名，没有别的
    assert result.text.startswith(f"[文件：{name}，音频，2 秒，")


@pytest.mark.parametrize(
    ("content", "declared"),
    [
        (b"\x89PNG\r\n\x1a\n" + b"\x00" * 16, AttachmentKind.FILE),
        (b"\x89PNG\r\n\x1a\n" + b"\x00" * 16, AttachmentKind.IMAGE),
        (b"%PDF-1.4\n%fake", AttachmentKind.FILE),
        (b"%PDF-1.4\n%fake", AttachmentKind.IMAGE),
    ],
)
async def test_non_audio_fetched_only_to_probe_for_audio_is_not_kept(
    tmp_path: Path, content: bytes, declared: AttachmentKind
) -> None:
    f, downloader = audio_fetcher(tmp_path, content)
    item = IncomingAttachment(kind=declared, url=SECRET_URL, filename="x")

    # 没人用得上图片与文件的原件，只是为了看看是不是音频才下载。
    probed = await acquire(f, item, audio_files=True, wanted=frozenset((VOICE,)))
    # 有人用得上图片或文件的原件时照旧：两种声明都下载、都保存。
    kept = await acquire(f, item, audio_files=True, wanted=frozenset((IMAGE,)))

    assert downloader.fetched == [SECRET_URL, SECRET_URL]
    assert (probed.status, probed.path) == (AttachmentStatus.SKIPPED, None)
    assert kept.status is AttachmentStatus.STORED
    assert kept.path is not None
    assert leftovers(f.store, D7) == [kept.path]


async def test_generic_mp4_without_the_m4a_hint_is_unsupported(tmp_path: Path) -> None:
    f, _ = audio_fetcher(tmp_path, audio("generic.mp4"))

    result = await acquire(f, sent_file("片段.mp4"), audio_files=True)

    assert (result.status, result.mime_type, result.path) == (
        AttachmentStatus.UNSUPPORTED,
        None,
        None,
    )
    assert leftovers(f.store, D7) == []


async def test_audio_declared_as_an_image_becomes_an_audio_file(tmp_path: Path) -> None:
    f, _ = audio_fetcher(tmp_path, audio("sine.flac"))
    item = IncomingAttachment(kind=AttachmentKind.IMAGE, declared_type="image/png", url=SECRET_URL)

    result = await acquire(f, item, audio_files=True)

    assert (result.status, result.kind, result.mime_type) == (
        AttachmentStatus.STORED,
        AttachmentKind.FILE,
        FLAC,
    )


async def test_audio_over_the_duration_limit_is_too_long_and_not_kept(tmp_path: Path) -> None:
    data = audio("vorbis.ogg")
    f, _ = audio_fetcher(tmp_path, data, max_audio_seconds=1)

    result = await acquire(f, sent_file("长.ogg"), audio_files=True)

    assert (result.status, result.kind, result.mime_type, result.size, result.path) == (
        AttachmentStatus.TOO_LONG,
        AttachmentKind.FILE,
        OGG,
        len(data),
        None,
    )
    assert result.duration_ms is not None
    assert abs(result.duration_ms - TRUE_MS) <= 50
    assert result.text == "[文件：长.ogg，音频，2 秒，3 KB，音频太长，没能收听]"
    assert leftovers(f.store, D7) == []


def exact_wav(frames: int, rate: int = 8000) -> bytes:
    """`frames` 个采样的单声道 16 位 WAV（静音）：`rate` 个采样正好 1 秒。"""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\x00\x00" * frames)
    return buffer.getvalue()


@pytest.mark.parametrize("seconds", [1, 3])
async def test_audio_exactly_at_the_limit_is_kept_and_one_sample_more_is_too_long(
    tmp_path: Path, seconds: int
) -> None:
    exact = exact_wav(8000 * seconds)
    longer = exact_wav(8000 * seconds + 1)  # 多一个采样：舍入成毫秒后仍是整秒，比较要用没舍入的时长
    exact_path = tmp_path / "exact.wav"
    exact_path.write_bytes(exact)
    assert audio_duration(exact_path, WAV) == seconds  # 素材确实正好等于上限

    f, _ = audio_fetcher(tmp_path, exact, max_audio_seconds=seconds)
    kept = await acquire(f, sent_file("正好.wav"), audio_files=True)
    f, _ = audio_fetcher(tmp_path, longer, max_audio_seconds=seconds)
    cut = await acquire(f, sent_file("多一点.wav"), audio_files=True)

    assert (kept.status, kept.duration_ms) == (AttachmentStatus.STORED, 1000 * seconds)
    assert (cut.status, cut.duration_ms, cut.path) == (
        AttachmentStatus.TOO_LONG,
        1000 * seconds,
        None,
    )
    assert kept.path is not None
    assert leftovers(f.store, D7) == [kept.path]


async def test_audio_without_a_readable_duration_is_unsupported_and_not_kept(
    tmp_path: Path,
) -> None:
    data = audio("sine.m4a")[:200]
    f, _ = audio_fetcher(tmp_path, data)

    result = await acquire(f, sent_file("坏.m4a"), audio_files=True)

    assert (result.status, result.kind, result.mime_type, result.size, result.path) == (
        AttachmentStatus.UNSUPPORTED,
        AttachmentKind.FILE,
        M4A,
        200,
        None,
    )
    assert result.duration_ms is None
    assert leftovers(f.store, D7) == []


async def test_declared_size_check_is_unchanged_for_audio(tmp_path: Path) -> None:
    f, downloader = audio_fetcher(tmp_path, audio("sine.wav"), max_size_mb=1)

    result = await acquire(f, sent_file("大.wav", size=2 * 1024 * 1024), audio_files=True)

    assert result.status is AttachmentStatus.TOO_LARGE
    assert downloader.fetched == []


@pytest.mark.parametrize("audio_files", [False, True])
async def test_qq_voice_is_unchanged(tmp_path: Path, audio_files: bool) -> None:
    wav = audio("sine.wav")
    downloader = FakeDownloader(
        {"https://qqbot.ugcimg.cn/wav": wav, "https://qqbot.ugcimg.cn/mp3": audio("plain.mp3")}
    )
    # 时长上限只管音频文件：1.5 秒的语音在 1 秒的上限下照样保存，也不读时长。
    f = Fetcher(MediaStore.under(tmp_path), downloader, AttachmentSettings(max_audio_seconds=1))

    def voice(url: str) -> IncomingAttachment:
        return IncomingAttachment(
            kind=AttachmentKind.VOICE,
            url="https://multimedia.nt.qq.com.cn/amr",
            wav_url=url,
            asr_text="你好",
        )

    heard = await acquire(f, voice("https://qqbot.ugcimg.cn/wav"), audio_files=audio_files)
    not_wav = await acquire(f, voice("https://qqbot.ugcimg.cn/mp3"), audio_files=audio_files)
    skipped = await acquire(
        f, voice("https://qqbot.ugcimg.cn/wav"), audio_files=audio_files, wanted=frozenset()
    )

    assert (heard.status, heard.kind, heard.mime_type, heard.duration_ms, heard.text) == (
        AttachmentStatus.STORED,
        AttachmentKind.VOICE,
        WAV,
        None,
        "[语音] 你好",
    )
    assert heard.path is not None
    assert f.store.read(D7, heard.path) == wav
    assert (not_wav.status, not_wav.path) == (AttachmentStatus.UNSUPPORTED, None)
    assert skipped.status is AttachmentStatus.SKIPPED


# ---- 写进附件表 ----


@pytest.fixture
async def db(tmp_path: Path) -> AsyncIterator[Database]:
    async with await Database.open(tmp_path / DATABASE_FILENAME) as database:
        yield database


async def test_duration_is_written_and_read_back(tmp_path: Path, db: Database) -> None:
    user = await db.transaction(ensure_user, "FAKE-OPENID-ALICE", "小王", 0)
    f, _ = audio_fetcher(tmp_path, audio("opus.ogg"), max_audio_seconds=1)
    too_long = await acquire(f, sent_file("长.ogg"), audio_files=True)
    f, _ = audio_fetcher(tmp_path, audio("opus.ogg"))
    stored = await acquire(f, sent_file("短.ogg"), audio_files=True)
    assert too_long.duration_ms is not None
    assert stored.duration_ms is not None

    def write(conn: sqlite3.Connection) -> tuple[int, list[int]]:
        message_id = journal.add_user_message(conn, user.id, "", "qq-1", 0)
        ids: list[int] = []
        for position, item in enumerate((too_long, stored)):
            placeholder = Acquired(
                position=position,
                kind=AttachmentKind.FILE,
                quoted=False,
                status=AttachmentStatus.FAILED,
                mime_type=None,
                size=None,
                path=None,
                filename=item.filename,
                text="[文件]",
            )
            record = journal.add_attachment(
                conn,
                user_id=user.id,
                message_id=message_id,
                item=placeholder,
                describe=False,
                now=0,
            )
            assert record.duration_ms is None
            journal.update_attachment(
                conn,
                user_id=user.id,
                message_id=message_id,
                item=replace(item, position=position),
                describe=False,
            )
            ids.append(record.id)
        direct = Acquired(
            position=2,
            kind=too_long.kind,
            quoted=False,
            status=too_long.status,
            mime_type=too_long.mime_type,
            size=too_long.size,
            path=None,
            filename=too_long.filename,
            text=too_long.text,
            duration_ms=too_long.duration_ms,
        )
        inserted = journal.add_attachment(
            conn, user_id=user.id, message_id=message_id, item=direct, describe=False, now=0
        )
        assert inserted.duration_ms == too_long.duration_ms
        return message_id, ids

    message_id, _ = await db.transaction(write)
    records = await db.transaction(journal.message_attachments, user.id, [message_id])

    assert [(r.status, r.mime_type, r.duration_ms) for r in records[message_id]] == [
        (AttachmentStatus.TOO_LONG, OGG, too_long.duration_ms),
        (AttachmentStatus.STORED, OGG, stored.duration_ms),
        (AttachmentStatus.TOO_LONG, OGG, too_long.duration_ms),
    ]


# ---- 读时长在线程里，有时限 ----


THREAD_GUARD = 5  # 秒：等替身的线程进来或退出最多这么久，回归时失败而不是挂住


class BlockedReader:
    """替身：读时长时停在 `release` 上，只有测试放行才返回 `value` 秒，没有自行退出的时限（否则线程可能在被测代码
    开始等之前就自己返回，「线程还没退出」的断言会误报）。每个调用退出时数一次（`exits`），全部退出后设 `exited`：
    协程清理完之后线程还没退出，才证明没有等线程。用它的测试都要在 `finally` 里调用 `finish_threads()`。

    要在测试的协程里创建：记下事件循环所在的线程。被调用时跑在这个线程上（实现回归成同步调用）就不阻塞，记下
    `on_loop` 后立刻返回，否则事件循环会永远停在这里、测试的 `finally` 也放行不了；`check_off_loop()` 让测试以
    可读的断言失败。"""

    def __init__(self, value: float | None = 1.234, expected: int = 1) -> None:
        self.entered = threading.Event()  # 已有 `expected` 个调用停在这里
        self.release = threading.Event()
        self.exited = threading.Event()  # `expected` 个调用都已退出
        self.value = value
        self.expected = expected
        self.calls = 0
        self.exits = 0
        self.on_loop = False  # 有调用跑在了事件循环的线程上
        self.loop_thread = threading.get_ident()
        self._lock = threading.Lock()

    def __call__(self, path: Path, mime: str) -> float | None:
        with self._lock:
            self.calls += 1
            if self.calls >= self.expected:
                self.entered.set()
        try:
            if threading.get_ident() == self.loop_thread:
                self.on_loop = True
                return self.value
            self.release.wait()
            return self.value
        finally:
            with self._lock:
                self.exits += 1
                if self.exits >= self.expected:
                    self.exited.set()


def check_off_loop(reader: BlockedReader) -> None:
    assert not reader.on_loop, "读时长跑在了事件循环的线程上（应当在线程里读）"


async def wait_until_entered(reader: BlockedReader) -> None:
    entered = await asyncio.to_thread(reader.entered.wait, THREAD_GUARD)
    check_off_loop(reader)
    assert entered, f"{THREAD_GUARD} 秒内读时长的线程没有进到替身里"


async def finish_threads(reader: BlockedReader) -> None:
    """放行替身，等它的线程都退出，别让它们拖到测试结束之后。放行在最前面，任何失败路径都会做到。"""
    reader.release.set()
    exited = await asyncio.to_thread(reader.exited.wait, THREAD_GUARD)
    assert exited, f"放行后 {THREAD_GUARD} 秒替身的线程还没全部退出（只退出了 {reader.exits} 个）"


async def bounded[T](awaitable: Awaitable[T], what: str, reader: BlockedReader) -> T:
    """等 `awaitable`（协程或已经建好的任务）最多 `THREAD_GUARD` 秒，用可读的失败代替挂死。

    被测代码错误地等线程时，线程要等测试放行才退出；`asyncio.wait_for()` 到期后还要等任务真的结束，任务若吞掉
    取消继续等线程就会挂住。所以这里用不取消、不等待任务的 `asyncio.wait()` 计时：到期后先放行替身的线程，让任务
    有机会结束，再有上限地等它收尾，仍不结束就取消它，然后失败。"""
    task = asyncio.ensure_future(awaitable)
    done, _ = await asyncio.wait({task}, timeout=THREAD_GUARD)
    if not done:
        reader.release.set()
        done, _ = await asyncio.wait({task}, timeout=THREAD_GUARD)
        if not done:
            task.cancel()
            await asyncio.wait({task}, timeout=THREAD_GUARD)
        pytest.fail(f"{THREAD_GUARD} 秒内{what}没有返回：大概在等读时长的线程")
    check_off_loop(reader)
    return task.result()


async def test_reading_the_duration_does_not_block_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = BlockedReader()
    monkeypatch.setattr(media, "_read_duration", reader)
    f, _ = audio_fetcher(tmp_path, audio("sine.flac"))
    try:
        task = asyncio.create_task(acquire(f, sent_file("a.flac"), audio_files=True))
        await wait_until_entered(reader)
        ticks = 0
        for _ in range(5):  # 线程还停着，别的协程照样能跑
            await asyncio.sleep(0.01)
            ticks += 1
        assert ticks == 5
        assert not task.done()
        assert f.busy == 1
    finally:
        await finish_threads(reader)
    result = await bounded(task, "附件的获取", reader)

    assert (result.status, result.mime_type, result.duration_ms) == (
        AttachmentStatus.STORED,
        FLAC,
        1234,
    )
    assert result.path is not None
    assert leftovers(f.store, D7) == [result.path]
    assert f.busy == 0


async def test_cancelled_while_reading_the_duration_leaves_nothing_and_returns_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = BlockedReader(expected=DOWNLOAD_CONCURRENCY)
    monkeypatch.setattr(media, "_read_duration", reader)
    data = audio("sine.flac")
    f, downloader = audio_fetcher(tmp_path, data)
    # 占满全部下载槽位，全都停在读时长上。
    items = [sent_file("a.flac") for _ in range(DOWNLOAD_CONCURRENCY)]
    try:
        task = asyncio.create_task(
            f.acquire(D7, items, wanted=ALL, label="#7 小王", audio_files=True)
        )
        await wait_until_entered(reader)
        assert f.busy == DOWNLOAD_CONCURRENCY
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await bounded(task, "被取消的获取", reader)

        # 临时文件已经删掉、槽位已经归还，而解析线程一个都还没退出：协程没有等线程。
        assert leftovers(f.store, D7) == []
        assert f.busy == 0
        assert reader.exits == 0
        monkeypatch.setattr(media, "_read_duration", media.audio_duration)
        again = await bounded(
            acquire(f, sent_file("b.flac"), audio_files=True), "第二次获取", reader
        )
        assert reader.exits == 0
    finally:
        await finish_threads(reader)

    assert again.status is AttachmentStatus.STORED
    assert again.duration_ms == TRUE_MS
    assert len(downloader.fetched) == DOWNLOAD_CONCURRENCY + 1
    assert again.path is not None
    assert leftovers(f.store, D7) == [again.path]


class TimeoutAfterEntered:
    """代替 `media` 模块里的 `asyncio`：`wait_for()` 先等替身的线程真的进到读时长里（`entered`），再交给真实的
    `asyncio.wait_for()` 按原来的时限等。这时线程停在 `release` 上，时限一到必定超时，不靠线程调度得够快；超时
    取消的是正在运行的线程的等待，而不是还在排队、没开始的任务。其余属性照旧取自 `asyncio`。"""

    def __init__(self, reader: BlockedReader) -> None:
        self.reader = reader

    def __getattr__(self, name: str) -> object:
        return getattr(asyncio, name)

    async def wait_for[T](self, awaitable: Awaitable[T], limit: float | None, /) -> T:
        # 被测代码按位置传时限；参数不叫 timeout，免得被当成自己实现的超时参数。
        task = asyncio.ensure_future(awaitable)
        await wait_until_entered(self.reader)
        return await asyncio.wait_for(task, limit)


async def test_reading_the_duration_times_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    reader = BlockedReader(value=1.0)  # 万一没有超时，放行后会读出一个合法的时长，测试就会失败
    monkeypatch.setattr(media, "_read_duration", reader)
    monkeypatch.setattr(media, "DURATION_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(media, "asyncio", TimeoutAfterEntered(reader))
    data = audio("opus.ogg")
    f, _ = audio_fetcher(tmp_path, data)
    try:
        with caplog.at_level(logging.INFO):
            result = await bounded(
                acquire(f, sent_file("秘密.ogg"), audio_files=True), "超时的获取", reader
            )
        assert reader.calls == 1  # 线程确实进到了替身里，超时打断的是它
        assert reader.exits == 0  # 已经返回、清理完，解析线程还没退出：没等线程
        assert (result.status, result.kind, result.mime_type, result.size, result.path) == (
            AttachmentStatus.UNSUPPORTED,
            AttachmentKind.FILE,
            OGG,
            len(data),
            None,
        )
        assert result.duration_ms is None
        assert leftovers(f.store, D7) == []
        assert f.busy == 0
        assert "读音频文件的时长超时" in caplog.text
        assert "秘密" not in caplog.text
    finally:
        await finish_threads(reader)

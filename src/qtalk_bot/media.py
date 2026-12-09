"""附件：种类与状态、按文件头识别格式、文字版、本地存放、下载与过期清理。

不依赖 pyqbot 与 SDK：接线层把平台的附件转成 `IncomingAttachment`，下载经可注入的 `Downloader`（接线层用
pyqbot 的 HTTP 客户端实现）。

- **不信任平台声明的类型**：下载后按文件头（`detect_format()`）判断实际格式，只认 `KNOWN_TYPES` 里的几种；
  认不出的按「暂不支持」处理，不保存。实际的种类也以文件头为准（`effective_kind()`）：以文件发来的 PNG 是
  图片，标成图片的 PDF 是文件。
- **音频文件**（以文件发来的 MP3、M4A、FLAC、Ogg Vorbis / Opus、WAV，种类是文件，靠 MIME 区分）：只在调用方说
  有人用得上时保存；保存前用 tinytag 读出时长（`audio_duration()`），读不出的按不支持处理，超过
  `[attachments].max_audio_seconds` 的记 `too_long`，都不保存。QQ 语音（带识别文本）不走这条路。
- **下载**：有总时限与大小上限；平台声明的大小已经超过上限就不下载。`Downloader` 按块交出内容，这里边数边
  写进这个用户目录下的私有临时文件（0600），内存里只留识别格式要用的文件头，超过上限就停；识别通过后改名成
  正式的文件，否则删掉。文件操作都在事件循环里同步做，不进线程，理由见 `_Spool`；唯一的例外是读音频文件的
  时长：第三方库解析构造过的文件可能要几百毫秒到数秒，同步做会卡住所有用户，所以放进线程并加时限，为什么这样
  仍然安全见 `Fetcher._duration()`。整个进程共用一个下载并发上限（`DOWNLOAD_CONCURRENCY`，`Fetcher` 每个进程只建一个）。
  单个附件下载或落盘失败只算这一件失败。日志只记异常类型或原因的分类，不记地址。
- **存放**：`data_dir/attachments/<用户目录名>/<随机名>.<扩展名>`，目录 0700、文件 0600。用户目录名是
  `users.media_dir`（32 位十六进制的随机名，永不复用，不带任何信息），附件表只存文件名。文件名由程序生成，不用
  原始文件名，也不用内容哈希（会让不同用户的同一个文件撞到一起，也会泄露「两个人发过同一个文件」）。读取时
  只用附件表里存的文件名，拒绝含路径分隔符、`..` 或以 `.` 开头的名字，并确认解析后仍直接在这个用户的目录里
  （`MediaStore.locate()`），否则当作不存在。附件根目录或用户目录本身是符号链接时，读、写、删一律拒绝（数据
  恢复后可能出现）。
- **清理**（每小时一次）：附件表里过期的行改成 `expired` 并删掉文件；再按用户目录扫一遍，删掉附件表没有引用、
  修改时间早于一小时前的孤儿文件（下载后没能写进流水的、中途留下的临时文件，以及生成后没能记进附件表的图）；
  最后删掉不属于任何用户、过了保存期限的目录（`MediaStore.sweep_unowned()`）。模型画的图（挂在助手回复上的附件
  行）同样按保存期限清理。以后做删除用户时可以整个删掉用户目录（`MediaStore.remove_user()`；忘掉话题是逐个删文件）。
"""

import asyncio
import logging
import math
import os
import re
import secrets
import shutil
import sqlite3
import stat
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from tinytag import TinyTag

from .config import AttachmentSettings
from .storage import Database

logger = logging.getLogger(__name__)

ATTACHMENTS_DIRNAME = "attachments"
DIR_MODE = 0o700
FILE_MODE = 0o600
DOWNLOAD_CONCURRENCY = (
    4  # 整个进程同时下载的附件数；内容直接写盘，内存里每个下载只留文件头与一块缓冲
)
HEAD_BYTES = 1024  # 内存里留的文件头长度，够所有格式的识别用
WRITE_BUFFER_BYTES = 256 * 1024  # 攒够这么多再写一次盘
TEMP_PREFIX = ".partial-"
DURATION_TIMEOUT_SECONDS = 5.0
"""读一个音频文件时长的时限（秒）。正常的 20 MB 文件在本机是几十毫秒以内，构造过的文件可以到数秒；超时当作读
不出。线程停不下来，超时后它仍会跑完，见 `Fetcher._duration()`。"""
CLEANUP_INTERVAL_SECONDS = 3600  # 清理过期附件与孤儿文件的间隔
ORPHAN_GRACE_SECONDS = 3600
"""附件表没有引用、修改时间早于这么久之前的文件就是孤儿，直接删（保存期限只用于有记录的附件）。一小时的余量
足够覆盖「已改名成正式文件、还没写进数据库」这段时间；批量下载被再次取消等少见的路径留下的文件都由它兜底。"""


class AttachmentKind(StrEnum):
    """附件的种类。前三种能处理，其余回「暂不支持」。"""

    IMAGE = "image"
    VOICE = "voice"
    FILE = "file"
    VIDEO = "video"
    CARD = "card"  # 结构化卡片（ark）
    CHAT_HISTORY = "chat_history"  # 转发的聊天记录
    OTHER = "other"


SUPPORTED_KINDS = frozenset((AttachmentKind.IMAGE, AttachmentKind.VOICE, AttachmentKind.FILE))


class AttachmentStatus(StrEnum):
    """原件的情况，见 `storage.py` 里 `attachments` 表的注释。"""

    STORED = "stored"
    FAILED = "failed"
    TOO_LARGE = "too_large"
    TOO_LONG = "too_long"  # 音频文件的时长超过上限（`[attachments].max_audio_seconds`）
    UNSUPPORTED = "unsupported"
    SKIPPED = "skipped"
    EXPIRED = "expired"


class DescribeStatus(StrEnum):
    PENDING = "pending"
    DONE = "done"
    FAILED = "failed"


# ---- 格式 ----

PNG = "image/png"
JPEG = "image/jpeg"
GIF = "image/gif"
WEBP = "image/webp"
HEIC = "image/heic"
HEIF = "image/heif"
PDF = "application/pdf"
WAV = "audio/wav"
MP3 = "audio/mpeg"
M4A = "audio/m4a"
FLAC = "audio/flac"
OGG = "audio/ogg"  # 只认 Vorbis 与 Opus

EXTENSIONS = {
    PNG: "png",
    JPEG: "jpg",
    GIF: "gif",
    WEBP: "webp",
    HEIC: "heic",
    HEIF: "heif",
    PDF: "pdf",
    WAV: "wav",
    MP3: "mp3",
    M4A: "m4a",
    FLAC: "flac",
    OGG: "ogg",
}
KNOWN_TYPES = frozenset(EXTENSIONS)
"""按文件头认得的格式。"""

AUDIO_TYPES = frozenset((WAV, MP3, M4A, FLAC, OGG))
"""认得的音频格式。以文件发来时种类是 `AttachmentKind.FILE`，靠 MIME 与其它文件区分；QQ 语音只认其中的 WAV。"""

_HEIC_BRANDS = frozenset((b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx"))
_HEIF_BRANDS = frozenset((b"mif1", b"msf1", b"heif"))
_M4A_BRANDS = frozenset((b"M4A ", b"M4B "))
# 通用的 MP4 主品牌：音频与视频都用，只凭文件头分不出来，要靠扩展名提示。
_GENERIC_MP4_BRANDS = frozenset((b"isom", b"iso2", b"mp41", b"mp42"))
# PDF 的文件头行：`%PDF-` 加版本号再换行；规范允许它之前有少量杂字节（在前 1024 字节内）。只出现
# 「%PDF-」几个字、后面不是版本号加换行的（如普通文本里提到它）不算。
_PDF_HEADER = re.compile(rb"%PDF-[12]\.[0-9][\r\n]")


def detect_format(data: bytes, *, extension: str | None = None) -> str | None:
    """按文件头判断实际格式，返回 MIME 类型；不是 `KNOWN_TYPES` 里的格式时返回 `None`。

    `extension` 是调用方给的扩展名提示（平台给的文件名里的，不可信），只用来在同一种容器里分辨：主品牌是通用
    MP4 品牌的文件，只有提示是 `m4a` 时才当作 M4A 音频（同样的容器也装视频）。其余一律只看文件头。
    """
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return PNG
    if data.startswith(b"\xff\xd8\xff"):
        return JPEG
    if data.startswith((b"GIF87a", b"GIF89a")):
        return GIF
    if data.startswith(b"RIFF") and len(data) >= 12:
        match data[8:12]:
            case b"WEBP":
                return WEBP
            case b"WAVE":
                return WAV
            case _:
                return None
    if data[4:8] == b"ftyp" and len(data) >= 12:
        brand = data[8:12]
        if brand in _HEIC_BRANDS:
            return HEIC
        # mif1 也是 AVIF 的主品牌之一；兼容品牌里有 avif 的认不出，按不支持处理。
        if brand in _HEIF_BRANDS and b"avif" not in data[12:64]:
            return HEIF
        if brand in _M4A_BRANDS:
            return M4A
        hint = (extension or "").strip().lower().removeprefix(".")
        if brand in _GENERIC_MP4_BRANDS and hint == "m4a":
            return M4A
        return None
    if data.startswith(b"fLaC"):
        return FLAC
    if data.startswith(b"OggS") and _ogg_codec_supported(data):
        return OGG
    if _id3v2_header(data) or _mp3_frame_header(data):
        return MP3
    if _PDF_HEADER.search(data, 0, HEAD_BYTES + 16):
        return PDF
    return None


def _ogg_codec_supported(data: bytes) -> bool:
    """Ogg 的第一页装的是 Vorbis 或 Opus 的标识头。页头 27 字节，第 27 字节是分段表的长度，负载紧接在分段表之后。"""
    if len(data) < 27 or data[4] != 0:  # 版本号只有 0
        return False
    segments = data[26]
    if segments == 0:
        return False
    payload = data[27 + segments :]
    return payload.startswith((b"\x01vorbis", b"OpusHead"))


def _id3v2_header(data: bytes) -> bool:
    """以合法的 ID3v2 标签头开头：`ID3`、主版本 2 到 4、修订号不是 0xFF，四个长度字节都是同步安全的（最高位为 0）。"""
    return (
        len(data) >= 10
        and data.startswith(b"ID3")
        and data[3] in (2, 3, 4)
        and data[4] != 0xFF
        and all(byte < 0x80 for byte in data[6:10])
    )


def _mp3_frame_header(data: bytes) -> bool:
    """以合法的 MPEG 音频 Layer III 帧头开头：11 位帧同步，版本不是保留值，层是 Layer III，比特率索引不是 0（自由
    格式）也不是 15（非法），采样率索引不是 3（保留）。ADTS 的 AAC 层位是 00，不会被认成 MP3。"""
    if len(data) < 4 or data[0] != 0xFF or data[1] & 0xE0 != 0xE0:
        return False
    version = (data[1] >> 3) & 0b11
    layer = (data[1] >> 1) & 0b11
    bitrate = data[2] >> 4
    sample_rate = (data[2] >> 2) & 0b11
    return version != 0b01 and layer == 0b01 and bitrate not in (0, 15) and sample_rate != 0b11


def effective_kind(declared: AttachmentKind, mime_type: str) -> AttachmentKind | None:
    """按实际格式定种类：图片格式是图片，PDF 与音频是文件；声明是语音的只认 WAV（其它都返回 `None`）。对不上的
    返回 `None`（不支持）。"""
    if declared is AttachmentKind.VOICE:
        return AttachmentKind.VOICE if mime_type == WAV else None
    if mime_type.startswith("image/"):
        return AttachmentKind.IMAGE
    if mime_type == PDF or mime_type in AUDIO_TYPES:
        return AttachmentKind.FILE
    return None


# ---- 音频时长 ----

# 交给 tinytag 的「文件名」：它按扩展名选解析器（`check_magic_bytes=False` 时），这里给的是按我们自己识别出的格式
# 定的固定名字，不用用户的原始文件名。`.mp3` 与 `.flac` 在 tinytag 里都由它的 ID3 解析器接手，再按扩展名与内容
# 转给 MPEG 或 FLAC 的解析器。
_TINYTAG_NAMES = {
    MP3: "audio.mp3",
    M4A: "audio.m4a",
    FLAC: "audio.flac",
    OGG: "audio.ogg",
    WAV: "audio.wav",
}
_MAX_PLAUSIBLE_SECONDS = 30 * 24 * 3600
"""读出的时长超过这么久（30 天）的不可信，当作读不出：100 MB 以内的真实音频远到不了，也免得写库时整数溢出。"""


def audio_duration(path: Path, mime_type: str) -> float | None:
    """读本地音频文件 `path` 的时长（秒，不舍入：和上限比较要用它，毫秒整数只用于记录），`mime_type` 是 `detect_format()` 识别出的格式（`AUDIO_TYPES` 之一）。

    用 tinytag 读，只要时长，不读标签与封面；解析器按 `mime_type` 选（见 `_TINYTAG_NAMES`）。读不出（不是音频格式、
    打不开、不是普通文件、解析出错，时长为空、不是正的有限数或大得不合理）时返回 `None`。同步执行，调用方决定在
    哪里调用。日志只记异常类型，不记文件名与路径。
    """
    name = _TINYTAG_NAMES.get(mime_type)
    if name is None:
        return None
    try:
        # 不跟随符号链接、不阻塞地打开，确认是普通文件再读（理由同 `MediaStore.read()`）。
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except OSError as exc:
        logger.info("没能打开音频文件读时长：%s", type(exc).__name__)
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        with os.fdopen(fd, "rb", closefd=False) as file:
            tag = TinyTag.get(
                filename=name,
                file_obj=file,
                tags=False,
                duration=True,
                image=False,
                check_magic_bytes=False,
            )
        seconds = tag.duration
        if seconds is None or not math.isfinite(seconds):
            return None
        if not 0 < seconds <= _MAX_PLAUSIBLE_SECONDS:
            return None
    except Exception as exc:  # noqa: BLE001  第三方库解析不可信的输入，抛什么都可能；一律当作读不出，只记类型
        logger.info("没能读出音频的时长：%s", type(exc).__name__)
        return None
    finally:
        os.close(fd)
    return float(seconds)


# ---- 数据 ----


@dataclass(frozen=True, slots=True, kw_only=True)
class IncomingAttachment:
    """平台给出的一个附件（或卡片、转发的聊天记录这类不支持的内容），由接线层从 pyqbot 的数据转换而来。

    `declared_type`、`extension` 是平台声明的，不可信，只用于记录与兜底的说明。地址、文件名、识别文本是
    对话内容或带令牌，不进 `repr`。
    """

    kind: AttachmentKind
    declared_type: str | None = None
    extension: str | None = None
    filename: str | None = field(default=None, repr=False)
    size: int | None = None
    url: str | None = field(default=None, repr=False)
    wav_url: str | None = field(default=None, repr=False)
    asr_text: str | None = field(default=None, repr=False)
    quoted: bool = False  # 来自被引用的消息


@dataclass(frozen=True, slots=True, kw_only=True)
class Acquired:
    """下载、识别、保存之后的附件，还没有写进数据库。"""

    position: int
    kind: AttachmentKind
    quoted: bool
    status: AttachmentStatus
    mime_type: str | None
    size: int | None
    path: str | None  # 用户目录里的文件名
    filename: str | None = field(repr=False)
    text: str = field(repr=False)
    duration_ms: int | None = None  # 音频文件的时长（毫秒），读出来了才有


@dataclass(frozen=True, slots=True, kw_only=True)
class AttachmentRecord:
    """附件表里的一行（核心逻辑用到的部分）。"""

    id: int
    message_id: int
    kind: AttachmentKind
    status: AttachmentStatus
    quoted: bool
    mime_type: str | None
    size: int | None
    path: str | None
    text: str = field(repr=False)
    filename: str | None = field(default=None, repr=False)
    description: str | None = field(default=None, repr=False)
    """模型写的图片描述或 PDF 摘要（只有内容本身，不带标签）；还没有时为空。"""
    given: bool = False
    """原件在回答它的那一轮实际交给过模型（`journal.set_given()`）。"""
    generated: bool = False
    """模型在那一轮里画的图：挂在助手的回复上，而不是用户消息上（`journal.add_generated_images()`）。"""
    duration_ms: int | None = None
    """音频文件的时长（毫秒）；不是音频文件、或没读出时长的为空。"""


@dataclass(frozen=True, slots=True, kw_only=True)
class GeneratedImage:
    """一张生成的图，文件已经经 `MediaStore.save()` 存好，还没有写进附件表。

    `path` 是用户目录里的文件名；`description` 是模型写的画面描述。两者都不进 `repr`（日志里不能有文件名与
    画面描述）。
    """

    path: str = field(repr=False)
    mime_type: str
    size: int
    description: str = field(repr=False)


# ---- 文字版 ----
#
# 文字版是给模型看的，不是面向用户的文案，所以不放 `texts.py`。

_UNSUPPORTED_LABELS = {
    AttachmentKind.VIDEO: "视频",
    AttachmentKind.CARD: "卡片消息",
    AttachmentKind.CHAT_HISTORY: "转发的聊天记录",
    AttachmentKind.OTHER: "附件",
}
_FILENAME_CHARS = 80
VOICE_UNRECOGNIZED = "[语音，未识别出文字]"
VOICE_PREFIX = "[语音] "
DESCRIPTION_CHARS = 300
SUMMARY_CHARS = 600
"""PDF 摘要的长度上限（字）。提示词要求 400 字以内，超出的截断。"""


def image_label(quoted: bool) -> str:
    return "被引用的图片" if quoted else "图片"


def image_text(quoted: bool, description: str | None = None) -> str:
    """图片的文字版：有描述时带上描述，否则是占位。"""
    label = image_label(quoted)
    return f"[{label}：{description}]" if description else f"[{label}]"


GENERATED_LABEL = "生成的图片"


def generated_image_text(description: str) -> str:
    """生成的图在附件表里的文字版（`text` 列），如「[生成的图片：一只橘猫]」。用第三人称：写摘要的后台模型也读
    它。对话的历史里另用 `history_text()` 的措辞，让对话模型明白这是它自己画的。"""
    return f"[{GENERATED_LABEL}：{description}]" if description else f"[{GENERATED_LABEL}]"


def text_version(
    *,
    kind: AttachmentKind,
    status: AttachmentStatus,
    quoted: bool = False,
    mime_type: str | None = None,
    size: int | None = None,
    filename: str | None = None,
    asr_text: str | None = None,
    duration_ms: int | None = None,
) -> str:
    """一个附件的文字版。`duration_ms` 只用于音频文件。"""
    match kind:
        case AttachmentKind.IMAGE:
            label = image_label(quoted)
            match status:
                case AttachmentStatus.FAILED:
                    return f"[{label}，没能下载]"
                case AttachmentStatus.TOO_LARGE:
                    return f"[{label}，文件太大，没能查看]"
                case AttachmentStatus.UNSUPPORTED:
                    return f"[{label}，格式不支持，没能查看]"
                case _:
                    return image_text(quoted)
        case AttachmentKind.VOICE:
            spoken = " ".join((asr_text or "").split())
            return f"{VOICE_PREFIX}{spoken}" if spoken else VOICE_UNRECOGNIZED
        case AttachmentKind.FILE:
            return file_text(
                filename=filename,
                mime_type=mime_type,
                size=size,
                status=status,
                duration_ms=duration_ms,
            )
        case _:
            return f"[{_UNSUPPORTED_LABELS[kind]}，暂不支持查看]"


def file_text(
    *,
    filename: str | None,
    mime_type: str | None,
    size: int | None,
    status: AttachmentStatus,
    summary: str | None = None,
    duration_ms: int | None = None,
) -> str:
    """文件的文字版，如「[文件：名字，PDF，1.2 MB]」「[文件：名字，音频，3 分 20 秒，4.6 MB]」；有摘要时在后面接上
    「。摘要：……」。时长只在音频文件上写。"""
    details = [_one_line(filename, _FILENAME_CHARS)] if filename else []
    audio = mime_type in AUDIO_TYPES
    if mime_type == PDF:
        details.append("PDF")
    elif audio:
        details.append("音频")
        if duration_ms is not None:
            details.append(human_duration(duration_ms))
    if size is not None:
        details.append(human_size(size))
    match status:
        case AttachmentStatus.FAILED:
            details.append("没能下载")
        case AttachmentStatus.TOO_LARGE:
            details.append("文件太大，没能查看")
        case AttachmentStatus.TOO_LONG:
            details.append("音频太长，没能收听")
        case AttachmentStatus.STORED | AttachmentStatus.EXPIRED if mime_type == PDF or audio:
            pass
        case _:
            details.append("暂不支持查看这种文件")
    label = f"文件：{'，'.join(details)}" if details else "文件"
    return f"[{label}。摘要：{summary}]" if summary else f"[{label}]"


# 历史里的附件说明：原件（或当时给的文字版）在那一轮已经交给过模型，历史里只带这条说明。写清楚这一点，模型才
# 不会把「历史里只有标签」误当成「自己从没看过」，和它当时的回答自相矛盾。
_GIVEN_BEFORE = "在当时那一轮已经给过你"
_ONLY_THIS_NOTE = "这里只保留这条说明，细节记不清时如实告诉用户、请对方重新发送"


def history_text(record: AttachmentRecord) -> str:
    """历史里不给原件时，一个附件的文字版。

    原件在回答它的那一轮实际交给过模型时（`record.given`，按那一轮最终的请求记下）：说明里写清楚这一点，这里只
    保留描述、摘要或识别文本，没有时只保留这条说明（音频文件只有这条说明）。没有这个记录的（当时给的就是文字版、下载失败、太大、不支持、
    那一轮被取消等）照旧用当时的文字版（`record.text`），不声称给过。

    模型自己画的图（`record.generated`）写成「[你之前画的图片：画面描述]」，接在那条回复的文字后面。
    """
    if record.generated:
        if record.description:
            return f"[你之前画的图片：{record.description}]"
        return "[你之前画的图片]"
    if not record.given:
        return record.text
    match record.kind:
        case AttachmentKind.IMAGE:
            head = f"{image_label(record.quoted)}。原图{_GIVEN_BEFORE}"
            if record.description:
                return f"[{head}，这里只保留描述：{record.description}]"
            return f"[{head}，{_ONLY_THIS_NOTE}]"
        case AttachmentKind.VOICE:
            head = f"语音。原声{_GIVEN_BEFORE}"
            if record.text.startswith(VOICE_PREFIX):
                spoken = record.text.removeprefix(VOICE_PREFIX)
                return f"[{head}，这里只保留自动识别的文字：{spoken}]"
            return f"[{head}，{_ONLY_THIS_NOTE}]"
        case AttachmentKind.FILE if record.mime_type == PDF:
            details = [_one_line(record.filename, _FILENAME_CHARS)] if record.filename else []
            if record.size is not None:
                details.append(human_size(record.size))
            label = f"PDF 文件：{'，'.join(details)}" if details else "PDF 文件"
            head = f"{label}。原文{_GIVEN_BEFORE}"
            if record.description:
                return f"[{head}，这里只保留摘要：{record.description}]"
            return f"[{head}，{_ONLY_THIS_NOTE}]"
        case AttachmentKind.FILE if record.mime_type in AUDIO_TYPES:
            # 音频文件不写摘要、不转写，只留这条说明。
            details = [_one_line(record.filename, _FILENAME_CHARS)] if record.filename else []
            if record.duration_ms is not None:
                details.append(human_duration(record.duration_ms))
            label = f"音频文件：{'，'.join(details)}" if details else "音频文件"
            return f"[{label}。原声{_GIVEN_BEFORE}，{_ONLY_THIS_NOTE}]"
        case _:
            return record.text


def marker(record: AttachmentRecord) -> str:
    """决策题目里的简短标记：图片只写「[图片]」（生成的图写「[生成的图片]」，都不带描述），文件只写标签（不带
    摘要），其余用文字版（本来就短）。"""
    match record.kind:
        case AttachmentKind.IMAGE if record.generated:
            return f"[{GENERATED_LABEL}]"
        case AttachmentKind.IMAGE:
            return f"[{image_label(record.quoted)}]"
        case AttachmentKind.FILE if record.description:
            return file_text(
                filename=record.filename,
                mime_type=record.mime_type,
                size=record.size,
                status=record.status,
                duration_ms=record.duration_ms,
            )
        case _:
            return record.text


def human_size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.0f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def human_duration(ms: int) -> str:
    """时长的写法：「45 秒」「3 分 20 秒」「3 分钟」「1 小时 2 分钟」「1 小时」。按秒四舍五入，不到 1 秒的写成
    1 秒；一小时以上只写到分。分是最后一个单位时写「分钟」（单独的「10 分」读起来像分数）。"""
    seconds = max(1, (ms + 500) // 1000)
    if seconds < 60:
        return f"{seconds} 秒"
    minutes, rest = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} 分 {rest} 秒" if rest else f"{minutes} 分钟"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} 小时 {minutes} 分钟" if minutes else f"{hours} 小时"


def _one_line(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def clean_description(text: str) -> str:
    """模型写的描述：压成一行，过长的截断。"""
    return _one_line(text, DESCRIPTION_CHARS)


def clean_summary(text: str) -> str:
    """模型写的 PDF 摘要：压成一行，过长的截断。"""
    return _one_line(text, SUMMARY_CHARS)


# ---- 本地存放 ----

_MEDIA_DIR = re.compile(r"[0-9a-f]{32}")
_TEMP_NAME = re.compile(re.escape(TEMP_PREFIX) + r"[0-9a-f]{32}")


def valid_media_dir(name: str) -> bool:
    """`name` 是不是合法的用户目录名：32 位小写十六进制（`users.media_dir`，建用户时由 `secrets.token_hex(16)` 生成）。"""
    return _MEDIA_DIR.fullmatch(name) is not None


def valid_filename(name: str) -> bool:
    """附件表里存的文件名能不能用：不为空，不以 `.` 开头（临时文件以 `.` 开头，另走自己的路径），不含路径分隔符、
    `..` 与 NUL。这样一行附件无论如何指不到用户目录之外。"""
    return (
        bool(name)
        and not name.startswith(".")
        and ".." not in name
        and not any(char in name for char in ("/", "\\", "\0"))
    )


class MediaStore:
    """附件目录：`root/<用户目录名>/<随机名>.<扩展名>`。方法都是同步的，调用方经 `asyncio.to_thread()` 调用。

    用户目录名是这个用户的 `users.media_dir`（`valid_media_dir()`），由调用方传入，不由用户编号推算；附件表里只存
    文件名（`valid_filename()`）。名字不合法时读、删都当作不存在，写入抛 `UnsafeDirectoryError`。

    根目录或用户目录本身是符号链接时，`locate()` 返回 `None`（读、删都当作不存在），写入抛
    `UnsafeDirectoryError`：否则会沿链接写到别处、改掉链接目标的权限，并把链接目标当作边界。
    """

    def __init__(self, root: Path) -> None:
        self.root = root.absolute()

    @classmethod
    def under(cls, data_dir: Path) -> MediaStore:
        return cls(data_dir / ATTACHMENTS_DIRNAME)

    def user_dir(self, media_dir: str) -> Path:
        """这个用户的目录。

        Raises:
            ValueError: `media_dir` 不是合法的用户目录名。
        """
        if not valid_media_dir(media_dir):
            raise ValueError("用户目录名无效")
        return self.root / media_dir

    def _boundary(self, media_dir: str) -> Path | None:
        """这个用户的目录；名字不合法，或它、根目录是符号链接时返回 `None`。"""
        if not valid_media_dir(media_dir):
            return None
        directory = self.root / media_dir
        if self.root.is_symlink() or directory.is_symlink():
            return None
        return directory

    def _writable_dir(self, media_dir: str) -> Path:
        directory = self._boundary(media_dir)
        if directory is None:
            raise UnsafeDirectoryError("用户目录名无效，或附件目录是符号链接")
        _private_dir(self.root)
        _private_dir(directory)
        if self.root.is_symlink() or directory.is_symlink():  # 建目录与检查之间被换掉
            raise UnsafeDirectoryError("附件目录是符号链接")
        return directory

    def _inside(self, media_dir: str, name: str) -> Path | None:
        """`name` 在这个用户目录里对应的文件；解析后不直接位于这个目录里（经符号链接跑到别处等）时返回 `None`。"""
        directory = self._boundary(media_dir)
        if directory is None:
            return None
        try:
            user_dir = directory.resolve()
            path = (directory / name).resolve()
        except OSError, RuntimeError:  # 符号链接成环等
            return None
        if path.parent != user_dir:
            return None
        return path

    def create_temp(self, media_dir: str) -> tuple[int, str]:
        """在用户目录里独占新建一个私有的临时文件，返回（文件描述符，临时文件名）。临时文件名以 `.` 开头，只能经
        `commit()` 与 `discard_temp()` 处理。"""
        directory = self._writable_dir(media_dir)
        while True:
            name = f"{TEMP_PREFIX}{secrets.token_hex(16)}"
            try:
                fd = os.open(
                    directory / name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    FILE_MODE,
                )
            except FileExistsError:
                continue
            try:
                os.fchmod(fd, FILE_MODE)  # os.open 的权限会被 umask 削减
            except BaseException:
                os.close(fd)
                (directory / name).unlink(missing_ok=True)
                raise
            return fd, name

    def _temp(self, media_dir: str, temp: str) -> Path | None:
        if _TEMP_NAME.fullmatch(temp) is None:
            return None
        return self._inside(media_dir, temp)

    def temp_path(self, media_dir: str, temp: str) -> Path | None:
        """`create_temp()` 建的临时文件的路径（只用来读，如读音频的时长）；名字不对、不在这个用户的目录里，或目录是
        符号链接时返回 `None`。"""
        return self._temp(media_dir, temp)

    def commit(self, media_dir: str, temp: str, mime_type: str) -> str:
        """把临时文件改名成正式的附件，返回它的文件名（附件表里存的就是它）。"""
        source = self._temp(media_dir, temp)
        directory = self._boundary(media_dir)
        if source is None or directory is None:
            raise UnsafeDirectoryError("附件目录是符号链接")
        while True:
            name = f"{secrets.token_hex(16)}.{EXTENSIONS[mime_type]}"
            target = directory / name
            if not target.exists():
                source.rename(target)
                return name

    def discard_temp(self, media_dir: str, temp: str) -> None:
        """删掉 `create_temp()` 建的临时文件。"""
        path = self._temp(media_dir, temp)
        if path is not None:
            path.unlink(missing_ok=True)

    def save(self, media_dir: str, data: bytes, mime_type: str) -> str:
        """一次存下一个附件，返回文件名。"""
        fd, temp = self.create_temp(media_dir)
        try:
            with os.fdopen(fd, "wb") as file:
                file.write(data)
            return self.commit(media_dir, temp, mime_type)
        except BaseException:
            self.discard_temp(media_dir, temp)
            raise

    def locate(self, media_dir: str, name: str) -> Path | None:
        """附件表里存的文件名对应的文件。文件名不合法（`valid_filename()`）、用户目录名不合法、解析后不直接在这个用户
        的目录里，或目录本身是符号链接时返回 `None`。"""
        if not valid_filename(name):
            return None
        return self._inside(media_dir, name)

    def read(self, media_dir: str, name: str) -> bytes | None:
        """读出附件；不存在、名字不合法、不在这个用户的目录之内或读不了时返回 `None`。"""
        path = self.locate(media_dir, name)
        if path is None:
            return None
        # 不跟随符号链接、不阻塞地打开，确认是普通文件再读：恢复或迁移后路径可能变成命名管道之类，直接读会
        # 一直等下去，读文件的线程挡住多模态名额与关停。
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        except OSError:
            return None
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return None
            chunks: list[bytes] = []
            while chunk := os.read(fd, 1024 * 1024):
                chunks.append(chunk)
            return b"".join(chunks)
        except OSError:
            return None
        finally:
            os.close(fd)

    def delete(self, media_dir: str, name: str) -> None:
        path = self.locate(media_dir, name)
        if path is not None:
            path.unlink(missing_ok=True)

    def sweep(
        self, cutoff: float, keep: Collection[tuple[str, str]], owned: Collection[str]
    ) -> int:
        """在 `owned`（`users.media_dir` 里有的目录名）各目录里删掉修改时间早于 `cutoff`（Unix 秒）、又不在 `keep`
        （附件表仍引用的（目录名，文件名））里的文件，也就是孤儿文件，返回删了几个。根目录或用户目录是符号链接时
        跳过。不属于任何用户的目录由 `sweep_unowned()` 处理。"""
        removed = 0
        if self.root.is_symlink() or not self.root.is_dir():
            return 0
        for media_dir in owned:
            directory = self._boundary(media_dir)
            if directory is None or not directory.is_dir():
                continue
            try:
                entries = list(directory.iterdir())
            except OSError:
                continue
            for path in entries:
                if (media_dir, path.name) in keep:
                    continue
                try:
                    if path.is_symlink() or not path.is_file() or path.stat().st_mtime >= cutoff:
                        continue
                    path.unlink()
                    removed += 1
                except OSError:
                    continue
        return removed

    def sweep_unowned(self, owned: Collection[str], cutoff: float) -> int:
        """删掉无主的用户目录，返回删了几个：根目录下名字是 32 位十六进制、不在 `owned` 里、目录本身与里面所有东西的修改时间都早于 `cutoff`（Unix 秒，附件的保存期限）的目录。其它名字的目录、
        普通文件与符号链接不碰。`owned` 要包括所有用户的目录名。看不清（遍历出错、无权访问）的目录，以及它本身或里面任何一层是挂载点的目录，整个跳过，
        什么都不删；删不掉的只记日志。

        挂载点有两道判断：读得到 `/proc/self/mountinfo`（Linux）时，按其中的挂载点认出候选目录本身或里面的挂载点，
        包括同一文件系统里的绑定挂载（它的 `st_dev` 与根目录相同）；另外每一层都比较 `st_dev`，读不到 mountinfo 的系统
        上只有这一道。"""
        root = _lstat(self.root)
        if root is None or not stat.S_ISDIR(root.st_mode):
            return 0
        mounts = _mount_points()
        real_root = Path(os.path.realpath(self.root))
        removed = 0
        for directory in self.root.iterdir():
            name = directory.name
            if name in owned or not _MEDIA_DIR.fullmatch(name):
                continue
            try:
                found = os.lstat(directory)
                if not stat.S_ISDIR(found.st_mode):  # 符号链接与普通文件不碰
                    continue
                if found.st_dev != root.st_dev or _has_mount(real_root / name, mounts):
                    raise _MountPointError
                if _newest_mtime(directory, root.st_dev) >= cutoff:
                    continue
                shutil.rmtree(directory)
            except _MountPointError:
                logger.warning("无主的附件目录里有挂载点，跳过，不删")
                continue
            except OSError as exc:
                logger.warning("没能删掉无主的附件目录：%s", type(exc).__name__)
                continue
            removed += 1
        return removed

    def dir_taken(self, media_dir: str) -> bool:
        """附件根目录下这个名字是否已被占用（给新用户取目录名时用，见 `access.new_media_dir()`）：已经存在（含符号链接、
        普通文件），或无法确认不存在（无权访问等）时返回真；名字不合法也返回真。只看，不改动任何东西。

        先看附件根目录本身：不存在（全新安装，首次写入时由 `_writable_dir()` 建出）时照常看子目录；是符号链接（含悬空的）、
        不是目录或无权访问时一律返回真，因为这样的根目录下读写本来就会被拒绝，不能让新用户建在它下面。"""
        if not valid_media_dir(media_dir):
            return True
        try:
            root = os.lstat(self.root)
        except FileNotFoundError:
            return False
        except OSError:
            return True
        if not stat.S_ISDIR(root.st_mode):  # 符号链接或普通文件
            return True
        try:
            os.lstat(self.root / media_dir)
        except FileNotFoundError:
            return False
        except OSError:
            return True
        return True

    def remove_user(self, media_dir: str) -> None:
        """删掉这个用户的全部附件（留给以后做删除用户时用，现在没有调用方）。用户目录是符号链接时只删链接本身。

        Raises:
            ValueError: `media_dir` 不是合法的用户目录名。
        """
        directory = self.user_dir(media_dir)
        if directory.is_symlink():
            directory.unlink()
        else:
            shutil.rmtree(directory, ignore_errors=True)


def _lstat(path: Path) -> os.stat_result | None:
    """`path` 本身（不跟随符号链接）的状态；确实不存在时返回 `None`，无权访问等别的错误照常抛出（`os.path.lexists()`
    会把它们当成不存在）。"""
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None


MOUNTINFO = Path("/proc/self/mountinfo")
"""Linux 上本进程能看到的挂载点。别的系统上没有这个文件，清理无主目录时只靠比较 `st_dev`。"""

_MOUNT_ESCAPE = re.compile(r"\\([0-7]{3})")


def parse_mount_points(text: str) -> list[str]:
    """从 mountinfo 的内容里取出每个挂载点（第 5 列），还原其中的八进制转义（如 `\\040` 是空格）。格式不对的行跳过。"""
    points: list[str] = []
    for line in text.splitlines():
        fields = line.split(" ")
        if len(fields) < 5 or not fields[4].startswith("/"):
            continue
        points.append(_MOUNT_ESCAPE.sub(lambda match: chr(int(match[1], 8)), fields[4]))
    return points


def _mount_points() -> list[Path] | None:
    """本进程能看到的全部挂载点；读不到 mountinfo（不是 Linux，或读取出错）时返回 `None`。"""
    try:
        text = MOUNTINFO.read_text(encoding="utf-8", errors="surrogateescape")
    except OSError:
        return None
    return [Path(point) for point in parse_mount_points(text)]


def _has_mount(directory: Path, mounts: list[Path] | None) -> bool:
    """`directory`（真实路径）本身或里面有挂载点。"""
    return mounts is not None and any(m == directory or m.is_relative_to(directory) for m in mounts)


def _raise(exc: OSError) -> None:
    raise exc


class _MountPointError(OSError):
    """无主目录本身或里面某一层是挂载点。"""


def _newest_mtime(directory: Path, device: int) -> float:
    """目录本身与其中所有东西（不跟随符号链接）里最新的修改时间。遍历出错（如有读不了的子目录）时抛出，不在算漏的
    情况下给出结果；某一层的 `st_dev` 不是 `device`（挂载点）时抛 `_MountPointError`，不往里走。"""
    newest = os.lstat(directory).st_mtime
    for parent, dirnames, filenames in os.walk(directory, onerror=_raise, followlinks=False):
        for name in (*dirnames, *filenames):
            found = os.lstat(os.path.join(parent, name))
            if found.st_dev != device:
                raise _MountPointError
            newest = max(newest, found.st_mtime)
    return newest


class UnsafeDirectoryError(OSError):
    """用户目录名不合法，或附件根目录、用户目录是符号链接，拒绝写入。"""


def _private_dir(path: Path) -> None:
    path.mkdir(mode=DIR_MODE, parents=True, exist_ok=True)
    if not path.is_symlink() and path.stat().st_mode & 0o777 != DIR_MODE:
        path.chmod(DIR_MODE)


# ---- 下载 ----

HOST_NAME = re.compile(r"(?=.{1,253}\Z)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}")
"""合法的主机名（小写）：至少两段，每段 1–63 个字母、数字或连字符（不以连字符开头或结尾），最后一段是 2–63 个
字母，总长不超过 253。IP 字面量（最后一段是数字，或含冒号）与以点结尾的名字都不匹配。"""


def in_hosts(host: str, hosts: Sequence[str]) -> bool:
    """主机名是白名单 `hosts`（小写的域名后缀）里的某一项，或它的子域名。按整段比较：后缀 `gov` 匹配
    `nasa.gov`，不匹配 `data.gov.au`、`notgov`。调用方先把主机名转成小写。"""
    return any(host == suffix or host.endswith(f".{suffix}") for suffix in hosts)


def known_host(host: str, hosts: Sequence[str]) -> bool:
    """主机名（不分大小写）是合法的域名，并且属于白名单 `hosts`。"""
    host = host.lower()
    return bool(HOST_NAME.fullmatch(host)) and in_hosts(host, hosts)


class DownloadError(Exception):
    """下载失败。文案只有异常类型、HTTP 状态码或原因的分类这类不含地址的信息。"""


class DownloadTooLargeError(DownloadError):
    """超过大小上限，已停止下载。"""


class HostRefusedError(DownloadError):
    """因为主机拒绝下载（不在白名单里、是 IP 地址、不是合法的域名），包括重定向的某一跳。

    Attributes:
        key: 提醒管理员时用的键：合法域名就是主机名，否则是类别。
        shown: 提醒里可以写出来的东西：主机名（只有主机名，不含端口、路径与查询串），或类别。
        is_host: `shown` 是主机名（而不是类别）。
    """

    def __init__(self, reason: str, *, key: str, shown: str, is_host: bool) -> None:
        super().__init__(reason)
        self.key = key
        self.shown = shown
        self.is_host = is_host


type HostRefusedHook = Callable[[str, HostRefusedError], None]
"""下载因为主机被拒时调用：（用户的称呼，异常）。同步执行，不能抛出（抛出也只记日志）。"""


class Downloader(Protocol):
    """下载一个附件。"""

    def fetch(self, url: str, *, max_bytes: int) -> AsyncGenerator[bytes]:
        """按块交出 `url` 的内容（异步生成器，用完或中途放弃时要 `aclose()`）。

        响应声明的长度已超过 `max_bytes` 时可以直接抛 `DownloadTooLargeError`；边读边数由调用方负责。失败抛
        `DownloadError`。总时限由调用方控制。
        """
        ...

    async def aclose(self) -> None:
        """关停时调用：等下载器自己还在做的收尾（如被取消的下载留下的响应关闭）。"""
        ...


def _acquired(
    item: IncomingAttachment,
    position: int,
    status: AttachmentStatus,
    *,
    kind: AttachmentKind | None = None,
    mime_type: str | None = None,
    size: int | None = None,
    path: str | None = None,
    duration_ms: int | None = None,
) -> Acquired:
    kind = item.kind if kind is None else kind
    size = item.size if size is None and path is None else size
    text = text_version(
        kind=kind,
        status=status,
        quoted=item.quoted,
        mime_type=mime_type,
        size=size,
        filename=item.filename,
        asr_text=item.asr_text,
        duration_ms=duration_ms,
    )
    return Acquired(
        position=position,
        kind=kind,
        quoted=item.quoted,
        status=status,
        mime_type=mime_type,
        size=size,
        path=path,
        filename=item.filename,
        text=text,
        duration_ms=duration_ms,
    )


def skipped(attachments: Sequence[IncomingAttachment]) -> list[Acquired]:
    """不下载时的结果：能处理的种类记成 `skipped`，其余 `unsupported`。"""
    return [
        _acquired(
            item,
            position,
            AttachmentStatus.SKIPPED
            if item.kind in SUPPORTED_KINDS
            else AttachmentStatus.UNSUPPORTED,
        )
        for position, item in enumerate(attachments)
    ]


def placeholders(attachments: Sequence[IncomingAttachment]) -> list[Acquired]:
    """下载之前先写进流水的占位：能处理的种类记成 `failed`（没有下载完就关停或出错时，它就停在这个状态，
    按下载失败处理），其余 `unsupported`。下载完再按结果改写（`journal.update_attachment()`）。"""
    return [
        _acquired(
            item,
            position,
            AttachmentStatus.FAILED
            if item.kind in SUPPORTED_KINDS
            else AttachmentStatus.UNSUPPORTED,
        )
        for position, item in enumerate(attachments)
    ]


_VISUAL = frozenset((AttachmentKind.IMAGE, AttachmentKind.FILE))


class _Spool:
    """一个下载的落盘：临时文件的描述符与路径，以及已经改名、还没交给调用方的正式路径。

    所有文件操作（建临时文件、写一块、关闭、改名、删除）都直接在事件循环里同步做，不进线程：它们都是本地磁盘
    上的小操作（每次最多写 `WRITE_BUFFER_BYTES`），耗时以微秒到毫秒计；而只要进了线程，取消就可能发生在操作
    正在运行或还在线程池里排队的时候，描述符被提前关掉、被别的下载复用，或者操作根本没执行、收尾无人负责。
    同步做之后取消只会发生在网络读取的 `await` 上，每一步要么完整做完、要么没开始，`dispose()` 在 `finally`
    里同步执行，描述符一定关闭且只关一次。
    """

    def __init__(self, store: MediaStore, media_dir: str) -> None:
        self._store = store
        self._media_dir = media_dir
        self._fd: int | None = None
        self._temp: str | None = None
        self._final: str | None = None

    def create(self) -> None:
        self._fd, self._temp = self._store.create_temp(self._media_dir)

    def write(self, data: bytes) -> None:
        assert self._fd is not None, "要先 create()"
        _write_all(self._fd, data)

    def close(self) -> None:
        if self._fd is not None:
            fd, self._fd = self._fd, None
            _close_fd(fd)

    def temp_path(self) -> Path | None:
        """临时文件的路径，只给读音频时长用（`Fetcher._duration()`）；要在 `close()` 之后、`commit()` 之前取。"""
        assert self._temp is not None, "要先 create()"
        return self._store.temp_path(self._media_dir, self._temp)

    def commit(self, mime_type: str) -> str:
        """改名成正式的附件，把它交给调用方（之后不再由这里清理）。"""
        assert self._temp is not None, "要先 create()"
        self._final = self._store.commit(self._media_dir, self._temp, mime_type)
        self._temp = None
        final, self._final = self._final, None
        return final

    def dispose(self) -> None:
        """关闭描述符，删掉还没交出去的文件。关不掉、删不掉都只记日志（不记路径），关闭失败也照样去删。"""
        try:
            self.close()
        except OSError as exc:
            logger.warning("关闭附件的临时文件失败：%s", type(exc).__name__)
        for name, remove in (
            (self._temp, self._store.discard_temp),
            (self._final, self._store.delete),
        ):
            if name is None:
                continue
            try:
                remove(self._media_dir, name)
            except OSError as exc:
                logger.warning("清理附件的临时文件失败：%s", type(exc).__name__)
        self._temp = self._final = None


_close_fd = os.close  # 测试替换它来数关闭的次数
_read_duration = audio_duration  # 测试替换它来控制读时长要多久


class Fetcher:
    """把一轮里的附件下载、识别、存到本地。同一个实例服务所有用户，每个进程只建一个：下载的并发上限
    （`DOWNLOAD_CONCURRENCY`）由它持有，所有用户共用。关停时用 `aclose()` 等还在退出的下载与下载器的收尾。
    """

    def __init__(
        self,
        store: MediaStore,
        downloader: Downloader,
        settings: AttachmentSettings,
        *,
        on_host_refused: HostRefusedHook | None = None,
    ) -> None:
        """`on_host_refused` 在下载因为主机被拒时调用（接线层用它提醒管理员），它出错不影响下载的结果。"""
        self.store = store
        self._downloader = downloader
        self._settings = settings
        self._on_host_refused = on_host_refused
        self._slots = asyncio.Semaphore(DOWNLOAD_CONCURRENCY)
        self._active: set[asyncio.Task[Acquired]] = set()
        self.busy = 0  # 正占着下载槽位的下载数

    async def acquire(
        self,
        media_dir: str,
        attachments: Sequence[IncomingAttachment],
        *,
        wanted: frozenset[AttachmentKind],
        label: str,
        allowed: Callable[[], Awaitable[bool]] | None = None,
        audio_files: bool = False,
    ) -> list[Acquired]:
        """处理一条消息的附件，存进用户目录 `media_dir`，按原来的顺序返回。`wanted` 是用得上原件的种类，其余不下载；`label` 是记日志
        用的用户称呼。单个附件的预期内的失败只体现在它自己的结果里。

        `audio_files` 是有没有谁用得上以文件发来的音频（MP3、M4A 等，不是 QQ 语音）：用不上时这类文件不保存，记成
        不支持；用得上时声明为图片或文件的附件也都下载，识别出是音频后读时长，超过 `max_audio_seconds` 的记
        `too_long`、读不出的记不支持，都不保存。

        `allowed` 是授权的复查（接线层用 `access.chat_allowed()` 实现）：每个附件拿到下载槽位之后、发请求之前
        调用一次。槽位占满时附件要排队，排队期间用户可能被停用、服务可能被暂停；不可用时这一件按「没有下载」
        （`skipped`）处理。

        某个附件抛出意外的异常、或这里被取消时，取消其余附件、等它们真正退出（取走它们的异常），删掉已经
        存下、还没交出去的文件，再把异常抛出去。
        """
        tasks = [
            asyncio.create_task(
                self._one(media_dir, index, item, wanted, label, allowed, audio_files=audio_files)
            )
            for index, item in enumerate(attachments)
        ]
        for task in tasks:
            self._active.add(task)
            task.add_done_callback(self._active.discard)
            task.add_done_callback(_retrieve_exception)
        if not tasks:
            return []
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        except BaseException:
            await self._abandon(media_dir, tasks)
            raise
        failure = next(
            (t.exception() for t in tasks if t.done() and t.exception() is not None), None
        )
        if failure is not None:
            await self._abandon(media_dir, tasks)
            raise failure
        return [task.result() for task in tasks]

    async def _abandon(self, media_dir: str, tasks: Sequence[asyncio.Task[Acquired]]) -> None:
        for task in tasks:
            task.cancel()
        # 子任务的收尾都是同步的，取消后立刻退出。这里再被取消时不再等，`aclose()` 会等 `_active`。
        await asyncio.wait(tasks)
        for task in tasks:
            if not task.cancelled() and task.exception() is None:
                self.discard(media_dir, [task.result()])

    def discard(self, media_dir: str, acquired: Sequence[Acquired]) -> None:
        """删掉已经存下、却没能写进流水的文件。删不掉只记日志。"""
        for item in acquired:
            if item.path is not None:
                try:
                    self.store.delete(media_dir, item.path)
                except OSError as exc:
                    logger.warning("没能删掉没写进流水的附件文件：%s", type(exc).__name__)

    def stop(self) -> None:
        """发出停止请求（同步，立即生效）：取消所有还在进行的下载。"""
        for task in self._active:
            task.cancel()

    async def aclose(self) -> None:
        """关停时调用：`stop()`，等还在退出的下载，再等下载器自己的收尾。"""
        self.stop()
        if self._active:
            await asyncio.wait(set(self._active))
        await self._downloader.aclose()

    async def _one(
        self,
        media_dir: str,
        position: int,
        item: IncomingAttachment,
        wanted: frozenset[AttachmentKind],
        label: str,
        allowed: Callable[[], Awaitable[bool]] | None = None,
        *,
        audio_files: bool = False,
    ) -> Acquired:
        def result(
            status: AttachmentStatus,
            *,
            kind: AttachmentKind | None = None,
            mime_type: str | None = None,
            size: int | None = None,
            path: str | None = None,
            duration_ms: int | None = None,
        ) -> Acquired:
            return _acquired(
                item,
                position,
                status,
                kind=kind,
                mime_type=mime_type,
                size=size,
                path=path,
                duration_ms=duration_ms,
            )

        if item.kind not in SUPPORTED_KINDS:
            return result(AttachmentStatus.UNSUPPORTED)
        url = item.wav_url if item.kind is AttachmentKind.VOICE else item.url
        # 图片与文件的声明都不可信（PNG 可能以文件发来，PDF 可能标成图片），预筛用同一条规则：只要有谁
        # 用得上图片或文件的原件，或用得上音频文件，两种声明都下载，下载后再按文件头定种类。
        want = (
            bool(wanted & _VISUAL) or audio_files if item.kind in _VISUAL else item.kind in wanted
        )
        if not want or not url:
            return result(AttachmentStatus.SKIPPED)
        max_bytes = self._settings.max_bytes
        # 语音的大小是 AMR 原件的，转出的 WAV 要大得多，不按它预先判断。
        if (
            item.kind is not AttachmentKind.VOICE
            and item.size is not None
            and item.size > max_bytes
        ):
            return result(AttachmentStatus.TOO_LARGE)
        if not url.lower().startswith(("https://", "http://")):
            logger.warning("用户 %s 的附件地址不是 http(s)，不下载", label)
            return result(AttachmentStatus.FAILED)
        spool = _Spool(self.store, media_dir)
        await self._slots.acquire()
        self.busy += 1
        try:
            if allowed is not None and not await allowed():
                logger.info("用户 %s 在附件排队期间已不能使用对话，不再下载", label)
                return result(AttachmentStatus.SKIPPED)
            spool.create()
            head, size = await self._download(url, spool, max_bytes)
            spool.close()
            mime_type = detect_format(head, extension=item.extension)
            kind = None if mime_type is None else effective_kind(item.kind, mime_type)
            if mime_type is None or kind is None:
                return result(AttachmentStatus.UNSUPPORTED, size=size)
            duration_ms: int | None = None
            if (
                kind is not AttachmentKind.VOICE
                and not (wanted & _VISUAL)
                and not (kind is AttachmentKind.FILE and mime_type in AUDIO_TYPES)
            ):
                # 只为探测音频才下载的（没人用得上图片与文件的原件），实际不是音频：不保存，按「用不上」记。
                return result(AttachmentStatus.SKIPPED)
            if kind is AttachmentKind.FILE and mime_type in AUDIO_TYPES:
                # 不保存的音频文件也带上格式与大小（超过上限的还有时长），之后按它们给用户说明。
                if not audio_files:
                    return result(
                        AttachmentStatus.UNSUPPORTED, kind=kind, mime_type=mime_type, size=size
                    )
                # 要在改名成正式文件之前读：读不出、太长的都不保存。先用没舍入的秒数和上限比较，
                # 毫秒整数只用于记录；换算后为 0 的也当作读不出。
                seconds = await self._duration(spool, mime_type)
                duration_ms = None if seconds is None else round(seconds * 1000)
                if seconds is None or not duration_ms:
                    logger.info("用户 %s 的音频文件读不出时长，没有保存", label)
                    return result(
                        AttachmentStatus.UNSUPPORTED, kind=kind, mime_type=mime_type, size=size
                    )
                if seconds > self._settings.max_audio_seconds:
                    logger.info(
                        "用户 %s 的音频文件超过 %d 秒，没有保存",
                        label,
                        self._settings.max_audio_seconds,
                    )
                    return result(
                        AttachmentStatus.TOO_LONG,
                        kind=kind,
                        mime_type=mime_type,
                        size=size,
                        duration_ms=duration_ms,
                    )
            path = spool.commit(mime_type)
            return result(
                AttachmentStatus.STORED,
                kind=kind,
                mime_type=mime_type,
                size=size,
                path=path,
                duration_ms=duration_ms,
            )
        except DownloadTooLargeError:
            logger.info("用户 %s 的附件超过 %d MB，没有下载完", label, self._settings.max_size_mb)
            return result(AttachmentStatus.TOO_LARGE)
        except TimeoutError:
            logger.warning("用户 %s 的附件下载超时", label)
            return result(AttachmentStatus.FAILED)
        except HostRefusedError as exc:
            logger.warning("用户 %s 的附件下载失败：%s", label, exc)
            self._report_host(label, exc)
            return result(AttachmentStatus.FAILED)
        except DownloadError as exc:
            logger.warning("用户 %s 的附件下载失败：%s", label, exc)
            return result(AttachmentStatus.FAILED)
        except OSError as exc:
            logger.warning("用户 %s 的附件没能存到本地：%s", label, type(exc).__name__)
            return result(AttachmentStatus.FAILED)
        finally:
            try:
                spool.dispose()  # 同步执行，取消也打断不了
            finally:
                self.busy -= 1  # 无论收尾出了什么错，槽位都要还
                self._slots.release()

    async def _duration(self, spool: _Spool, mime_type: str) -> float | None:
        """在线程里读临时文件的音频时长（秒），最多等 `DURATION_TIMEOUT_SECONDS`；读不出或超时返回 `None`。

        这是「文件操作不进线程」（见 `_Spool`）的例外：tinytag 解析构造过的文件可能要几百毫秒到数秒，同步做会卡住
        所有用户的事件循环。被取消或超时时不等线程（不 `shield`，`finally` 里也不等它），协程照常走 `_one()` 的
        `finally`：丢掉临时文件、归还槽位，线程自己跑完、结果丢弃。这样是安全的：

        - 线程用的描述符是它自己只读打开、自己关闭的（`audio_duration()`），不碰临时文件的写描述符；调用这里之前
          `_Spool.close()` 已经关掉了写描述符，线程与落盘不共用任何描述符。
        - 临时文件名是随机的（`create_temp()` 用 `O_EXCL` 新建），不会被别的下载复用；线程晚一步打开时只会打不开，
          或读到它自己那一份。
        - POSIX 上删掉一个还开着的文件没有问题，线程读完关闭后空间才释放。
        - 槽位在协程的 `finally` 里归还，与线程无关；线程池里排队的任务被撤掉也不会让槽位不归还。

        代价：线程停不下来，超时或被取消后它仍可能占着一个执行器线程与 CPU 直到解析结束，这里不去解决。关停时
        `asyncio.run()` 收尾会等默认执行器里的线程跑完，所以关停最多被它拖到解析结束。
        """
        path = spool.temp_path()
        if path is None:
            return None
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(_read_duration, path, mime_type), DURATION_TIMEOUT_SECONDS
            )
        except TimeoutError:
            logger.warning("读音频文件的时长超时，按读不出处理")
            return None

    def _report_host(self, label: str, exc: HostRefusedError) -> None:
        if self._on_host_refused is None:
            return
        try:
            self._on_host_refused(label, exc)
        except Exception as exc2:  # noqa: BLE001  提醒出错不能影响下载的结果；只记类型
            logger.warning("提醒管理员时出错：%s", type(exc2).__name__)

    async def _download(self, url: str, spool: _Spool, max_bytes: int) -> tuple[bytes, int]:
        """把内容写进临时文件，返回（文件头，总字节数）。超过上限抛 `DownloadTooLargeError`。"""
        head = bytearray()
        buffer = bytearray()
        size = 0
        async with (
            asyncio.timeout(self._settings.download_timeout_seconds),
            aclosing(self._downloader.fetch(url, max_bytes=max_bytes)) as chunks,
        ):
            async for chunk in chunks:
                size += len(chunk)
                if size > max_bytes:
                    raise DownloadTooLargeError("超过大小上限")
                if len(head) < HEAD_BYTES:
                    head += chunk[: HEAD_BYTES - len(head)]
                buffer += chunk
                if len(buffer) >= WRITE_BUFFER_BYTES:
                    await _write_in_slices(spool, bytes(buffer))
                    buffer.clear()
            if buffer:
                await _write_in_slices(spool, bytes(buffer))
        return bytes(head), size


async def _write_in_slices(spool: _Spool, data: bytes) -> None:
    """按不超过 `WRITE_BUFFER_BYTES` 的片同步写盘，片与片之间让出一次事件循环：解压后的单块可能有几 MiB，
    一次写完会占住事件循环太久。"""
    for start in range(0, len(data), WRITE_BUFFER_BYTES):
        if start:
            await asyncio.sleep(0)
        spool.write(data[start : start + WRITE_BUFFER_BYTES])


def _retrieve_exception(task: asyncio.Task[Acquired]) -> None:
    if not task.cancelled():
        task.exception()


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


# ---- 清理 ----


async def purge_expired(db: Database, store: MediaStore, *, cutoff: int, now: int) -> int:
    """删掉 `cutoff`（Unix 秒）之前存下的附件文件，附件表里改成 `expired`；再按用户目录清掉孤儿文件：附件表
    没有引用、修改时间早于 `now - ORPHAN_GRACE_SECONDS` 的；最后删掉不属于任何用户、最新的修改时间也早于 `cutoff`
    的目录（`MediaStore.sweep_unowned()`）。返回删掉的文件数（不含无主目录里的）。"""
    from . import journal  # 避免循环导入：journal 要用这里的类型

    expired = await db.transaction(journal.expire_attachments, cutoff)
    for media_dir, name in expired:
        await asyncio.to_thread(store.delete, media_dir, name)
    # 先取引用与用户目录、再看修改时间：之后才落盘、入库的文件修改时间是新的，不会被当成孤儿；之后才建的用户，
    # 目录也是新的，不会被当成无主目录。
    referenced, owned = await db.transaction(_references)
    orphans = await asyncio.to_thread(store.sweep, now - ORPHAN_GRACE_SECONDS, referenced, owned)
    unowned = await asyncio.to_thread(store.sweep_unowned, owned, cutoff)
    if unowned:
        logger.info("删掉了 %d 个不属于任何用户的附件目录", unowned)
    return len(expired) + orphans


def _references(conn: sqlite3.Connection) -> tuple[set[tuple[str, str]], set[str]]:
    """（附件表引用的文件，所有用户的目录名）。"""
    from . import access, journal

    return journal.referenced_paths(conn), access.media_dirs(conn)


async def run_cleanup(
    db: Database,
    store: MediaStore,
    settings: AttachmentSettings,
    *,
    clock: Callable[[], float] = time.time,
    interval: float = CLEANUP_INTERVAL_SECONDS,
    also: Sequence[Callable[[int], Awaitable[None]]] = (),
) -> None:
    """启动时清理一次，之后每隔 `interval` 秒一次，直到被取消。出错只记日志。

    `also` 是并进来的其它清理（如过期的提醒数据，`reminders.reminder_cleanup()`），每次在附件之后依次调用，参数是
    当前时刻；各自出错只记日志，不影响别的。"""
    while True:
        now = int(clock())
        cutoff = now - settings.retention_days * 24 * 3600
        try:
            removed = await purge_expired(db, store, cutoff=cutoff, now=now)
        except Exception as exc:  # noqa: BLE001  清理失败不能让机器人停下，下次再试
            logger.warning("清理过期附件失败：%s", type(exc).__name__)
        else:
            if removed:
                logger.info("清理了 %d 个过期的附件文件", removed)
        for step in also:
            try:
                await step(now)
            except Exception as exc:  # noqa: BLE001  同上
                logger.warning("定期清理出错：%s", type(exc).__name__)
        await asyncio.sleep(interval)

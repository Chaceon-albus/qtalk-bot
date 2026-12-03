"""回答的流式消息接近长度上限时主动分条：在合适的位置结束这一条，对同一条用户消息另开一条接着写。

平台按 Markdown 原文的 UTF-8 字节数，把超过约 15000 字节的流式消息硬切成几条气泡，切口不看 Markdown 结构：切进
代码块、表格、列表项时，后一条显示错乱；平台不给任何信号（pyqbot `docs/errata.md`「流式消息：超过约 15000 字节
被拆成几条气泡，多出的每条占一个 `msg_seq`」）。所以由这里在接近上限时选切点。

规则（字节数按这一条实际交给通道的文字计，含为分条补上的围栏行）：

- 这一条过了 `SPLIT_SOFT_BYTES` 之后开始的行，只在整行到齐后才交出（不完整的行先攒着），这样随时都能在行边界
  上切。之前开始的行照常边到边交出，整行都留在这一条里。
- 过了软上限之后遇到合适的边界就切：不在围栏代码块里、上一行是空行（段落之间；空行结束表格，列表项之间也可以
  切）而这一行不是空行；或者这一行是表格行（行首可以有空格，然后是 `|`）而上一行不是空行也不是表格行（表格开始
  之前）。空行本身总是留在上一条的末尾，新的一条开头不带空行。
- 再交出下一整行就会超过 `SPLIT_HARD_BYTES`、又一直没等到合适的边界时，就在当前的行边界切。在围栏代码块里切时，
  这一条末尾补上闭合围栏那一行，下一条开头先写同样的开头行（含列表标记与信息串），代码在新的一条里接着显示
  成代码。表格开始之前已经是合适的边界，所以到了这里还在表格里，说明表格是在软上限之前开始的，只能切在表格行
  之间。
- 一行本身就超过硬上限时不切，交给平台去拆，记一条日志。
- 全部输入完（`finish()`）时剩下的最后一行不按软上限切（例如接在后面的固定说明），只按硬上限。

围栏的识别复用 `MarkdownGuard` 的规则（只用它的状态，不用它的输出）。输出的文字（不含补上的围栏行）拼起来与
输入完全相同，调用方据此把回答的原文与显示用的围栏分开。无论怎样切分输入，得到的分条结果都相同。

不依赖 asyncio，不发任何东西：执行由 `conversation._Outbox` 负责。
"""

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum

from .markdown_guard import MarkdownGuard

logger = logging.getLogger(__name__)

SPLIT_SOFT_BYTES = 12000
"""一条流式消息过了这么多字节（UTF-8）之后，只交出整行，遇到合适的边界就结束这一条。平台在约 15000 字节处硬切，
实测有一次表格横跨边界时 14387 字节就拆了，所以从这里开始找切点。在它之前开始的行整行留在这一条里、边到边交出，
所以它与平台的上限之间要留够一整段的余量：12000 到 15000 之间的 3000 字节约是 1000 个中文字，一段很少更长。"""

SPLIT_HARD_BYTES = 14000
"""一条流式消息不超过这么多字节：再交出下一整行就会超过时，没等到合适的边界也在当前的行边界切。比 14387 留了些
余量。在软上限之前开始的行整行留在这一条里，太长的行仍可能越过它。"""

_TABLE_ROW = re.compile(r"[ \t]*\|")


@dataclass(frozen=True, slots=True)
class Cut:
    """在这里结束当前这条流式消息：先在末尾补上 `close`（闭合围栏那一行，不含换行；不在代码块里时为空），
    结束它，下一条以 `reopen`（同样的开头行加换行；不在代码块里时为空）开头。"""

    close: str = ""
    reopen: str = ""


type Piece = str | Cut


class _Kind(Enum):
    BLANK = "blank"  # 代码块外的空行
    TABLE = "table"  # 代码块外的表格行
    CODE = "code"  # 代码块里的行（含结束行）
    OTHER = "other"


class StreamSplitter:
    """一条回答用一个实例。`feed()` 喂进要发的文字，吐出要发的文字与切点（`Cut`）。"""

    def __init__(
        self, *, soft: int = SPLIT_SOFT_BYTES, hard: int = SPLIT_HARD_BYTES, label: str = ""
    ) -> None:
        self._soft = soft
        self._hard = hard
        self._label = label  # 只用于日志
        self._fences = MarkdownGuard()  # 只用它判断围栏的状态，输出丢掉
        self._size = 0  # 当前这一条已经交出的字节数
        self._line = ""  # 当前这一行已经收到的部分
        self._sent = 0  # 当前这一行里已经交出的字符数
        self._streaming = False  # 当前这一行在软上限之前开始，边到边交出
        self._in_fence = False  # 当前这一行开始时是否在围栏代码块里
        self._previous = _Kind.OTHER
        self._enabled = True
        self.cuts = 0  # 切过几次

    @property
    def held(self) -> str:
        """收到了、还没交出的文字。"""
        return self._line[self._sent :]

    def feed(self, text: str) -> list[Piece]:
        if not self._enabled:
            return [text] if text else []
        out: list[Piece] = []
        while text:
            newline = text.find("\n")
            piece, text = (text, "") if newline < 0 else (text[: newline + 1], text[newline + 1 :])
            self._receive(piece, out)
            if newline >= 0:
                self._complete(out, final=False)
        return out

    def finish(self) -> list[Piece]:
        """全部输入完：交出剩下的最后一行（不按软上限切）。"""
        out: list[Piece] = []
        if self._enabled and self._line:
            self._complete(out, final=True)
        return out

    def stop(self) -> str:
        """不再分条（例如被动回复的次数不够）：返回还攒着的文字，之后 `feed()` 原样交出。"""
        held = self.held if self._enabled else ""
        self._enabled = False
        self._line = ""
        self._sent = 0
        return held

    def _receive(self, piece: str, out: list[Piece]) -> None:
        """收下一行的一部分；软上限之前开始的行，到软上限为止边到边交出。"""
        if not self._line:
            self._streaming = self._size <= self._soft
            self._in_fence = self._fences.fence_opening is not None
        self._line += piece
        if self._streaming and self._size <= self._soft:
            self._emit(self._line[self._sent :], out)

    def _complete(self, out: list[Piece], *, final: bool) -> None:
        """一行到齐（或者全部输入完）：决定它放在哪一条。"""
        line = self._line
        kind = self._kind(line)
        if not self._streaming:
            if kind is not _Kind.BLANK and (not final and self._good_boundary(kind, line)):
                self._cut(out)
            else:
                # 空行也要看硬上限（评审修正）：一串只有空白的行同样会把这一条推过平台的上限。
                self._check_hard(line, out)
        self._emit(line[self._sent :], out)
        self._previous = kind
        self._line = ""
        self._sent = 0

    def _check_hard(self, line: str, out: list[Piece]) -> None:
        size = len(line.encode())
        if size > self._hard:
            logger.warning(
                "回答里一行就有 %d 字节，超过分条的上限，交给平台去拆（用户 %s）", size, self._label
            )
            return
        close = self._fences.closing_fence() if self._in_fence else ""
        if self._size + size + len(close.encode()) > self._hard:
            self._cut(out)

    def _good_boundary(self, kind: _Kind, line: str) -> bool:
        if self._in_fence:
            return False
        if self._previous is _Kind.BLANK:
            # 空行之后缩进的行仍属于上面的列表项（如子列表、续段），切开的话新的一条以空格开头，在独立的消息里会
            # 变成缩进代码块（评审修正）。
            return line[:1] not in (" ", "\t")
        return kind is _Kind.TABLE and self._previous is not _Kind.TABLE

    def _kind(self, line: str) -> _Kind:
        if self._in_fence:
            return _Kind.CODE
        if not line.strip(" \t\r\n"):
            return _Kind.BLANK
        if _TABLE_ROW.match(line):
            return _Kind.TABLE
        return _Kind.OTHER

    def _cut(self, out: list[Piece]) -> None:
        opening = self._fences.fence_opening if self._in_fence else None
        cut = Cut() if opening is None else Cut(self._fences.closing_fence(), opening + "\n")
        out.append(cut)
        self._size = len(cut.reopen.encode())
        self.cuts += 1

    def _emit(self, text: str, out: list[Piece]) -> None:
        if not text:
            return
        self._sent += len(text)
        self._size += len(text.encode())
        self._fences.feed(text)
        if out and isinstance(out[-1], str):
            out[-1] += text
        else:
            out.append(text)


def split_message(
    text: str,
    *,
    soft: int = SPLIT_SOFT_BYTES,
    hard: int = SPLIT_HARD_BYTES,
    label: str = "",
) -> list[str]:
    """一条写好的完整消息（不是流式的，如定时任务的结果）切成几条，每条不超过 `hard` 字节。

    先按流式的同样规则（`StreamSplitter`）在段落、行边界切：每个切点处给前一条补上闭合围栏（`Cut.close`），后一条
    以 `Cut.reopen` 开头。全文事先就有，所以再加一道流式做不到的保护（`_fit()`）：仍超过 `hard` 的那一条（软上限之前
    开始的长行整行留在上一条里，或单独一行就超过上限），先在行边界、再在字符边界（按 UTF-8 字节数，不切坏多字节
    字符）切开。在围栏代码块里切时同样补上闭合围栏、下一条重开；切在一行中间时，这一行在下一条里从新的一行接着
    显示（代码里会多出一个换行，做不到更好）。不用切时就是原样的一条；空串得到空列表。`label` 只用于日志。

    条数不设上限；要限制条数（与工作量）时用 `split_limited()`。"""
    return list(_parts(text, soft, hard, label))


@dataclass(frozen=True, slots=True)
class Limited:
    """`split_limited()` 的结果：至多 `max_parts` 条，`truncated` 表示后面还有没切出来的内容。"""

    parts: list[str]
    truncated: bool


def split_limited(
    text: str,
    *,
    max_parts: int,
    soft: int = SPLIT_SOFT_BYTES,
    hard: int = SPLIT_HARD_BYTES,
    label: str = "",
) -> Limited:
    """同 `split_message()`，但至多切出 `max_parts` 条，到了就停下，后面的不再处理。

    工作量有上界、与输入多长无关：每条至多 `hard` 字节、至少吃掉一个字符，`max_parts` 条装得下的原文不超过
    `max_parts × hard` 个字符，所以先只取这么多字符（多出来的一定装不下，`truncated` 为真），再一条条地切，切满
    `max_parts` 条、确认后面还有就停（不会因为长围栏之类的输入切出成百上千条）。"""
    limit = max_parts * hard
    truncated = len(text) > limit
    parts: list[str] = []
    for part in _parts(text[:limit], soft, hard, label):
        if len(parts) == max_parts:
            truncated = True
            break
        parts.append(part)
    return Limited(parts, truncated)


def _parts(text: str, soft: int, hard: int, label: str) -> Iterator[str]:
    """`split_message()` 的各条，一条条地交出（调用方随时可以停下）。按行喂给 `StreamSplitter`（输入怎样切分，
    分条结果都一样）；行只按 `\n` 分，与 `StreamSplitter`、`MarkdownGuard` 一致（`_lines()`）。"""
    splitter = StreamSplitter(soft=soft, hard=hard, label=label)
    current = ""
    for line in (*_lines(text), None):
        pieces = splitter.finish() if line is None else splitter.feed(line)
        for piece in pieces:
            if isinstance(piece, Cut):
                yield from _fit(current + piece.close, hard)
                current = piece.reopen
            else:
                current += piece
    if current:
        yield from _fit(current, hard)


def _lines(text: str) -> Iterator[str]:
    """按 `\n` 分的各行（含行尾的 `\n`，最后一行可能没有）。不用 `str.splitlines()`：它还把单独的 `\r`、`\x0b`、
    `\x1c`、` ` 等当作行尾，切出的「一行」在 `StreamSplitter`、`MarkdownGuard` 看来没写完，会被当作可能的
    围栏开头反复判断。"""
    start = 0
    while start < len(text):
        end = text.find("\n", start)
        end = len(text) if end < 0 else end + 1
        yield text[start:end]
        start = end


def _size(text: str) -> int:
    return len(text.encode())


def _fit(part: str, hard: int) -> Iterator[str]:
    """把超过 `hard` 字节的一条再切开（见 `split_message()`），一片片地交出。`part` 自成一体：它要么不在代码块里
    开头，要么以重开的围栏开头，所以从头喂一个 `MarkdownGuard` 就知道每一行开头时在不在代码块里。

    一定会结束、每片都不超过 `hard`：按字符切的每一步至少吃掉一个字符；补上闭合、重开的围栏之后连一个字符的正文都
    放不下时（围栏本身太长），这一行不再补围栏，只按字节切；最后再兜一道，仍超过上限的片按字节切开（`_cut_bytes()`）。"""
    if _size(part) <= hard:
        yield part
        return
    fences = MarkdownGuard()  # 只用它判断围栏的状态，输出丢掉
    current = fresh = ""  # `fresh`：这一片开头补上的重开围栏，`current` 等于它时这一片还没有正文
    for line in _lines(part):
        opening = fences.fence_opening  # 这一行开头时所在的代码块
        close = fences.closing_fence() if opening is not None else ""  # 行首，不带换行
        reopen = "" if opening is None else opening + "\n"
        mid_close = "" if opening is None else "\n" + close  # 切在行中间时，闭合围栏前先换行
        fences.feed(line)
        if not line.endswith("\n"):
            fences.finish()  # 最后一行没有换行：收尾，guard 才会判断它是不是闭合行（之后不再有行）
        # 这一行就是原有的闭合行：放进这一片就闭合了，不用再为它另留一个闭合围栏。
        reserve = "" if opening is not None and fences.fence_opening is None else close
        if _size(reopen) + _size(mid_close) + _size(line[:1]) > hard:
            close = reopen = mid_close = reserve = ""
        if current != fresh and _size(current + line) + _size(reserve) > hard:
            yield from _cut_bytes(current + close, hard)  # 在行边界切：`current` 以换行结尾
            current = fresh = reopen
        rest = line
        # 单独一行（加上重开的围栏）仍放不下：在字符边界切。这时 `current` 只有重开的围栏。
        while rest and _size(current + rest) + _size(reserve) > hard:
            head = _prefix_within(rest, hard - _size(current) - _size(mid_close))
            yield from _cut_bytes(current + head + mid_close, hard)
            current = fresh = reopen
            rest = rest[len(head) :]
        current += rest
    if current != fresh:
        yield from _cut_bytes(current, hard)


def _cut_bytes(text: str, hard: int) -> Iterator[str]:
    """兜底：超过 `hard` 字节的按字节在字符边界切开（不再管 Markdown 结构）。每一步至少吃掉一个字符。"""
    while _size(text) > hard:
        head = _prefix_within(text, hard)
        yield head
        text = text[len(head) :]
    if text:
        yield text


def _prefix_within(text: str, room: int) -> str:
    """`text` 最长的、UTF-8 编码不超过 `room` 字节的前缀（按字符，不切坏多字节字符）；至少一个字符，保证往前走。"""
    encoded = text.encode()[: max(room, 0)]
    head = encoded.decode(errors="ignore")
    return head or text[:1]

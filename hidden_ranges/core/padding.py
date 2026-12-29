"""Find alignment padding between functions.

Compilers and linkers fill the bytes between two functions with filler: the
x86 ``int3`` (``0xCC``) or ``nop`` (``0x90``) bytes, the multi-byte NOP forms
the Intel and AMD optimisation manuals recommend (``0F 1F ...`` with ``66``
prefixes), architecture NOP words on ARM, or zero bytes.  A *gap* is the
hole between the end of one function's code and the start of the next one in
the same segment.  A hole between two address ranges of ONE function (dead code
after a ``jmp``, a jump table) is an *inner* gap (:func:`inner_gaps`): there only
the ``int3``/NOP run right after the earlier block is reported, never a run that
ends at the later block (it may be the tail of a dead instruction) and never zero
bytes.  This module reports the run of filler that starts right
after the earlier function and the run that ends right before the later one
(one run when the whole gap is filler).  Filler in the middle of a gap that
also holds other bytes is not reported: there it may be data.

Everything here works on bytes the caller read; nothing is read from a file.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from .errors import RangeError
from .ranges import RangeSet, check_interval

#: Default smallest run reported (bytes).
DEFAULT_MIN_SIZE = 4
#: Default largest number of runs reported by one scan.
DEFAULT_MAX_RUNS = 100_000
#: Default largest number of gaps between functions examined by one scan (far above the function count of
#: real binaries; a scan that reaches it is reported as incomplete, see :attr:`PaddingScan.gaps_truncated`).
DEFAULT_MAX_GAPS = 1 << 22

KIND_INT3 = "int3"
KIND_NOP = "nop"
KIND_ZERO = "zero"
KIND_MIXED = "mixed"


@dataclass(frozen=True)
class FillerProfile:
    """The filler of one architecture: single filler bytes and multi-byte NOP encodings."""

    name: str
    int3: Tuple[int, ...]
    nops: Tuple[bytes, ...]

    @property
    def longest(self) -> int:
        return max([1] + [len(item) for item in self.nops])


_X86_64_NOPS = (
    b"\x90",
    b"\x66\x90",
    b"\x0f\x1f\x00",
    b"\x0f\x1f\x40\x00",
    b"\x0f\x1f\x44\x00\x00",
    b"\x66\x0f\x1f\x44\x00\x00",
    b"\x0f\x1f\x80\x00\x00\x00\x00",
    b"\x0f\x1f\x84\x00\x00\x00\x00\x00",
    b"\x66\x0f\x1f\x84\x00\x00\x00\x00\x00",
) + tuple(
    # MSVC pads with "66 66 0F 1F 84 00 00 00 00 00" (10 bytes) and longer: more 0x66 prefixes in front of the
    # 8-byte "nop dword [rax+rax*1+0x0]" (at most 15 bytes in all, the x86 instruction length limit)
    b"\x66" * count + b"\x0f\x1f\x84\x00\x00\x00\x00\x00" for count in range(2, 8)
) + tuple(b"\x66" * count + b"\x2e\x0f\x1f\x84\x00\x00\x00\x00\x00" for count in range(1, 7))

# 32-bit GCC and binutils also pad with "lea esi, [esi]" style no-ops and "mov esi, esi"; 32-bit MSVC pads
# with "lea ecx, [ecx]", "lea esp, [esp]", "lea ebx, [ebx]" and "mov eax, eax".  MSVC's "mov edi, edi"
# (8B FF) is left out on purpose: it is the first instruction of every hot-patchable function, so taking it
# for filler would hide the start of a function Binary Ninja has not found.
_X86_NOPS = _X86_64_NOPS + (
    b"\x89\xf6",
    b"\x8d\x76\x00",
    b"\x8d\x74\x26\x00",
    b"\x8d\xb6\x00\x00\x00\x00",
    b"\x8d\xb4\x26\x00\x00\x00\x00",
    b"\x8d\xbc\x27\x00\x00\x00\x00",
    b"\x8b\xc0",
    b"\x8d\x49\x00",
    b"\x8d\x64\x24\x00",
    b"\x8d\x9b\x00\x00\x00\x00",
    b"\x8d\xa4\x24\x00\x00\x00\x00",
)

#: Filler profiles by Binary Ninja architecture name (read-only).
PROFILES = MappingProxyType({
    "x86_64": FillerProfile("x86_64", (0xCC,), _X86_64_NOPS),
    "x86": FillerProfile("x86", (0xCC,), _X86_NOPS),
    # NOP (D503201F), little and big endian data
    "aarch64": FillerProfile("aarch64", (), (b"\x1f\x20\x03\xd5",)),
    "aarch64_be": FillerProfile("aarch64_be", (), (b"\xd5\x03\x20\x1f",)),
    # ARM "nop" (E320F000) and "mov r0, r0" (E1A00000); Thumb "nop" (BF00)
    "armv7": FillerProfile("armv7", (), (b"\x00\xf0\x20\xe3", b"\x00\x00\xa0\xe1")),
    "thumb2": FillerProfile("thumb2", (), (b"\x00\xbf",)),
    "armv7eb": FillerProfile("armv7eb", (), (b"\xe3\x20\xf0\x00", b"\xe1\xa0\x00\x00")),
    "thumb2eb": FillerProfile("thumb2eb", (), (b"\xbf\x00",)),
})
#: Profile for every other architecture: zero bytes only (when they count as filler).
GENERIC = FillerProfile("generic", (), ())


def profile_for(arch_name: Optional[str]) -> FillerProfile:
    """The filler profile of a Binary Ninja architecture name (``x86_64``, ``armv7``...)."""
    if not isinstance(arch_name, str):
        return GENERIC
    return PROFILES.get(arch_name, GENERIC)


@dataclass(frozen=True)
class PaddingRun:
    """``[start, end)`` holds only filler of ``kind`` (``int3``, ``nop``, ``zero`` or ``mixed``)."""

    start: int
    end: int
    kind: str

    @property
    def size(self) -> int:
        return self.end - self.start

    @property
    def label(self) -> str:
        return f"padding ({self.kind})"


#: The scans call their ``poll`` callback at least once per this many bytes examined.
POLL_BYTES = 1 << 16
#: First read size of :func:`read_head` and :func:`read_tail` (grows fourfold while filler continues).
FIRST_READ = 1 << 16

Poll = Optional[Callable[[], None]]


def _as_bytes(data: Sequence[int]) -> bytes:
    return data if isinstance(data, bytes) else bytes(data)


def _token_at(data: bytes, position: int, profile: FillerProfile, zero: bool) -> Tuple[int, str]:
    """``(length, kind)`` of the longest filler token at ``position``, or ``(0, "")``."""
    best = (0, "")
    for nop in profile.nops:
        size = len(nop)
        if size > best[0] and data.startswith(nop, position):
            best = (size, KIND_NOP)
    if best[0]:
        return best
    value = data[position]
    if value in profile.int3:
        return 1, KIND_INT3
    if zero and value == 0:
        return 1, KIND_ZERO
    return best


def _single_kinds(profile: FillerProfile, zero: bool) -> Dict[int, str]:
    """Byte values that are a filler token on their own and inside a run of themselves never start a longer one.

    Inside a run of such a byte (away from the run's last ``longest - 1`` bytes) every
    position is one single-byte token of the returned kind, in both scan directions, so
    the run can be skipped at C speed.  A byte that some multi-byte NOP consists of
    entirely is left out.
    """
    kinds: Dict[int, str] = {}
    for value in range(256):
        if bytes([value]) in profile.nops:
            kind = KIND_NOP
        elif value in profile.int3:
            kind = KIND_INT3
        elif zero and value == 0:
            kind = KIND_ZERO
        else:
            continue
        if not any(len(nop) > 1 and nop == bytes([value]) * len(nop) for nop in profile.nops):
            kinds[value] = kind
    return kinds


def _run_end(data: bytes, position: int, value: int, poll: Poll) -> int:
    """First index at or after ``position`` whose byte is not ``value`` (``len(data)`` when none)."""
    single = bytes([value])
    window = 64
    size = len(data)
    while position < size:
        chunk = data[position:position + window]
        rest = len(chunk.lstrip(single))
        if rest:
            return position + len(chunk) - rest
        position += len(chunk)
        window = min(window * 4, POLL_BYTES)
        if poll is not None and window == POLL_BYTES:
            poll()
    return size


def _run_start(data: bytes, position: int, value: int, poll: Poll) -> int:
    """Lowest index ``i <= position`` with ``data[i:position + 1]`` all ``value``."""
    single = bytes([value])
    window = 64
    end = position + 1
    while end > 0:
        low = max(0, end - window)
        chunk = data[low:end]
        rest = len(chunk.rstrip(single))
        if rest:
            return low + rest
        end = low
        window = min(window * 4, POLL_BYTES)
        if poll is not None and window == POLL_BYTES:
            poll()
    return 0


def _kind(kinds: Iterable[str]) -> str:
    found = set(kinds)
    return found.pop() if len(found) == 1 else KIND_MIXED


def leading_run(data: Sequence[int], profile: FillerProfile, zero: bool = True, poll: Poll = None) -> Tuple[int, str]:
    """``(length, kind)`` of the filler that starts ``data`` (``(0, "")`` when there is none).

    Filler tokens are matched longest first; the x86 NOP encodings never
    share a prefix with each other or with ``int3`` (``66 66 0F 1F 84 ...``
    and ``66 66 2E 0F 1F 84 ...`` differ in their third byte), so the match is unique.
    Runs of one repeated filler byte are skipped at C speed; ``poll`` (if
    given) is called at least once per :data:`POLL_BYTES` bytes examined, so
    a caller can cancel by raising from it.  Memory use is constant.
    """
    data = _as_bytes(data)
    singles = _single_kinds(profile, zero)
    keep = profile.longest - 1
    size = len(data)
    position = 0
    kinds: Set[str] = set()
    next_poll = POLL_BYTES
    while position < size:
        value = data[position]
        single = singles.get(value)
        if single is not None and position + 1 < size and data[position + 1] == value:
            # every position up to ``run_end - longest`` is one single-byte token
            safe = _run_end(data, position, value, poll) - keep
            if safe > position:
                kinds.add(single)
                position = safe
                if position >= size:
                    break
        length, kind = _token_at(data, position, profile, zero)
        if not length:
            break
        position += length
        kinds.add(kind)
        if poll is not None and position >= next_poll:
            poll()
            next_poll = position + POLL_BYTES
    return (position, _kind(kinds)) if position else (0, "")


def trailing_run(data: Sequence[int], profile: FillerProfile, zero: bool = True,
                 poll: Poll = None) -> Tuple[int, str]:
    """``(length, kind)`` of the longest suffix of ``data`` that is a sequence of filler tokens.

    Scans backwards with ``ok[i]`` = "``data[i:]`` splits into filler tokens";
    once ``longest`` consecutive positions are not ``ok`` no earlier position
    can be, so the scan stops there.  ``ok`` maps a position to the kinds met
    on the split from there (the shortest NOP is taken where several fit), and
    only the last ``longest`` positions are kept, so memory use is constant.
    Runs of one repeated filler byte are skipped at C speed; ``poll`` as in
    :func:`leading_run`.
    """
    data = _as_bytes(data)
    singles = _single_kinds(profile, zero)
    size = len(data)
    longest = profile.longest
    ok: Dict[int, FrozenSet[str]] = {size: frozenset()}
    best, best_kinds = size, frozenset()
    misses = 0
    position = size - 1
    next_poll = size - POLL_BYTES
    while position >= 0 and misses < longest:
        value = data[position]
        single = singles.get(value)
        after = ok.get(position + 1)
        if (single is not None and after is not None and position > 0 and data[position - 1] == value
                and data.startswith(bytes([value]) * longest, position)):
            # Every NOP that starts at or before ``position`` and ends no later than ``position + 1`` lies
            # inside the run of ``value``, so each such position is one single-byte token followed by an
            # ``ok`` position: the whole run down to its first byte is ``ok``.
            low = _run_start(data, position, value, poll)
            kinds = after | {single}
            ok = {index: found for index, found in ok.items() if position < index <= low + longest}
            ok.update((index, kinds) for index in range(low, min(position, low + longest) + 1))
            best, best_kinds = low, kinds
            misses = 0
            position = low - 1
        else:
            step = 0
            for nop in profile.nops:
                if (not step or len(nop) < step) and position + len(nop) in ok and data.startswith(nop, position):
                    step = len(nop)
            found: Optional[FrozenSet[str]] = None
            if step:
                found = ok[position + step] | {KIND_NOP}
            elif after is not None:
                if value in profile.int3:
                    found = after | {KIND_INT3}
                elif zero and value == 0:
                    found = after | {KIND_ZERO}
            if found is not None:
                ok[position] = found
                best, best_kinds = position, found
                misses = 0
            else:
                misses += 1
            ok.pop(position + longest, None)  # only positions up to ``position - 1 + longest`` are looked up
            position -= 1
        if poll is not None and position < next_poll:
            poll()
            next_poll = position - POLL_BYTES
    if best == size:
        return 0, ""
    return size - best, _kind(best_kinds)


def read_head(read: Callable[[int], bytes], available: int, profile: FillerProfile, zero: bool = True,
              poll: Poll = None, first: int = FIRST_READ) -> bytes:
    """The first bytes of a gap, enough for :func:`leading_run` to give the same answer as on all of them.

    ``read(n)`` returns the first ``n`` (at most ``available``) bytes of the gap.  Reading
    starts with ``first`` bytes and grows fourfold only while the filler reaches the end of
    what was read, so a gap that holds code or data after a short run is not read in full.
    A short read ends the reading.
    """
    size = max(1, min(first, available))
    while True:
        data = read(size)
        if len(data) < size or size >= available:
            return data[:size]
        length, _ = leading_run(data, profile, zero, poll)
        if length <= size - profile.longest:
            return data
        size = min(size * 4, available)


def read_tail(read: Callable[[int], bytes], available: int, profile: FillerProfile, zero: bool = True,
              poll: Poll = None, first: int = FIRST_READ) -> Optional[bytes]:
    """The last bytes of a gap, enough for :func:`trailing_run` to give the same answer as on all of them.

    ``read(n)`` returns the last ``n`` (at most ``available``) bytes of the gap.  ``None``
    when a read came back short (it would not end at the gap's end).
    """
    size = max(1, min(first, available))
    while True:
        data = read(size)
        if len(data) != size:
            return None
        if size >= available:
            return data
        length, _ = trailing_run(data, profile, zero, poll)
        if length <= size - profile.longest:
            return data
        size = min(size * 4, available)


@dataclass(frozen=True)
class Gap:
    """The bytes between two functions: ``[start, end)``, of which ``head`` (from ``start``) and ``tail``
    (ending at ``end``) were read.  When the whole gap was read, ``head`` holds it all and ``tail`` is empty.

    A caller that must not report filler past some address (a symbol or data variable inside the gap) passes
    a shorter ``head`` and ``tail_allowed=False``: then no trailing run is reported.  ``poll`` (optional)
    is passed to the run scans of :func:`scan_gap` so a long gap can be cancelled.  ``unread`` says that
    some bytes of the gap could not be read (a failed or short read): filler there may be missing, and
    :func:`find_padding` counts such gaps so the result is reported as "at least".

    ``inner`` marks a hole inside one function's body (:func:`inner_gaps`): only its leading run of
    ``int3`` or NOP filler is reported (a leading run starts where a basic block ends, at an instruction
    boundary; a trailing run may be the tail of a dead instruction, zero bytes may be the function's data).

    ``head_cut`` (``tail_cut``) says that the bytes right after ``head`` (right before ``tail``) were not
    read because of the caller's per-gap read limit, not because the gap or a symbol ends there.  A run
    that reaches such a cut may continue past it: :func:`scan_gap_limited` reports the gap as limited
    and :func:`find_padding` counts it in :attr:`PaddingScan.limited`, so the result says "at least".
    """

    start: int
    end: int
    head: bytes
    tail: bytes = b""
    tail_allowed: bool = True
    poll: Poll = field(default=None, compare=False, repr=False)
    unread: bool = False
    head_cut: bool = False
    tail_cut: bool = False
    inner: bool = False


def _zero_prefix(data: bytes, poll: Poll) -> int:
    """Number of zero bytes ``data`` starts with (scanned in windows, see :func:`_run_end`)."""
    return _run_end(data, 0, 0, poll) if data and data[0] == 0 else 0


def _zero_suffix(data: bytes, poll: Poll) -> int:
    """Number of zero bytes ``data`` ends with (scanned in windows, see :func:`_run_start`)."""
    return len(data) - _run_start(data, len(data) - 1, 0, poll) if data and data[-1] == 0 else 0


def _joined(zero_size: int, rest: Tuple[int, str]) -> Tuple[int, str]:
    kinds = ([KIND_ZERO] if zero_size else []) + ([rest[1]] if rest[0] else [])
    size = zero_size + rest[0]
    return (size, _kind(kinds)) if size else (0, "")


def edge_leading_run(data: Sequence[int], profile: FillerProfile, zero: bool = True,
                     poll: Poll = None) -> Tuple[int, str]:
    """:func:`leading_run` for a run that ends inside a gap, next to bytes that are not filler.

    Zero bytes count only next to the function (before any other filler): zero bytes after
    ``int3`` or NOP filler, on the side of the unknown bytes, may be the start of a table or
    literal pool that has no data variable, so they are not reported.  The run found is a
    prefix of the one :func:`leading_run` finds, so the bytes :func:`read_head` reads suffice.
    """
    data = _as_bytes(data)
    return _edge_leading(data, leading_run(data, profile, zero, poll), profile, zero, poll)


def _edge_leading(data: bytes, found: Tuple[int, str], profile: FillerProfile, zero: bool,
                  poll: Poll) -> Tuple[int, str]:
    """:func:`edge_leading_run` given ``found`` = ``leading_run(data, ...)``."""
    if not zero or found[1] != KIND_MIXED:
        return found  # no zero byte follows other filler
    zeros = _zero_prefix(data, poll)
    best = (0, "")
    # ``count`` zero bytes, then filler without zero bytes (a NOP may start with zero bytes: ARM, Thumb)
    for count in range(max(0, zeros - profile.longest + 1), zeros + 1):
        if count == zeros or any(data.startswith(nop, count) for nop in profile.nops):
            candidate = _joined(count, leading_run(data[count:], profile, False, poll))
            if candidate[0] > best[0]:
                best = candidate
    return best


def edge_trailing_run(data: Sequence[int], profile: FillerProfile, zero: bool = True,
                      poll: Poll = None) -> Tuple[int, str]:
    """:func:`trailing_run` for a run that starts inside a gap, after bytes that are not filler.

    Zero bytes count only next to the function (after any other filler): zero bytes before
    ``int3`` or NOP filler, on the side of the unknown bytes, may be the end of a table or
    literal pool that has no data variable (an x86 switch index table, an ARM literal pool),
    so they are not reported.  The run found is a suffix of the one :func:`trailing_run` finds,
    so the bytes :func:`read_tail` reads suffice.
    """
    data = _as_bytes(data)
    return _edge_trailing(data, trailing_run(data, profile, zero, poll), profile, zero, poll)


def _edge_trailing(data: bytes, found: Tuple[int, str], profile: FillerProfile, zero: bool,
                   poll: Poll) -> Tuple[int, str]:
    """:func:`edge_trailing_run` given ``found`` = ``trailing_run(data, ...)``."""
    if not zero or found[1] != KIND_MIXED:
        return found  # no zero byte precedes other filler
    size = len(data)
    zeros = _zero_suffix(data, poll)
    best = (0, "")
    # filler without zero bytes, then ``count`` zero bytes (a NOP may end with zero bytes: ``0f 1f 00``)
    for count in range(max(0, zeros - profile.longest + 1), zeros + 1):
        if count == zeros or any(data.endswith(nop, 0, size - count) for nop in profile.nops):
            candidate = _joined(count, trailing_run(data[:size - count], profile, False, poll))
            if candidate[0] > best[0]:
                best = candidate
    return best


def scan_gap(gap: Gap, profile: FillerProfile, zero: bool = True, poll: Poll = None) -> List[PaddingRun]:
    """The filler runs at the two ends of ``gap`` (one run when the whole gap is filler).

    A run that reaches into the gap's other bytes (not the whole gap) is found with
    :func:`edge_leading_run` and :func:`edge_trailing_run`: zero bytes on the side of those
    bytes are not padding when other filler separates them from the function.
    """
    return scan_gap_limited(gap, profile, zero, poll)[0]


def _joined_gap(gap: Gap, size: int) -> Gap:
    """``gap`` with ``head`` and ``tail`` joined into the whole gap when together they cover it."""
    if not gap.tail or not gap.tail_allowed or len(gap.head) + len(gap.tail) < size:
        return gap
    overlap = len(gap.head) + len(gap.tail) - size
    return replace(gap, head=gap.head + gap.tail[overlap:], tail=b"", head_cut=False, tail_cut=False)


def scan_gap_limited(gap: Gap, profile: FillerProfile, zero: bool = True,
                     poll: Poll = None) -> Tuple[List[PaddingRun], bool]:
    """``(runs, limited)``: :func:`scan_gap`, and whether a run reached a read-limit cut of ``gap``.

    When ``limited`` is true, filler continues past the bytes that were read (``head_cut`` or
    ``tail_cut``; a run that ends within ``longest - 1`` bytes of the cut counts, since a filler token may
    straddle it), so the run reported there is a lower bound and more padding may exist.  Such a
    run is still trimmed as an edge run (zero bytes on the side of the unread bytes are left out):
    what follows the cut is unknown, so it is treated like any other unknown bytes.
    """
    start, end = check_interval(gap.start, gap.end)
    if len(gap.head) > end - start or len(gap.tail) > end - start:
        raise RangeError(f"gap {start:#x}-{end:#x} holds more bytes than its size")
    if gap.inner:
        # inside one function: the leading int3/NOP run only (see ``Gap.inner``)
        zero = False
        gap = replace(gap, tail=b"", tail_allowed=False, tail_cut=False)
    gap = _joined_gap(gap, end - start)
    poll = poll if poll is not None else gap.poll
    whole = not gap.tail and len(gap.head) == end - start
    head_size, head_kind = leading_run(gap.head, profile, zero, poll)
    if whole and head_size == len(gap.head):
        return [PaddingRun(start, end, head_kind)], False
    full_head, full_kind = head_size, head_kind
    # a run within ``longest - 1`` bytes of a cut may continue: a token can straddle the cut
    near = profile.longest - 1
    limited = not whole and gap.head_cut and bool(gap.head) and full_head >= len(gap.head) - near
    runs: List[PaddingRun] = []
    head_size, head_kind = _edge_leading(gap.head, (full_head, full_kind), profile, zero, poll)
    if head_size:
        runs.append(PaddingRun(start, start + head_size, head_kind))
    if gap.tail_allowed:
        tail_data = gap.head if whole else gap.tail
        found = trailing_run(tail_data, profile, zero, poll)
        if found[0] and full_head and end - found[0] <= start + full_head:
            # head and tail meet: the whole gap is filler (different split points of the same bytes)
            return [PaddingRun(start, end, _kind([full_kind, found[1]]))], False
        if not whole and gap.tail_cut and tail_data and found[0] >= len(tail_data) - near:
            limited = True
        tail_size, tail_kind = _edge_trailing(tail_data, found, profile, zero, poll)
        if tail_size:
            runs.append(PaddingRun(end - tail_size, end, tail_kind))
    return runs, limited


def function_gaps(extents: Iterable[Tuple[int, int]], segments: Iterable[Tuple[int, int]],
                  max_gaps: int = DEFAULT_MAX_GAPS) -> Tuple[List[Tuple[int, int]], bool]:
    """``(gaps, truncated)``: the holes between consecutive code extents inside one segment.

    ``extents`` are the address ranges of the functions (overlapping or
    nested ones are merged); ``segments`` the executable segments.  Gaps
    before the first or after the last extent of a segment are not
    reported.  At most ``max_gaps`` gaps are returned; ``truncated`` says
    whether more exist.
    """
    merged: List[List[int]] = []
    for low, high in sorted(check_interval(low, high) for low, high in extents):
        if merged and low <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], high)
        else:
            merged.append([low, high])
    bounds = sorted(check_interval(low, high) for low, high in segments)
    gaps: List[Tuple[int, int]] = []
    for (_, previous_end), (next_start, _) in zip(merged, merged[1:]):
        if any(seg_start <= previous_end and next_start <= seg_end for seg_start, seg_end in bounds):
            if len(gaps) >= max_gaps:
                return gaps, True
            gaps.append((previous_end, next_start))
    return gaps, False


def extents_from(extents: Iterable[Tuple[int, int]], start_at: int) -> List[Tuple[int, int]]:
    """The extents a scan that continues at ``start_at`` passes to :func:`function_gaps`.

    ``start_at`` is the start of the function after the last gap an earlier scan examined
    (:attr:`PaddingScan.resume_at`): every extent of that merged function and of every later
    one ends after it, every earlier extent ends at or before the earlier gap.  So the gaps
    :func:`function_gaps` gives for the result are exactly the gaps after ``start_at``.
    """
    if start_at <= 0:
        return list(extents)
    return [(low, high) for low, high in extents if high > start_at]


def drop_gaps_containing(gaps: Sequence[Tuple[int, int]],
                         points: Iterable[int]) -> Tuple[List[Tuple[int, int]], int]:
    """``(kept, dropped)``: the gaps that contain none of ``points``, and how many did.

    A function whose address ranges could not be read is known only by its start: a gap that
    contains it may hold that function's code, so it is not examined (``gaps`` are sorted and
    disjoint, as :func:`function_gaps` returns them; work is ``O((gaps + points) log points)``).
    """
    marks = sorted(point for point in points if isinstance(point, int) and not isinstance(point, bool))
    if not marks:
        return list(gaps), 0
    kept: List[Tuple[int, int]] = []
    dropped = 0
    for low, high in gaps:
        index = bisect.bisect_left(marks, low)
        if index < len(marks) and marks[index] < high:
            dropped += 1
        else:
            kept.append((low, high))
    return kept, dropped


def inner_gaps(gaps: Sequence[Tuple[int, int]], owned: Iterable[Tuple[int, int, object]]) -> Set[Tuple[int, int]]:
    """The gaps of ``gaps`` that are holes inside ONE function's body, not filler between two functions.

    ``owned`` holds ``(low, high, owner)`` per address range of a function (``owner`` identifies the
    function).  A gap whose code before it ends a range of some function and whose code after it starts a
    range of the SAME function lies between two of that function's basic blocks: its bytes may be dead code
    of the function (an instruction after a ``jmp`` whose last bytes look like filler, ``... 90 00 00 00``)
    or its data (a jump table).  :func:`scan_gap` reports only the leading ``int3``/NOP run of such a gap
    (mark it with ``Gap.inner``).  Work is ``O(ranges + gaps)``.
    """
    ending: Dict[int, Set[object]] = {}
    starting: Dict[int, Set[object]] = {}
    for low, high, owner in owned:
        ending.setdefault(high, set()).add(owner)
        starting.setdefault(low, set()).add(owner)
    return {(low, high) for low, high in gaps if ending.get(low, set()) & starting.get(high, set())}


@dataclass(frozen=True)
class PaddingScan:
    """The result of :func:`find_padding`."""

    runs: Tuple[PaddingRun, ...]
    truncated: bool
    gaps: int
    already_hidden: int = 0  # runs left out because they are hidden already
    partly_hidden: int = 0  # runs cut down to the bytes no existing range hides
    unread: int = 0  # gaps whose bytes could not all be read: more padding may exist
    gaps_truncated: bool = False  # more gaps exist than were examined (gap limit reached): more padding may exist
    unlisted: int = 0  # functions or segments whose address ranges could not be read: gaps may be missing
    start_at: int = 0  # the scan continued an earlier one: only gaps after this address were examined
    resume_at: Optional[int] = None  # set when the gap limit was reached: where the next scan continues
    limited: int = 0  # gaps whose filler ran past the per-gap read limit: more padding may exist there

    @property
    def complete(self) -> bool:
        """``False`` when more runs may exist than were found (run, gap or read limit reached, bytes or
        extents unread)."""
        return (not self.truncated and not self.unread and not self.gaps_truncated and not self.unlisted
                and not self.limited)

    @property
    def total_bytes(self) -> int:
        return sum(run.size for run in self.runs)

    def with_gaps_truncated(self, truncated: bool) -> "PaddingScan":
        """This result, marked incomplete when ``truncated`` (the gaps came from a :func:`function_gaps`
        call that reached its limit)."""
        return replace(self, gaps_truncated=self.gaps_truncated or bool(truncated))


def find_padding(gaps: Iterable[Gap], profile: FillerProfile, min_size: int = DEFAULT_MIN_SIZE, zero: bool = True,
                 max_runs: int = DEFAULT_MAX_RUNS, hidden: Optional[RangeSet] = None,
                 poll: Poll = None) -> PaddingScan:
    """Every filler run of at least ``min_size`` bytes at the ends of ``gaps``, at most ``max_runs``.

    Runs that ``hidden`` already covers completely are counted but not returned, so a scan that
    stopped at ``max_runs`` finds the next runs when it is repeated after these were hidden.  A run
    that ``hidden`` covers in part is returned as the pieces outside the existing ranges (counted in
    ``partly_hidden``): padding never replaces or relabels a range that is hidden already.  Gaps
    marked ``unread`` are counted in ``unread``, gaps whose filler reached a read-limit cut in ``limited``.
    """
    if isinstance(min_size, bool) or not isinstance(min_size, int) or min_size < 1:
        raise RangeError("min_size must be a positive integer")
    runs: List[PaddingRun] = []
    count = 0
    skipped = 0
    partly = 0
    unread = 0
    limited = 0
    for gap in gaps:
        count += 1
        if gap.unread:
            unread += 1
        found, cut = scan_gap_limited(gap, profile, zero, poll)
        limited += cut
        for run in found:
            if run.size < min_size:
                continue
            pieces = [(run.start, run.end)] if hidden is None else hidden.uncovered(run.start, run.end)
            if not pieces:
                skipped += 1
                continue
            if pieces[0] != (run.start, run.end):
                partly += 1
            for low, high in pieces:
                if len(runs) >= max_runs:
                    return PaddingScan(tuple(runs), True, count, skipped, partly, unread, limited=limited)
                runs.append(PaddingRun(low, high, run.kind))
    return PaddingScan(tuple(runs), False, count, skipped, partly, unread, limited=limited)

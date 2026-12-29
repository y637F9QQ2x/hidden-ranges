"""A set of disjoint, labelled address intervals (the hidden ranges of one view).

Every range is half-open, ``[start, end)``.  The set keeps two invariants
after every operation:

* the ranges are sorted and never overlap;
* two ranges that touch (one ends where the next starts) have different
  labels, so a range is always the largest run of one label.

Adding a range over existing ones replaces the overlapped parts (the newest
label wins there) and merges with touching or overlapped ranges of the same
label.  Removing an interval trims or splits the ranges it overlaps.
Lookups are ``bisect`` based, O(log n).
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

from .errors import RangeError

#: Exclusive upper bound of an address (64-bit address space).
ADDRESS_LIMIT = 1 << 64
#: Default largest number of ranges one view holds.
MAX_RANGES = 100_000
#: Longest label kept; longer labels are shortened by :func:`clean_label`.
MAX_LABEL = 200
#: Label used when none is given.
DEFAULT_LABEL = "hidden"


@dataclass(frozen=True)
class HiddenRange:
    """One hidden interval ``[start, end)`` with its label."""

    start: int
    end: int
    label: str

    @property
    def size(self) -> int:
        return self.end - self.start

    def __contains__(self, address: object) -> bool:
        return isinstance(address, int) and self.start <= address < self.end


def is_address(value: object) -> bool:
    """True for an ``int`` (not ``bool``) inside the 64-bit address space."""
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < ADDRESS_LIMIT


def clean_label(label: object) -> str:
    """``label`` as one printable line of at most :data:`MAX_LABEL` characters.

    Control characters become spaces, runs of whitespace collapse, and an
    empty result is :data:`DEFAULT_LABEL`.  A longer label ends in ``...``.
    """
    if isinstance(label, bytes):
        label = label.decode("utf-8", "replace")
    if not isinstance(label, str):
        return DEFAULT_LABEL
    if len(label) <= MAX_LABEL and label.isprintable():
        # the common case (every stored label is clean already), at C speed: same result as below
        return " ".join(label.split()) or DEFAULT_LABEL
    text = " ".join("".join(ch if ch.isprintable() else " " for ch in label[: MAX_LABEL * 4]).split())
    if not text:
        return DEFAULT_LABEL
    if len(text) > MAX_LABEL:
        text = text[: MAX_LABEL - 3].rstrip() + "..."
    return text


def check_interval(start: object, end: object) -> Tuple[int, int]:
    """``(start, end)`` if it is a non-empty interval of the address space, else :class:`RangeError`."""
    if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
        raise RangeError("a range needs integer start and end addresses")
    if start < 0 or end > ADDRESS_LIMIT:
        raise RangeError(f"range {start:#x}-{end:#x} is outside the 64-bit address space")
    if end <= start:
        raise RangeError(f"range {start:#x}-{end:#x} is empty")
    return start, end


class RangeSet:
    """Disjoint labelled ranges; see the module docstring for the invariants."""

    __slots__ = ("_ranges", "_starts", "max_ranges")

    def __init__(self, max_ranges: int = MAX_RANGES) -> None:
        if isinstance(max_ranges, bool) or not isinstance(max_ranges, int) or max_ranges < 1:
            raise RangeError("max_ranges must be a positive integer")
        self._ranges: List[HiddenRange] = []
        self._starts: List[int] = []
        self.max_ranges = max_ranges

    # -- construction -------------------------------------------------------------

    @classmethod
    def from_ranges(cls, ranges: Iterable[HiddenRange], max_ranges: int = MAX_RANGES) -> Tuple["RangeSet", int]:
        """``(set, adjusted)`` built from possibly overlapping ranges in one sorted sweep.

        Where ranges overlap, the one that starts first (then the longer one)
        keeps the overlapped bytes; the later one is trimmed or dropped.
        Touching or overlapping ranges with the same label merge.  ``adjusted``
        counts the ranges that were trimmed or dropped because of an overlap
        with a different label.  More than ``max_ranges`` resulting ranges
        raise :class:`RangeError`.
        """
        result = cls(max_ranges)
        adjusted = 0
        out: List[HiddenRange] = []
        for item in sorted(ranges, key=lambda r: (r.start, -r.end, r.label)):
            start, end = check_interval(item.start, item.end)
            label = clean_label(item.label)
            if out:
                last = out[-1]
                if start <= last.end and label == last.label:
                    if end > last.end:
                        out[-1] = HiddenRange(last.start, end, label)
                    continue
                if start < last.end:
                    adjusted += 1
                    if end <= last.end:
                        continue
                    start = last.end
            out.append(HiddenRange(start, end, label))
            if len(out) > max_ranges:
                raise RangeError(f"more than {max_ranges} hidden ranges")
        result._ranges = out
        result._starts = [item.start for item in out]
        return result, adjusted

    def copy(self) -> "RangeSet":
        other = RangeSet(self.max_ranges)
        other._ranges = list(self._ranges)
        other._starts = list(self._starts)
        return other

    # -- queries ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._ranges)

    def __iter__(self) -> Iterator[HiddenRange]:
        return iter(tuple(self._ranges))

    def __bool__(self) -> bool:
        return bool(self._ranges)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, RangeSet) and self._ranges == other._ranges

    def __repr__(self) -> str:
        return f"RangeSet({len(self._ranges)} ranges)"

    @property
    def ranges(self) -> Tuple[HiddenRange, ...]:
        return tuple(self._ranges)

    @property
    def total_bytes(self) -> int:
        return sum(item.size for item in self._ranges)

    def find(self, address: object) -> Optional[HiddenRange]:
        """The range containing ``address``, or ``None``."""
        if not is_address(address):
            return None
        index = bisect.bisect_right(self._starts, address) - 1  # type: ignore[arg-type]
        if index >= 0:
            item = self._ranges[index]
            if address < item.end:  # type: ignore[operator]
                return item
        return None

    def overlapping(self, start: int, end: int) -> List[HiddenRange]:
        """The ranges that share at least one byte with ``[start, end)``."""
        start, end = check_interval(start, end)
        low, high = self._window(start, end, touching=False)
        return self._ranges[low:high]

    def covers(self, start: int, end: int) -> bool:
        """True when every byte of ``[start, end)`` is hidden (possibly by several ranges)."""
        return not self.uncovered(start, end)

    def uncovered(self, start: int, end: int) -> List[Tuple[int, int]]:
        """The sub-intervals of ``[start, end)`` that no range hides, in address order."""
        start, end = check_interval(start, end)
        holes: List[Tuple[int, int]] = []
        position = start
        for item in self.overlapping(start, end):
            if item.start > position:
                holes.append((position, item.start))
            position = max(position, item.end)
        if position < end:
            holes.append((position, end))
        return holes

    def _window(self, start: int, end: int, touching: bool) -> Tuple[int, int]:
        """Slice bounds of the ranges overlapping (or, with ``touching``, also adjacent to) ``[start, end)``."""
        # the last range starting at or before ``start``, or the first one when none does
        low = max(0, bisect.bisect_right(self._starts, start) - 1)
        if low < len(self._ranges) and (self._ranges[low].end < start
                                        or (not touching and self._ranges[low].end == start)):
            low += 1
        # A range starting exactly at ``start`` comes after the one that ends there.
        if touching and low > 0 and self._ranges[low - 1].end == start:
            low -= 1
        if touching:
            high = bisect.bisect_right(self._starts, end)
        else:
            high = bisect.bisect_left(self._starts, end)
        return low, max(low, high)

    # -- changes ------------------------------------------------------------------

    def _replace(self, low: int, high: int, pieces: Sequence[HiddenRange]) -> None:
        if len(self._ranges) - (high - low) + len(pieces) > self.max_ranges:
            raise RangeError(f"at most {self.max_ranges} hidden ranges can be kept")
        self._ranges[low:high] = pieces
        self._starts[low:high] = [item.start for item in pieces]

    def add(self, start: int, end: int, label: object = DEFAULT_LABEL) -> HiddenRange:
        """Hide ``[start, end)`` under ``label``; returns the stored range that contains it.

        Overlapped parts of ranges with another label are replaced; ranges
        with the same label that overlap or touch are merged into it.  Raises
        :class:`RangeError` (and changes nothing) for an invalid interval or
        when the result would hold more than ``max_ranges`` ranges.
        """
        start, end = check_interval(start, end)
        label = clean_label(label)
        low, high = self._window(start, end, touching=True)
        new_start, new_end = start, end
        for item in self._ranges[low:high]:
            if item.label == label:
                new_start = min(new_start, item.start)
                new_end = max(new_end, item.end)
        pieces: List[HiddenRange] = []
        merged = HiddenRange(new_start, new_end, label)
        for item in self._ranges[low:high]:
            if item.label == label:
                continue
            if item.start < new_start:
                pieces.append(HiddenRange(item.start, min(item.end, new_start), item.label))
        pieces.append(merged)
        for item in self._ranges[low:high]:
            if item.label != label and item.end > new_end:
                pieces.append(HiddenRange(max(item.start, new_end), item.end, item.label))
        self._replace(low, high, pieces)
        return merged

    def fill(self, start: int, end: int, label: object = DEFAULT_LABEL) -> List[HiddenRange]:
        """Hide only the bytes of ``[start, end)`` that are not hidden yet; returns the pieces added.

        Unlike :meth:`add`, existing ranges and their labels are never changed: a piece only merges
        with a touching range of the same label.  All or nothing: when the range limit is reached
        partway, the pieces added so far are taken back and :class:`RangeError` is raised.
        """
        label = clean_label(label)
        pieces = [HiddenRange(low, high, label) for low, high in self.uncovered(start, end)]
        added: List[HiddenRange] = []
        try:
            for piece in pieces:
                self.add(piece.start, piece.end, label)
                added.append(piece)
        except RangeError:
            for piece in reversed(added):
                self.remove(piece.start, piece.end)  # restores the state before that piece exactly
            raise
        return pieces

    def remove(self, start: int, end: int) -> List[HiddenRange]:
        """Unhide ``[start, end)``; returns the parts that were hidden there.

        Ranges are trimmed, or split in two when the interval lies inside one.
        """
        start, end = check_interval(start, end)
        low, high = self._window(start, end, touching=False)
        removed: List[HiddenRange] = []
        pieces: List[HiddenRange] = []
        for item in self._ranges[low:high]:
            if item.start < start:
                pieces.append(HiddenRange(item.start, start, item.label))
            removed.append(HiddenRange(max(item.start, start), min(item.end, end), item.label))
            if item.end > end:
                pieces.append(HiddenRange(end, item.end, item.label))
        if removed:
            self._replace(low, high, pieces)
        return removed

    def remove_at(self, address: object) -> Optional[HiddenRange]:
        """Unhide the whole range containing ``address``; returns it, or ``None``."""
        item = self.find(address)
        if item is None:
            return None
        index = bisect.bisect_right(self._starts, item.start) - 1
        del self._ranges[index]
        del self._starts[index]
        return item

    def clear(self) -> int:
        """Unhide everything; returns the number of ranges removed."""
        count = len(self._ranges)
        self._ranges = []
        self._starts = []
        return count

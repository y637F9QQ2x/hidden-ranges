"""Which rendered lines to keep, and where a summary line replaces hidden ones.

The adapter describes each line Binary Ninja is about to draw as a
:class:`LineInfo`: its address (or ``None``) and a kind.  ``code`` and
``data`` lines are *content*: a content line whose address lies in a hidden
range is hidden.  ``other`` lines (blank lines, function headers, section
separators...) are never hidden on their own, but those between two hidden
content lines of the same range go with them, so a range collapses to one
line even across basic-block boundaries.  Each run of hidden lines becomes
one summary line at the position of its first line.

A data line (a hex-dump line, a data variable) may also say where it ends.  Such
a line is hidden only when ONE range covers all of its bytes.  A data line that
holds bytes of no range, or of several ranges (a range that begins or ends
partway through a hex line, two ranges sharing one line), stays visible: hiding
it would hide bytes no range covers, or swallow a range without a summary.
Each range that ENDS on such a line and has no summary yet gets one right after
the line; a range that goes on below the line gets its summary at its first
hidden line there (or after the next visible line it ends on).  So every range
still collapses to exactly one summary.

A block (graph view) whose lines are all hidden becomes its summary line, so
the graph keeps every node and edge.

Binary Ninja's linear view draws some regions as many small objects (each
hex-dump line between functions is its own object) and asks for the lines of
one object at a time.  :func:`join_neighbours` turns the per-object plans of
such a region back into one summary per range: a data summary whose range
already started in the object above is dropped, and a data summary whose range
goes on into the object below does not count data lines it cannot see.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, List, Optional, Sequence, Tuple, TypeVar, Union

from .ranges import HiddenRange, RangeSet, is_address

KIND_CODE = "code"
KIND_DATA = "data"
KIND_OTHER = "other"
CONTENT_KINDS = (KIND_CODE, KIND_DATA)


@dataclass(frozen=True)
class LineInfo:
    """What the plan needs to know about one rendered line.

    ``end`` (optional, data lines only) is the address after the line's last byte: with it a data line is
    hidden only when one range covers ``[address, end)``; without it the line goes by its address alone.
    """

    address: Optional[int]
    kind: str
    end: Optional[int] = None


@dataclass(frozen=True)
class Summary:
    """One run of hidden lines, drawn as a single line."""

    range: HiddenRange
    position: int  # index of the first hidden line in the input (or of the visible line it follows)
    lines: int  # input lines the summary replaces (0 when it follows a visible line that the range shares)
    instructions: int  # distinct addresses of hidden code lines
    data_lines: int  # hidden data lines

    @property
    def address(self) -> int:
        return self.range.start


Step = Union[int, Summary]  # an ``int`` keeps the input line with that index


@dataclass(frozen=True)
class RenderPlan:
    """The output, in order: indexes of kept input lines and :class:`Summary` entries."""

    steps: Tuple[Step, ...]
    hidden: int  # input lines hidden

    @property
    def changed(self) -> bool:
        return self.hidden > 0 or any(isinstance(step, Summary) for step in self.steps)

    @property
    def summaries(self) -> Tuple[Summary, ...]:
        return tuple(step for step in self.steps if isinstance(step, Summary))


T = TypeVar("T")


def _span(line: LineInfo, address: int) -> Optional[int]:
    """The end of a data line that knows it (``None`` for code lines and lines without a valid end)."""
    end = line.end
    if line.kind == KIND_DATA and is_address(end) and end > address:  # type: ignore[operator]
        return end  # type: ignore[return-value]
    return None


def plan_lines(lines: Sequence[LineInfo], ranges: RangeSet, next_start: Optional[int] = None) -> RenderPlan:
    """The :class:`RenderPlan` for ``lines`` under ``ranges`` (see the module docstring).

    ``next_start`` is where the next object of the same kind starts (linear view; ``None``: there is none).
    A range that goes on below the last visible data line it touches gets its summary in the next object
    when that object starts inside the range; otherwise (nothing below shows it) right here, at the end.
    """
    steps: List[Step] = []
    hidden = 0
    current: Optional[HiddenRange] = None
    run_start = -1
    run_lines = 0
    addresses: set = set()
    data_lines = 0
    pending: List[int] = []  # "other" lines after the last hidden line of the open run
    summarized: set = set()  # ranges that have a summary in this plan
    deferred: List[Tuple[HiddenRange, int]] = []  # ranges that go on below a visible line, with its index

    def close() -> None:
        nonlocal current, run_lines, data_lines, addresses
        if current is not None:
            steps.append(Summary(current, run_start, run_lines, len(addresses), data_lines))
            summarized.add(current)
        steps.extend(pending)
        pending.clear()
        current = None
        run_lines = 0
        data_lines = 0
        addresses = set()

    for index, line in enumerate(lines):
        address = line.address if is_address(line.address) else None
        if line.kind in CONTENT_KINDS and address is not None:
            end = _span(line, address)
            if end is None:
                item = ranges.find(address) if ranges else None
            else:
                touched = ranges.overlapping(address, end) if ranges else []
                item = touched[0] if len(touched) == 1 and touched[0].start <= address and end <= touched[0].end \
                    else None
                if item is None and touched:
                    # bytes of no range or of several ranges: the line stays, each range on it gets its summary
                    close()
                    steps.append(index)
                    for shared in touched:
                        # a range that goes on below the line gets its summary at its first hidden line there
                        if shared in summarized:
                            continue
                        if shared.end <= end:
                            summarized.add(shared)
                            steps.append(Summary(shared, index, 0, 0, 0))
                        else:
                            deferred.append((shared, index))
                    continue
            if item is not None:
                if item != current:
                    close()
                    current = item
                    run_start = index
                hidden += len(pending) + 1
                run_lines += len(pending) + 1
                pending.clear()
                if line.kind == KIND_CODE:
                    addresses.add(address)
                else:
                    data_lines += 1
                continue
            close()
            steps.append(index)
            continue
        if current is not None and (address is None or address in current):
            pending.append(index)
            continue
        close()
        steps.append(index)
    close()
    for item, index in deferred:
        # no later line of this object showed it: summarize it here unless the object below starts inside it
        if item not in summarized and not (is_address(next_start) and next_start in item):
            summarized.add(item)
            steps.append(Summary(item, index, 0, 0, 0))
    return RenderPlan(tuple(steps), hidden)


def join_neighbours(plan: RenderPlan, lines: Sequence[LineInfo], prev_start: Optional[int],
                    next_start: Optional[int]) -> RenderPlan:
    """``plan`` for one linear view object whose neighbours of the same kind start at ``prev_start`` and
    ``next_start`` (``None``: no such neighbour).

    A data-only summary (no instructions) is the one summary of its range only in the object where the range
    is first drawn: when the object above starts inside the same range, before this summary's first line, it
    holds that summary, so this one is dropped and its lines stay hidden.  (An object above that only ENDS
    inside the range, a range that begins partway through its hex line, holds no summary of it: see
    :func:`plan_lines`.)  When the object below starts inside
    the same range, after this summary's first line, the range goes on there, so this summary's data-line count
    is incomplete and is left out (the byte count is the whole range's size anyway).
    """
    found = [(index, step) for index, step in enumerate(plan.steps) if isinstance(step, Summary)]
    if not found:
        return plan
    steps: List[Optional[Step]] = list(plan.steps)

    def first_address(summary: Summary) -> Optional[int]:
        address = lines[summary.position].address
        return None if summary.instructions or not is_address(address) else address

    index, summary = found[-1]
    first = first_address(summary)
    if first is not None and is_address(next_start) and next_start in summary.range and next_start > first:
        steps[index] = replace(summary, data_lines=0)
    index, summary = found[0]
    first = first_address(summary)
    if first is not None and is_address(prev_start) and prev_start in summary.range and prev_start < first:
        steps[index] = None
    return RenderPlan(tuple(step for step in steps if step is not None), plan.hidden)


def apply_plan(plan: RenderPlan, lines: Sequence[T], make_summary: Callable[[Summary, T], T]) -> List[T]:
    """The new line list: kept lines as they are, each summary built by ``make_summary(summary, first_line)``."""
    result: List[T] = []
    for step in plan.steps:
        if isinstance(step, Summary):
            result.append(make_summary(step, lines[step.position]))
        else:
            result.append(lines[step])
    return result


def _count(value: int, noun: str) -> str:
    return f"{value} {noun}" if value == 1 else f"{value} {noun}s"


def summary_text(summary: Summary) -> str:
    """``... hidden 32 bytes / 5 instructions: label`` (the byte count is the whole range's size)."""
    parts = [_count(summary.range.size, "byte")]
    if summary.instructions:
        parts.append(_count(summary.instructions, "instruction"))
    elif summary.data_lines:
        parts.append(_count(summary.data_lines, "data line"))
    return f"... hidden {' / '.join(parts)}: {summary.range.label}"


def summary_tokens(summary: Summary) -> List[Tuple[str, str, int]]:
    """The summary line as ``(kind, text, value)`` tokens: ``text`` pieces and two ``address`` pieces
    (start and end of the range, so the line can be followed to either end)."""
    item = summary.range
    return [
        ("text", summary_text(summary) + " [", 0),
        ("address", f"{item.start:#x}", item.start),
        ("text", " - ", 0),
        ("address", f"{item.end:#x}", item.end),
        ("text", "]", 0),
    ]

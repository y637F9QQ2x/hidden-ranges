"""Which rendered lines to keep, and where a summary line replaces hidden ones.

The adapter describes each line Binary Ninja is about to draw as a
:class:`LineInfo`: its address (or ``None``) and a kind.  ``code`` and
``data`` lines are *content*: a content line whose address lies in a hidden
range is hidden.  ``other`` lines (blank lines, function headers, section
separators...) are never hidden on their own, but those between two hidden
content lines of the same range go with them, so a range collapses to one
line even across basic-block boundaries.  Each run of hidden lines becomes
one summary line at the position of its first line.

A block (graph view) whose lines are all hidden becomes its summary line, so
the graph keeps every node and edge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple, TypeVar, Union

from .ranges import HiddenRange, RangeSet, is_address

KIND_CODE = "code"
KIND_DATA = "data"
KIND_OTHER = "other"
CONTENT_KINDS = (KIND_CODE, KIND_DATA)


@dataclass(frozen=True)
class LineInfo:
    """What the plan needs to know about one rendered line."""

    address: Optional[int]
    kind: str


@dataclass(frozen=True)
class Summary:
    """One run of hidden lines, drawn as a single line."""

    range: HiddenRange
    position: int  # index of the first hidden line in the input
    lines: int  # input lines the summary replaces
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
        return self.hidden > 0

    @property
    def summaries(self) -> Tuple[Summary, ...]:
        return tuple(step for step in self.steps if isinstance(step, Summary))


T = TypeVar("T")


def plan_lines(lines: Sequence[LineInfo], ranges: RangeSet) -> RenderPlan:
    """The :class:`RenderPlan` for ``lines`` under ``ranges`` (see the module docstring)."""
    steps: List[Step] = []
    hidden = 0
    current: Optional[HiddenRange] = None
    run_start = -1
    run_lines = 0
    addresses: set = set()
    data_lines = 0
    pending: List[int] = []  # "other" lines after the last hidden line of the open run

    def close() -> None:
        nonlocal current, run_lines, data_lines, addresses
        if current is not None:
            steps.append(Summary(current, run_start, run_lines, len(addresses), data_lines))
        steps.extend(pending)
        pending.clear()
        current = None
        run_lines = 0
        data_lines = 0
        addresses = set()

    for index, line in enumerate(lines):
        address = line.address if is_address(line.address) else None
        if line.kind in CONTENT_KINDS and address is not None:
            item = ranges.find(address) if ranges else None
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
    return RenderPlan(tuple(steps), hidden)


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

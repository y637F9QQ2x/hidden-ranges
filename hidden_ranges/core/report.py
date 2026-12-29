"""Text of the List Hidden Ranges report and of the padding preview."""

from __future__ import annotations

from typing import List

from .padding import PaddingScan
from .ranges import HiddenRange, RangeSet

#: Address links Binary Ninja follows from a Markdown report.
LINK_PREFIX = "binaryninja://?expr="
#: Rows listed in one report; the heading always gives the full count.
MAX_ROWS = 10_000


def _cell(text: str) -> str:
    """``text`` safe inside a Markdown table cell."""
    for char in ("\\", "|", "`", "*", "_", "[", "]", "<", ">"):
        text = text.replace(char, "\\" + char)
    return text


def _plural(value: int, noun: str) -> str:
    return f"{value} {noun}" if value == 1 else f"{value} {noun}s"


def range_line(item: HiddenRange) -> str:
    """One plain-text line: ``0x401000-0x401020  32 bytes  label``."""
    return f"{item.start:#x}-{item.end:#x}  {_plural(item.size, 'byte')}  {item.label}"


def heading(ranges: RangeSet, shown: bool) -> str:
    state = "shown (toggled off)" if shown else "collapsed"
    return (f"{_plural(len(ranges), 'hidden range')}, {_plural(ranges.total_bytes, 'byte')} in all; "
            f"currently {state}")


def markdown(ranges: RangeSet, view_name: str, shown: bool = False, max_rows: int = MAX_ROWS) -> str:
    """The report as Markdown; addresses are links that navigate to the range."""
    lines: List[str] = [f"# Hidden Ranges: {_cell(view_name)}", "", heading(ranges, shown) + ".", ""]
    if not ranges:
        lines.append("No address range is hidden in this view.")
        return "\n".join(lines) + "\n"
    rows = ranges.ranges
    if len(rows) > max_rows:
        lines += [f"The first {max_rows} of {len(rows)} ranges are listed; the log holds every range.", ""]
    lines += ["| Start | End | Size | Label |", "| --- | --- | ---: | --- |"]
    for item in rows[:max_rows]:
        lines.append(f"| [{item.start:#x}]({LINK_PREFIX}{item.start:#x}) | {item.end:#x} | {item.size} | "
                     f"{_cell(item.label)} |")
    return "\n".join(lines) + "\n"


def plain_text(ranges: RangeSet, view_name: str, shown: bool = False) -> str:
    """The report as plain text (every range, one per line)."""
    lines = [f"Hidden Ranges: {view_name}", heading(ranges, shown) + "."]
    lines += [range_line(item) for item in ranges]
    return "\n".join(lines) + "\n"


def padding_preview(scan: PaddingScan, min_size: int) -> str:
    """The question asked before padding runs are hidden."""
    count = str(len(scan.runs)) if scan.complete else f"at least {len(scan.runs)}"
    text = (f"Found {count} padding runs of {min_size} or more bytes ({_plural(scan.total_bytes, 'byte')}) "
            f"in {_plural(scan.gaps, 'gap')} between functions.")
    if scan.already_hidden:
        text += f" {_plural(scan.already_hidden, 'more run')} hidden already."
    if scan.partly_hidden:
        text += (f" {_plural(scan.partly_hidden, 'run')} overlapped ranges you hid already: only the bytes outside "
                 "those ranges are counted and hidden, and your ranges and labels are kept.")
    for note in scan_notes(scan):
        text += " " + note
    return text + "\n\nHide them?"


def unread_note(gaps: int) -> str:
    """The sentence that says some gaps could not be read in full (so more padding may exist)."""
    return (f"The bytes of {_plural(gaps, 'gap')} between functions could not be read in full (see the log), so "
            "padding there may have been missed.")


def gap_limit_note(gaps: int) -> str:
    """The sentence that says the scan examined only its first ``gaps`` gaps (so more padding may exist)."""
    return (f"Only the first {_plural(gaps, 'gap')} between functions were examined (the scan's gap limit); "
            "padding after them was not looked for. Run Hide Padding again to examine the next gaps.")


def unlisted_note(count: int) -> str:
    """The sentence that says the address ranges of some functions or segments could not be read."""
    things = "1 function or segment" if count == 1 else f"{count} functions or segments"
    return (f"The address ranges of {things} could not be read (see the log), so "
            "the gaps next to them were not examined.")


def limited_note(gaps: int) -> str:
    """The sentence that says filler in some gaps ran past the per-gap read limit (so more padding may exist)."""
    return (f"In {_plural(gaps, 'gap')} between functions the filler reached the end of the bytes read from each "
            "end (the Padding Gap Read Limit setting) and may continue, so the middle of those gaps was not "
            "examined; raise the limit to find the rest.")


def continued_note(start_at: int) -> str:
    """The sentence that says a scan continued where the previous one reached its gap limit."""
    return (f"This scan continued after {start_at:#x}, where the previous scan reached its gap limit; the gaps "
            "before it were examined then.")


def incomplete_notes(scan: PaddingScan) -> List[str]:
    """One sentence per reason the scan may have missed padding; empty exactly when ``scan.complete``.

    Every message about a scan takes its notes from here, so no limit or failed read is ever
    left out of what the user is told.
    """
    notes: List[str] = []
    if scan.truncated:
        notes.append("The scan stopped at its run limit; run it again after hiding these to find the rest.")
    if scan.gaps_truncated:
        notes.append(gap_limit_note(scan.gaps))
    if scan.unread:
        notes.append(unread_note(scan.unread))
    if scan.unlisted:
        notes.append(unlisted_note(scan.unlisted))
    if scan.limited:
        notes.append(limited_note(scan.limited))
    return notes


def scan_notes(scan: PaddingScan) -> List[str]:
    """Every sentence a message about ``scan`` carries: where it started, then :func:`incomplete_notes`."""
    return ([continued_note(scan.start_at)] if scan.start_at else []) + incomplete_notes(scan)


def no_padding_message(scan: PaddingScan, min_size: int) -> str:
    """The message shown when a scan found no run to hide."""
    where = "in the gaps that were examined" if scan.gaps_truncated or scan.start_at else "between functions"
    text = f"No padding of {min_size} or more bytes was found {where}"
    if scan.already_hidden:
        text += f" ({scan.already_hidden} runs are hidden already)"
    text += "."
    for note in scan_notes(scan):
        text += " " + note
    return text


def partial_hide_message(hidden: int, not_hidden: int) -> str:
    """The message shown when the range limit of the view stopped hiding part of the runs the user agreed to."""
    total = hidden + not_hidden
    return (f"Only {hidden} of {_plural(total, 'padding run')} were hidden: this view reached its limit of hidden "
            f"ranges, so {_plural(not_hidden, 'run')} stayed visible (see the log). Unhide some ranges to make room.")

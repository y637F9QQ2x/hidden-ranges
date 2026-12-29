"""Report and preview texts."""

from __future__ import annotations

from hidden_ranges.core.padding import PaddingRun, PaddingScan
from hidden_ranges.core.ranges import RangeSet
from hidden_ranges.core.report import LINK_PREFIX, heading, markdown, padding_preview, plain_text, range_line


def _ranges(count=2):
    ranges = RangeSet()
    for number in range(count):
        ranges.add(0x1000 + number * 0x100, 0x1010 + number * 0x100, f"label|{number}")
    return ranges


def test_range_line_and_heading():
    ranges = _ranges()
    assert range_line(ranges.ranges[0]) == "0x1000-0x1010  16 bytes  label|0"
    assert heading(ranges, False) == "2 hidden ranges, 32 bytes in all; currently collapsed"
    single = RangeSet()
    single.add(0, 1, "x")
    assert heading(single, True) == "1 hidden range, 1 byte in all; currently shown (toggled off)"


def test_markdown_table_with_links_and_escaping():
    text = markdown(_ranges(), "a|b.exe")
    assert text.startswith("# Hidden Ranges: a\\|b.exe\n")
    assert f"| [0x1000]({LINK_PREFIX}0x1000) | 0x1010 | 16 | label\\|0 |" in text
    assert text.count("\n| [0x") == 2


def test_markdown_empty_and_capped():
    assert "No address range is hidden in this view." in markdown(RangeSet(), "x")
    text = markdown(_ranges(5), "x", max_rows=3)
    assert "The first 3 of 5 ranges are listed; the log holds every range." in text
    assert text.count("\n| [0x") == 3
    assert "5 hidden ranges" in text


def test_plain_text_lists_every_range():
    text = plain_text(_ranges(3), "x", shown=True)
    assert text.splitlines()[0] == "Hidden Ranges: x"
    assert len(text.splitlines()) == 5 and "currently shown" in text


def test_padding_preview():
    runs = (PaddingRun(0, 8, "int3"), PaddingRun(16, 20, "nop"))
    text = padding_preview(PaddingScan(runs, False, 7), 4)
    assert text.startswith("Found 2 padding runs of 4 or more bytes (12 bytes) in 7 gaps between functions.")
    assert text.endswith("\n\nHide them?")
    capped = padding_preview(PaddingScan(runs, True, 9, 3), 4)
    assert "Found at least 2 padding runs" in capped
    assert "3 more runs hidden already." in capped
    assert "run it again after hiding these to find the rest" in capped
    assert "1 gap between" in padding_preview(PaddingScan(runs[:1], False, 1, 1), 1)

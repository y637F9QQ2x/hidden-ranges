"""RangeSet.uncovered and RangeSet.fill: padding never changes a range that is hidden already."""

from __future__ import annotations

import random

import pytest

from hidden_ranges.core.errors import RangeError
from hidden_ranges.core.padding import Gap, PROFILES, find_padding
from hidden_ranges.core.ranges import HiddenRange, RangeSet
from hidden_ranges.core.report import padding_preview


def _labels(ranges, low, high):
    return {address: (item.label if (item := ranges.find(address)) else None) for address in range(low, high)}


def test_uncovered():
    ranges = RangeSet()
    ranges.add(10, 20, "a")
    ranges.add(30, 40, "b")
    assert ranges.uncovered(0, 50) == [(0, 10), (20, 30), (40, 50)]
    assert ranges.uncovered(12, 18) == []
    assert ranges.uncovered(15, 35) == [(20, 30)]
    assert ranges.uncovered(20, 30) == [(20, 30)]
    with pytest.raises(RangeError):
        ranges.uncovered(5, 5)


def test_fill_keeps_existing_ranges_and_labels():
    ranges = RangeSet()
    ranges.add(0x1004, 0x1008, "my note")
    pieces = ranges.fill(0x1002, 0x1010, "padding (int3)")
    assert pieces == [HiddenRange(0x1002, 0x1004, "padding (int3)"), HiddenRange(0x1008, 0x1010, "padding (int3)")]
    assert ranges.ranges == (HiddenRange(0x1002, 0x1004, "padding (int3)"), HiddenRange(0x1004, 0x1008, "my note"),
                             HiddenRange(0x1008, 0x1010, "padding (int3)"))
    assert ranges.fill(0x1004, 0x1008, "padding (int3)") == []
    # a piece merges with a touching range of the same label only
    ranges.fill(0x1010, 0x1018, "padding (int3)")
    assert ranges.ranges[-1] == HiddenRange(0x1008, 0x1018, "padding (int3)")


def test_fill_is_all_or_nothing_at_the_limit():
    ranges = RangeSet(4)
    ranges.add(10, 20, "a")
    ranges.add(30, 40, "b")
    before = ranges.ranges
    with pytest.raises(RangeError):
        ranges.fill(0, 50, "pad")  # three pieces, two would fit
    assert ranges.ranges == before
    ranges.add(0, 5, "pad")
    with pytest.raises(RangeError):
        ranges.fill(5, 50, "pad")  # the first piece merges, the second and third do not fit
    assert ranges.ranges == (HiddenRange(0, 5, "pad"),) + before


def test_fill_property_against_a_byte_model():
    rng = random.Random(3)
    for _ in range(300):
        ranges = RangeSet(rng.choice([3, 6, 50]))
        for _ in range(rng.randrange(0, 6)):
            low = rng.randrange(0, 60)
            try:
                ranges.add(low, low + rng.randrange(1, 12), rng.choice(["a", "b", "pad"]))
            except RangeError:
                pass
        before = _labels(ranges, 0, 80)
        low = rng.randrange(0, 70)
        high = low + rng.randrange(1, 10)
        try:
            ranges.fill(low, high, "pad")
        except RangeError:
            assert _labels(ranges, 0, 80) == before
            continue
        after = _labels(ranges, 0, 80)
        for address, label in before.items():
            if label is not None:
                assert after[address] == label  # never replaced or relabelled
            elif low <= address < high:
                assert after[address] == "pad"
            else:
                assert after[address] is None


def test_find_padding_reports_only_uncovered_bytes():
    x64 = PROFILES["x86_64"]
    gaps = [Gap(0x1002, 0x1010, b"\xcc" * 14), Gap(0x1012, 0x1020, b"\x00" * 14)]
    hidden = RangeSet()
    hidden.add(0x1004, 0x1008, "my note")
    scan = find_padding(gaps, x64, hidden=hidden)
    assert [(run.start, run.end, run.kind) for run in scan.runs] == [
        (0x1002, 0x1004, "int3"), (0x1008, 0x1010, "int3"), (0x1012, 0x1020, "zero")]
    assert scan.partly_hidden == 1 and scan.already_hidden == 0
    text = padding_preview(scan, 4)
    assert "1 run overlapped ranges you hid already" in text and "labels are kept" in text
    capped = find_padding(gaps, x64, hidden=hidden, max_runs=1)
    assert len(capped.runs) == 1 and capped.truncated

"""The interval set, checked against a brute-force per-address model."""

from __future__ import annotations

import random

import pytest

from hidden_ranges.core.errors import HiddenRangesError, RangeError
from hidden_ranges.core.ranges import (
    ADDRESS_LIMIT,
    DEFAULT_LABEL,
    MAX_LABEL,
    HiddenRange,
    RangeSet,
    check_interval,
    clean_label,
    is_address,
)

SPACE = 64  # addresses of the brute-force model
LABELS = ("a", "b", "c")


def decompose(model):
    """Maximal runs of one label in ``{address: label}``: the canonical range list."""
    result = []
    for address in range(SPACE + 1):
        label = model.get(address)
        if result and result[-1][1] == address and result[-1][2] == label:
            result[-1][1] = address + 1
        elif label is not None:
            result.append([address, address + 1, label])
    return [HiddenRange(low, high, label) for low, high, label in result]


def check_invariants(ranges):
    items = ranges.ranges
    for previous, current in zip(items, items[1:]):
        assert previous.end <= current.start
        if previous.end == current.start:
            assert previous.label != current.label
    for item in items:
        assert item.start < item.end


def test_clean_label():
    assert clean_label("  init\tcode \n") == "init code"
    assert clean_label("") == DEFAULT_LABEL
    assert clean_label(None) == DEFAULT_LABEL
    assert clean_label(b"bytes \xff") == "bytes \ufffd"
    assert clean_label("\x00\x01") == DEFAULT_LABEL
    long = clean_label("x" * 1000)
    assert len(long) == MAX_LABEL and long.endswith("...")
    assert clean_label("y" * MAX_LABEL) == "y" * MAX_LABEL


def test_check_interval_and_is_address():
    assert check_interval(1, 2) == (1, 2)
    assert check_interval(0, ADDRESS_LIMIT) == (0, ADDRESS_LIMIT)
    for start, end in ((2, 2), (3, 1), (-1, 4), (0, ADDRESS_LIMIT + 1), (True, 3), (1, 2.0), ("1", 2)):
        with pytest.raises(RangeError):
            check_interval(start, end)
    assert issubclass(RangeError, HiddenRangesError)
    assert is_address(0) and is_address(ADDRESS_LIMIT - 1)
    assert not is_address(ADDRESS_LIMIT) and not is_address(-1) and not is_address(True) and not is_address(1.0)


def test_hidden_range_basics():
    item = HiddenRange(0x10, 0x20, "x")
    assert item.size == 0x10
    assert 0x10 in item and 0x1F in item
    assert 0x20 not in item and "a" not in item


def test_add_find_and_merge():
    ranges = RangeSet()
    assert not ranges and len(ranges) == 0 and repr(ranges) == "RangeSet(0 ranges)"
    first = ranges.add(0x100, 0x110, "init")
    assert first == HiddenRange(0x100, 0x110, "init")
    assert ranges.find(0x100) == first and ranges.find(0x10F) == first
    assert ranges.find(0x110) is None and ranges.find(0xFF) is None and ranges.find("x") is None
    # touching, same label: merged
    merged = ranges.add(0x110, 0x120, "init")
    assert merged == HiddenRange(0x100, 0x120, "init") and len(ranges) == 1
    # touching, other label: kept apart
    ranges.add(0x120, 0x130, "other")
    assert [item.label for item in ranges] == ["init", "other"]
    assert ranges.total_bytes == 0x30
    # overlap with another label: the new label wins there
    ranges.add(0x118, 0x128, "new")
    assert ranges.ranges == (HiddenRange(0x100, 0x118, "init"), HiddenRange(0x118, 0x128, "new"),
                             HiddenRange(0x128, 0x130, "other"))
    check_invariants(ranges)


def test_add_inside_another_label_splits_it():
    ranges = RangeSet()
    ranges.add(0, 100, "outer")
    ranges.add(40, 60, "inner")
    assert ranges.ranges == (HiddenRange(0, 40, "outer"), HiddenRange(40, 60, "inner"), HiddenRange(60, 100, "outer"))


def test_remove_trims_and_splits():
    ranges = RangeSet()
    ranges.add(0, 100, "x")
    removed = ranges.remove(40, 60)
    assert removed == [HiddenRange(40, 60, "x")]
    assert ranges.ranges == (HiddenRange(0, 40, "x"), HiddenRange(60, 100, "x"))
    assert ranges.remove(200, 300) == []
    assert ranges.remove(30, 70) == [HiddenRange(30, 40, "x"), HiddenRange(60, 70, "x")]
    assert ranges.ranges == (HiddenRange(0, 30, "x"), HiddenRange(70, 100, "x"))


def test_remove_at_clear_overlapping_and_covers():
    ranges = RangeSet()
    ranges.add(0, 10, "a")
    ranges.add(10, 20, "b")
    ranges.add(30, 40, "a")
    assert ranges.overlapping(5, 35) == [HiddenRange(0, 10, "a"), HiddenRange(10, 20, "b"), HiddenRange(30, 40, "a")]
    assert ranges.overlapping(20, 30) == []
    assert ranges.overlapping(10, 11) == [HiddenRange(10, 20, "b")]
    assert ranges.covers(0, 20) and ranges.covers(5, 15) and not ranges.covers(15, 35) and not ranges.covers(25, 26)
    assert ranges.remove_at(15) == HiddenRange(10, 20, "b")
    assert ranges.remove_at(15) is None
    copy = ranges.copy()
    assert copy == ranges and copy is not ranges and ranges != "x"
    assert ranges.clear() == 2 and not ranges
    assert copy.ranges == (HiddenRange(0, 10, "a"), HiddenRange(30, 40, "a"))


def test_limit_is_enforced_without_partial_changes():
    ranges = RangeSet(max_ranges=2)
    ranges.add(0, 10, "a")
    ranges.add(20, 30, "b")
    before = ranges.ranges
    with pytest.raises(RangeError):
        ranges.add(40, 50, "c")
    with pytest.raises(RangeError):
        ranges.remove(3, 5)  # a split would make three ranges
    assert ranges.ranges == before
    ranges.add(10, 20, "a")  # merging keeps the count
    assert len(ranges) == 2
    for bad in (0, -1, True, 1.5):
        with pytest.raises(RangeError):
            RangeSet(max_ranges=bad)


def test_invalid_intervals_change_nothing():
    ranges = RangeSet()
    ranges.add(0, 4, "a")
    for start, end in ((5, 5), (6, 2), (-1, 3), (0, ADDRESS_LIMIT + 1)):
        with pytest.raises(RangeError):
            ranges.add(start, end, "z")
        with pytest.raises(RangeError):
            ranges.remove(start, end)
        with pytest.raises(RangeError):
            ranges.overlapping(start, end)
    assert ranges.ranges == (HiddenRange(0, 4, "a"),)


def test_top_of_the_address_space():
    ranges = RangeSet()
    ranges.add(ADDRESS_LIMIT - 16, ADDRESS_LIMIT, "top")
    assert ranges.find(ADDRESS_LIMIT - 1).label == "top"
    assert ranges.find(ADDRESS_LIMIT) is None


@pytest.mark.parametrize("seed", range(150))
def test_random_operations_match_the_brute_force_model(seed):
    rng = random.Random(seed)
    ranges = RangeSet()
    model = {}
    for _ in range(60):
        start = rng.randrange(SPACE)
        end = rng.randrange(start + 1, SPACE + 1)
        operation = rng.random()
        if operation < 0.55:
            label = rng.choice(LABELS)
            stored = ranges.add(start, end, label)
            for address in range(start, end):
                model[address] = label
            assert stored.label == label and stored.start <= start and end <= stored.end
        elif operation < 0.85:
            removed = ranges.remove(start, end)
            assert sum(item.size for item in removed) == sum(1 for a in range(start, end) if a in model)
            for address in range(start, end):
                model.pop(address, None)
        else:
            address = rng.randrange(SPACE)
            removed = ranges.remove_at(address)
            if address in model:
                assert removed is not None
                for covered in range(removed.start, removed.end):
                    assert model.pop(covered) == removed.label
            else:
                assert removed is None
        check_invariants(ranges)
        assert list(ranges.ranges) == decompose(model)
        for address in range(SPACE + 1):
            found = ranges.find(address)
            assert (found.label if found else None) == model.get(address)
        low = rng.randrange(SPACE)
        high = rng.randrange(low + 1, SPACE + 1)
        expected = [item for item in decompose(model) if item.start < high and low < item.end]
        assert ranges.overlapping(low, high) == expected
        assert ranges.covers(low, high) == all(address in model for address in range(low, high))


@pytest.mark.parametrize("seed", range(150))
def test_from_ranges_matches_the_first_covering_range(seed):
    rng = random.Random(1000 + seed)
    items = []
    for _ in range(rng.randrange(0, 12)):
        start = rng.randrange(SPACE)
        items.append(HiddenRange(start, rng.randrange(start + 1, SPACE + 1), rng.choice(LABELS)))
    ranges, adjusted = RangeSet.from_ranges(items)
    model = {}
    for item in sorted(items, key=lambda r: (r.start, -r.end, r.label)):
        for address in range(item.start, item.end):
            model.setdefault(address, item.label)
    check_invariants(ranges)
    assert list(ranges.ranges) == decompose(model)
    assert adjusted >= 0


def test_from_ranges_counts_adjustments_and_enforces_the_limit():
    ranges, adjusted = RangeSet.from_ranges([HiddenRange(0, 10, "a"), HiddenRange(5, 8, "b"),
                                             HiddenRange(9, 20, "b"), HiddenRange(20, 30, "b")])
    assert ranges.ranges == (HiddenRange(0, 10, "a"), HiddenRange(10, 30, "b"))
    assert adjusted == 2
    with pytest.raises(RangeError):
        RangeSet.from_ranges([HiddenRange(0, 1, "a"), HiddenRange(2, 3, "a")], max_ranges=1)
    with pytest.raises(RangeError):
        RangeSet.from_ranges([HiddenRange(3, 1, "a")])
    labelled, _ = RangeSet.from_ranges([HiddenRange(0, 1, "  spaced\nlabel ")])
    assert labelled.ranges[0].label == "spaced label"


def test_many_ranges_stay_sorted():
    ranges = RangeSet()
    rng = random.Random(7)
    starts = rng.sample(range(0, 1 << 20, 16), 2000)
    for start in starts:
        ranges.add(start, start + 8, "x")
    assert len(ranges) == 2000
    assert [item.start for item in ranges] == sorted(starts)
    for start in starts[:200]:
        assert ranges.find(start + 7).start == start
        assert ranges.find(start + 8) is None

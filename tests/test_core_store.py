"""The versioned metadata format: round trips and hostile input."""

from __future__ import annotations

import json

import pytest

from hidden_ranges.core.errors import HiddenRangesError, StoreError
from hidden_ranges.core.ranges import HiddenRange, RangeSet
from hidden_ranges.core.store import FORMAT_NAME, FORMAT_VERSION, MAX_TEXT, LoadResult, deserialize, serialize


def _sample():
    ranges = RangeSet()
    ranges.add(0x401000, 0x401020, "init")
    ranges.add(0x402000, 0x402010, "label with \"quotes\" and \u00e9")
    ranges.add((1 << 64) - 8, 1 << 64, "top")
    return ranges


def _payload(entries, **extra):
    payload = {"format": FORMAT_NAME, "version": FORMAT_VERSION, "ranges": entries}
    payload.update(extra)
    return json.dumps(payload)


def test_round_trip():
    ranges = _sample()
    text = serialize(ranges)
    assert text.isascii()
    assert json.loads(text)["version"] == 1 and json.loads(text)["format"] == "hidden-ranges"
    result = deserialize(text)
    assert result.ranges == ranges
    assert (result.skipped, result.over_limit, result.adjusted) == (0, 0, 0)
    assert result.warnings() == []
    assert deserialize(text.encode("utf-8")).ranges == ranges
    assert deserialize(serialize(RangeSet())).ranges == RangeSet()


@pytest.mark.parametrize("text", [
    None, 42, 1.5, ["x"], b"\xff\xfe",
    "", "not json", "[]", "{}", "null", "[" * 100000,
    json.dumps({"format": "other", "version": 1, "ranges": []}),
    json.dumps({"format": FORMAT_NAME, "ranges": []}),
    json.dumps({"format": FORMAT_NAME, "version": True, "ranges": []}),
    json.dumps({"format": FORMAT_NAME, "version": "1", "ranges": []}),
    json.dumps({"format": FORMAT_NAME, "version": 0, "ranges": []}),
    json.dumps({"format": FORMAT_NAME, "version": 2, "ranges": []}),
    json.dumps({"format": FORMAT_NAME, "version": 1, "ranges": {}}),
    json.dumps({"format": FORMAT_NAME, "version": 1}),
    '{"format": "hidden-ranges", "version": 1' + "1" * 50 + ', "ranges": []}',
])
def test_unusable_text_raises_store_error(text):
    with pytest.raises(StoreError):
        deserialize(text)
    assert issubclass(StoreError, HiddenRangesError)


def test_newer_version_is_refused_with_a_clear_message():
    with pytest.raises(StoreError, match="newer than this release"):
        deserialize(_payload([], version=FORMAT_VERSION + 1))


def test_oversized_text_is_refused():
    with pytest.raises(StoreError, match="larger than"):
        deserialize(" " * (MAX_TEXT + 1))


def test_malformed_entries_are_skipped_and_counted():
    entries = [
        [0x10, 0x20, "good"],
        [0x30, 0x20, "reversed"],
        [-1, 4, "negative"],
        [0, (1 << 64) + 1, "too high"],
        [True, 4, "bool"],
        [1, 2],
        "text",
        [1.0, 2, "float"],
        [5, 6, 7],
        {"start": 1, "end": 2, "label": "dict"},
        [0x40, 0x50, ""],
    ]
    result = deserialize(_payload(entries))
    assert result.ranges.ranges == (HiddenRange(0x10, 0x20, "good"), HiddenRange(0x40, 0x50, "hidden"))
    assert result.skipped == 9
    assert result.warnings() == ["9 malformed stored entries were skipped"]


def test_overlaps_and_limit_are_reported():
    result = deserialize(_payload([[0, 10, "a"], [5, 15, "b"], [20, 30, "c"], [40, 50, "d"]]), max_ranges=3)
    assert result.ranges.ranges == (HiddenRange(0, 10, "a"), HiddenRange(10, 15, "b"), HiddenRange(20, 30, "c"))
    assert result.over_limit == 1 and result.adjusted == 1
    notes = result.warnings()
    assert "1 stored entries past the limit of 3 ranges were not loaded" in notes
    assert "1 stored entries overlapped another range and were trimmed" in notes


def test_load_result_defaults():
    result = LoadResult(RangeSet())
    assert result.warnings() == []

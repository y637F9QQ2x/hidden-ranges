"""What save writes can always be read back, and reading is bounded by JSON values, not only characters.

Property: for every RangeSet the plugin can hold (at most MAX_RANGES ranges, labels cleaned to
MAX_LABEL characters of any script), ``serialize`` stays under ``MAX_TEXT`` and within the token
limit, and ``deserialize`` returns the same ranges.  Fault injection: texts made of many tiny JSON
values (the cheap-to-write, costly-to-parse shape) are refused before ``json.loads`` builds them.
"""

from __future__ import annotations

import json
import random

import pytest

from hidden_ranges.core import store
from hidden_ranges.core.errors import StoreError
from hidden_ranges.core.ranges import ADDRESS_LIMIT, MAX_LABEL, MAX_RANGES, HiddenRange, RangeSet
from hidden_ranges.core.store import (MAX_ENTRY_TEXT, MAX_TEXT, TOKENS_PER_ENTRY, deserialize, serialize,
                                      max_tokens)

ASTRAL = "\U0001f600"


def _header(entries: str) -> str:
    return '{"format":"hidden-ranges","version":1,"ranges":[' + entries + "]}"


def test_worst_case_entry_fits_the_per_entry_bound():
    """The longest entry serialize can write: top addresses, a full label of surrogate-pair characters."""
    ranges = RangeSet()
    ranges.add(ADDRESS_LIMIT - 2, ADDRESS_LIMIT, ASTRAL * (MAX_LABEL * 2))
    text = serialize(ranges)
    entry = text[len(_header("")) - 2:-2] + ","
    assert len(entry) <= MAX_ENTRY_TEXT
    assert MAX_TEXT >= MAX_RANGES * MAX_ENTRY_TEXT
    for label in ('"' * 500, "\\" * 500, "\u65e5" * 500, "\u00e9" * 500):
        one = RangeSet()
        one.add(ADDRESS_LIMIT - 2, ADDRESS_LIMIT, label)
        assert len(serialize(one)) - len(_header("")) + 1 <= MAX_ENTRY_TEXT
        assert deserialize(serialize(one)).ranges == one


def test_inspector_repro_non_ascii_labels_round_trip():
    """60 000 ranges with 200-character CJK labels serialized past the old 64 MiB cap and were unreadable."""
    label = "\u65e5\u672c" * 100
    entries = [HiddenRange(number * 16, number * 16 + 8, label) for number in range(60_000)]
    ranges, adjusted = RangeSet.from_ranges(entries)
    assert adjusted == 0
    text = serialize(ranges)
    assert len(text) > 64 * 1024 * 1024 and text.isascii()
    result = deserialize(text)
    assert result.ranges == ranges and result.warnings() == []


def test_property_random_sets_round_trip_within_bounds():
    rng = random.Random(1234)
    alphabet = ["a", " ", '"', "\\", "\u00e9", "\u65e5", ASTRAL, ",", "[", "{", ":", "\u2028", "\x00"]
    for _ in range(200):
        ranges = RangeSet()
        for _ in range(rng.randrange(0, 30)):
            start = rng.randrange(0, ADDRESS_LIMIT - 1)
            end = min(ADDRESS_LIMIT, start + rng.randrange(1, 1 << 20))
            ranges.add(start, end, "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 400))))
        text = serialize(ranges)
        assert text.isascii()
        assert len(text) <= len(ranges) * MAX_ENTRY_TEXT + store.HEADER_TEXT
        assert deserialize(text).ranges == ranges


def test_serialize_refuses_what_deserialize_would_refuse(monkeypatch):
    big, _ = RangeSet.from_ranges([HiddenRange(n * 2, n * 2 + 1, "x") for n in range(MAX_RANGES + 1)],
                                  MAX_RANGES + 5)
    with pytest.raises(StoreError, match="at most"):
        serialize(big)
    ranges = RangeSet()
    ranges.add(0, 4, "label")
    monkeypatch.setattr(store, "MAX_TEXT", 20)
    with pytest.raises(StoreError, match="reads back; nothing was stored"):
        serialize(ranges)


def test_serialize_cleans_labels_of_hand_made_ranges():
    ranges, _ = RangeSet.from_ranges([HiddenRange(0, 4, "ok")])
    ranges._ranges[0] = HiddenRange(0, 4, "x" * 10_000)  # bypassing the API on purpose
    text = serialize(ranges)
    assert len(text) < 1000
    assert len(deserialize(text).ranges.ranges[0].label) == MAX_LABEL


def test_full_limit_of_entries_is_within_the_max_tokens():
    entries = ",".join(f"[{n * 2},{n * 2 + 1},\"a,b[c{{d:e\"]" for n in range(MAX_RANGES))
    text = _header(entries)
    result = deserialize(text)
    assert len(result.ranges) == MAX_RANGES and result.over_limit == 0


@pytest.mark.parametrize("filler", ["[],", "0,", '"",', "{},", "[[[]]],", "null,", '"a":'])
def test_many_tiny_values_are_refused_before_parsing(monkeypatch, filler):
    """Fault injection: json.loads must never see a text with more values than the limit allows."""
    calls = []
    monkeypatch.setattr(store.json, "loads", lambda *args, **kwargs: calls.append(1))
    count = max_tokens() + 10
    text = _header(filler * count + "[0,1,\"z\"]")
    with pytest.raises(StoreError, match="JSON values"):
        deserialize(text)
    assert calls == []


def test_inspector_repro_empty_lists_are_refused_quickly():
    """The inspector's 64 MiB text of '[],' (22M lists, 1.37 GB when parsed) is refused by counting."""
    text = _header("[]," * 22_369_600 + '[0,1,"z"]')
    with pytest.raises(StoreError, match="more than .* JSON values"):
        deserialize(text)


def test_separators_inside_strings_do_not_count():
    """Labels full of separators take the exact walk and still load."""
    label = ",[{:" * 50
    count = max_tokens() // 200 + 1  # the quick estimate is over the limit, the exact count is not
    entries = ",".join(f'[{n * 2},{n * 2 + 1},"{label}"]' for n in range(count))
    text = _header(entries)
    assert sum(text.count(char) for char in ",[{:") > max_tokens()
    assert len(deserialize(text).ranges) == count


def test_separators_outside_strings_after_strings_are_counted():
    label = "x" * 10
    entries = ",".join(f'[{n},{n + 1},"{label}"]' for n in range(0, 2 * max_tokens(), 2))
    with pytest.raises(StoreError, match="JSON values"):
        deserialize(_header(entries))


def test_unterminated_string_in_the_exact_walk_is_a_store_error():
    text ='{"format":"hidden-ranges","version":1,"ranges":["' + ",[{:" * max_tokens()
    with pytest.raises(StoreError, match="not valid JSON"):
        deserialize(text)


def test_limit_scales_with_a_larger_range_limit():
    assert max_tokens(10) == max_tokens()
    assert max_tokens(MAX_RANGES * 2) == TOKENS_PER_ENTRY * MAX_RANGES * 2 + store.HEADER_TOKENS


@pytest.mark.parametrize("number", ["1." + "0" * 60, "1e" + "1" * 60])
def test_long_floats_are_refused(number):
    with pytest.raises(StoreError, match="not valid JSON"):
        deserialize(_header(f"[{number},2,\"x\"]"))


def test_short_floats_still_only_skip_their_entry():
    result = deserialize(_header('[1.5,2,"x"],[4,8,"y"]'))
    assert result.skipped == 1 and result.ranges.ranges == (HiddenRange(4, 8, "y"),)


def test_old_text_written_with_raw_non_ascii_is_read():
    text = json.dumps({"format": "hidden-ranges", "version": 1, "ranges": [[0, 4, "\u65e5\u672c"]]},
                      ensure_ascii=False)
    assert deserialize(text).ranges.ranges == (HiddenRange(0, 4, "\u65e5\u672c"),)


def _reference_clean_label(label):
    """clean_label without its fast path (the general rule, character by character)."""
    text = " ".join("".join(ch if ch.isprintable() else " " for ch in label[: MAX_LABEL * 4]).split())
    if not text:
        return "hidden"
    if len(text) > MAX_LABEL:
        text = text[: MAX_LABEL - 3].rstrip() + "..."
    return text


def test_clean_label_fast_path_matches_the_general_rule():
    from hidden_ranges.core.ranges import clean_label

    rng = random.Random(99)
    alphabet = ["a", " ", "  ", "\t", "\n", "\u3000", "\u00a0", "\u2028", "\x00", "\u65e5", ASTRAL, "\ud800", "."]
    for _ in range(3000):
        label = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 260)))
        assert clean_label(label) == _reference_clean_label(label), repr(label)


def test_text_that_ends_in_a_string_full_of_separators_is_walked_to_its_end():
    text = '"' + ",[{:" * max_tokens() + '"'
    with pytest.raises(StoreError, match="not a JSON object"):
        deserialize(text)

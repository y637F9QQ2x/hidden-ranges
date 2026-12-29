"""Seeded mutation fuzzing of everything that reads untrusted input.

Each target runs at least 2000 mutations.  The only failures allowed are the
core's own :class:`HiddenRangesError` types, and every result stays bounded.
These tests are functional: no assertion compares elapsed time.
"""

from __future__ import annotations

import json
import random

from hidden_ranges.core.errors import HiddenRangesError, StoreError
from hidden_ranges.core.padding import PROFILES, Gap, find_padding, leading_run, scan_gap, trailing_run
from hidden_ranges.core.ranges import MAX_LABEL, RangeSet
from hidden_ranges.core.render import KIND_CODE, KIND_DATA, KIND_OTHER, LineInfo, plan_lines
from hidden_ranges.core.store import deserialize, serialize

MUTATIONS = 2000


def _seed_text():
    ranges = RangeSet()
    for number in range(12):
        ranges.add(0x400000 + number * 0x40, 0x400010 + number * 0x40, f"range {number}")
    return serialize(ranges)


def _mutate(rng, data):
    data = bytearray(data)
    for _ in range(rng.randrange(1, 6)):
        choice = rng.random()
        if not data:
            data.extend(rng.randbytes(4))
            continue
        position = rng.randrange(len(data))
        if choice < 0.3:
            data[position] ^= 1 << rng.randrange(8)
        elif choice < 0.45:
            del data[position:]
        elif choice < 0.6:
            data[position:position] = rng.choice([b"9" * rng.randrange(1, 60), b"-", b"[", b"]", b"{", b"}", b",",
                                                  b'"', b"null", b"1e309", b"true", b"\xff"])
        elif choice < 0.75:
            del data[position:position + rng.randrange(1, 8)]
        elif choice < 0.9:
            data[position:position] = data[: rng.randrange(1, 64)]  # duplicate a stretch
        else:
            data[position] = rng.randrange(256)
    return bytes(data)


def test_fuzz_store_deserialize():
    rng = random.Random(20261228)
    seed = _seed_text().encode("utf-8")
    outcomes = {"ok": 0, "error": 0}
    for _ in range(MUTATIONS):
        sample = _mutate(rng, seed)
        text = sample if rng.random() < 0.3 else sample.decode("utf-8", "replace")
        try:
            result = deserialize(text, max_ranges=64)
        except StoreError:
            outcomes["error"] += 1
            continue
        outcomes["ok"] += 1
        assert len(result.ranges) <= 64
        items = result.ranges.ranges
        for item in items:
            assert 0 <= item.start < item.end <= 1 << 64 and 0 < len(item.label) <= MAX_LABEL
        for previous, current in zip(items, items[1:]):
            assert previous.end <= current.start
        assert deserialize(serialize(result.ranges)).ranges == result.ranges
    assert outcomes["ok"] and outcomes["error"]


def test_fuzz_store_structures():
    """Random JSON structures (not only byte mutations of a valid file)."""
    rng = random.Random(77)

    def value(depth):
        kind = rng.randrange(8 if depth < 4 else 5)
        if kind == 0:
            return rng.choice([0, 1, -1, 1 << 64, (1 << 64) + 1, 2 ** 70])
        if kind == 1:
            return rng.choice(["", "x", "hidden-ranges", "\u0000\u202e"])
        if kind == 2:
            return rng.choice([None, True, False, 1.5])
        if kind == 3:
            return [rng.randrange(0, 1 << 20), rng.randrange(0, 1 << 20), "l"]
        if kind == 4:
            return []
        if kind == 5:
            return [value(depth + 1) for _ in range(rng.randrange(0, 5))]
        return {rng.choice(["format", "version", "ranges", "x"]): value(depth + 1) for _ in range(rng.randrange(0, 4))}

    for _ in range(MUTATIONS):
        payload = {"format": "hidden-ranges", "version": rng.choice([1, 1, 1, 0, 2, "1", None])}
        payload["ranges"] = [value(0) for _ in range(rng.randrange(0, 20))]
        if rng.random() < 0.2:
            payload = value(0)
        try:
            result = deserialize(json.dumps(payload), max_ranges=8)
        except StoreError:
            continue
        assert len(result.ranges) <= 8


def test_fuzz_padding_detector():
    rng = random.Random(4242)
    profiles = list(PROFILES.values())
    alphabet = [b"\xcc", b"\x90", b"\x00", b"\x66", b"\x0f\x1f", b"\x2e", b"\x84", b"\x1f\x20\x03\xd5", b"\x00\xbf"]
    for _ in range(MUTATIONS):
        profile = rng.choice(profiles)
        pieces = [rng.choice(alphabet + list(profile.nops)) if rng.random() < 0.8 else rng.randbytes(1)
                  for _ in range(rng.randrange(0, 40))]
        data = b"".join(pieces)
        zero = rng.random() < 0.5
        lead = leading_run(data, profile, zero)
        trail = trailing_run(data, profile, zero)
        assert 0 <= lead[0] <= len(data) and 0 <= trail[0] <= len(data)
        start = rng.randrange(0, 1 << 32)
        size = len(data) + rng.choice([0, 0, 0, rng.randrange(0, 4096)])
        if size == 0:
            continue
        head = data if size == len(data) else data[: size // 2]
        tail = b"" if size == len(data) else data[-(size // 2):] if size // 2 else b""
        try:
            runs = scan_gap(Gap(start, start + size, head, tail, rng.random() < 0.8), profile, zero)
        except HiddenRangesError:
            continue
        for run in runs:
            assert start <= run.start < run.end <= start + size
        assert len(runs) <= 2
        scan = find_padding([Gap(start, start + size, head, tail)], profile, rng.randrange(1, 8), zero, max_runs=1)
        assert len(scan.runs) <= 1


def test_fuzz_render_plan():
    rng = random.Random(99)
    for _ in range(MUTATIONS):
        ranges = RangeSet(max_ranges=8)
        for _ in range(rng.randrange(0, 8)):
            start = rng.randrange(0, 0x200)
            try:
                ranges.add(start, start + rng.randrange(1, 0x80), rng.choice(["a", "b", "", "\x00", "x" * 300]))
            except HiddenRangesError:
                pass
        lines = [LineInfo(rng.choice([None, -1, True, 1 << 70, "x", rng.randrange(0, 0x280)]),
                          rng.choice([KIND_CODE, KIND_DATA, KIND_OTHER, "unknown"]))
                 for _ in range(rng.randrange(0, 60))]
        plan = plan_lines(lines, ranges)
        assert len(plan.steps) <= len(lines)
        kept = [step for step in plan.steps if isinstance(step, int)]
        assert len(kept) + sum(summary.lines for summary in plan.summaries) == len(lines)

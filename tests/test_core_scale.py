"""Many ranges and long line lists: the work always runs and is checked functionally.

The clock comparisons only run with ``HIDDEN_RANGES_PERF=1`` (shared CI runners
are too slow and too noisy for fixed budgets).
"""

from __future__ import annotations

import os
import random
import time

from hidden_ranges.core.padding import PROFILES, Gap, find_padding
from hidden_ranges.core.ranges import MAX_RANGES, RangeSet
from hidden_ranges.core.render import KIND_CODE, LineInfo, plan_lines
from hidden_ranges.core.store import deserialize, serialize

PERF = bool(os.environ.get("HIDDEN_RANGES_PERF"))


def _many(count):
    ranges = RangeSet()
    for number in range(count):
        ranges.add(number * 0x20, number * 0x20 + 0x10, f"r{number % 7}")
    return ranges


def test_the_full_range_limit_round_trips():
    started = time.perf_counter()
    ranges = _many(MAX_RANGES)
    assert len(ranges) == MAX_RANGES
    result = deserialize(serialize(ranges))
    assert result.ranges == ranges and not result.warnings()
    elapsed = time.perf_counter() - started
    if PERF:
        assert elapsed < 10.0


def test_lookups_and_plans_with_thousands_of_ranges():
    ranges = _many(10_000)
    rng = random.Random(3)
    lines = [LineInfo(address, KIND_CODE) for address in sorted(rng.randrange(0, 10_000 * 0x20) for _ in range(5000))]
    started = time.perf_counter()
    plan = plan_lines(lines, ranges)
    elapsed = time.perf_counter() - started
    hidden = sum(1 for line in lines if ranges.find(line.address) is not None)
    assert plan.hidden == hidden
    if PERF:
        assert elapsed < 1.0


def test_padding_scan_over_many_gaps():
    profile = PROFILES["x86_64"]
    gaps = [Gap(number * 0x40, number * 0x40 + 0x10, b"\xcc" * 0x10) for number in range(20_000)]
    started = time.perf_counter()
    scan = find_padding(gaps, profile)
    elapsed = time.perf_counter() - started
    assert len(scan.runs) == 20_000 and scan.total_bytes == 20_000 * 0x10
    if PERF:
        assert elapsed < 5.0

"""The line plan: which lines are kept and where summaries go."""

from __future__ import annotations

import random

import pytest

from hidden_ranges.core.ranges import HiddenRange, RangeSet
from hidden_ranges.core.render import (
    KIND_CODE,
    KIND_DATA,
    KIND_OTHER,
    LineInfo,
    RenderPlan,
    Summary,
    apply_plan,
    plan_lines,
    summary_text,
    summary_tokens,
)


def code(address):
    return LineInfo(address, KIND_CODE)


def data(address):
    return LineInfo(address, KIND_DATA)


def other(address=None):
    return LineInfo(address, KIND_OTHER)


def _ranges(*items):
    ranges = RangeSet()
    for start, end, label in items:
        ranges.add(start, end, label)
    return ranges


def _render(lines, ranges):
    plan = plan_lines(lines, ranges)
    return plan, apply_plan(plan, list(range(len(lines))), lambda summary, first: ("S", summary.range.label, first))


def test_nothing_hidden_keeps_every_line():
    lines = [code(0x10), other(), code(0x14)]
    plan, out = _render(lines, RangeSet())
    assert out == [0, 1, 2] and not plan.changed and plan.summaries == ()
    plan, out = _render(lines, _ranges((0x100, 0x200, "far")))
    assert out == [0, 1, 2] and not plan.changed


def test_a_run_becomes_one_summary_at_its_first_line():
    lines = [code(0x10), code(0x12), code(0x14), code(0x18), code(0x1C)]
    plan, out = _render(lines, _ranges((0x12, 0x1C, "middle")))
    assert out == [0, ("S", "middle", 1), 4]
    assert plan.hidden == 3 and plan.changed
    (summary,) = plan.summaries
    assert summary == Summary(HiddenRange(0x12, 0x1C, "middle"), 1, 3, 3, 0)
    assert summary.address == 0x12


def test_other_lines_between_hidden_lines_go_with_them():
    # a block boundary (blank line) and a label line inside the range are swallowed
    lines = [code(0x10), code(0x12), other(None), other(0x14), code(0x14), code(0x16), other(None), code(0x20)]
    plan, out = _render(lines, _ranges((0x12, 0x18, "x")))
    assert out == [0, ("S", "x", 1), 6, 7]
    assert plan.hidden == 5
    assert plan.summaries[0].lines == 5 and plan.summaries[0].instructions == 3


def test_header_before_the_first_hidden_line_stays():
    lines = [other(0x40), other(None), code(0x40), code(0x44)]
    plan, out = _render(lines, _ranges((0x40, 0x48, "fn")))
    assert out == [0, 1, ("S", "fn", 2)]


def test_other_lines_outside_the_range_end_the_run():
    lines = [code(0x10), other(0x30), code(0x12)]
    plan, out = _render(lines, _ranges((0x10, 0x20, "x")))
    assert out == [("S", "x", 0), 1, ("S", "x", 2)]
    assert len(plan.summaries) == 2


def test_adjacent_ranges_get_one_summary_each():
    lines = [code(0x10), code(0x14), code(0x18), code(0x1C)]
    plan, out = _render(lines, _ranges((0x10, 0x18, "a"), (0x18, 0x20, "b")))
    assert out == [("S", "a", 0), ("S", "b", 2)]


def test_a_fully_hidden_block_keeps_one_line():
    lines = [code(0x10), code(0x14)]
    plan, out = _render(lines, _ranges((0, 0x100, "all")))
    assert out == [("S", "all", 0)]


def test_data_lines_are_counted_separately_and_bad_addresses_ignored():
    lines = [data(0x10), data(0x20), code(0x30), LineInfo(-5, KIND_CODE), LineInfo(True, KIND_CODE),
             LineInfo(None, KIND_DATA)]
    plan, out = _render(lines, _ranges((0x10, 0x38, "mix")))
    assert out == [("S", "mix", 0), 3, 4, 5]
    summary = plan.summaries[0]
    assert summary.data_lines == 2 and summary.instructions == 1


def test_lines_sharing_an_address_count_once():
    lines = [code(0x10), code(0x10), code(0x12)]
    plan, _ = _render(lines, _ranges((0x10, 0x14, "x")))
    assert plan.summaries[0].instructions == 2 and plan.summaries[0].lines == 3


def test_trailing_other_lines_after_a_run_are_kept():
    lines = [code(0x10), other(None), other(0x11)]
    plan, out = _render(lines, _ranges((0x10, 0x20, "x")))
    assert out == [("S", "x", 0), 1, 2]


def test_summary_text_and_tokens():
    summary = Summary(HiddenRange(0x1000, 0x1020, "init"), 0, 9, 8, 0)
    assert summary_text(summary) == "... hidden 32 bytes / 8 instructions: init"
    assert summary_text(Summary(HiddenRange(0, 1, "x"), 0, 1, 1, 0)) == "... hidden 1 byte / 1 instruction: x"
    assert summary_text(Summary(HiddenRange(0, 64, "pad"), 0, 4, 0, 4)) == "... hidden 64 bytes / 4 data lines: pad"
    assert summary_text(Summary(HiddenRange(0, 2, "pad"), 0, 1, 0, 0)) == "... hidden 2 bytes: pad"
    tokens = summary_tokens(summary)
    assert "".join(text for _, text, _ in tokens) == "... hidden 32 bytes / 8 instructions: init [0x1000 - 0x1020]"
    assert [(kind, value) for kind, _, value in tokens if kind == "address"] == [("address", 0x1000),
                                                                                    ("address", 0x1020)]


@pytest.mark.parametrize("seed", range(60))
def test_random_plans_hide_exactly_the_content_in_ranges(seed):
    rng = random.Random(seed)
    ranges = RangeSet()
    for _ in range(rng.randrange(0, 4)):
        start = rng.randrange(0, 0x60)
        ranges.add(start, start + rng.randrange(1, 0x20), rng.choice("abc"))
    lines = []
    address = 0
    for _ in range(rng.randrange(0, 40)):
        kind = rng.choice([KIND_CODE, KIND_CODE, KIND_DATA, KIND_OTHER])
        lines.append(LineInfo(rng.choice([address, None]) if kind == KIND_OTHER else address, kind))
        address += rng.randrange(0, 5)
    plan = plan_lines(lines, ranges)
    assert isinstance(plan, RenderPlan)
    kept = [step for step in plan.steps if isinstance(step, int)]
    assert kept == sorted(kept) and len(set(kept)) == len(kept)
    summaries = plan.summaries
    assert len(kept) + sum(summary.lines for summary in summaries) == len(lines)
    assert plan.hidden == sum(summary.lines for summary in summaries)
    for index, line in enumerate(lines):
        if line.kind != KIND_OTHER and line.address is not None:
            assert (index in kept) == (ranges.find(line.address) is None)
    # each summary sits where its first hidden line was
    order = [step if isinstance(step, int) else step.position for step in plan.steps]
    assert order == sorted(order)

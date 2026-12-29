"""Regressions for defects found by running the plugin in real Binary Ninja 6.0 on notepad.exe and cmd.exe.

* MSVC's 10-byte NOP ``66 66 0F 1F 84 00 00 00 00 00`` (and the rest of the ``0x66`` ladder) is one filler
  token: its leading ``0x66`` was left unhidden and one gap became two ranges.
* A hex line is hidden only when one range covers all of its bytes; every range keeps exactly one summary
  even when it starts partway through a hex line or shares a hex line with another range (notepad: 5 of 521
  ranges showed no summary, cmd: 9 of 864), and bytes of no range stay visible.
* cmd.exe ``0x14003121b-0x14003121f`` (``90 00 00 00``, the tail of a dead ``mov`` after a ``jmp`` between
  two blocks of ONE function) was hidden as ``padding (mixed)``.
* The adapter docstring claimed undo works; Binary Ninja 6.0 does not undo ``store_metadata``.
* The default Hide Selection label used the raw (mangled) symbol name.
"""

from __future__ import annotations

import random
import re

import binaryninja as bn
import pytest

from hidden_ranges import bn_adapter
from hidden_ranges.core.padding import (
    KIND_INT3,
    KIND_NOP,
    PROFILES,
    Gap,
    PaddingRun,
    find_padding,
    inner_gaps,
    leading_run,
    scan_gap,
    trailing_run,
)
from hidden_ranges.core.ranges import RangeSet
from hidden_ranges.core.render import KIND_DATA, KIND_OTHER, LineInfo, Summary, join_neighbours, plan_lines

X64 = PROFILES["x86_64"]
X86 = PROFILES["x86"]
HEXDUMP = bn.LinearDisassemblyLineType.HexDumpLineType

NOP8 = b"\x0f\x1f\x84\x00\x00\x00\x00\x00"
#: The x86 multi-byte NOP ladder (Intel SDM / AMD optimisation guide forms, then MSVC's 0x66-prefixed forms).
LADDER = [
    b"\x90",
    b"\x66\x90",
    b"\x0f\x1f\x00",
    b"\x0f\x1f\x40\x00",
    b"\x0f\x1f\x44\x00\x00",
    b"\x66\x0f\x1f\x44\x00\x00",
    b"\x0f\x1f\x80\x00\x00\x00\x00",
    NOP8,
] + [b"\x66" * count + NOP8 for count in range(1, 8)]


# (1) the 10-byte MSVC NOP and the whole ladder


def test_msvc_ten_byte_nop_is_one_token():
    ten = b"\x66\x66\x0f\x1f\x84\x00\x00\x00\x00\x00"
    assert len(ten) == 10
    for profile in (X64, X86):
        assert ten in profile.nops
        assert leading_run(ten, profile) == (10, KIND_NOP)
        assert trailing_run(ten, profile) == (10, KIND_NOP)
        assert leading_run(ten + b"\x55", profile) == (10, KIND_NOP)
        assert trailing_run(b"\x55" + ten, profile) == (10, KIND_NOP)


@pytest.mark.parametrize("nop", LADDER, ids=lambda nop: f"{len(nop)}-bytes")
def test_every_ladder_nop_is_whole_filler(nop):
    for profile in (X64, X86):
        assert leading_run(nop, profile) == (len(nop), KIND_NOP)
        assert trailing_run(nop, profile) == (len(nop), KIND_NOP)
        # also next to other bytes on either side: the whole NOP, never only its tail
        assert leading_run(nop + b"\x55\x8b\xec", profile) == (len(nop), KIND_NOP)
        assert trailing_run(b"\xc3\x48\x8b" + nop, profile) == (len(nop), KIND_NOP)
    assert len(nop) <= 15  # the x86 instruction length limit


def test_ladder_sequence_is_one_run_and_one_range():
    # every ladder form back to back between two functions, starting with the double-0x66 lead
    filler = b"".join([LADDER[9]] + LADDER + [b"\xcc" * 3])
    gap = Gap(0x1000, 0x1000 + len(filler), filler)
    assert scan_gap(gap, X64) == [PaddingRun(0x1000, 0x1000 + len(filler), "mixed")]
    # inside a gap that also holds other bytes: the run after the function still starts at its first 0x66
    data = LADDER[9] + b"\xcc\xcc" + b"\x48\x8d\x05\x11\x22\x33\x44" + b"\xcc" * 4
    runs = scan_gap(Gap(0x2000, 0x2000 + len(data), data), X64)
    assert runs[0] == PaddingRun(0x2000, 0x200C, "mixed") and runs[-1].end == 0x2000 + len(data)


def test_ten_byte_nop_gap_is_one_range_in_the_adapter():
    # the notepad.exe shape: ret, then 66 66 0F 1F 84 00 00 00 00 00 up to the next function
    body = b"\x55\x48\x8b\xec\x90\x90\x5d\xc3"
    ten = b"\x66\x66\x0f\x1f\x84\x00\x00\x00\x00\x00"
    data = body + ten + body + b"\xcc" * 8 + body
    bv = bn.BinaryView(data, 0x1000, arch=bn.Architecture["x86_64"])
    bv.add_function(0x1000, 0x1008, "a")
    bv.add_function(0x1012, 0x101A, "b")
    bv.add_function(0x1022, 0x102A, "c")
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(min_size=4))
    assert [(run.start, run.end, run.kind) for run in scan.runs] == [
        (0x1008, 0x1012, KIND_NOP), (0x101A, 0x1022, KIND_INT3)]


# (2) one summary per range, unhidden bytes stay visible


def hexline(address, end):
    return LineInfo(address, KIND_DATA, end)


def _ranges(*items):
    ranges = RangeSet()
    for start, end in items:
        ranges.add(start, end, f"r{start:x}")
    return ranges


def _summaries(plan):
    return [step.range.start for step in plan.steps if isinstance(step, Summary)]


def test_two_ranges_inside_one_hex_line_both_get_a_summary_and_the_line_stays():
    lines = [hexline(0x1000, 0x1010), hexline(0x1010, 0x1020)]
    ranges = _ranges((0x1002, 0x1006), (0x1009, 0x100C))
    plan = plan_lines(lines, ranges)
    assert plan.steps[0] == 0 and plan.steps[-1] == 1  # both lines visible
    assert _summaries(plan) == [0x1002, 0x1009]
    assert plan.changed and plan.hidden == 0


def test_line_starting_inside_one_range_does_not_swallow_the_next_range():
    # notepad.exe 0x140027437 shape: the hex line starts in range A, holds unhidden bytes, then all of range B
    lines = [hexline(0x1000, 0x1010), hexline(0x1010, 0x1020), hexline(0x1020, 0x1030)]
    ranges = _ranges((0x1000, 0x1014), (0x1017, 0x101C))
    plan = plan_lines(lines, ranges)
    assert _summaries(plan) == [0x1000, 0x1017]
    assert 1 in plan.steps and 2 in plan.steps and 0 not in plan.steps  # line 0 hidden, A's tail line visible
    assert plan.hidden == 1


def test_range_starting_partway_through_a_line_gets_its_summary_at_its_first_hidden_line():
    lines = [hexline(0x1000, 0x1010), hexline(0x1010, 0x1020), hexline(0x1020, 0x1030)]
    plan = plan_lines(lines, _ranges((0x1007, 0x1020)))
    summary = plan.summaries[0]
    assert len(plan.summaries) == 1 and summary.position == 1 and summary.lines == 1
    assert plan.steps == (0, summary, 2)


def test_range_ending_partway_through_a_line_gets_its_summary_there():
    lines = [hexline(0x1000, 0x1010), hexline(0x1010, 0x1020)]
    plan = plan_lines(lines, _ranges((0x1007, 0x1018)))
    assert len(plan.summaries) == 1
    assert plan.steps[0] == 0 and plan.steps[1] == 1 and plan.summaries[0].position == 1


def test_lines_without_an_end_keep_the_address_rule():
    plan = plan_lines([LineInfo(0x1000, KIND_DATA), LineInfo(0x1010, KIND_DATA)], _ranges((0x1000, 0x1004)))
    assert plan.hidden == 1 and len(plan.summaries) == 1
    # an end at or before the address is ignored too
    plan = plan_lines([LineInfo(0x1000, KIND_DATA, 0x1000)], _ranges((0x1000, 0x1004)))
    assert plan.hidden == 1


def test_join_neighbours_keeps_a_summary_whose_range_only_ends_in_the_object_above():
    # the object above holds the first 9 bytes of the range on a visible line and no summary of it
    lines = [hexline(0x1010, 0x1020)]
    ranges = _ranges((0x1007, 0x1020))
    plan = plan_lines(lines, ranges)
    assert len(join_neighbours(plan, lines, 0x1000, None).summaries) == 1


def _hex_object(bv, start, end):
    return bn.LinearViewObject(name="Hex line", start=start, end=end), [
        bn.LinearDisassemblyLine(HEXDUMP, None, None, bn.DisassemblyTextLine(
            [bn.InstructionTextToken(bn.InstructionTextTokenType.TextToken, f"{start:x}")], start), bv)]


def _render(layer, objects):
    out = []
    for index, (obj, lines) in enumerate(objects):
        prev = objects[index - 1][0] if index else None
        following = objects[index + 1][0] if index + 1 < len(objects) else None
        out.extend(layer.apply_to_linear_view_object(obj, prev, following, lines))
    return out


_SUMMARY = re.compile(r"\[(0x[0-9a-f]+) - (0x[0-9a-f]+)\]")


def _check_rendering(bv, layer, bounds):
    """Every range drawn shows exactly one summary; every byte of no range is on a visible line."""
    objects = [_hex_object(bv, start, end) for start, end in bounds]
    out = _render(layer, objects)
    ranges = bn_adapter.state_for(bv).ranges
    starts = [int(m.group(1), 16) for m in (_SUMMARY.search(str(line)) for line in out) if m]
    low, high = bounds[0][0], bounds[-1][1]
    drawn = [item for item in ranges if item.start < high and item.end > low]
    assert sorted(starts) == sorted(item.start for item in drawn), (starts, drawn)
    visible = {line.contents.address for line in out if not _SUMMARY.search(str(line))}
    for start, end in bounds:
        if start not in visible:
            owners = ranges.overlapping(start, end)
            assert len(owners) == 1 and owners[0].start <= start and end <= owners[0].end, (start, end, owners)


def test_linear_view_ranges_sharing_hex_lines_each_show_one_summary():
    layer = bn_adapter.make_render_layer_class()()
    bv = bn.BinaryView(b"\xcc" * 0x100, 0x1000, arch=bn.Architecture["x86_64"])
    bounds = [(address, address + 0x10) for address in range(0x1000, 0x1060, 0x10)]
    # A starts on the first line and ends partway through the third, B lies inside the third, C starts in the
    # fourth line and goes on through the fifth into the sixth
    for start, end in ((0x1000, 0x1024), (0x1027, 0x102B), (0x1035, 0x1058)):
        bn_adapter.hide(bv, start, end, f"r{start:x}")
    _check_rendering(bv, layer, bounds)


def test_linear_view_single_summary_property():
    layer = bn_adapter.make_render_layer_class()()
    rng = random.Random(20261229)
    for _ in range(150):
        bv = bn.BinaryView(b"\xcc" * 0x200, 0x1000, arch=bn.Architecture["x86_64"])
        address, bounds = 0x1000, []
        while address < 0x1100:
            size = rng.choice([1, 2, 7, 16, 16, 16])
            bounds.append((address, address + size))
            address += size
        position = 0x1000 + rng.randrange(8)
        while position < 0x1100:
            size = rng.randrange(1, 40)
            bn_adapter.hide(bv, position, position + size, f"r{position:x}")
            position += size + rng.randrange(1, 20)
        _check_rendering(bv, layer, bounds)


def test_data_line_ends_come_from_the_next_line_or_the_object_end():
    obj = bn.LinearViewObject(name="Data", start=0x2000, end=0x2030)
    infos = [LineInfo(0x2000, KIND_DATA), LineInfo(0x2000, KIND_DATA), LineInfo(None, KIND_OTHER),
             LineInfo(0x2010, KIND_DATA), LineInfo(0x2008, KIND_DATA), LineInfo(0x2020, KIND_DATA)]
    ends = [info.end for info in bn_adapter._with_data_ends(infos, obj)]
    # 0x2010 is out of order (a higher address above a lower one): it keeps the address rule
    assert ends == [0x2008, 0x2008, None, None, 0x2020, 0x2030]
    ends = [info.end for info in bn_adapter._with_data_ends([LineInfo(0x2000, KIND_DATA)], object())]
    assert ends == [None]

    class Broken:
        @property
        def end(self):
            raise RuntimeError("no end")

    assert bn_adapter._with_data_ends([LineInfo(0x2000, KIND_DATA)], Broken())[0].end is None


# (3) dead code between two blocks of one function is not padding

#: cmd.exe 0x14003121b shape: jmp, then a dead "mov dword [rip+x], 0x90" whose last bytes are 90 00 00 00
DEAD_MOV = b"\xc7\x05\x11\x22\x33\x44\x90\x00\x00\x00"


def test_inner_gaps_are_found_by_owner():
    owned = [(0x1000, 0x1010, 1), (0x101A, 0x1030, 1), (0x1040, 0x1050, 2), (0x1060, 0x1070, 3)]
    gaps = [(0x1010, 0x101A), (0x1030, 0x1040), (0x1050, 0x1060)]
    assert inner_gaps(gaps, owned) == {(0x1010, 0x101A)}
    assert inner_gaps(gaps, []) == set()


def test_inner_gap_tail_of_a_dead_instruction_is_not_padding():
    gap = Gap(0x1010, 0x101A, DEAD_MOV)
    assert scan_gap(gap, X64) == [PaddingRun(0x1016, 0x101A, "mixed")]  # between two functions: kept as before
    assert scan_gap(Gap(0x1010, 0x101A, DEAD_MOV, inner=True), X64) == []
    # the int3/NOP run right after the earlier block is still padding; zero bytes there are not
    filler = b"\xcc" * 6 + DEAD_MOV
    assert scan_gap(Gap(0x1000, 0x1000 + len(filler), filler, inner=True), X64) == [PaddingRun(0x1000, 0x1006,
                                                                                                 KIND_INT3)]
    zeros = b"\x00" * 8 + DEAD_MOV
    assert scan_gap(Gap(0x1000, 0x1000 + len(zeros), zeros, inner=True), X64) == []
    whole = b"\xcc" * 8
    assert scan_gap(Gap(0x1000, 0x1008, whole, inner=True), X64) == [PaddingRun(0x1000, 0x1008, KIND_INT3)]
    scan = find_padding([Gap(0x1010, 0x101A, DEAD_MOV, inner=True)], X64)
    assert scan.runs == () and scan.complete


def test_adapter_skips_dead_code_tail_inside_one_function():
    head = b"\x55\x48\x8b\xec\x5d\xe9\x00\x00\x00\x00"  # ... jmp
    tail = b"\x48\x31\xc0\x5d\xc3\xcc\xcc\xcc\xcc\xcc"
    data = head + DEAD_MOV + tail + b"\x55\x48\x8b\xec\x5d\xc3"
    bv = bn.BinaryView(data, 0x140031200, arch=bn.Architecture["x86_64"])
    bv.add_function(0x140031200, 0x14003121E, "f", ranges=[(0x140031200, 0x14003120A), (0x140031214, 0x140031219)])
    bv.add_function(0x14003121E, 0x140031224, "g")
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(min_size=4))
    assert [(run.start, run.end, run.kind) for run in scan.runs] == [(0x140031219, 0x14003121E, KIND_INT3)]
    assert scan.complete
    # the same bytes between two different functions are still examined as before
    other = bn.BinaryView(data, 0x140031200, arch=bn.Architecture["x86_64"])
    other.add_function(0x140031200, 0x14003120A, "f")
    other.add_function(0x140031214, 0x140031219, "f2")
    other.add_function(0x14003121E, 0x140031224, "g")
    runs = bn_adapter.scan_padding(other, bn_adapter.PaddingOptions(min_size=4)).runs
    assert (0x140031210, 0x140031214, "mixed") in [(run.start, run.end, run.kind) for run in runs]


# (4) undo is not claimed; (5) readable default labels


def test_adapter_does_not_claim_undo():
    text = " ".join(bn_adapter.__doc__.split())
    assert "Undo is NOT supported" in text
    assert "an undo is picked up" not in text
    for function in (bn_adapter.save, bn_adapter._write):
        assert "one undo step" not in " ".join(function.__doc__.split())


def test_default_label_uses_the_demangled_short_name():
    bv = bn.BinaryView(b"\x90" * 0x100, 0x1000, arch=bn.Architecture["x86_64"])
    bv.add_function(0x1000, 0x1040, "CCmdApp::Run", raw_name="?Run@CCmdApp@@QEAAHXZ")
    assert bv.get_symbol_at(0x1000).name == "?Run@CCmdApp@@QEAAHXZ"  # the real API's raw name
    assert bn_adapter.default_label(bv, 0x1000) == "CCmdApp::Run"
    assert bn_adapter.default_label(bv, 0x1010) == "in CCmdApp::Run"
    long_name = "std::basic_string<wchar_t,std::char_traits<wchar_t>,std::allocator<wchar_t> >::_Reallocate_grow_by"
    bv.add_symbol(0x1080, long_name, raw_name="??$_Reallocate_grow_by@V<lambda_1>@@" + "x" * 120)
    label = bn_adapter.default_label(bv, 0x1080)
    assert len(label) == bn_adapter.MAX_DEFAULT_LABEL and label.endswith("...") and label.startswith("std::")


def test_default_label_falls_back_to_the_raw_name():
    class Symbol:
        short_name = ""
        full_name = None

        @property
        def name(self):
            return "raw_only"

    class Failing:
        @property
        def short_name(self):
            raise RuntimeError("no demangler")

        name = "fallback"

    class View:
        def __init__(self, symbol):
            self.symbol = symbol

        def get_symbol_at(self, address):
            return self.symbol

        def get_functions_containing(self, address):
            return []

    assert bn_adapter.default_label(View(Symbol()), 0) == "raw_only"
    assert bn_adapter.default_label(View(Failing()), 0) == "fallback"

    class Nameless:
        short_name = full_name = name = ""

    class FunctionView(View):
        def get_functions_containing(self, address):
            class Function:
                symbol = None
                name = "sub_1000"

            return [Function()]

    assert bn_adapter.default_label(FunctionView(Nameless()), 0) == "in sub_1000"
    assert bn_adapter.default_label(View(Nameless()), 0) == "hidden"


def test_range_going_on_past_the_last_line_is_summarized_unless_the_object_below_shows_it():
    lines = [hexline(0x1000, 0x1010)]
    ranges = _ranges((0x1007, 0x1040))
    assert _summaries(plan_lines(lines, ranges)) == [0x1007]  # nothing below: summarized here
    assert _summaries(plan_lines(lines, ranges, next_start=0x1010)) == []  # the object below holds it
    assert _summaries(plan_lines(lines, ranges, next_start=0x1050)) == [0x1007]  # the object below is past it

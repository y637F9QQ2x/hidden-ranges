"""The Binary Ninja glue, against the stand-in package."""

from __future__ import annotations

import json

import binaryninja as bn
import pytest

from hidden_ranges import bn_adapter
from hidden_ranges.core.errors import RangeError, StoreError
from hidden_ranges.core.padding import PaddingRun
from hidden_ranges.core.ranges import HiddenRange, RangeSet

CODE = bn.LinearDisassemblyLineType.CodeDisassemblyLineType
BLANK = bn.LinearDisassemblyLineType.BlankLineType
HEXDUMP = bn.LinearDisassemblyLineType.HexDumpLineType
HEADER = bn.LinearDisassemblyLineType.FunctionHeaderLineType


def _view(size=0x100, start=0x1000, data=None, arch="x86_64"):
    return bn.BinaryView(data if data is not None else b"\x90" * size, start, arch=bn.Architecture[arch])


def _text(address, text="insn"):
    return bn.DisassemblyTextLine([bn.InstructionTextToken(bn.InstructionTextTokenType.InstructionToken, text)],
                                  address)


def _linear(view, function, block, line_type, address, text="insn"):
    return bn.LinearDisassemblyLine(line_type, function, block, _text(address, text), view)


def _summary_texts(lines):
    return ["".join(token.text for token in line.tokens) for line in lines]


# state


def test_empty_state_and_round_trip():
    bv = _view()
    state = bn_adapter.state_for(bv)
    assert not state.ranges and state.revision is None and not state.shown and state.error is None
    stored = bn_adapter.hide(bv, 0x1010, 0x1020, "init")
    assert stored == HiddenRange(0x1010, 0x1020, "init")
    assert bv.transactions == 1
    payload = json.loads(bv.metadata[bn_adapter.STATE_KEY])
    assert payload == {"format": "hidden-ranges", "version": 1, "ranges": [[0x1010, 0x1020, "init"]]}
    revision = bv.metadata[bn_adapter.REVISION_KEY]
    assert isinstance(revision, str) and len(revision) == 32
    # a fresh cache (another session of the same database) reads the same ranges back
    bn_adapter.forget(bv)
    again = bn_adapter.state_for(bv)
    assert again.ranges.ranges == (stored,) and again.revision == revision
    assert bn_adapter.state_for(bv) is again  # cached while the revision is unchanged


def test_an_undo_of_the_metadata_is_picked_up():
    bv = _view()
    bn_adapter.hide(bv, 0x1010, 0x1020, "one")
    before = dict(bv.metadata)
    bn_adapter.hide(bv, 0x1040, 0x1050, "two")
    assert len(bn_adapter.state_for(bv).ranges) == 2
    bv.metadata.clear()
    bv.metadata.update(before)  # what an undo of the second transaction restores
    assert [item.label for item in bn_adapter.state_for(bv).ranges] == ["one"]


def test_corrupt_state_is_never_overwritten():
    bv = _view()
    bv.metadata[bn_adapter.STATE_KEY] = "{not json"
    state = bn_adapter.state_for(bv)
    assert state.error and not state.ranges
    assert any(level == "warn" and "could not be read" in text for level, text in bn.LOG)
    with pytest.raises(StoreError, match="Unhide All"):
        bn_adapter.hide(bv, 0x1000, 0x1004, "x")
    assert bv.metadata[bn_adapter.STATE_KEY] == "{not json"
    bn_adapter.discard_unreadable(bv)
    assert bn_adapter.STATE_KEY not in bv.metadata
    assert bn_adapter.state_for(bv).error is None
    bn_adapter.hide(bv, 0x1000, 0x1004, "x")
    assert len(bn_adapter.state_for(bv).ranges) == 1


def test_newer_format_is_left_alone():
    bv = _view()
    bv.metadata[bn_adapter.STATE_KEY] = json.dumps({"format": "hidden-ranges", "version": 9, "ranges": []})
    assert "newer" in bn_adapter.state_for(bv).error


def test_repaired_state_logs_what_was_dropped():
    bv = _view()
    bv.metadata[bn_adapter.STATE_KEY] = json.dumps(
        {"format": "hidden-ranges", "version": 1, "ranges": [[1, 2, "a"], "junk", [1, 3, "b"]]})
    state = bn_adapter.state_for(bv)
    assert state.ranges.ranges == (HiddenRange(1, 3, "b"),)  # the longer range starting first wins
    warnings = [text for level, text in bn.LOG if level == "warn"]
    assert any("1 malformed stored entries were skipped" in text for text in warnings)
    assert any("1 stored entries overlapped another range and were trimmed" in text for text in warnings)


def test_metadata_that_cannot_be_queried():
    class Broken(bn.BinaryView):
        def query_metadata(self, key):
            raise RuntimeError("boom")

    bv = Broken(b"\x00" * 4)
    state = bn_adapter.state_for(bv)
    assert not state.ranges
    assert sum("could not read metadata" in text for _, text in bn.LOG) == 2  # one line per key, logged once
    bn_adapter.state_for(bv)
    assert sum("could not read metadata" in text for _, text in bn.LOG) == 2


def test_view_key_without_a_file():
    class Bare:
        pass

    bare = Bare()
    assert bn_adapter.view_key(bare) == ("object", id(bare))
    bv = _view()
    assert bn_adapter.view_key(bv) == ("session", bv.file.session_id)


def test_save_without_an_undo_api():
    class NoUndo(bn.BinaryView):
        undoable_transaction = None

    bv = NoUndo(b"\x00" * 16, 0)
    ranges = RangeSet()
    ranges.add(0, 4, "x")
    bn_adapter.save(bv, ranges)
    assert bn_adapter.STATE_KEY in bv.metadata and bv.transactions == 0


# operations


def test_hide_unhide_and_refresh():
    bv = _view()
    inside = bv.add_function(0x1000, 0x1040, "main")
    outside = bv.add_function(0x1080, 0x10A0, "other")
    bn_adapter.hide(bv, 0x1010, 0x1020, "x")
    assert inside.updates_required == 1 and outside.updates_required == 0 and bv.analysis_updates == 1
    assert bn_adapter.unhide_at(bv, 0x1500) is None
    removed = bn_adapter.unhide_at(bv, 0x1018)
    assert removed == HiddenRange(0x1010, 0x1020, "x")
    assert not bn_adapter.state_for(bv).ranges
    assert inside.updates_required == 2
    assert bn_adapter.unhide_all(bv) == 0
    bn_adapter.hide(bv, 0x1000, 0x1004, "a")
    bn_adapter.hide(bv, 0x1090, 0x1094, "b")
    assert bn_adapter.unhide_all(bv) == 2
    assert not bn_adapter.state_for(bv).ranges
    assert outside.updates_required == 2


def test_hide_rejects_bad_ranges_and_keeps_state():
    bv = _view()
    with pytest.raises(RangeError):
        bn_adapter.hide(bv, 0x1010, 0x1010, "x")
    assert bn_adapter.STATE_KEY not in bv.metadata


def test_toggle_keeps_ranges_and_survives_saves():
    bv = _view()
    bn_adapter.hide(bv, 0x1010, 0x1020, "x")
    assert bn_adapter.set_shown(bv, True).shown
    bn_adapter.hide(bv, 0x1030, 0x1040, "y")
    state = bn_adapter.state_for(bv)
    assert state.shown and len(state.ranges) == 2
    bn_adapter.forget(bv)
    assert not bn_adapter.state_for(bv).shown  # the toggle is not stored with the view
    assert not bn_adapter.set_shown(bv, False).shown


def test_refresh_tolerates_failures():
    class Failing(bn.BinaryView):
        @property
        def functions(self):
            raise RuntimeError("no functions")

        def update_analysis(self):
            raise RuntimeError("no analysis")

    bv = Failing(b"\x00" * 16)
    bn_adapter.refresh(bv, [(0, 4)])
    bn_adapter.refresh(bv, [])
    warnings = [text for level, text in bn.LOG if level == "warn"]
    assert any("could not mark functions" in text for text in warnings)
    assert any("could not request a redraw" in text for text in warnings)


def test_default_label_and_view_name():
    bv = _view()
    bv.add_function(0x1000, 0x1040, "main")
    bv.add_symbol(0x1020, "loop_head")
    assert bn_adapter.default_label(bv, 0x1000) == "main"
    assert bn_adapter.default_label(bv, 0x1020) == "loop_head"
    assert bn_adapter.default_label(bv, 0x1010) == "in main"
    assert bn_adapter.default_label(bv, 0x1080) == "hidden"
    assert bn_adapter.view_name(bv) == "sample.bin"

    class Broken:
        def get_symbol_at(self, address):
            raise RuntimeError("x")

    assert bn_adapter.default_label(Broken(), 0) == "hidden"
    assert bn_adapter.view_name(Broken()) == "this view"


def test_block_bounds():
    bv = _view()
    bv.add_function(0x1000, 0x1040, "main", blocks=[(0x1000, 0x1010), (0x1010, 0x1040)])
    assert bn_adapter.block_bounds(bv, 0x1014) == (0x1010, 0x1040)
    assert bn_adapter.block_bounds(bv, 0x1090) is None

    class Broken:
        def get_basic_blocks_at(self, address):
            raise RuntimeError("x")

    assert bn_adapter.block_bounds(Broken(), 0) is None


def test_hide_runs_stops_at_the_limit(monkeypatch):
    bv = _view()
    runs = [PaddingRun(0x1000 + 0x10 * number, 0x1008 + 0x10 * number, "int3") for number in range(5)]
    original = RangeSet.__init__

    def small(self, max_ranges=3):
        original(self, 3)

    monkeypatch.setattr(RangeSet, "__init__", small)
    hidden, missed = bn_adapter.hide_runs(bv, runs)
    assert (hidden, missed) == (3, 2)
    assert any("only 3 of 5 padding runs were hidden" in text for level, text in bn.LOG if level == "warn")
    monkeypatch.setattr(RangeSet, "__init__", original)
    assert bn_adapter.hide_runs(bv, []) == (0, 0)


def test_report_lines():
    bv = _view()
    bn_adapter.hide(bv, 0x1010, 0x1020, "x")
    markdown, plain, lines = bn_adapter.report(bv)
    assert "| [0x1010](binaryninja://?expr=0x1010) | 0x1020 | 16 | x |" in markdown
    assert "0x1010-0x1020  16 bytes  x" in plain
    assert lines == ["0x1010-0x1020  16 bytes  x"]


def test_report_log_lines_are_capped_with_a_count(monkeypatch):
    bv = _view()
    for number in range(4):
        bn_adapter.hide(bv, 0x1000 + number * 0x10, 0x1004 + number * 0x10, f"r{number}")
    monkeypatch.setattr(bn_adapter, "MAX_LOG_LINES", 2)
    _, _, lines = bn_adapter.report(bv)
    assert len(lines) == 3 and lines[-1] == "... and 2 more ranges (see the report)"


# padding scan


def _padded_view():
    """Three functions separated by int3 padding, a NOP run and a gap holding a variable."""
    data = bytearray(b"\x55" * 0x100)
    data[0x10:0x20] = b"\xcc" * 0x10  # main .. second
    data[0x30:0x34] = b"\x0f\x1f\x40\x00"  # second .. third
    data[0x34:0x40] = b"\x55" * 0x0C
    data[0x40:0x48] = b"\xcc" * 8  # third .. fourth, holds a variable at 0x1048
    bv = bn.BinaryView(bytes(data), 0x1000, arch=bn.Architecture["x86_64"])
    bv.add_function(0x1000, 0x1010, "main")
    bv.add_function(0x1020, 0x1030, "second")
    bv.add_function(0x1080, 0x1090, "fourth")
    bv.add_function(0x1050, 0x1060, "third_tail", ranges=[(0x1034, 0x1040), (0x1050, 0x1060)])
    bv.add_data_var(0x1048)
    return bv


def test_scan_padding_finds_runs_next_to_functions():
    bv = _padded_view()
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(min_size=4))
    assert [(run.start, run.end, run.kind) for run in scan.runs] == [
        (0x1010, 0x1020, "int3"), (0x1030, 0x1034, "nop"), (0x1040, 0x1048, "int3")]
    assert scan.gaps == 4 and not scan.truncated
    assert any("3 padding runs" in text for level, text in bn.LOG if level == "info")
    hidden, _ = bn_adapter.hide_runs(bv, scan.runs)
    assert hidden == 3
    labels = [item.label for item in bn_adapter.state_for(bv).ranges]
    assert labels == ["padding (int3)", "padding (nop)", "padding (int3)"]
    again = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(min_size=4))
    assert not again.runs and again.already_hidden == 3


def test_scan_padding_respects_symbols_threshold_and_segments():
    bv = _padded_view()
    bv.add_symbol(0x1018, "jump_table")
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(min_size=8))
    assert [(run.start, run.end) for run in scan.runs] == [(0x1010, 0x1018), (0x1040, 0x1048)]
    data_only = bn.BinaryView(b"\xcc" * 0x40, 0, arch=bn.Architecture["x86_64"],
                              segments=[bn.Segment(0, 0x40, bn.SegmentFlag.SegmentReadable)])
    data_only.add_function(0, 0x10, "a")
    data_only.add_function(0x20, 0x30, "b")
    assert not bn_adapter.scan_padding(data_only, bn_adapter.PaddingOptions()).runs


def test_scan_padding_reads_large_gaps_at_both_ends():
    data = b"\x55" * 0x10 + b"\xcc" * 0x20 + b"\x11" * 0x100 + b"\x00" * 0x30 + b"\x55" * 0x10
    bv = bn.BinaryView(data, 0, arch=bn.Architecture["x86_64"])
    bv.add_function(0, 0x10, "a")
    bv.add_function(len(data) - 0x10, len(data), "b")
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(min_size=4, max_gap_read=0x40))
    assert [(run.start, run.end, run.kind) for run in scan.runs] == [(0x10, 0x30, "int3"), (0x130, 0x160, "zero")]
    no_zero = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(min_size=4, zero=False, max_gap_read=0x40))
    assert [(run.start, run.kind) for run in no_zero.runs] == [(0x10, "int3")]


def test_scan_padding_short_reads_and_failures():
    class ShortReads(bn.BinaryView):
        def read(self, addr, length):
            return bn.BinaryView.read(self, addr, min(length, 4))

    data = b"\x55" * 0x10 + b"\xcc" * 0x40 + b"\x55" * 0x10
    bv = ShortReads(data, 0, arch=bn.Architecture["x86_64"])
    bv.add_function(0, 0x10, "a")
    bv.add_function(0x50, 0x60, "b")
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(min_size=2, max_gap_read=0x20))
    assert [(run.start, run.end) for run in scan.runs] == [(0x10, 0x14)]  # no tail from a short read

    class NoSymbols(bn.BinaryView):
        def get_symbols(self, start=None, length=None, namespace=None):
            raise RuntimeError("x")

        def read(self, addr, length):
            raise RuntimeError("unreadable")

    broken = NoSymbols(data, 0, arch=bn.Architecture["x86_64"])
    broken.add_function(0, 0x10, "a")
    broken.add_function(0x50, 0x60, "b")
    assert not bn_adapter.scan_padding(broken, bn_adapter.PaddingOptions()).runs
    assert any("such gaps are skipped" in text for level, text in bn.LOG if level == "warn")
    assert bn_adapter._read(broken, 0, 4) == b""


def test_scan_padding_progress_and_cancel():
    bv = _padded_view()
    messages = []
    bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(), messages.append)
    assert messages == ["scanning gap 1 of 4"]

    def cancel(message):
        raise bn_adapter.Cancelled("stop")

    with pytest.raises(bn_adapter.Cancelled):
        bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(), cancel)


def test_scan_padding_reports_caps(monkeypatch):
    bv = _padded_view()
    real_gaps = bn_adapter.padding_core.function_gaps
    monkeypatch.setattr(bn_adapter.padding_core, "function_gaps", lambda e, s: real_gaps(e, s, max_gaps=2))
    real_find = bn_adapter.padding_core.find_padding

    def capped(gaps, profile, min_size, zero, hidden=None):
        return real_find(gaps, profile, 1, zero, max_runs=1, hidden=hidden)

    monkeypatch.setattr(bn_adapter.padding_core, "find_padding", capped)
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions())
    warnings = [text for level, text in bn.LOG if level == "warn"]
    assert any("only the first 2 gaps" in text and "at least 3" in text for text in warnings)
    assert scan.truncated and any("stopped after at least 1 runs" in text for text in warnings)


# render layer


def test_graph_block_lines_collapse_to_a_summary():
    bv = _view()
    function = bv.add_function(0x1000, 0x1040, "main")
    block = bn.BasicBlock(0x1000, 0x1020, bv, function)
    lines = [_text(0x1000), _text(0x1004), _text(0x1008), _text(0x100C)]
    assert bn_adapter.filter_block_lines(block, lines) is lines  # nothing hidden yet
    bn_adapter.hide(bv, 0x1004, 0x100C, "middle")
    out = bn_adapter.filter_block_lines(block, lines)
    assert out[0] is lines[0] and out[2] is lines[3] and len(out) == 3
    assert _summary_texts([out[1]]) == ["... hidden 8 bytes / 2 instructions: middle [0x1004 - 0x100c]"]
    assert out[1].address == 0x1004
    kinds = [token.type for token in out[1].tokens]
    assert kinds.count(bn.InstructionTextTokenType.PossibleAddressToken) == 2
    assert [token.value for token in out[1].tokens if token.type == bn.InstructionTextTokenType.PossibleAddressToken] \
        == [0x1004, 0x100C]
    # a block that is hidden completely keeps one line
    bn_adapter.hide(bv, 0x1000, 0x1020, "middle")
    assert _summary_texts(bn_adapter.filter_block_lines(block, lines)) == [
        "... hidden 32 bytes / 4 instructions: middle [0x1000 - 0x1020]"]
    # toggled: everything is drawn
    bn_adapter.set_shown(bv, True)
    assert bn_adapter.filter_block_lines(block, lines) is lines
    assert bn_adapter.filter_block_lines(None, lines) is lines
    assert bn_adapter.filter_block_lines(block, []) == []
    assert bn_adapter.filter_block_lines(bn.BasicBlock(0, 4), lines) is lines  # no view


def test_summary_line_without_a_usable_template_address():
    from hidden_ranges.core.render import Summary

    line = bn_adapter.summary_line(Summary(HiddenRange(0x10, 0x20, "x"), 0, 1, 1, 0), _text(None))
    assert line.address == 0x10


def test_linear_lines_collapse_across_blocks():
    bv = _view()
    function = bv.add_function(0x1000, 0x1040, "main")
    first = bn.BasicBlock(0x1000, 0x1010, bv, function)
    second = bn.BasicBlock(0x1010, 0x1040, bv, function)
    lines = [
        _linear(bv, function, None, HEADER, 0x1000, "int main()"),
        _linear(bv, function, first, CODE, 0x1000),
        _linear(bv, function, first, CODE, 0x1008),
        _linear(bv, function, first, BLANK, 0x1010, ""),
        _linear(bv, function, second, CODE, 0x1010),
        _linear(bv, function, second, CODE, 0x1018),
    ]
    obj = bn.LinearViewObject(name="Function Body")
    assert bn_adapter.filter_linear_lines(obj, lines) is lines
    bn_adapter.hide(bv, 0x1008, 0x1018, "spill")
    out = bn_adapter.filter_linear_lines(obj, lines)
    assert [line.contents.address for line in out] == [0x1000, 0x1000, 0x1008, 0x1018]
    summary = out[2]
    assert summary.type == CODE and summary.function is function and summary.block is first and summary.view is bv
    assert str(summary) == "... hidden 16 bytes / 2 instructions: spill [0x1008 - 0x1018]"


def test_linear_data_lines_and_skipped_objects():
    bv = _view()
    lines = [_linear(bv, None, None, HEXDUMP, 0x1010, "cc cc cc cc"),
             _linear(bv, None, None, HEXDUMP, 0x1020, "cc cc cc cc")]
    bn_adapter.hide(bv, 0x1010, 0x1030, "padding (int3)")
    out = bn_adapter.filter_linear_lines(bn.LinearViewObject(name="Data"), lines)
    assert [str(line) for line in out] == ["... hidden 32 bytes / 2 data lines: padding (int3) [0x1010 - 0x1030]"]
    assert out[0].type == HEXDUMP
    # HLIL bodies, IL linear views, lines without a view and toggled views are left alone
    assert bn_adapter.filter_linear_lines(bn.LinearViewObject(name="HLIL Function Body"), lines) is lines
    il_block = bn.BasicBlock(0x1010, 0x1030, bv, None, is_il=True)
    il_lines = [_linear(bv, None, il_block, CODE, 0x1010)]
    assert bn_adapter.filter_linear_lines(bn.LinearViewObject(), il_lines) is il_lines
    orphan = [bn.LinearDisassemblyLine(CODE, None, None, _text(0x1010), None)]
    assert bn_adapter.filter_linear_lines(bn.LinearViewObject(), orphan) is orphan
    assert bn_adapter.filter_linear_lines(bn.LinearViewObject(), []) == []
    bn_adapter.set_shown(bv, True)
    assert bn_adapter.filter_linear_lines(bn.LinearViewObject(), lines) is lines


def test_linear_view_found_through_the_function():
    bv = _view()
    function = bv.add_function(0x1000, 0x1040, "main")
    line = bn.LinearDisassemblyLine(CODE, function, None, _text(0x1000))
    line.view = None
    bn_adapter.hide(bv, 0x1000, 0x1004, "x")
    out = bn_adapter.filter_linear_lines(bn.LinearViewObject(), [line])
    assert str(out[0]).startswith("... hidden 4 bytes / 1 instruction: x")


def _render_linear(layer, objects):
    """Binary Ninja's linear view: the layer is asked for one object at a time, with its neighbours."""
    out = []
    for index, (obj, lines) in enumerate(objects):
        prev = objects[index - 1][0] if index else None
        following = objects[index + 1][0] if index + 1 < len(objects) else None
        out.extend(layer.apply_to_linear_view_object(obj, prev, following, lines))
    return out


def _hex_object(bv, start, end):
    """One BN 6.0 'Hex line' object between functions: a single hex-dump line."""
    return bn.LinearViewObject(name="Hex line", start=start, end=end), [_linear(bv, None, None, HEXDUMP, start, "cc")]


def test_linear_range_over_several_hex_line_objects_shows_one_summary():
    # found in real Binary Ninja 6.0: a 19-byte run over 3 hex lines showed 3 identical summary lines
    layer = bn_adapter.make_render_layer_class()()
    bv = _view()
    bounds = [(0x1000, 0x100E), (0x100E, 0x1010), (0x1010, 0x1020), (0x1020, 0x1021), (0x1021, 0x1030)]
    objects = [_hex_object(bv, start, end) for start, end in bounds]
    bn_adapter.hide(bv, 0x100E, 0x1021, "padding (int3)")
    out = _render_linear(layer, objects)
    assert [str(line) for line in out] == [
        "cc", "... hidden 19 bytes: padding (int3) [0x100e - 0x1021]", "cc"]
    assert [line.contents.address for line in out] == [0x1000, 0x100E, 0x1021]
    assert out[1].type == HEXDUMP
    # a range that starts inside a hex line: the summary is at its first hidden line, once
    bn_adapter.unhide_all(bv)
    bn_adapter.hide(bv, 0x1005, 0x1021, "pad")
    out = _render_linear(layer, objects)
    assert [str(line) for line in out] == ["cc", "... hidden 28 bytes: pad [0x1005 - 0x1021]", "cc"]
    assert out[1].contents.address == 0x100E
    # toggled: every hex line is drawn
    bn_adapter.set_shown(bv, True)
    assert [line.contents.address for line in _render_linear(layer, objects)] == [start for start, _ in bounds]


def test_linear_adjacent_ranges_over_hex_line_objects_keep_one_summary_each():
    layer = bn_adapter.make_render_layer_class()()
    bv = _view()
    objects = [_hex_object(bv, start, start + 0x10) for start in (0x1000, 0x1010, 0x1020, 0x1030)]
    bn_adapter.hide(bv, 0x1000, 0x1010, "a")
    bn_adapter.hide(bv, 0x1010, 0x1030, "b")
    out = _render_linear(layer, objects)
    assert [str(line) for line in out] == [
        "... hidden 16 bytes / 1 data line: a [0x1000 - 0x1010]",
        "... hidden 32 bytes: b [0x1010 - 0x1030]",
        "cc"]
    # with no object below, the last summary counts the data lines it holds
    single = _render_linear(layer, objects[:2])
    assert [str(line) for line in single] == [
        "... hidden 16 bytes / 1 data line: a [0x1000 - 0x1010]",
        "... hidden 32 bytes / 1 data line: b [0x1010 - 0x1030]"]


def test_linear_hex_lines_after_another_kind_of_object_keep_their_summary():
    # the object above is a function (another kind): its own summary does not stand for the hex lines
    bv = _view()
    function = bv.add_function(0x1000, 0x1010, "main")
    body = bn.LinearViewObject(name="Function Body", start=0x1000, end=0x1010)
    hex_line = bn.LinearViewObject(name="Hex line", start=0x1010, end=0x1020)
    bn_adapter.hide(bv, 0x1000, 0x1020, "tail")
    lines = [_linear(bv, None, None, HEXDUMP, 0x1010, "cc")]
    out = bn_adapter.filter_linear_lines(hex_line, lines, body, None)
    assert [str(line) for line in out] == ["... hidden 32 bytes / 1 data line: tail [0x1000 - 0x1020]"]
    code_lines = [_linear(bv, function, None, CODE, 0x1000)]
    out = bn_adapter.filter_linear_lines(body, code_lines, None, hex_line)
    assert [str(line) for line in out] == ["... hidden 32 bytes / 1 instruction: tail [0x1000 - 0x1020]"]
    # neighbours without a usable start, or no identifier, are ignored
    nameless = bn_adapter.filter_linear_lines(None, lines, bn.LinearViewObject(name="Hex line", start=None), None)
    assert [str(line) for line in nameless] == ["... hidden 32 bytes / 1 data line: tail [0x1000 - 0x1020]"]
    odd = bn.LinearViewObject(name="Hex line")
    odd._start = True
    out = bn_adapter.filter_linear_lines(hex_line, lines, odd, None)
    assert [str(line) for line in out] == ["... hidden 32 bytes / 1 data line: tail [0x1000 - 0x1020]"]


def test_render_layer_class_and_its_hooks():
    layer_class = bn_adapter.make_render_layer_class()
    assert issubclass(layer_class, bn.RenderLayer) and layer_class.name == "Hidden Ranges"
    layer = layer_class()
    bv = _view()
    function = bv.add_function(0x1000, 0x1040, "main")
    block = bn.BasicBlock(0x1000, 0x1010, bv, function)
    bn_adapter.hide(bv, 0x1000, 0x1010, "all")
    # graph view through the default dispatch: the node keeps its edges and shows one line
    node = bn.FlowGraphNode(None, [_text(0x1000), _text(0x1004)], block)
    node.outgoing_edges = ["edge"]
    graph = bn.FlowGraph([node])
    layer.apply_to_flow_graph(graph)
    assert _summary_texts(node.lines) == ["... hidden 16 bytes / 2 instructions: all [0x1000 - 0x1010]"]
    assert node.outgoing_edges == ["edge"]
    lines = [_linear(bv, function, block, CODE, 0x1000)]
    assert len(layer.apply_to_linear_view_object(bn.LinearViewObject(), None, None, lines)) == 1


def test_render_layer_failures_leave_lines_unchanged(monkeypatch):
    layer = bn_adapter.make_render_layer_class()()

    def boom(*args):
        raise RuntimeError("render bug")

    monkeypatch.setattr(bn_adapter, "filter_block_lines", boom)
    monkeypatch.setattr(bn_adapter, "filter_linear_lines", boom)
    lines = ["a"]
    assert layer.apply_to_disassembly_block(None, lines) is lines
    assert layer.apply_to_disassembly_block(None, lines) is lines
    assert layer.apply_to_linear_view_object(None, None, None, lines) is lines
    warnings = [text for level, text in bn.LOG if level == "warn"]
    assert len(warnings) == 2  # each failure kind is logged once
    assert all("render bug" in text for text in warnings)


def test_no_render_layer_api(monkeypatch):
    monkeypatch.delattr(bn, "RenderLayer")
    assert bn_adapter.make_render_layer_class() is None


def test_layer_without_enable_state_enum(monkeypatch):
    monkeypatch.delattr(bn, "RenderLayerDefaultEnableState")
    layer_class = bn_adapter.make_render_layer_class()
    assert layer_class.default_enable_state == bn.RenderLayer.default_enable_state


def test_line_kind_mapping():
    assert bn_adapter._line_kind(CODE) == "code"
    assert bn_adapter._line_kind(HEXDUMP) == "data"
    assert bn_adapter._line_kind(bn.LinearDisassemblyLineType.DataVariableLineType) == "data"
    assert bn_adapter._line_kind(BLANK) == "other"
    assert bn_adapter._line_kind(None) == "other"


def test_intervals_filter_bad_values():
    class Item:
        def __init__(self, start, end):
            self.start, self.end = start, end

    items = [Item(0, 4), Item(4, 4), Item(-1, 2), Item(True, 3), Item(1, True), Item(2, 1 << 65), Item(1, "x")]
    assert bn_adapter._intervals(items) == [(0, 4)]
    assert bn_adapter._intervals(None) == []


def test_hide_runs_counts_runs_hidden_in_full_already_as_neither():
    """A run some range covers in full adds nothing: not counted as hidden, and no empty save."""
    bv = _view()
    runs = [PaddingRun(0x1010, 0x1018, "int3"), PaddingRun(0x1020, 0x1028, "int3")]
    bn_adapter.hide(bv, 0x1008, 0x1030, "mine")  # hidden between the scan and the confirmation
    revision = bv.metadata[bn_adapter.REVISION_KEY]
    bn.LOG.clear()
    assert bn_adapter.hide_runs(bv, runs) == (0, 0)
    assert bv.metadata[bn_adapter.REVISION_KEY] == revision  # nothing saved, no new revision
    assert any("2 padding runs were hidden in full already" in text for level, text in bn.LOG if level == "info")
    assert not any("overlapped ranges" in text for _, text in bn.LOG)
    # one covered and one new: only the new one counts and is saved
    runs.append(PaddingRun(0x1040, 0x1048, "int3"))
    assert bn_adapter.hide_runs(bv, runs) == (1, 0)
    assert bv.metadata[bn_adapter.REVISION_KEY] != revision
    assert HiddenRange(0x1040, 0x1048, "padding (int3)") in bn_adapter.state_for(bv).ranges.ranges


def test_save_refuses_ranges_that_could_not_be_read_back(monkeypatch):
    """serialize raises before anything is written, so the stored state stays readable."""
    bv = _view()
    bn_adapter.hide(bv, 0x1000, 0x1004, "a")
    before = dict(bv.metadata)
    monkeypatch.setattr(bn_adapter.store_core, "MAX_TEXT", 10)
    with pytest.raises(StoreError, match="nothing was stored"):
        bn_adapter.hide(bv, 0x1010, 0x1014, "b")
    assert bv.metadata == before
    monkeypatch.undo()
    bn_adapter.forget(bv)
    assert bn_adapter.state_for(bv).ranges.ranges == (HiddenRange(0x1000, 0x1004, "a"),)

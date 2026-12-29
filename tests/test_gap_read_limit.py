"""The per-gap read limit and unknown function extents never lose padding or code silently.

* A run that reaches the bytes the per-gap read limit left unread makes the scan incomplete:
  counted in ``PaddingScan.limited``, logged at warn, "at least N" and a note in every message
  (core property over random gaps and limits, then the adapter and the task).
* Head and tail that together cover a gap are joined, so the result equals a scan of the whole gap.
* Fault injection over every way the extents of a function or segment can be unknown (raises,
  empty, invalid, the whole list raises): the scan never raises, never reports a run over the
  function's code, and reports itself incomplete with a warning.
* ``register()`` never registers a command twice, also after a registration raised.
"""

from __future__ import annotations

import random

import binaryninja as bn
import pytest

from hidden_ranges import bn_adapter, plugin
from hidden_ranges.core import padding as padding_core
from hidden_ranges.core import report as report_core
from hidden_ranges.core.padding import PROFILES, Gap, PaddingRun, PaddingScan, scan_gap, scan_gap_limited

YES = bn.MessageBoxButtonResult.YesButton
X64 = PROFILES["x86_64"]
ALL_PROFILES = list(PROFILES.values()) + [padding_core.GENERIC]


def _warns():
    return [text for level, text in bn.LOG if level == "warn"]


# --------------------------------------------------------------------------
# core: limited gaps (property)
# --------------------------------------------------------------------------


def _limited_gap(data: bytes, limit: int, start: int = 0x1000) -> Gap:
    """The gap the adapter builds when it reads at most ``limit`` bytes from each end."""
    size = len(data)
    available = min(size, limit)
    if available == size:
        return Gap(start, start + size, data)
    return Gap(start, start + size, data[:available], data[size - available:], head_cut=True, tail_cut=True)


def _random_gap(rng: random.Random, profile) -> bytes:
    pieces = []
    tokens = [bytes([value]) for value in profile.int3] + list(profile.nops) + [b"\x00"]
    for _ in range(rng.randrange(1, 5)):
        if rng.random() < 0.7:
            token = rng.choice(tokens)
            pieces.append(token * rng.randrange(1, 40))
        else:
            pieces.append(bytes(rng.randrange(256) for _ in range(rng.randrange(1, 6))))
    return b"".join(pieces)


def _inside(run: PaddingRun, runs) -> bool:
    return any(other.start <= run.start and run.end <= other.end for other in runs)


@pytest.mark.parametrize("profile", ALL_PROFILES, ids=lambda item: item.name)
def test_a_limited_scan_is_exact_or_says_it_is_limited(profile):
    rng = random.Random(f"limit-{profile.name}")
    for _ in range(600):
        data = _random_gap(rng, profile)
        zero = rng.random() < 0.8
        limit = rng.randrange(1, len(data) + 3)
        expected = scan_gap(Gap(0x1000, 0x1000 + len(data), data), profile, zero)
        runs, limited = scan_gap_limited(_limited_gap(data, limit), profile, zero)
        if 2 * limit >= len(data) or not limited:
            assert not limited or 2 * limit < len(data)
            assert runs == expected, (data.hex(), limit, zero)
        else:
            assert all(_inside(run, expected) for run in runs), (data.hex(), limit, zero)


def test_big_filler_gap_over_the_limit_is_limited():
    data = b"\xcc" * (3 * 4096)
    runs, limited = scan_gap_limited(_limited_gap(data, 4096), X64)
    assert limited
    assert runs == [PaddingRun(0x1000, 0x2000, "int3"), PaddingRun(0x3000, 0x4000, "int3")]


def test_head_and_tail_that_cover_the_gap_are_joined():
    # filler runs past the head into bytes only the tail holds; joined, the head run is measured in full
    data = b"\xcc" * 6 + b"\x55" + b"\x90" * 3
    gap = Gap(0, len(data), data[:4], data[3:], head_cut=True, tail_cut=True)
    runs, limited = scan_gap_limited(gap, X64)
    assert not limited and runs == scan_gap(Gap(0, len(data), data), X64)
    assert runs[0] == PaddingRun(0, 6, "int3")


def test_a_cut_that_the_run_does_not_reach_is_not_limited():
    data = b"\xcc" * 4 + b"\x55" * 60 + b"\x90" * 4
    runs, limited = scan_gap_limited(_limited_gap(data, 32), X64)
    assert not limited and runs == [PaddingRun(0x1000, 0x1004, "int3"), PaddingRun(0x1040, 0x1044, "nop")]
    # within ``longest - 1`` bytes of the cut a token may straddle it: reported as limited (a lower bound)
    assert scan_gap_limited(_limited_gap(data, 8), X64)[1]


def test_head_only_gap_cut_by_the_limit_is_limited():
    gap = Gap(0, 100, b"\xcc" * 10, b"", False, head_cut=True)
    assert scan_gap_limited(gap, X64) == ([PaddingRun(0, 10, "int3")], True)
    assert scan_gap_limited(Gap(0, 100, b"\xcc" * 10, b"", False), X64) == ([PaddingRun(0, 10, "int3")], False)


def test_find_padding_counts_limited_gaps_and_the_result_says_at_least():
    gaps = [_limited_gap(b"\xcc" * 64, 8, 0x1000), _limited_gap(b"\xcc" * 8, 8, 0x2000)]
    scan = padding_core.find_padding(gaps, X64)
    assert scan.limited == 1 and not scan.complete
    capped = padding_core.find_padding(gaps, X64, max_runs=1)
    assert capped.truncated and capped.limited == 1


@pytest.mark.parametrize("runs", [(), (PaddingRun(0, 8, "int3"),)])
def test_limited_reaches_every_message(runs):
    scan = PaddingScan(runs, False, 5, limited=2)
    assert not scan.complete
    notes = report_core.incomplete_notes(scan)
    assert notes == [report_core.limited_note(2)]
    assert "2 gaps" in notes[0] and "Padding Gap Read Limit" in notes[0]
    preview = report_core.padding_preview(scan, 4)
    assert f"at least {len(runs)}" in preview and notes[0] in preview
    assert notes[0] in report_core.no_padding_message(scan, 4)
    assert "1 gap " in report_core.limited_note(1)


# --------------------------------------------------------------------------
# adapter and task: the limit is reported
# --------------------------------------------------------------------------


def _filler_view(gap: bytes):
    data = b"\xc3" * 5 + gap + b"\xc3" * 5
    bv = bn.BinaryView(data, 0x1000, arch=bn.Architecture["x86_64"])
    bv.add_function(0x1000, 0x1005, "a")
    bv.add_function(0x1005 + len(gap), 0x100a + len(gap), "b")
    return bv


def test_adapter_reports_a_gap_over_the_read_limit():
    bv = _filler_view(b"\xcc" * (3 * 4096))
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(max_gap_read=4096))
    assert [(run.start, run.end) for run in scan.runs] == [(0x1005, 0x2005), (0x3005, 0x4005)]
    assert scan.limited == 1 and not scan.complete
    assert any("reached the end of the 4096 bytes" in text and "at least 2 runs" in text for text in _warns())
    assert any("at least 2 padding runs" in text for level, text in bn.LOG if level == "info")


def test_adapter_whole_gap_within_twice_the_limit_is_exact():
    bv = _filler_view(b"\xcc" * 6000)
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(max_gap_read=4096))
    assert [(run.start, run.end) for run in scan.runs] == [(0x1005, 0x1005 + 6000)]
    assert scan.complete and not _warns()


def test_adapter_limit_before_a_marker_is_reported():
    bv = _filler_view(b"\xcc" * 64)
    bv.add_data_var(0x1005 + 40)
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(max_gap_read=16))
    assert [(run.start, run.end) for run in scan.runs] == [(0x1005, 0x1015)]
    assert scan.limited == 1 and not scan.complete
    near = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(max_gap_read=64))
    assert [(run.start, run.end) for run in near.runs] == [(0x1005, 0x1005 + 40)] and near.complete


def test_adapter_reads_that_stop_early_are_not_limited():
    bv = _filler_view(b"\xcc" * 4 + b"\x55" * 9000 + b"\x90" * 4)
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(max_gap_read=4096))
    assert len(scan.runs) == 2 and scan.complete and scan.limited == 0


def test_hide_padding_preview_says_at_least_for_a_limited_gap():
    bv = _filler_view(b"\xcc" * 4096)
    plugin._register_settings()
    bn.Settings().set_integer(plugin.GAP_READ_KEY, 1024)
    bn.queue_response("message_box", YES)
    task = plugin.hide_padding_command(bv)
    assert task.scan.limited == 1 and task.outcome == "hidden"
    asked = [text for _title, text, _buttons, _icon in bn.MESSAGES]
    assert any("Found at least 2" in text and "Padding Gap Read Limit" in text for text in asked)


# --------------------------------------------------------------------------
# fault injection: unknown function and segment extents (centralized in _collect_extents)
# --------------------------------------------------------------------------


class _Range:
    def __init__(self, start, end):
        self.start, self.end = start, end


def _code_view():
    """a at 0x1000 (c3), 15 int3, unnamed b at 0x1010 (8 nop, 4 int3, c3), 3 int3, c at 0x1020 (c3)."""
    data = b"\xc3" + b"\xcc" * 15 + b"\x90" * 8 + b"\xcc" * 4 + b"\xc3" + b"\xcc" * 3 + b"\xc3"
    bv = bn.BinaryView(data, 0x1000, arch=bn.Architecture["x86_64"])
    bv.add_function(0x1000, 0x1001, "a")
    b = bv.add_function(0x1010, 0x101d)  # unnamed: no symbol protects it
    bv.add_function(0x1020, 0x1021, "c")
    return bv, b


class _Raising:
    def __get__(self, obj, owner=None):
        raise RuntimeError("not available")


def _break_ranges(function, how):
    if how == "raise":
        class Broken(type(function)):
            address_ranges = _Raising()
        function.__class__ = Broken
    elif how == "empty":
        function._ranges = []
    elif how == "none":
        function._ranges = None
    elif how == "invalid":
        function._ranges = [_Range(0x101d, 0x1010), _Range("x", 4)]


@pytest.mark.parametrize("how", ["raise", "empty", "none", "invalid"])
def test_function_with_unknown_extents_is_never_padding(how):
    bv, b = _code_view()
    _break_ranges(b, how)
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions())
    for run in scan.runs:
        assert run.end <= 0x1010 or run.start >= 0x101d, run
    assert scan.unlisted == 1 and not scan.complete
    assert any("could not be read" in text for text in _warns())


def test_partly_invalid_ranges_keep_the_valid_ones_and_are_counted():
    bv, b = _code_view()
    b._ranges = [_Range(0x1010, 0x101d), _Range(5, 5)]
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions())
    assert scan.unlisted == 1 and not scan.complete
    assert [(run.start, run.end) for run in scan.runs] == [(0x1001, 0x1010)]  # 3 int3 after b: below 4


@pytest.mark.parametrize("name", ["functions", "segments"])
def test_a_view_that_cannot_list_functions_or_segments_degrades(name):
    bv, _ = _code_view()

    class Broken(type(bv)):
        pass

    setattr(Broken, name, _Raising())
    bv.__class__ = Broken
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions())
    assert scan.runs == () and scan.unlisted == 1 and not scan.complete
    assert any(f"{name} list" in text for text in _warns())
    task = plugin.hide_padding_command(bv)
    assert task.outcome == "none"


def test_fault_injection_over_every_function_never_reports_its_code():
    rng = random.Random("extents")
    for _ in range(60):
        bv, _ = _code_view()
        functions = bv.functions
        broken = [function for function in functions if rng.random() < 0.5]
        for function in broken:
            _break_ranges(function, rng.choice(["raise", "empty", "none", "invalid"]))
        scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions())
        code = [(0x1000, 0x1001), (0x1010, 0x101d), (0x1020, 0x1021)]
        for run in scan.runs:
            assert all(run.end <= low or run.start >= high for low, high in code), run
        assert scan.unlisted == len(broken)
        assert scan.complete is (not broken)


# --------------------------------------------------------------------------
# registration is never repeated
# --------------------------------------------------------------------------


def test_register_after_a_failing_render_layer_registers_nothing_twice(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)

    class Layer:
        @classmethod
        def register(cls):
            raise RuntimeError("no layers today")

    monkeypatch.setattr(bn_adapter, "make_render_layer_class", lambda: Layer)
    assert plugin.register() is True
    assert any("render layer could not be registered" in text for text in _warns())
    assert plugin.register() is False
    assert len(bn.PluginCommand.registered) == len(plugin.COMMANDS)


def test_register_after_a_failing_command_registration_registers_nothing_twice(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    real = bn.PluginCommand.register_for_address.__func__

    def boom(cls, *args, **kwargs):
        raise RuntimeError("refused")

    monkeypatch.setattr(bn.PluginCommand, "register_for_address", classmethod(boom))
    with pytest.raises(RuntimeError):
        plugin.register()
    count = len(bn.PluginCommand.registered)
    monkeypatch.setattr(bn.PluginCommand, "register_for_address", classmethod(real))
    assert plugin.register() is False
    assert len(bn.PluginCommand.registered) == count

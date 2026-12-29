"""A scan that reached the gap limit is continued by the next one, and unreadable extents never end a scan.

* :func:`extents_from` + :func:`function_gaps` give exactly the gaps after a resume point (property).
* :func:`drop_gaps_containing` keeps exactly the gaps that hold no unknown function (property).
* Repeated Hide Padding runs over a view with more gaps than the limit hide every run in the end.
* A function or segment whose properties raise is counted, warned about and reported as "at least",
  never ends the scan, and the gap that holds such a function is not examined (fault injection).
"""

from __future__ import annotations

import random

import binaryninja as bn
import pytest

from hidden_ranges import bn_adapter, plugin
from hidden_ranges.core import padding as padding_core
from hidden_ranges.core import report as report_core
from hidden_ranges.core.padding import PaddingRun, PaddingScan, drop_gaps_containing, extents_from, function_gaps

YES = bn.MessageBoxButtonResult.YesButton
NO = bn.MessageBoxButtonResult.NoButton


# --------------------------------------------------------------------------
# core properties
# --------------------------------------------------------------------------


def _random_extents(rng):
    extents = []
    for _ in range(rng.randrange(0, 30)):
        low = rng.randrange(0, 0x400)
        extents.append((low, low + rng.randrange(1, 0x30)))
    return extents


def test_resuming_at_the_limit_gives_every_gap_once():
    rng = random.Random("resume")
    for _ in range(400):
        extents = _random_extents(rng)
        segments = [(0, 0x200), (0x220, 0x500)] if rng.random() < 0.5 else [(0, 1 << 20)]
        everything, _ = function_gaps(extents, segments, max_gaps=1 << 20)
        limit = rng.randrange(1, 5)
        seen, start_at = [], 0
        for _ in range(len(everything) + 2):
            gaps, truncated = function_gaps(extents_from(extents, start_at), segments, max_gaps=limit)
            seen += gaps
            if not truncated:
                break
            start_at = gaps[-1][1]
        assert seen == everything, (extents, segments, limit)


def test_extents_from_zero_keeps_everything():
    extents = [(5, 9), (1, 3)]
    assert extents_from(extents, 0) == extents
    assert extents_from(extents, 4) == [(5, 9)]


def test_drop_gaps_containing_matches_a_brute_force_reference():
    rng = random.Random("drop")
    for _ in range(300):
        gaps, _ = function_gaps(_random_extents(rng), [(0, 1 << 20)])
        points = [rng.randrange(0, 0x440) for _ in range(rng.randrange(0, 6))] + [True, "x"]
        kept, dropped = drop_gaps_containing(gaps, points)
        expected = [gap for gap in gaps if not any(gap[0] <= point < gap[1] for point in points[:-2])]
        assert kept == expected and dropped == len(gaps) - len(expected)
    assert drop_gaps_containing([(0, 4)], []) == ([(0, 4)], 0)


def test_unlisted_makes_the_scan_incomplete_and_is_explained():
    scan = PaddingScan((), False, 2, unlisted=3)
    assert not scan.complete
    notes = report_core.incomplete_notes(scan)
    assert notes == [report_core.unlisted_note(3)]
    assert "3 functions or segments could not be read" in notes[0]
    assert notes[0] in report_core.no_padding_message(scan, 4)
    assert "at least 1" in report_core.padding_preview(PaddingScan((PaddingRun(0, 4, "int3"),), False, 1,
                                                                   unlisted=1), 4)


def test_continued_scan_says_so():
    scan = PaddingScan((PaddingRun(0x2000, 0x2004, "int3"),), False, 1, start_at=0x2000)
    assert scan.complete  # the gaps before were examined by the earlier scan
    preview = report_core.padding_preview(scan, 4)
    assert "continued after 0x2000" in preview and "Found 1 padding runs" in preview
    message = report_core.no_padding_message(PaddingScan((), False, 1, start_at=0x2000), 4)
    assert message.startswith("No padding of 4 or more bytes was found in the gaps that were examined")
    assert "continued after 0x2000" in message
    assert "Run Hide Padding again" in report_core.gap_limit_note(3)


# --------------------------------------------------------------------------
# adapter and task: the gap limit no longer repeats the same gaps forever
# --------------------------------------------------------------------------


def _many_gaps_view(count=6):
    data = bytearray()
    for _ in range(count):
        data += b"\x55" * 0x10 + b"\xcc" * 0x10
    data += b"\x55" * 0x10
    bv = bn.BinaryView(bytes(data), 0x1000, arch=bn.Architecture["x86_64"])
    for index in range(count + 1):
        bv.add_function(0x1000 + index * 0x20, 0x1010 + index * 0x20)
    return bv


@pytest.fixture
def gap_limit(monkeypatch):
    real = padding_core.function_gaps
    monkeypatch.setattr(bn_adapter.padding_core, "function_gaps", lambda e, s: real(e, s, max_gaps=2))


def _hidden(bv):
    return [(item.start, item.end) for item in bn_adapter.state_for(bv).ranges]


def test_repeated_scans_hide_every_gap_beyond_the_limit(gap_limit):
    bv = _many_gaps_view(6)
    plugin._register_settings()
    starts = []
    for _ in range(3):
        bn.queue_response("message_box", YES)
        task = plugin.hide_padding_command(bv)
        assert task.outcome == "hidden"
        starts.append(task.scan.start_at)
        assert task.scan.gaps_truncated or task.scan.start_at
    assert starts == [0, 0x1040, 0x1080]
    assert _hidden(bv) == [(0x1010 + index * 0x20, 0x1020 + index * 0x20) for index in range(6)]
    assert bn_adapter.padding_resume(bv) == 0  # the last scan reached the end: the next starts over
    assert any("continued after 0x1040" in text for level, text in bn.LOG if level == "info")


def test_declined_scan_does_not_advance(gap_limit):
    bv = _many_gaps_view(6)
    plugin._register_settings()
    bn.queue_response("message_box", NO)
    assert plugin.hide_padding_command(bv).outcome == "declined"
    assert bn_adapter.padding_resume(bv) == 0
    bn.queue_response("message_box", YES)
    task = plugin.hide_padding_command(bv)
    assert task.scan.start_at == 0 and task.outcome == "hidden"


def test_nothing_found_advances_and_run_limit_does_not(gap_limit, monkeypatch):
    bv = _many_gaps_view(6)
    plugin._register_settings()
    bn.Settings().set_integer(plugin.MIN_SIZE_KEY, 64)
    task = plugin.hide_padding_command(bv)
    assert task.outcome == "none" and bn_adapter.padding_resume(bv) == 0x1040
    bn.Settings().set_integer(plugin.MIN_SIZE_KEY, 4)
    bn_adapter.set_padding_resume(bv, None)
    real = padding_core.find_padding
    monkeypatch.setattr(bn_adapter.padding_core, "find_padding",
                        lambda gaps, profile, *args, **kwargs: real(gaps, profile, *args, max_runs=1, **kwargs))
    bn.queue_response("message_box", YES)
    task = plugin.hide_padding_command(bv)
    assert task.scan.truncated and task.scan.resume_at is None and task.outcome == "hidden"
    assert bn_adapter.padding_resume(bv) == 0


def test_partial_hide_does_not_advance(gap_limit, monkeypatch):
    bv = _many_gaps_view(6)
    plugin._register_settings()
    monkeypatch.setattr(bn_adapter, "hide_runs", lambda view, runs: (1, len(runs) - 1))
    bn.queue_response("message_box", YES)
    assert plugin.hide_padding_command(bv).outcome == "partial"
    assert bn_adapter.padding_resume(bv) == 0


def test_resume_store_is_bounded_and_guarded(monkeypatch):
    views = [bn.BinaryView(b"\x00") for _ in range(bn_adapter.MAX_CACHED_VIEWS + 5)]
    for view in views:
        bn_adapter.set_padding_resume(view, 0x10)
    assert len(bn_adapter._RESUME) == bn_adapter.MAX_CACHED_VIEWS
    assert bn_adapter.padding_resume(views[0]) == 0 and bn_adapter.padding_resume(views[-1]) == 0x10
    bn_adapter.set_padding_resume(views[-1], 0)
    assert bn_adapter.padding_resume(views[-1]) == 0
    # remembering fails: logged, the task still ends normally
    bv = _many_gaps_view(2)

    def boom(*args):
        raise RuntimeError("no room")

    monkeypatch.setattr(bn_adapter, "set_padding_resume", boom)
    bn.queue_response("message_box", YES)
    assert plugin.hide_padding_command(bv).outcome == "hidden"
    assert any("could not remember" in text for level, text in bn.LOG if level == "warn")


def test_scan_padding_ignores_a_bad_start():
    bv = _many_gaps_view(2)
    assert bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(), None, -5).start_at == 0
    assert len(bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(), None, 0x1020).runs) == 1


# --------------------------------------------------------------------------
# fault injection: one unreadable function or segment never ends the scan
# --------------------------------------------------------------------------


class Broken(RuntimeError):
    pass


def _break(obj, name, cls_name):
    def raising(self):
        raise Broken(f"{name} failed")

    broken = type(cls_name, (type(obj),), {name: property(raising)})
    obj.__class__ = broken


@pytest.mark.parametrize("which", range(7))
def test_function_whose_ranges_raise_is_skipped_with_its_gaps(which):
    bv = _many_gaps_view(6)
    _break(bv.functions[which], "address_ranges", "BrokenRanges")
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions())
    assert scan.unlisted == 1 and not scan.complete
    starts = sorted(run.start for run in scan.runs)
    function_start = 0x1000 + which * 0x20
    # the merged gap that now spans the broken function is not examined; every other gap is
    assert all(not (run.start <= function_start < run.end) for run in scan.runs)
    assert len(starts) == (5 if which in (0, 6) else 4)  # an edge function takes one gap, a middle one two
    warnings = [text for level, text in bn.LOG if level == "warn"]
    assert any("1 functions or segments" in text and "Broken: address_ranges failed" in text for text in warnings)
    assert "at least" in report_core.padding_preview(scan, 4)


def test_function_without_a_start_is_counted():
    bv = _many_gaps_view(3)
    function = bv.functions[1]
    _break(function, "address_ranges", "BrokenRanges")
    _break(function, "start", "BrokenStart")
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions())
    assert scan.unlisted == 1 and not scan.complete


@pytest.mark.parametrize("prop", ["executable", "start"])
def test_segment_whose_properties_raise_is_skipped(prop):
    bv = _many_gaps_view(2)
    good = bn.Segment(0, 0x10, bn.SegmentFlag.SegmentReadable)
    bad = bn.Segment(0x1000, 0x60, bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentExecutable)
    _break(bad, prop, "BrokenSegment")
    bv._segments = [good, bad]
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions())
    assert scan.unlisted == 1 and scan.runs == () and not scan.complete
    plugin._register_settings()
    task = plugin.hide_padding_command(bv)
    assert task.outcome == "none" and "could not be read" in bn.MESSAGES[-1][1]
    assert bn.MESSAGES[-1][3] == bn.MessageBoxIcon.WarningIcon

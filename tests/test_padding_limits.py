"""Every limit of a padding scan reaches the user, and zero bytes next to unknown bytes are not hidden.

* The gap limit of :func:`function_gaps` marks the result incomplete ("at least N" and a note),
  in the core, the adapter and every message, as the run limit and failed reads do.
* When the range limit stops hiding part of the runs the user agreed to, a message says so.
* A run at one end of a gap keeps zero bytes only on the side of the function (fault model: a
  table or literal pool without a data variable sits right before or after int3/NOP filler).
"""

from __future__ import annotations

import itertools
import random

import binaryninja as bn
import pytest

from hidden_ranges import bn_adapter, plugin
from hidden_ranges.core import padding as padding_core
from hidden_ranges.core import report as report_core
from hidden_ranges.core.padding import (
    KIND_INT3,
    KIND_NOP,
    KIND_ZERO,
    PROFILES,
    Gap,
    PaddingRun,
    PaddingScan,
    edge_leading_run,
    edge_trailing_run,
    leading_run,
    scan_gap,
    trailing_run,
)
from hidden_ranges.core.ranges import RangeSet

X64 = PROFILES["x86_64"]
X86 = PROFILES["x86"]
ALL_PROFILES = list(PROFILES.values()) + [padding_core.GENERIC]


# --------------------------------------------------------------------------
# incompleteness reaches every message (property over all combinations)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("truncated, gaps_truncated, unread", list(itertools.product([False, True], repeat=3)))
@pytest.mark.parametrize("runs", [(), (PaddingRun(0, 8, "int3"),)])
def test_every_limit_makes_the_result_at_least_and_explains_it(truncated, gaps_truncated, unread, runs):
    scan = PaddingScan(runs, truncated, 5, 0, 0, 2 if unread else 0, gaps_truncated)
    incomplete = truncated or gaps_truncated or unread
    assert scan.complete is (not incomplete)
    notes = report_core.incomplete_notes(scan)
    assert bool(notes) is incomplete
    assert len(notes) == truncated + gaps_truncated + unread
    preview = report_core.padding_preview(scan, 4)
    assert ("at least" in preview) is incomplete
    message = report_core.no_padding_message(scan, 4)
    for note in notes:
        assert note in preview and note in message
    if gaps_truncated:
        assert "Only the first 5 gaps" in preview
        assert message.startswith("No padding of 4 or more bytes was found in the gaps that were examined")


def test_with_gaps_truncated_never_clears_the_flag():
    scan = PaddingScan((), False, 1)
    assert scan.with_gaps_truncated(False) == scan and scan.complete
    marked = scan.with_gaps_truncated(True)
    assert marked.gaps_truncated and not marked.complete
    assert marked.with_gaps_truncated(False).gaps_truncated


def test_gap_limit_is_far_above_the_run_limit():
    assert padding_core.DEFAULT_MAX_GAPS >= 1 << 22 > padding_core.DEFAULT_MAX_RUNS
    many = [(index * 0x20, index * 0x20 + 0x10) for index in range(200_001)]
    gaps, truncated = padding_core.function_gaps(many, [(0, 1 << 32)])
    assert len(gaps) == 200_000 and not truncated  # more than the old limit of 100000 gaps


def _padded_view():
    data = bytearray(b"\x55" * 0x100)
    data[0x10:0x20] = b"\xcc" * 0x10
    data[0x30:0x34] = b"\x0f\x1f\x40\x00"
    data[0x34:0x40] = b"\x55" * 0x0C
    data[0x40:0x48] = b"\xcc" * 8
    bv = bn.BinaryView(bytes(data), 0x1000, arch=bn.Architecture["x86_64"])
    bv.add_function(0x1000, 0x1010, "main")
    bv.add_function(0x1020, 0x1030, "second")
    bv.add_function(0x1080, 0x1090, "fourth")
    bv.add_function(0x1050, 0x1060, "third_tail", ranges=[(0x1034, 0x1040), (0x1050, 0x1060)])
    bv.add_data_var(0x1048)
    return bv


def _gap_limit(monkeypatch, limit):
    real = padding_core.function_gaps
    monkeypatch.setattr(bn_adapter.padding_core, "function_gaps", lambda e, s: real(e, s, max_gaps=limit))


def test_adapter_reports_the_gap_limit_as_incomplete(monkeypatch):
    _gap_limit(monkeypatch, 1)
    scan = bn_adapter.scan_padding(_padded_view(), bn_adapter.PaddingOptions())
    assert scan.gaps_truncated and not scan.complete and len(scan.runs) == 1
    preview = report_core.padding_preview(scan, 4)
    assert preview.startswith("Found at least 1 padding runs") and "gap limit" in preview
    warnings = [text for level, text in bn.LOG if level == "warn"]
    assert any("only the first 1 gaps" in text and "lower bound" in text for text in warnings)
    assert any("at least 1 padding runs" in text for level, text in bn.LOG if level == "info")


def test_task_shows_the_gap_limit_when_nothing_was_found(monkeypatch):
    _gap_limit(monkeypatch, 1)
    bv = _padded_view()
    plugin._register_settings()
    bn.Settings().set_integer(plugin.MIN_SIZE_KEY, 64)
    task = plugin.hide_padding_command(bv)
    assert task.outcome == "none"
    title, text, _, icon = bn.MESSAGES[-1]
    assert "in the gaps that were examined" in text and "gap limit" in text
    assert icon == bn.MessageBoxIcon.WarningIcon


def test_task_tells_the_user_when_the_range_limit_stops_hiding(monkeypatch):
    bv = _padded_view()
    plugin._register_settings()
    original = RangeSet.__init__

    def small(self, max_ranges=1):
        original(self, 1)

    monkeypatch.setattr(RangeSet, "__init__", small)
    bn.queue_response("message_box", bn.MessageBoxButtonResult.YesButton)
    task = plugin.hide_padding_command(bv)
    assert (task.hidden, task.not_hidden) == (1, 2) and task.outcome == "partial"
    _, text, _, icon = bn.MESSAGES[-1]
    assert text.startswith("Only 1 of 3 padding runs were hidden") and "2 runs stayed visible" in text
    assert icon == bn.MessageBoxIcon.WarningIcon


def test_partial_hide_message_text():
    assert report_core.partial_hide_message(0, 1) == (
        "Only 0 of 1 padding run were hidden: this view reached its limit of hidden ranges, so 1 run stayed "
        "visible (see the log). Unhide some ranges to make room.")


# --------------------------------------------------------------------------
# zero bytes on the side of the unknown bytes of a gap
# --------------------------------------------------------------------------


def test_table_zero_bytes_before_trailing_filler_are_not_padding():
    table = b"\x34\x12\x00\x00\x00\x00\xcc\xcc\xcc\xcc"
    assert trailing_run(table, X86) == (8, "mixed")  # the plain run (kept for whole gaps)
    assert edge_trailing_run(table, X86) == (4, KIND_INT3)
    assert edge_leading_run(b"\xcc\xcc\x00\x00\x34\x12", X86) == (2, KIND_INT3)
    # zero bytes next to the function stay padding
    assert edge_trailing_run(b"\x34\xcc\xcc\x00\x00", X86) == (4, "mixed")
    assert edge_leading_run(b"\x00\x00\xcc\xcc\x34", X86) == (4, "mixed")
    # a NOP that ends with a zero byte next to the function, and one that starts with zero bytes (ARM)
    assert edge_trailing_run(b"\x55\x00\x0f\x1f\x00", X64) == (3, KIND_NOP)
    armv7 = PROFILES["armv7"]
    assert edge_leading_run(b"\x00\x00\x00\xa0\xe1\xcc", armv7) == (5, "mixed")
    assert edge_leading_run(b"\x00\xf0\x20\xe3\x00\x00\x11", armv7) == (4, KIND_NOP)
    assert edge_leading_run(b"\x00\x00\x00\xbf\x11", PROFILES["thumb2"]) == (4, "mixed")
    # setting off: no zero bytes at all, as before
    assert edge_trailing_run(table, X86, zero=False) == trailing_run(table, X86, zero=False)


def test_scan_gap_keeps_whole_filler_gaps_and_trims_partial_runs():
    assert scan_gap(Gap(0x100, 0x104, b"\xcc\x00\xcc\x00"), X64) == [PaddingRun(0x100, 0x104, "mixed")]
    data = b"\xcc\xcc\x00\x00\x34\x12\x00\x00\x00\x00\xcc\xcc\xcc\xcc"
    assert scan_gap(Gap(0x100, 0x100 + len(data), data), X64) == [
        PaddingRun(0x100, 0x102, KIND_INT3), PaddingRun(0x10A, 0x10E, KIND_INT3)]
    # head and tail read apart that meet are still one run
    assert scan_gap(Gap(0x1000, 0x1018, b"\xcc\x00" * 8, b"\x00\xcc" * 8), X64) == [
        PaddingRun(0x1000, 0x1018, "mixed")]
    # a gap cut short by a variable: the run before it keeps no zero bytes after the int3 filler
    assert scan_gap(Gap(0x100, 0x110, b"\xcc\xcc\x00\x00", b"", False), X64) == [PaddingRun(0x100, 0x102, KIND_INT3)]
    assert scan_gap(Gap(0x100, 0x110, b"\x00\x00\x00\x00", b"", False), X64) == [PaddingRun(0x100, 0x104, KIND_ZERO)]


def _tokens(profile, zero):
    return list(profile.nops) + [bytes([value]) for value in profile.int3] + ([b"\x00"] if zero else [])


def _splits(data, start, end, tokens):
    if start == end:
        return True
    return any(data.startswith(token, start) and start + len(token) <= end and _splits(data, start + len(token), end,
                                                                                       tokens)
               for token in tokens)


def _reference_edge_trailing(data, profile, zero):
    """Brute force: the longest suffix = filler without zero-byte tokens, then only zero bytes."""
    tokens = _tokens(profile, False)
    size = len(data)
    for start in range(size + 1):
        for middle in range(start, size + 1):
            if (zero or middle == size) and not data[middle:].strip(b"\x00") and _splits(data, start, middle, tokens):
                return size - start
    return 0  # pragma: no cover


def _reference_edge_leading(data, profile, zero):
    """Brute force: the longest prefix = only zero bytes, then filler without zero-byte tokens."""
    tokens = _tokens(profile, False)
    for end in range(len(data), -1, -1):
        for middle in range(0, end + 1):
            if (zero or middle == 0) and not data[:middle].strip(b"\x00") and _splits(data, middle, end, tokens):
                return end
    return 0  # pragma: no cover


@pytest.mark.parametrize("profile", ALL_PROFILES, ids=lambda item: item.name)
def test_edge_runs_match_a_brute_force_reference(profile):
    rng = random.Random("edge-" + profile.name)
    alphabet = list(profile.nops) + [b"\xcc", b"\x00", b"\x00\x00", b"\x55", b"\x0f", b"\x66", b"\x1f", b"\xa0"]
    for _ in range(300):
        data = b"".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 7)))[:24]
        zero = rng.random() < 0.8
        lead, lead_kind = edge_leading_run(data, profile, zero)
        tail, tail_kind = edge_trailing_run(data, profile, zero)
        assert lead == _reference_edge_leading(data, profile, zero), data.hex()
        assert tail == _reference_edge_trailing(data, profile, zero), data.hex()
        # never more than the plain runs, so the bytes read_head/read_tail read are enough
        assert lead <= leading_run(data, profile, zero)[0] and tail <= trailing_run(data, profile, zero)[0]
        assert bool(lead) == bool(lead_kind) and bool(tail) == bool(tail_kind)


def test_edge_runs_do_bounded_work_on_large_alternating_filler():
    data = b"\x00\xcc" * (1 << 16)  # 128 KiB of alternating zero and int3 bytes: one extra short scan, no rescans
    calls = []
    assert edge_trailing_run(data, X64, poll=lambda: calls.append(1)) == (1, KIND_INT3)
    assert edge_leading_run(data, X64) == (2, "mixed")
    assert calls  # the scans still poll (cancellable)

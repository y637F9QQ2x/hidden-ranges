"""Failed reads during Hide Padding, the List Hidden Ranges log, and the per-view state cache.

Property asserted by fault injection: whichever read of a padding scan fails or comes back short,
the scan never looks complete (``scan.unread`` > 0), a warning names the failure, and the result is
reported as "at least N" (or as a warning that padding may have been missed when nothing was found).
"""

from __future__ import annotations

import random

import binaryninja as bn
import pytest

from hidden_ranges import bn_adapter, plugin
from hidden_ranges.core import padding as padding_core
from hidden_ranges.core import report as report_core
from hidden_ranges.core.ranges import MAX_RANGES, HiddenRange, RangeSet

SEED = 42


def _warns():
    return [text for level, text in bn.LOG if level == "warn"]


class FlakyReads(bn.BinaryView):
    """Read number ``at`` (counted from 0) raises (``mode="raise"``) or comes back short (``"short"``)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.at, self.mode, self.calls = -1, "raise", 0

    def read(self, addr, length):
        number = self.calls
        self.calls += 1
        if number == self.at or self.at == "all":
            if self.mode == "raise":
                raise RuntimeError("unreadable")
            return bn.BinaryView.read(self, addr, max(0, length - 1))
        return bn.BinaryView.read(self, addr, length)


def _two_functions(cls=bn.BinaryView, filler=b"\xcc" * 0x13):
    data = b"\x55" + filler + b"\x55"
    bv = cls(data, 0x1000, arch=bn.Architecture["x86_64"])
    bv.add_function(0x1000, 0x1001, "a")
    bv.add_function(0x1000 + len(data) - 1, 0x1000 + len(data), "b")
    return bv


def test_failed_reads_are_warned_and_shown_not_hidden_as_no_padding():
    bv = _two_functions(FlakyReads)
    bv.at = "all"
    task = plugin.PaddingTask(bv, bn_adapter.PaddingOptions())
    task.run()
    assert task.outcome == "none"
    assert task.scan.unread == 1 and not task.scan.complete
    assert any("reads failed or came back short in 1 gaps" in text and "RuntimeError" in text for text in _warns())
    _, text, _, icon = bn.MESSAGES[-1]
    assert "could not be read in full" in text and "may have been missed" in text
    assert icon == bn.MessageBoxIcon.WarningIcon


def test_a_short_tail_read_is_warned_and_counted():
    # a large gap: the head read stops at code, the tail read comes back short
    data = b"\x55" * 0x10 + b"\xcc" * 0x20 + b"\x11" * 0x100 + b"\xcc" * 0x30 + b"\x55" * 0x10
    bv = FlakyReads(data, 0, arch=bn.Architecture["x86_64"])
    bv.add_function(0, 0x10, "a")
    bv.add_function(len(data) - 0x10, len(data), "b")
    bv.at, bv.mode = 1, "short"  # read 0 is the head, read 1 the first tail read
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(min_size=4, max_gap_read=0x40))
    assert [(run.start, run.end) for run in scan.runs] == [(0x10, 0x30)]
    assert scan.unread == 1
    assert any("at least 1 runs were found" in text for text in _warns())
    assert report_core.padding_preview(scan, 4).startswith("Found at least 1 padding runs")


def test_symbol_listing_failure_counts_the_gap_as_unread():
    class NoSymbols(bn.BinaryView):
        def get_symbols(self, start=None, length=None, namespace=None):
            raise RuntimeError("x")

    scan = bn_adapter.scan_padding(_two_functions(NoSymbols), bn_adapter.PaddingOptions())
    assert not scan.runs and scan.unread == 1
    assert any("symbols at 0x1001" in text for text in _warns())


def test_read_without_a_collector_keeps_its_answer():
    failures = bn_adapter.ReadFailures()
    bv = _two_functions()
    assert bn_adapter._read(bv, 0x1000, 4, failures) == b"\x55\xcc\xcc\xcc"
    assert failures.count == 0
    assert bn_adapter._read(bv, 0x1013, 8, failures) == b"\xcc\x55"
    assert failures.count == 1 and failures.first == "0x1013: 2 of 8 bytes"


@pytest.mark.parametrize("mode", ["raise", "short"])
def test_every_read_fault_point_is_reported(mode):
    """Fault injection over every read of a scan of a view with several gaps."""
    rng = random.Random(SEED)
    data = bytearray(b"\x55" * 0x400)
    for start in range(0x10, 0x3F0, 0x40):
        data[start:start + rng.randrange(4, 0x30)] = b"\xcc" * 0x30
    data = bytes(data[:0x400])
    starts = list(range(0, 0x400, 0x40))

    def view():
        bv = FlakyReads(data, 0, arch=bn.Architecture["x86_64"])
        for start in starts:
            bv.add_function(start, start + 0x10, f"f{start:x}")
        return bv

    clean = view()
    baseline = bn_adapter.scan_padding(clean, bn_adapter.PaddingOptions(max_gap_read=0x20))
    assert baseline.complete and baseline.runs
    total = clean.calls
    for at in range(total):
        bn.LOG.clear()
        bv = view()
        bv.at, bv.mode = at, mode
        scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(max_gap_read=0x20))
        assert scan.unread >= 1 and not scan.complete, at
        assert any("reads failed or came back short" in text for text in _warns()), at
        for run in scan.runs:  # a failed read never invents padding
            assert any(b.start <= run.start and run.end <= b.end for b in baseline.runs), (at, run)
        if scan.runs:
            assert "at least" in report_core.padding_preview(scan, 4)
        else:
            assert "may have been missed" in report_core.no_padding_message(scan, 4)


def test_core_counts_unread_gaps():
    profile = padding_core.profile_for("x86_64")
    gaps = [padding_core.Gap(0, 8, b"\xcc" * 8), padding_core.Gap(16, 32, b"\xcc" * 4, unread=True)]
    scan = padding_core.find_padding(gaps, profile, 4)
    assert scan.unread == 1 and not scan.complete and len(scan.runs) == 2
    assert padding_core.find_padding(gaps[:1], profile, 4).complete
    text = report_core.no_padding_message(padding_core.PaddingScan((), False, 3, 2, 0, 2), 4)
    assert text.startswith("No padding of 4 or more bytes was found between functions (2 runs are hidden already).")
    assert "The bytes of 2 gaps between functions could not be read in full" in text
    plain = report_core.no_padding_message(padding_core.PaddingScan((), False, 1), 4)
    assert plain == "No padding of 4 or more bytes was found between functions."


def test_function_collection_polls_for_cancel():
    bv = bn.BinaryView(b"\x55" * 0x2000, 0, arch=bn.Architecture["x86_64"])
    for number in range(300):
        bv.add_function(number * 0x10, number * 0x10 + 8, f"f{number}")
    messages = []
    bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(), messages.append)
    assert messages[0] == "collecting function 256 of 300"

    def cancel(message):
        raise bn_adapter.Cancelled(message)

    with pytest.raises(bn_adapter.Cancelled, match="collecting function"):
        bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(), cancel)


# --------------------------------------------------------------------------
# List Hidden Ranges: the log holds every range the report points to


def test_log_holds_every_range_past_the_report_rows():
    assert bn_adapter.MAX_LOG_LINES >= MAX_RANGES
    count = report_core.MAX_ROWS + 5
    ranges, _ = RangeSet.from_ranges(HiddenRange(0x10000 + n * 4, 0x10002 + n * 4, f"r{n}") for n in range(count))
    bv = bn.BinaryView(b"\x00" * 4, 0x1000)
    bn_adapter.save(bv, ranges)
    markdown, plain, lines = bn_adapter.report(bv)
    assert f"The first {report_core.MAX_ROWS} of {count} ranges are listed; the log holds every range." in markdown
    assert len(lines) == count and lines[-1] == report_core.range_line(ranges.ranges[-1])
    assert not any("more ranges" in line for line in lines)


# --------------------------------------------------------------------------
# per-view state cache


def test_views_of_one_file_have_their_own_state():
    class Typed(bn.BinaryView):
        def __init__(self, *args, view_type="PE", **kwargs):
            super().__init__(*args, **kwargs)
            self.view_type = view_type

    pe = Typed(b"\x00" * 0x20, 0x1000)
    raw = Typed(b"\x00" * 0x20, 0x1000, view_type="Raw")
    raw.file = pe.file  # Raw and PE share one FileMetadata
    assert bn_adapter.view_key(pe) == ("session", pe.file.session_id, "PE")
    assert bn_adapter.view_key(pe) != bn_adapter.view_key(raw)
    bn_adapter.hide(pe, 0x1000, 0x1004, "x")
    bn_adapter.set_shown(pe, True)
    assert not bn_adapter.state_for(raw).shown and not bn_adapter.state_for(raw).ranges
    assert bn_adapter.state_for(pe).shown and len(bn_adapter.state_for(pe).ranges) == 1


def test_view_type_that_cannot_be_read_falls_back_to_the_session():
    class Broken(bn.BinaryView):
        @property
        def view_type(self):
            raise RuntimeError("x")

    bv = Broken(b"\x00" * 4)
    assert bn_adapter.view_key(bv) == ("session", bv.file.session_id)


def test_state_cache_is_bounded_and_keeps_recent_views():
    views = [bn.BinaryView(b"\x00" * 4, 0x1000) for _ in range(bn_adapter.MAX_CACHED_VIEWS + 10)]
    first = views[0]
    bn_adapter.hide(first, 0x1000, 0x1002, "kept")
    for bv in views[1:]:
        bn_adapter.state_for(bv)
        bn_adapter.state_for(first)  # used recently: never the one dropped
    assert len(bn_adapter._STATES) == bn_adapter.MAX_CACHED_VIEWS
    assert bn_adapter.view_key(first) in bn_adapter._STATES
    assert bn_adapter.view_key(views[1]) not in bn_adapter._STATES
    # a dropped view is read again from its metadata
    assert not bn_adapter.state_for(views[1]).ranges
    assert [item.label for item in bn_adapter.state_for(first).ranges] == ["kept"]

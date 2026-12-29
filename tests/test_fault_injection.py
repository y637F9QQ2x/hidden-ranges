"""Fault injection: every metadata call of the adapter fails or answers emptily in turn.

Invariants asserted for every operation and every fault point:

* only the plugin's own errors (``HiddenRangesError``) leave the adapter, and no command lets any
  exception escape;
* the cached state always equals what a fresh read of the metadata gives (view and storage agree);
* a failed operation leaves the stored ranges as they were or as the operation intended, never
  anything else; a failed read never empties or overwrites them;
* padding never replaces, trims or relabels a range that was hidden already.
"""

from __future__ import annotations

import contextlib
import random

import binaryninja as bn
import pytest

from hidden_ranges import bn_adapter, plugin
from hidden_ranges.core.errors import HiddenRangesError, StoreError
from hidden_ranges.core.padding import PaddingRun
from hidden_ranges.core.ranges import HiddenRange

YES = bn.MessageBoxButtonResult.YesButton
USER = (HiddenRange(0x1004, 0x1008, "my note"), HiddenRange(0x1030, 0x1038, "u1"), HiddenRange(0x1060, 0x1068, "u2"))
EMPTY_ANSWERS = (None, "", b"", {}, 0)


class Injected(RuntimeError):
    pass


class FaultyView(bn.BinaryView):
    """Fails (or answers ``answer``) on call number ``at`` of ``method`` (counted from 0)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.method, self.at, self.answer, self.calls = None, -1, Injected, 0

    def arm(self, method, at, answer=Injected):
        self.method, self.at, self.answer, self.calls = method, at, answer, 0

    def disarm(self):
        self.method = None

    def _fault(self, method):
        if self.method != method:
            return False
        number = self.calls
        self.calls += 1
        if number != self.at:
            return False
        if self.answer is Injected:
            raise Injected(f"{method} failed")
        return True

    def query_metadata(self, key):
        if self._fault("query_metadata"):
            return self.answer
        return super().query_metadata(key)

    def store_metadata(self, key, md, flags=None, isAuto=None):
        self._fault("store_metadata")
        super().store_metadata(key, md, flags, isAuto)

    def remove_metadata(self, key):
        self._fault("remove_metadata")
        super().remove_metadata(key)

    @contextlib.contextmanager
    def undoable_transaction(self):
        self._fault("undoable_transaction")
        with super().undoable_transaction():
            yield
        self._fault("undoable_transaction_exit")


def _view(view_class=FaultyView):
    data = b"\x55\x55" + b"\xcc" * 14 + b"\x55\x55" + b"\x00" * 14 + b"\x55\x55" + b"\x90" * 0x5E
    bv = view_class(data, 0x1000, arch=bn.Architecture["x86_64"])
    bv.add_function(0x1000, 0x1002, "a")
    bv.add_function(0x1010, 0x1012, "b")
    bv.add_function(0x1020, 0x1022, "c")
    for item in USER:
        bn_adapter.hide(bv, item.start, item.end, item.label)
    return bv


def _fresh(bv):
    bn_adapter.forget(bv)
    return bn_adapter.state_for(bv).ranges.ranges


OPERATIONS = {
    "hide": lambda bv: bn_adapter.hide(bv, 0x1080, 0x1088, "new"),
    "hide_over": lambda bv: bn_adapter.hide(bv, 0x1000, 0x1040, "over"),
    "unhide_at": lambda bv: bn_adapter.unhide_at(bv, 0x1004),
    "unhide_all": bn_adapter.unhide_all,
    "hide_runs": lambda bv: bn_adapter.hide_runs(bv, [PaddingRun(0x1002, 0x1010, "int3"),
                                                      PaddingRun(0x1028, 0x1040, "nop")]),
    "scan_and_hide": lambda bv: bn_adapter.hide_runs(bv, bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions()).runs),
    "toggle": lambda bv: bn_adapter.set_shown(bv, True),
    "report": bn_adapter.report,
}
METHODS = ("query_metadata", "store_metadata", "remove_metadata", "undoable_transaction", "undoable_transaction_exit")


def _expected(name, cached):
    bv = _view(bn.BinaryView)
    if not cached:
        bn_adapter.forget(bv)
    OPERATIONS[name](bv)
    return _fresh(bv)


def _user_ranges_kept(ranges, allow_change):
    if allow_change:
        return
    for item in USER:
        for address in range(item.start, item.end):
            found = next((other for other in ranges if other.start <= address < other.end), None)
            assert found is not None and found.label == item.label, (hex(address), ranges)


@pytest.mark.parametrize("cached", [True, False], ids=["cached", "reopened"])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("name", sorted(OPERATIONS))
def test_operation_under_faults(name, method, cached):
    expected = _expected(name, cached)
    for at in range(6):
        for answer in ((Injected,) + EMPTY_ANSWERS if method == "query_metadata" else (Injected,)):
            bv = _view()
            original = _fresh(bv) if not cached else bn_adapter.state_for(bv).ranges.ranges
            assert original == USER
            if not cached:
                bn_adapter.forget(bv)
            bv.arm(method, at, answer)
            try:
                OPERATIONS[name](bv)
                failed = False
            except HiddenRangesError:
                failed = True
            # anything else propagates and fails the test
            bv.disarm()
            cached_view = bn_adapter.state_for(bv)
            seen = None if cached_view.error is not None else cached_view.ranges.ranges
            fresh = _fresh(bv)
            if seen is not None:
                assert seen == fresh, (name, method, at, answer)  # the view shows what is stored
            if failed:
                assert fresh in (original, expected), (name, method, at, answer, fresh)
            elif name not in ("toggle", "report"):
                # a faulty read that answered emptily is an error state; nothing was written then
                assert fresh in (expected, original), (name, method, at, answer, fresh)
            else:
                assert fresh == original
            _user_ranges_kept(fresh, name in ("hide_over", "unhide_at", "unhide_all") and fresh == expected)


def test_a_failed_read_after_reopening_never_overwrites_stored_ranges():
    bv = _view()
    stored = bv.metadata[bn_adapter.STATE_KEY]
    bn_adapter._STATES.clear()  # reopened
    bv.arm("query_metadata", 1)  # the revision answers, the state read fails
    with pytest.raises(StoreError, match="try again"):
        bn_adapter.hide(bv, 0x10F0, 0x10F8, "new")
    bv.disarm()
    assert bv.metadata[bn_adapter.STATE_KEY] == stored
    assert bn_adapter.state_for(bv).ranges.ranges == USER

    class AlwaysFails(bn.BinaryView):
        def query_metadata(self, key):
            raise RuntimeError("transient metadata failure")

    broken = AlwaysFails(b"\x00" * 16)
    broken.metadata[bn_adapter.STATE_KEY] = stored
    with pytest.raises(StoreError):
        bn_adapter.hide(broken, 0, 4, "new")
    assert broken.metadata[bn_adapter.STATE_KEY] == stored and bn_adapter.REVISION_KEY not in broken.metadata


def test_revision_without_ranges_is_not_treated_as_empty():
    bv = bn.BinaryView(b"\x00" * 16)
    bv.metadata[bn_adapter.REVISION_KEY] = "abc"
    state = bn_adapter.state_for(bv)
    assert state.error and state.unreadable
    with pytest.raises(StoreError, match="Unhide All"):
        bn_adapter.hide(bv, 0, 4, "x")


def test_padding_never_changes_user_ranges():
    """The inspector's repro: a user range inside a padding run keeps its bytes and label."""
    bv = bn.BinaryView(b"\x55\xc3" + b"\xcc" * 14 + b"\x55\xc3" + b"\x00" * 14 + b"\x55\xc3", 0x1000,
                       arch=bn.Architecture["x86_64"])
    for start in (0x1000, 0x1010, 0x1020):
        bv.add_function(start, start + 2)
    bn_adapter.hide(bv, 0x1004, 0x1008, "my note")
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions())
    assert scan.partly_hidden == 1
    assert bn_adapter.hide_runs(bv, scan.runs) == (len(scan.runs), 0)
    assert _fresh(bv) == (HiddenRange(0x1002, 0x1004, "padding (int3)"), HiddenRange(0x1004, 0x1008, "my note"),
                          HiddenRange(0x1008, 0x1010, "padding (int3)"), HiddenRange(0x1012, 0x1020, "padding (zero)"))
    # ranges hidden between the scan and the confirmation are kept too
    bn_adapter.unhide_all(bv)
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions())
    bn_adapter.hide(bv, 0x100C, 0x1014, "later")
    bn_adapter.hide_runs(bv, scan.runs)
    assert HiddenRange(0x100C, 0x1014, "later") in _fresh(bv)
    assert any("overlapped ranges that were hidden already" in text for level, text in bn.LOG if level == "info")


def test_padding_property_random_user_ranges():
    rng = random.Random(7)
    for _ in range(60):
        bv = _view(bn.BinaryView)
        user = list(bn_adapter.state_for(bv).ranges)
        for _ in range(rng.randrange(0, 5)):
            low = 0x1000 + rng.randrange(0, 0x70)
            user.append(bn_adapter.hide(bv, low, low + rng.randrange(1, 12), f"user{rng.randrange(3)}"))
        before = {address: item.label for item in bn_adapter.state_for(bv).ranges
                  for address in range(item.start, item.end)}
        runs = []
        for _ in range(rng.randrange(1, 6)):
            low = 0x1000 + rng.randrange(0, 0x70)
            runs.append(PaddingRun(low, low + rng.randrange(1, 20), rng.choice(["int3", "zero", "nop"])))
        bn_adapter.hide_runs(bv, runs)
        after = {address: item.label for item in _fresh(bv) for address in range(item.start, item.end)}
        for address, label in before.items():
            assert after[address] == label
        for run in runs:
            assert all(address in after for address in range(run.start, run.end))


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------


COMMANDS = {
    "hide_selection": lambda bv: (bn.queue_response("text_line", "x"), plugin.hide_selection_command(bv, 0x1080, 8)),
    "unhide_at": lambda bv: plugin.unhide_at_command(bv, 0x1004),
    "unhide_all": lambda bv: (bn.queue_response("message_box", YES), plugin.unhide_all_command(bv)),
    "toggle": plugin.toggle_command,
    "list": plugin.list_command,
    "padding": lambda bv: (bn.queue_response("message_box", YES), plugin.hide_padding_command(bv)),
}


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_commands_never_raise_under_faults(name, method):
    plugin._register_settings()
    for at in range(5):
        bv = _view()
        bv.arm(method, at)
        COMMANDS[name](bv)  # no exception may escape a command
        bv.disarm()
        state = bn_adapter.state_for(bv)
        if state.error is None:
            assert state.ranges.ranges == _fresh(bv)


def test_store_failure_is_reported_and_view_matches_storage():
    plugin._register_settings()
    bv = _view()
    bv.arm("store_metadata", 1)  # the state is written, the revision write fails
    bn.queue_response("text_line", "x")
    assert plugin.hide_selection_command(bv, 0x1080, 8) is None
    assert "Hiding the range failed: could not store the hidden ranges (Injected" in bn.MESSAGES[-1][1]
    bv.disarm()
    shown = bn_adapter.state_for(bv).ranges.ranges
    assert shown == _fresh(bv)


def test_unexpected_exceptions_in_commands_are_reported(monkeypatch):
    bv = _view()

    def boom(*args, **kwargs):
        raise ValueError("unexpected")

    monkeypatch.setattr(bn_adapter, "report", boom)
    plugin.list_command(bv)
    assert "Listing the hidden ranges failed: ValueError: unexpected" in bn.MESSAGES[-1][1]
    monkeypatch.setattr(bn_adapter, "set_shown", boom)
    assert plugin.toggle_command(bv) is False
    monkeypatch.setattr(bn_adapter, "state_for", boom)
    task = plugin.PaddingTask(bv, bn_adapter.PaddingOptions())
    task.start()
    assert task.outcome == "failed"


@pytest.mark.parametrize("stale", [False, True])
def test_hide_padding_refuses_unreadable_state_before_scanning(stale, monkeypatch):
    bv = _view()
    scans = []
    monkeypatch.setattr(bn_adapter, "scan_padding", lambda *args: scans.append(args))
    if stale:
        bn_adapter._STATES.clear()
        bv.arm("query_metadata", 1)
        task = plugin.PaddingTask(bv, bn_adapter.PaddingOptions())
        task.start()
        bv.disarm()
        assert "Try again." in bn.MESSAGES[-1][1]
    else:
        bv.metadata[bn_adapter.STATE_KEY] = "garbage"
        bn_adapter.forget(bv)  # as on reopening the database
        task = plugin.hide_padding_command(bv)
        assert "Use Unhide All to discard them first." in bn.MESSAGES[-1][1]
    assert task.outcome == "unreadable" and scans == []
    assert len(bn.MESSAGES) == 1  # no confirmation was asked


def test_scan_padding_itself_refuses_unreadable_state():
    bv = _view()
    bv.metadata[bn_adapter.STATE_KEY] = "garbage"
    bn_adapter.forget(bv)
    with pytest.raises(StoreError, match="Unhide All"):
        bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions())


def test_unhide_all_does_not_offer_to_discard_after_a_failed_read():
    bv = _view()
    bn_adapter._STATES.clear()
    bv.arm("query_metadata", 1)
    assert plugin.unhide_all_command(bv) == 0
    bv.disarm()
    assert "Nothing was changed; try again." in bn.MESSAGES[-1][1]
    assert bn_adapter.state_for(bv).ranges.ranges == USER


def test_discard_failure_is_reported():
    bv = _view()
    bv.metadata[bn_adapter.STATE_KEY] = "garbage"
    bn_adapter.forget(bv)
    bv.arm("remove_metadata", 0)
    bn.queue_response("message_box", YES)
    assert plugin.unhide_all_command(bv) == 0
    assert "Discarding the stored hidden ranges failed" in bn.MESSAGES[-1][1]


def test_padding_scan_polls_inside_a_large_gap():
    zeros = b"\x00" * (3 * (1 << 16))
    bv = bn.BinaryView(b"\x55" * 4 + zeros + b"\x55" * 4, 0, arch=bn.Architecture["x86_64"])
    bv.add_function(0, 4)
    bv.add_function(4 + len(zeros), 8 + len(zeros))
    messages = []
    scan = bn_adapter.scan_padding(bv, bn_adapter.PaddingOptions(), messages.append)
    assert [(run.start, run.end) for run in scan.runs] == [(4, 4 + len(zeros))]
    assert messages[0] == "scanning gap 1 of 1" and len(messages) >= 3

"""The commands: prompts, confirmations, background task and messages."""

from __future__ import annotations

import binaryninja as bn
import pytest

from hidden_ranges import bn_adapter, plugin
from hidden_ranges.core.ranges import HiddenRange

YES = bn.MessageBoxButtonResult.YesButton
NO = bn.MessageBoxButtonResult.NoButton


@pytest.fixture
def bv():
    view = bn.BinaryView(b"\x55" * 0x10 + b"\xcc" * 0x10 + b"\x55" * 0x10, 0x1000, arch=bn.Architecture["x86_64"])
    view.add_function(0x1000, 0x1010, "main", blocks=[(0x1000, 0x1008), (0x1008, 0x1010)])
    view.add_function(0x1020, 0x1030, "second")
    plugin._register_settings()
    return view


def _ranges(view):
    return bn_adapter.state_for(view).ranges.ranges


def test_hide_selection_with_a_label(bv):
    bn.queue_response("text_line", "  checks  ")
    stored = plugin.hide_selection_command(bv, 0x1004, 8)
    assert stored == HiddenRange(0x1004, 0x100C, "checks")
    assert bn.PROMPTS == [("text_line", "Label for the hidden range (empty: in main)")]
    assert any("hid 0x1004-0x100c (8 bytes): checks" in text for _, text in bn.LOG)


def test_hide_selection_default_label_and_cancel(bv):
    bn.queue_response("text_line", "")
    assert plugin.hide_selection_command(bv, 0x1000, 4).label == "main"
    bn.queue_response("text_line", None)
    assert plugin.hide_selection_command(bv, 0x1020, 4) is None
    assert len(_ranges(bv)) == 1


def test_long_labels_are_shortened_with_a_warning(bv):
    bn.queue_response("text_line", "x" * 500)
    stored = plugin.hide_selection_command(bv, 0x1000, 4)
    assert len(stored.label) == 200
    assert any("shortened or cleaned" in text for level, text in bn.LOG if level == "warn")


def test_hide_selection_failure_is_reported(bv):
    bv.metadata[bn_adapter.STATE_KEY] = "garbage"
    bn.queue_response("text_line", "x")
    assert plugin.hide_selection_command(bv, 0x1000, 4) is None
    assert bn.MESSAGES[-1][3] == bn.MessageBoxIcon.ErrorIcon
    assert "Hiding the range failed" in bn.MESSAGES[-1][1]
    assert any(level == "error" for level, _ in bn.LOG)


def test_hide_basic_block(bv):
    bn.queue_response("text_line", "tail")
    assert plugin.hide_block_command(bv, 0x100A) == HiddenRange(0x1008, 0x1010, "tail")
    assert plugin.hide_block_command(bv, 0x1018) is None
    assert "There is no basic block at 0x1018." in bn.MESSAGES[-1][1]


def test_unhide_at_cursor(bv):
    bn_adapter.hide(bv, 0x1000, 0x1008, "x")
    assert plugin.unhide_at_command(bv, 0x1050) is None
    assert "No hidden range contains 0x1050." in bn.MESSAGES[-1][1]
    assert plugin.unhide_at_command(bv, 0x1004) == HiddenRange(0x1000, 0x1008, "x")
    assert _ranges(bv) == ()


def test_unhide_at_cursor_failure(bv):
    bn_adapter.hide(bv, 0x1000, 0x1008, "x")
    state = bn_adapter.state_for(bv)
    state.error = "unreadable"
    assert plugin.unhide_at_command(bv, 0x1004) is None
    assert "Unhiding the range failed" in bn.MESSAGES[-1][1]


def test_unhide_all_asks_first(bv):
    assert plugin.unhide_all_command(bv) == 0
    assert "No address range is hidden" in bn.MESSAGES[-1][1]
    bn_adapter.hide(bv, 0x1000, 0x1004, "a")
    bn_adapter.hide(bv, 0x1020, 0x1024, "b")
    bn.queue_response("message_box", NO)
    assert plugin.unhide_all_command(bv) == 0 and len(_ranges(bv)) == 2
    assert bn.MESSAGES[-1][1] == "Unhide all 2 hidden ranges of this view?"
    bn.queue_response("message_box", YES)
    assert plugin.unhide_all_command(bv) == 2 and _ranges(bv) == ()


def test_unhide_all_failure(bv, monkeypatch):
    bn_adapter.hide(bv, 0x1000, 0x1004, "a")

    def fail(view):
        raise bn_adapter.StoreError("disk full")

    monkeypatch.setattr(bn_adapter, "unhide_all", fail)
    bn.queue_response("message_box", YES)
    assert plugin.unhide_all_command(bv) == 0
    assert "Unhiding all ranges failed: disk full" in bn.MESSAGES[-1][1]


def test_unhide_all_offers_to_discard_unreadable_state(bv):
    bv.metadata[bn_adapter.STATE_KEY] = "[1, 2"
    bn.queue_response("message_box", NO)
    assert plugin.unhide_all_command(bv) == 0
    assert bn_adapter.STATE_KEY in bv.metadata
    bn.queue_response("message_box", YES)
    assert plugin.unhide_all_command(bv) == 0
    assert bn_adapter.STATE_KEY not in bv.metadata
    assert "Discard them?" in bn.MESSAGES[-1][1]


def test_toggle(bv):
    bn_adapter.hide(bv, 0x1000, 0x1004, "a")
    assert plugin.toggle_command(bv) is True
    assert plugin.toggle_command(bv) is False
    texts = [text for _, text in bn.LOG]
    assert any("showing all 1 hidden ranges in full" in text for text in texts)
    assert any("collapsing 1 hidden ranges again" in text for text in texts)


def test_list(bv):
    bn_adapter.hide(bv, 0x1000, 0x1004, "a")
    plugin.list_command(bv)
    title, markdown, plain = bn.REPORTS[-1]
    assert title == "Hidden Ranges: sample.bin"
    assert "[0x1000](binaryninja://?expr=0x1000)" in markdown and "0x1000-0x1004  4 bytes  a" in plain
    assert ("info", "Hidden Ranges: 0x1000-0x1004  4 bytes  a") in bn.LOG


def test_hide_padding_confirmed(bv):
    bn.queue_response("message_box", YES)
    task = plugin.hide_padding_command(bv)
    assert task.outcome == "hidden" and task.hidden == 1 and task.finished
    assert task.can_cancel
    assert bn.MESSAGES[-1][1].startswith("Found 1 padding runs of 4 or more bytes (16 bytes)")
    assert _ranges(bv) == (HiddenRange(0x1010, 0x1020, "padding (int3)"),)
    # nothing new the second time
    task = plugin.hide_padding_command(bv)
    assert task.outcome == "none"
    assert "(1 runs are hidden already)" in bn.MESSAGES[-1][1]


def test_hide_padding_declined_and_threshold(bv):
    bn.queue_response("message_box", NO)
    assert plugin.hide_padding_command(bv).outcome == "declined"
    assert _ranges(bv) == ()
    bn.Settings().set_integer(plugin.MIN_SIZE_KEY, 64)
    task = plugin.hide_padding_command(bv)
    assert task.outcome == "none"
    assert bn.MESSAGES[-1][1] == "No padding of 64 or more bytes was found between functions."


def test_hide_padding_cancel_and_failures(bv, monkeypatch):
    task = plugin.PaddingTask(bv, bn_adapter.PaddingOptions())
    task.cancel()
    task.start()
    assert task.outcome == "cancelled"

    def boom(*args, **kwargs):
        raise RuntimeError("scan broke")

    monkeypatch.setattr(bn_adapter, "scan_padding", boom)
    task = plugin.hide_padding_command(bv)
    assert task.outcome == "failed" and "The padding scan failed: scan broke" in bn.MESSAGES[-1][1]


def test_hide_padding_cancelled_after_the_scan(bv, monkeypatch):
    real = bn_adapter.scan_padding

    def scan_then_cancel(view, options, progress):
        result = real(view, options, progress)
        task.cancel()
        return result

    monkeypatch.setattr(bn_adapter, "scan_padding", scan_then_cancel)
    task = plugin.PaddingTask(bv, bn_adapter.PaddingOptions())
    task.start()
    assert task.outcome == "cancelled" and _ranges(bv) == ()


def test_hide_padding_apply_failure(bv, monkeypatch):
    def boom(*args):
        raise RuntimeError("store broke")

    monkeypatch.setattr(bn_adapter, "hide_runs", boom)
    bn.queue_response("message_box", YES)
    task = plugin.hide_padding_command(bv)
    assert task.outcome == "failed" and "Hiding the padding failed: store broke" in bn.MESSAGES[-1][1]


def test_progress_raises_when_cancelled(bv):
    task = plugin.PaddingTask(bv, bn_adapter.PaddingOptions())
    task._report_progress("working")
    assert task.progress == "Hidden Ranges: working"
    task.cancel()
    with pytest.raises(bn_adapter.Cancelled):
        task._report_progress("more")


def test_load_options_defaults_and_values():
    assert plugin.load_options() == bn_adapter.PaddingOptions()  # nothing registered: defaults
    plugin._register_settings()
    settings = bn.Settings()
    settings.set_integer(plugin.MIN_SIZE_KEY, 0)
    settings.set_bool(plugin.ZERO_KEY, False)
    settings.set_integer(plugin.GAP_READ_KEY, 1)
    assert plugin.load_options() == bn_adapter.PaddingOptions(1, False, 64)


def test_settings_registration_is_valid_and_idempotent():
    plugin._register_settings()
    plugin._register_settings()
    assert bn.Settings.rejected == []
    assert set(bn.Settings.schema) == {key for key, _ in plugin.SETTINGS}
    assert not any(level == "warn" for level, _ in bn.LOG)


def test_settings_registration_failure_is_logged(monkeypatch):
    monkeypatch.setattr(bn.Settings, "register_setting", lambda self, key, properties: False)
    plugin._register_settings()
    assert sum("could not register setting" in text for _, text in bn.LOG) == 3


def test_validity_checks(bv):
    assert plugin._range_ok(bv, 0x1000, 4) and not plugin._range_ok(bv, 0x1000, True)
    assert not plugin._range_ok(bv, (1 << 64) - 2, 4)
    assert plugin._address_ok(bv, 0) and not plugin._address_ok(bv, "x")
    assert not plugin._hidden_at(bv, 0x1000)
    bn_adapter.hide(bv, 0x1000, 0x1004, "a")
    assert plugin._hidden_at(bv, 0x1000) and not plugin._hidden_at(bv, 0x1004)
    assert not plugin._hidden_at(None, 0x1000)

    class Broken:
        def query_metadata(self, key):
            raise KeyError(key)

        @property
        def file(self):
            raise RuntimeError("closed")

    assert plugin._hidden_at(Broken(), 0) is False


def test_hidden_at_survives_adapter_errors(bv, monkeypatch):
    def boom(view):
        raise RuntimeError("x")

    monkeypatch.setattr(bn_adapter, "state_for", boom)
    assert plugin._hidden_at(bv, 0x1000) is False


def test_register_without_render_layers(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    monkeypatch.delattr(bn, "RenderLayer")
    assert plugin.register() is True
    assert any("no render layers" in text for level, text in bn.LOG if level == "warn")
    assert len(bn.PluginCommand.registered) == len(plugin.COMMANDS)


def test_commands_table_is_consistent():
    names = [entry[0] for entry in plugin.COMMANDS]
    assert len(names) == len(set(names))
    assert {entry[2] for entry in plugin.COMMANDS} == {"range", "address", "view"}

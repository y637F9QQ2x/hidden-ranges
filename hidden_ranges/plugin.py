"""Binary Ninja registration: settings, the Hidden Ranges commands and the render layer."""

from __future__ import annotations

import json
from typing import Any, Callable, Optional, Tuple

import binaryninja
from binaryninja import BackgroundTaskThread, PluginCommand, Settings, log_error, log_info, log_warn

from . import bn_adapter
from .core.errors import HiddenRangesError
from .core.padding import PaddingScan
from .core.ranges import HiddenRange, clean_label, is_address
from .core.report import no_padding_message, padding_preview, partial_hide_message

TITLE = "Hidden Ranges"
SETTINGS_GROUP = "hidden_ranges"
MIN_SIZE_KEY = f"{SETTINGS_GROUP}.paddingMinSize"
ZERO_KEY = f"{SETTINGS_GROUP}.paddingZeroBytes"
GAP_READ_KEY = f"{SETTINGS_GROUP}.paddingGapReadLimit"

SETTINGS: Tuple[Tuple[str, dict], ...] = (
    (MIN_SIZE_KEY, {
        "title": "Padding Minimum Size",
        "type": "number",
        "default": 4,
        "minValue": 1,
        "maxValue": 1048576,
        "description": "Hide Padding reports only runs of filler bytes at least this long (bytes).",
    }),
    (ZERO_KEY, {
        "title": "Zero Bytes Are Padding",
        "type": "boolean",
        "default": True,
        "description": "Hide Padding also treats runs of zero bytes between functions as padding, besides int3 and "
                       "NOP filler.",
    }),
    (GAP_READ_KEY, {
        "title": "Padding Gap Read Limit",
        "type": "number",
        "default": 1048576,
        "minValue": 64,
        "maxValue": 268435456,
        "description": "Hide Padding reads at most this many bytes from each end of one gap between functions; filler "
                       "in the middle of a larger gap is not examined.",
    }),
)

_REGISTERED = False


def _register_settings() -> None:
    settings = Settings()
    settings.register_group(SETTINGS_GROUP, TITLE)
    for key, properties in SETTINGS:
        # Binary Ninja returns False for a key that is already registered (a second install of the plugin).
        if not settings.register_setting(key, json.dumps(properties)) and not settings.contains(key):
            log_warn(f"{TITLE}: could not register setting {key}")


def load_options(bv: Any = None) -> bn_adapter.PaddingOptions:
    """Padding options from the current settings (the defaults where a value cannot be read)."""
    defaults = bn_adapter.PaddingOptions()
    settings = Settings()
    try:
        min_size = max(1, int(settings.get_integer(MIN_SIZE_KEY, bv)))
    except Exception:  # noqa: BLE001 - unregistered: the default
        min_size = defaults.min_size
    try:
        zero = bool(settings.get_bool(ZERO_KEY, bv))
    except Exception:  # noqa: BLE001
        zero = defaults.zero
    try:
        gap_read = max(64, int(settings.get_integer(GAP_READ_KEY, bv)))
    except Exception:  # noqa: BLE001
        gap_read = defaults.max_gap_read
    return bn_adapter.PaddingOptions(min_size, zero, gap_read)


def _message(text: str, icon: Any = None) -> Any:
    if icon is None:
        icon = binaryninja.MessageBoxIcon.InformationIcon
    return binaryninja.show_message_box(TITLE, text, binaryninja.MessageBoxButtonSet.OKButtonSet, icon)


def _ask(text: str) -> bool:
    answer = binaryninja.show_message_box(TITLE, text, binaryninja.MessageBoxButtonSet.YesNoButtonSet,
                                          binaryninja.MessageBoxIcon.QuestionIcon)
    return answer == binaryninja.MessageBoxButtonResult.YesButton


def _failed(action: str, exc: Exception) -> None:
    log_error(f"{TITLE}: {action} failed: {exc}")
    _message(f"{action[0].upper()}{action[1:]} failed: {exc}", binaryninja.MessageBoxIcon.ErrorIcon)


def _attempt(action: str, call: Callable[[], Any]) -> Tuple[bool, Any]:
    """``(True, result)`` of ``call()``, or ``(False, None)`` after any failure was logged and shown.

    Every command runs its Binary Ninja work through here, so an unexpected exception (not only the
    plugin's own errors) ends in a message box instead of a raw traceback.
    """
    try:
        return True, call()
    except HiddenRangesError as exc:
        _failed(action, exc)
    except Exception as exc:  # noqa: BLE001 - a command must never end in a raw traceback
        _failed(action, HiddenRangesError(f"{type(exc).__name__}: {exc}"))
    return False, None


def _label(bv: Any, start: int) -> Optional[str]:
    """The label the user typed (the default when empty), or ``None`` when the prompt was cancelled."""
    default = bn_adapter.default_label(bv, start)
    answer = binaryninja.get_text_line_input(f"Label for the hidden range (empty: {default})", TITLE)
    if answer is None:
        return None
    if isinstance(answer, bytes):
        answer = answer.decode("utf-8", "replace")
    text = str(answer).strip()
    if not text:
        return default
    cleaned = clean_label(text)
    if cleaned != " ".join(text.split()):
        log_warn(f"{TITLE}: the label was shortened or cleaned to {cleaned!r}")
    return cleaned


def _hide(bv: Any, start: int, end: int) -> Optional[HiddenRange]:
    label = _label(bv, start)
    if label is None:
        return None
    done, stored = _attempt("hiding the range", lambda: bn_adapter.hide(bv, start, end, label))
    if not done:
        return None
    log_info(f"{TITLE}: hid {stored.start:#x}-{stored.end:#x} ({stored.size} bytes): {stored.label}")
    return stored


def hide_selection_command(bv: Any, start: int, length: int) -> Optional[HiddenRange]:
    """Hide the selected address range under a label."""
    return _hide(bv, start, start + length)


def hide_block_command(bv: Any, address: int) -> Optional[HiddenRange]:
    """Hide the basic block at the cursor under a label."""
    bounds = bn_adapter.block_bounds(bv, address)
    if bounds is None:
        _message(f"There is no basic block at {address:#x}.", binaryninja.MessageBoxIcon.WarningIcon)
        return None
    return _hide(bv, bounds[0], bounds[1])


def unhide_at_command(bv: Any, address: int) -> Optional[HiddenRange]:
    """Unhide the range that contains the cursor."""
    done, removed = _attempt("unhiding the range", lambda: bn_adapter.unhide_at(bv, address))
    if not done:
        return None
    if removed is None:
        _message(f"No hidden range contains {address:#x}.")
        return None
    log_info(f"{TITLE}: unhid {removed.start:#x}-{removed.end:#x}: {removed.label}")
    return removed


def unhide_all_command(bv: Any) -> int:
    """Unhide every range of the view (after a confirmation)."""
    state = bn_adapter.state_for(bv)
    if state.error is not None and not state.unreadable:
        _message(f"The stored hidden ranges of this view could not be read ({state.error}). Nothing was changed; "
                 "try again.", binaryninja.MessageBoxIcon.WarningIcon)
        return 0
    if state.error is not None:
        if _ask(f"The stored hidden ranges of this view could not be read ({state.error}). Discard them?"):
            done, _ = _attempt("discarding the stored hidden ranges", lambda: bn_adapter.discard_unreadable(bv))
            if done:
                log_info(f"{TITLE}: discarded unreadable stored hidden ranges")
        return 0
    count = len(state.ranges)
    if not count:
        _message("No address range is hidden in this view.")
        return 0
    if not _ask(f"Unhide all {count} hidden ranges of this view?"):
        return 0
    done, removed = _attempt("unhiding all ranges", lambda: bn_adapter.unhide_all(bv))
    if not done:
        return 0
    log_info(f"{TITLE}: unhid {removed} ranges")
    return removed


def toggle_command(bv: Any) -> bool:
    """Show every hidden range in full, or collapse them again; nothing is forgotten."""
    done, state = _attempt("toggling the hidden ranges",
                           lambda: bn_adapter.set_shown(bv, not bn_adapter.state_for(bv).shown))
    if not done:
        return False
    if state.shown:
        log_info(f"{TITLE}: showing all {len(state.ranges)} hidden ranges in full (run Toggle again to collapse)")
    else:
        log_info(f"{TITLE}: collapsing {len(state.ranges)} hidden ranges again")
    return state.shown


def list_command(bv: Any) -> None:
    """Show the hidden ranges as a report with address links, and log one line per range."""
    done, result = _attempt("listing the hidden ranges", lambda: bn_adapter.report(bv))
    if not done:
        return
    markdown, plain, lines = result
    for line in lines:
        log_info(f"{TITLE}: {line}")
    binaryninja.show_markdown_report(f"{TITLE}: {bn_adapter.view_name(bv)}", markdown, plain)


class PaddingTask(BackgroundTaskThread):
    """Scans for padding off the UI thread, asks before hiding; cancellable from the task list.

    ``outcome`` is ``"hidden"``, ``"partial"`` (the view's range limit stopped hiding part of the runs; the
    user is told), ``"declined"``, ``"none"``, ``"cancelled"``, ``"unreadable"`` (the stored
    ranges cannot be read, so nothing is scanned) or ``"failed"``.

    A scan that reached the gap limit is continued by the next one (:func:`bn_adapter.padding_resume`),
    but only after its runs were hidden or none were found: a declined, partial or failed hide, or a
    scan stopped by the run limit, is repeated over the same gaps.
    """

    def __init__(self, bv: Any, options: bn_adapter.PaddingOptions) -> None:
        BackgroundTaskThread.__init__(self, f"{TITLE}: scanning for padding...", True)
        self.bv = bv
        self.options = options
        self.scan: Optional[PaddingScan] = None
        self.outcome: Optional[str] = None
        self.hidden = 0
        self.not_hidden = 0

    def _report_progress(self, message: str) -> None:
        if self.cancelled:
            raise bn_adapter.Cancelled("cancelled")
        self.progress = f"{TITLE}: {message}"

    def run(self) -> None:
        done, state = _attempt("the padding scan", lambda: bn_adapter.state_for(self.bv))
        if not done:
            self.outcome = "failed"
            return
        if state.error is not None:
            self.outcome = "unreadable"
            advice = "Use Unhide All to discard them first." if state.unreadable else "Try again."
            log_warn(f"{TITLE}: padding scan not started: the stored hidden ranges could not be read ({state.error})")
            _message(f"The stored hidden ranges of this view could not be read ({state.error}), so Hide Padding did "
                     f"not scan. {advice}", binaryninja.MessageBoxIcon.WarningIcon)
            return
        try:
            start_at = bn_adapter.padding_resume(self.bv)
            if start_at:
                self.scan = bn_adapter.scan_padding(self.bv, self.options, self._report_progress, start_at)
            else:
                self.scan = bn_adapter.scan_padding(self.bv, self.options, self._report_progress)
            if self.cancelled:
                raise bn_adapter.Cancelled("cancelled")
        except bn_adapter.Cancelled:
            self.outcome = "cancelled"
            log_info(f"{TITLE}: padding scan cancelled; nothing was hidden")
            return
        except Exception as exc:  # noqa: BLE001 - never let the worker thread die silently
            self.outcome = "failed"
            _failed("the padding scan", exc)
            return
        scan = self.scan
        if not scan.runs:
            self.outcome = "none"
            self._advance(scan)
            icon = None if scan.complete else binaryninja.MessageBoxIcon.WarningIcon
            _message(no_padding_message(scan, self.options.min_size), icon)
            return
        if not _ask(padding_preview(scan, self.options.min_size)):
            self.outcome = "declined"
            return
        try:
            self.hidden, self.not_hidden = bn_adapter.hide_runs(self.bv, scan.runs)
        except Exception as exc:  # noqa: BLE001
            self.outcome = "failed"
            _failed("hiding the padding", exc)
            return
        log_info(f"{TITLE}: hid {self.hidden} padding runs")
        if self.not_hidden:
            # the user agreed to hide every run: say in the UI, not only in the log, that some were not
            self.outcome = "partial"
            _message(partial_hide_message(self.hidden, self.not_hidden), binaryninja.MessageBoxIcon.WarningIcon)
            return
        self.outcome = "hidden"
        self._advance(scan)

    def _advance(self, scan: PaddingScan) -> None:
        """Let the next scan continue after the gaps this one settled (from the start once all were seen)."""
        if scan.truncated:
            return  # the run limit stopped this scan inside its gaps: the next one repeats them
        try:
            bn_adapter.set_padding_resume(self.bv, scan.resume_at)
        except Exception as exc:  # noqa: BLE001 - the next scan then starts from the beginning
            log_warn(f"{TITLE}: could not remember where the next padding scan continues ({exc})")


def hide_padding_command(bv: Any) -> PaddingTask:
    """Find padding between functions in the background, then ask before hiding it."""
    task = PaddingTask(bv, load_options(bv))
    task.start()
    return task


def _view_ok(bv: Any) -> bool:
    return bv is not None


def _address_ok(bv: Any, address: Any) -> bool:
    return bv is not None and is_address(address)


def _range_ok(bv: Any, start: Any, length: Any) -> bool:
    return (bv is not None and is_address(start) and isinstance(length, int) and not isinstance(length, bool)
            and 0 < length and start + length <= 1 << 64)


def _hidden_at(bv: Any, address: Any) -> bool:
    if not _address_ok(bv, address):
        return False
    try:
        return bn_adapter.state_for(bv).ranges.find(address) is not None
    except Exception:  # noqa: BLE001
        return False


#: ``(menu name, description, kind, action, is_valid)``; kind is ``range``, ``address`` or ``view``.
COMMANDS: Tuple[Tuple[str, str, str, Callable[..., Any], Callable[..., bool]], ...] = (
    ("Hide Selection...", "Collapse the selected address range into one summary line.", "range",
     hide_selection_command, _range_ok),
    ("Hide Basic Block...", "Collapse the basic block at the cursor into one summary line.", "address",
     hide_block_command, _address_ok),
    ("Unhide at Cursor", "Show the hidden range that contains the cursor again.", "address",
     unhide_at_command, _hidden_at),
    ("Unhide All", "Show every hidden range of this view again.", "view", unhide_all_command, _view_ok),
    ("Toggle Hidden Ranges", "Show all hidden ranges in full, or collapse them again, without forgetting them.",
     "view", toggle_command, _view_ok),
    ("Hide Padding...", "Find int3, NOP and zero padding between functions and collapse it.", "view",
     hide_padding_command, _view_ok),
    ("List Hidden Ranges", "Report every hidden range with its address, size and label.", "view",
     list_command, _view_ok),
)


def _register_render_layer() -> bool:
    layer = bn_adapter.make_render_layer_class()
    if layer is None:
        log_warn(f"{TITLE}: this Binary Ninja has no render layers; hidden ranges are stored but not collapsed")
        return False
    try:
        layer.register()
    except Exception as exc:  # noqa: BLE001 - the commands are registered already; ranges stay stored
        log_warn(f"{TITLE}: the render layer could not be registered ({type(exc).__name__}: {exc}); hidden ranges "
                 "are stored but not collapsed")
        return False
    return True


def register() -> bool:
    """Register settings, commands and the render layer once; later calls return False and do nothing."""
    global _REGISTERED
    if _REGISTERED:
        return False
    # set first: when a registration below raises, a later call must not register the rest a second time
    _REGISTERED = True
    _register_settings()
    for name, description, kind, action, is_valid in COMMANDS:
        full = f"{TITLE}\\{name}"
        if kind == "range":
            PluginCommand.register_for_range(full, description, action, is_valid)
        elif kind == "address":
            PluginCommand.register_for_address(full, description, action, is_valid)
        else:
            PluginCommand.register(full, description, action, is_valid)
    _register_render_layer()
    return True

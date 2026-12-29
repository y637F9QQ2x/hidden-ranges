"""Binary Ninja glue: per-view state in metadata, the render layer, padding scans.

* The hidden ranges of a view live in ``bv`` metadata as versioned JSON
  (``hidden_ranges.state``) next to a revision string
  (``hidden_ranges.revision``).  Every change writes both inside one
  ``undoable_transaction`` (where the API has it); the render layer re-reads
  the state only when the revision differs from the one it cached.  Undo is
  NOT supported: Binary Ninja 6.0 does not record ``store_metadata`` calls
  in its undo history, so Edit > Undo does not bring back an earlier set of
  hidden ranges (use Unhide or Unhide All instead).
* :func:`make_render_layer_class` builds the ``RenderLayer`` that collapses
  each hidden range in linear and graph disassembly to one summary line.
* :func:`scan_padding` reads the gaps between functions for the padding
  detector of :mod:`.core.padding`.
"""

from __future__ import annotations

import collections
import contextlib
import os
import threading
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import binaryninja as bn
from binaryninja import log_info, log_warn

from .core import padding as padding_core
from .core import render as render_core
from .core import report as report_core
from .core import store as store_core
from .core.errors import RangeError, StoreError
from .core.ranges import DEFAULT_LABEL, MAX_RANGES, HiddenRange, RangeSet, clean_label, is_address

TITLE = "Hidden Ranges"
LAYER_NAME = "Hidden Ranges"
STATE_KEY = "hidden_ranges.state"
REVISION_KEY = "hidden_ranges.revision"
#: Linear view objects whose lines are HLIL text, not disassembly: left alone.
IL_BODY_OBJECTS = frozenset({"HLIL Function Body", "HLIL SSA Function Body", "Language Representation Function Body"})
#: Log lines written by List Hidden Ranges: the range limit of a view, so the log holds every range (the
#: Markdown report lists only its first rows and points to the log for the rest).
MAX_LOG_LINES = MAX_RANGES
#: Views whose state stays cached; the least recently used is dropped first (it is read again when needed).
MAX_CACHED_VIEWS = 64

Progress = Callable[[str], None]


class Cancelled(Exception):
    """Raised by a progress callback when the user cancels a background task."""


# per-view state


@dataclass
class ViewState:
    """The hidden ranges of one view as last read from its metadata."""

    ranges: RangeSet
    revision: Optional[str]
    shown: bool = False  # Toggle: every range drawn in full, nothing forgotten
    error: Optional[str] = None  # the stored data could not be read: it is never overwritten
    stale: bool = False  # read when the metadata did not answer (or a write failed): read again next time

    @property
    def unreadable(self) -> bool:
        """The stored text itself cannot be read (Unhide All may discard it); not a failed read."""
        return self.error is not None and not self.stale


_STATES: "collections.OrderedDict[Any, ViewState]" = collections.OrderedDict()
#: Where the next padding scan of a view continues after one reached the gap limit (views capped as above).
_RESUME: "collections.OrderedDict[Any, int]" = collections.OrderedDict()
_LOCK = threading.RLock()
_LOGGED: Set[str] = set()


def log_once(text: str) -> None:
    """``log_warn`` a message the first time it occurs (render callbacks run for every redraw)."""
    with _LOCK:
        if text in _LOGGED:
            return
        _LOGGED.add(text)
    log_warn(text)


def view_key(bv: Any) -> Any:
    """A key that stays the same for one open view across Python wrapper objects.

    Views of one file (Raw and PE, say) share their ``FileMetadata`` but each has its own metadata,
    so the view type is part of the key when the view has one.
    """
    try:
        session = int(bv.file.session_id)
    except Exception:  # noqa: BLE001 - no file object: fall back to the wrapper's identity
        return ("object", id(bv))
    try:
        view_type = bv.view_type
    except Exception:  # noqa: BLE001 - no view type: the session alone
        view_type = None
    if isinstance(view_type, str) and view_type:
        return ("session", session, view_type)
    return ("session", session)


def _cache(key: Any, state: ViewState) -> None:
    """Cache ``state`` under ``key`` (caller holds ``_LOCK``); the oldest views beyond the cap are dropped."""
    _STATES[key] = state
    _STATES.move_to_end(key)
    while len(_STATES) > MAX_CACHED_VIEWS:
        _STATES.popitem(last=False)


def _query(bv: Any, key: str) -> Tuple[Any, Optional[str]]:
    """``(value, failure)``: ``(None, None)`` when the key is absent, ``(None, reason)`` when the read failed."""
    try:
        return bv.query_metadata(key), None
    except KeyError:
        return None, None
    except Exception as exc:  # noqa: BLE001 - reported to the caller, which must not treat it as "no state"
        reason = f"{type(exc).__name__}: {exc}"
        log_once(f"{TITLE}: could not read metadata {key} ({reason})")
        return None, reason


def state_for(bv: Any) -> ViewState:
    """The view's current state, read from metadata when its revision changed.

    A failed metadata read never looks like "nothing stored": it gives an error state
    (``stale``, read again on the next call) that :func:`save` refuses to write over.
    """
    revision, revision_failed = _query(bv, REVISION_KEY)
    revision = revision if isinstance(revision, str) else None
    key = view_key(bv)
    with _LOCK:
        cached = _STATES.get(key)
        if cached is not None and not cached.stale and revision_failed is None and cached.revision == revision:
            _STATES.move_to_end(key)
            return cached
        shown = cached.shown if cached is not None else False
        text, failed = _query(bv, STATE_KEY)
        if failed is not None:
            state = ViewState(RangeSet(), revision, shown, f"the view's metadata could not be read ({failed})",
                              stale=True)
            log_once(f"{TITLE}: the hidden ranges of {view_name(bv)} could not be read ({failed}); nothing is "
                     "hidden or changed until they can be")
        elif text is None and revision is not None:
            # every save writes both keys: a revision without ranges is not "nothing hidden"
            state = ViewState(RangeSet(), revision, shown, "the view's metadata holds a revision but no hidden ranges")
            log_once(f"{TITLE}: the stored hidden ranges of {view_name(bv)} are missing although a revision is "
                     "stored; they are left as they are and nothing is hidden")
        elif text is None:
            state = ViewState(RangeSet(), revision, shown)
        else:
            try:
                result = store_core.deserialize(text)
            except StoreError as exc:
                state = ViewState(RangeSet(), revision, shown, str(exc))
                log_warn(f"{TITLE}: the stored hidden ranges of {view_name(bv)} could not be read ({exc}); "
                         "they are left as they are and nothing is hidden")
            else:
                state = ViewState(result.ranges, revision, shown)
                for note in result.warnings():
                    log_warn(f"{TITLE}: {view_name(bv)}: {note}")
        if revision_failed is not None:
            state.stale = True  # the cache cannot be checked against a revision that could not be read
        _cache(key, state)
        return state


def forget(bv: Any) -> None:
    """Drop the cached state of ``bv`` (the next access reads metadata again)."""
    with _LOCK:
        _STATES.pop(view_key(bv), None)


@contextlib.contextmanager
def _undo_group(bv: Any) -> Iterator[None]:
    transaction = getattr(bv, "undoable_transaction", None)
    if callable(transaction):
        with transaction():
            yield
    else:
        yield


def _invalidate(bv: Any) -> None:
    """Make the next :func:`state_for` read the metadata again (the Toggle state is kept)."""
    with _LOCK:
        cached = _STATES.get(view_key(bv))
        if cached is not None:
            cached.stale = True


def check_writable(state: ViewState) -> None:
    """Raise :class:`StoreError` when ``state`` must not be written over."""
    if state.error is None:
        return
    if state.stale:
        raise StoreError(f"the stored hidden ranges could not be read ({state.error}); nothing was changed, "
                         "try again")
    raise StoreError(f"the stored hidden ranges could not be read ({state.error}); use Unhide All to "
                     "discard them first")


def _write(bv: Any, action: str, change: Callable[[], None]) -> None:
    """Run ``change`` inside the view's ``undoable_transaction`` (Binary Ninja 6.0 does not undo metadata writes,
    so this groups the writes but makes no undo step); any failure becomes :class:`StoreError` and the cache is
    dropped."""
    try:
        with _undo_group(bv):
            change()
    except Exception as exc:  # noqa: BLE001 - the metadata may now hold part of the change
        _invalidate(bv)
        raise StoreError(f"could not {action} ({type(exc).__name__}: {exc}); the view shows what its "
                         "metadata holds now") from exc


def writable_state(bv: Any) -> ViewState:
    """The view's state, or :class:`StoreError` when it must not be written over (see :func:`check_writable`).

    Every change starts here and passes the result to :func:`save` as ``base``, so a change is
    never computed from one read and written after another.
    """
    state = state_for(bv)
    check_writable(state)
    return state


def save(bv: Any, ranges: RangeSet, base: Optional[ViewState] = None) -> ViewState:
    """Write ``ranges`` to the view's metadata (not undoable in Binary Ninja 6.0) and cache them.

    ``base`` is the state ``ranges`` were computed from (read now when not given).  It must be
    writable, and the metadata must still hold its revision: a change computed from a state that
    was read before the metadata changed (or could not be read) is refused, never written over.
    """
    current = base if base is not None else state_for(bv)
    check_writable(current)
    revision_now, failed = _query(bv, REVISION_KEY)
    if failed is not None or (revision_now if isinstance(revision_now, str) else None) != current.revision:
        _invalidate(bv)
        raise StoreError("the stored hidden ranges changed or could not be read while the change was made; "
                         "nothing was changed, try again")
    text = store_core.serialize(ranges)
    revision = uuid.uuid4().hex

    def change() -> None:
        bv.store_metadata(STATE_KEY, text)
        bv.store_metadata(REVISION_KEY, revision)

    _write(bv, "store the hidden ranges", change)
    state = ViewState(ranges.copy(), revision, current.shown)
    with _LOCK:
        _cache(view_key(bv), state)
    return state


def discard_unreadable(bv: Any) -> None:
    """Remove stored state that could not be read (after the user agreed)."""

    def change() -> None:
        for key in (STATE_KEY, REVISION_KEY):
            try:
                bv.remove_metadata(key)
            except KeyError:
                pass

    _write(bv, "discard the stored hidden ranges", change)
    forget(bv)


def refresh(bv: Any, changed: Sequence[Tuple[int, int]]) -> None:
    """Ask Binary Ninja to redraw the functions that overlap ``changed`` intervals."""
    if changed:
        try:
            spans, _ = RangeSet.from_ranges(HiddenRange(low, high, "x") for low, high in changed)
            for function in list(bv.functions):
                for extent in function.address_ranges:
                    if extent.end > extent.start and spans.overlapping(extent.start, extent.end):
                        function.mark_updates_required()
                        break
        except Exception as exc:  # noqa: BLE001 - a redraw hint must never fail the command
            log_once(f"{TITLE}: could not mark functions for redraw ({type(exc).__name__}: {exc})")
    try:
        bv.update_analysis()
    except Exception as exc:  # noqa: BLE001
        log_once(f"{TITLE}: could not request a redraw ({type(exc).__name__}: {exc})")


# operations behind the commands


def view_name(bv: Any) -> str:
    try:
        name = os.path.basename(bv.file.filename)
    except Exception:  # noqa: BLE001
        name = ""
    return name or "this view"


#: Longest default label (a demangled C++ name can be long); a longer one is cut and ends in ``...``.
MAX_DEFAULT_LABEL = 80


def _symbol_name(symbol: Any) -> str:
    """The readable name of ``symbol``: its demangled short name (``Class::method``), else its raw name.

    ``Symbol.name`` (and ``Function.name``) is the RAW name in Binary Ninja, mangled for C++ (``?Run@App@@...``).
    """
    for attribute in ("short_name", "full_name", "name"):
        try:
            value = getattr(symbol, attribute, None)
        except Exception:  # noqa: BLE001 - try the next form
            continue
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _short_label(text: str) -> str:
    text = clean_label(text)
    if len(text) > MAX_DEFAULT_LABEL:
        text = text[: MAX_DEFAULT_LABEL - 3].rstrip() + "..."
    return text


def default_label(bv: Any, start: int) -> str:
    """The symbol at ``start``, else ``in <function>``, else ``hidden`` (demangled short names, at most
    :data:`MAX_DEFAULT_LABEL` characters)."""
    try:
        symbol = bv.get_symbol_at(start)
        name = _symbol_name(symbol) if symbol is not None else ""
        if name:
            return _short_label(name)
        functions = bv.get_functions_containing(start)
        if functions:
            function = functions[0]
            name = _symbol_name(getattr(function, "symbol", None)) or _symbol_name(function)
            if name:
                return _short_label(f"in {name}")
    except Exception:  # noqa: BLE001 - a label is only a convenience
        pass
    return DEFAULT_LABEL


def hide(bv: Any, start: int, end: int, label: object) -> HiddenRange:
    """Hide ``[start, end)``; raises :class:`RangeError` or :class:`StoreError`."""
    state = writable_state(bv)
    ranges = state.ranges.copy()
    stored = ranges.add(start, end, label)
    save(bv, ranges, state)
    refresh(bv, [(stored.start, stored.end)])
    return stored


def block_bounds(bv: Any, address: int) -> Optional[Tuple[int, int]]:
    """``(start, end)`` of the (first) basic block at ``address``, or ``None``."""
    try:
        blocks = bv.get_basic_blocks_at(address)
    except Exception:  # noqa: BLE001
        return None
    for block in blocks or []:
        start, end = getattr(block, "start", None), getattr(block, "end", None)
        if is_address(start) and isinstance(end, int) and end > start:
            return start, end
    return None


def unhide_at(bv: Any, address: int) -> Optional[HiddenRange]:
    """Unhide the range containing ``address``; returns it, or ``None`` when there is none."""
    state = writable_state(bv)
    if state.ranges.find(address) is None:
        return None
    ranges = state.ranges.copy()
    removed = ranges.remove_at(address)
    save(bv, ranges, state)
    if removed is not None:
        refresh(bv, [(removed.start, removed.end)])
    return removed


def unhide_all(bv: Any) -> int:
    """Unhide every range; returns how many there were."""
    state = writable_state(bv)
    count = len(state.ranges)
    if count:
        changed = [(item.start, item.end) for item in state.ranges]
        save(bv, RangeSet(state.ranges.max_ranges), state)
        refresh(bv, changed)
    return count


def set_shown(bv: Any, shown: bool) -> ViewState:
    """Draw every range in full (``shown``) or collapse them again; the ranges stay stored."""
    state = state_for(bv)
    state.shown = bool(shown)
    refresh(bv, [(item.start, item.end) for item in state.ranges])
    return state


def hide_runs(bv: Any, runs: Sequence[padding_core.PaddingRun]) -> Tuple[int, int]:
    """Hide padding runs; returns ``(hidden, not_hidden)`` (the latter only at the range limit).

    ``hidden`` counts the runs that added bytes; a run that some range hides in full already
    adds nothing and is in neither count (nothing is saved when no run added bytes).

    Only bytes that no range hides yet are hidden (:meth:`RangeSet.fill`): a range the user
    hid, and its label, is never replaced, trimmed or relabelled by padding, also when the
    ranges changed between the scan and this call.
    """
    state = writable_state(bv)
    ranges = state.ranges.copy()
    hidden = 0
    kept = 0
    covered = 0
    not_hidden = 0
    changed: List[Tuple[int, int]] = []
    for index, run in enumerate(runs):
        try:
            pieces = ranges.fill(run.start, run.end, run.label)
        except RangeError:
            not_hidden = len(runs) - index
            break
        if not pieces:
            covered += 1  # hidden in full since the scan: nothing to add, and not counted as hidden now
            continue
        if pieces != [HiddenRange(run.start, run.end, clean_label(run.label))]:
            kept += 1
        hidden += 1
        changed.append((run.start, run.end))
    if kept:
        log_info(f"{TITLE}: {kept} padding runs overlapped ranges that were hidden already; those ranges and "
                 "their labels were kept and only the remaining bytes were hidden")
    if covered:
        log_info(f"{TITLE}: {covered} padding runs were hidden in full already (since the scan); nothing was "
                 "added for them")
    if hidden:
        save(bv, ranges, state)
        refresh(bv, changed)
    if not_hidden:
        log_warn(f"{TITLE}: only {len(runs) - not_hidden} of {len(runs)} padding runs were hidden: {view_name(bv)} "
                 f"reached the limit of {ranges.max_ranges} hidden ranges")
    return hidden, not_hidden


def report(bv: Any) -> Tuple[str, str, List[str]]:
    """``(markdown, plain text, log lines)`` of List Hidden Ranges."""
    state = state_for(bv)
    name = view_name(bv)
    lines = [report_core.range_line(item) for item in state.ranges.ranges[:MAX_LOG_LINES]]
    if len(state.ranges) > MAX_LOG_LINES:
        lines.append(f"... and {len(state.ranges) - MAX_LOG_LINES} more ranges (see the report)")
    return (report_core.markdown(state.ranges, name, state.shown),
            report_core.plain_text(state.ranges, name, state.shown), lines)


# padding scan


@dataclass(frozen=True)
class PaddingOptions:
    min_size: int = padding_core.DEFAULT_MIN_SIZE
    zero: bool = True
    max_gap_read: int = 1 << 20  # bytes read from each end of one gap


def _intervals(items: Any) -> List[Tuple[int, int]]:
    return _checked_intervals(items)[0]


def _checked_intervals(items: Any) -> Tuple[List[Tuple[int, int]], int]:
    """``(intervals, dropped)``: the valid ``[start, end)`` of ``items`` and how many items were not valid."""
    result = []
    dropped = 0
    for item in items or []:
        start, end = getattr(item, "start", None), getattr(item, "end", None)
        if is_address(start) and isinstance(end, int) and not isinstance(end, bool) and start < end <= 1 << 64:
            result.append((start, end))
        else:
            dropped += 1
    return result, dropped


def padding_resume(bv: Any) -> int:
    """Where the next padding scan of ``bv`` starts: ``0``, or past the gaps an earlier scan examined."""
    with _LOCK:
        return _RESUME.get(view_key(bv), 0)


def set_padding_resume(bv: Any, address: Optional[int]) -> None:
    """Make the next padding scan of ``bv`` continue at ``address`` (``None`` or ``0``: from the start)."""
    key = view_key(bv)
    with _LOCK:
        if not address:
            _RESUME.pop(key, None)
            return
        _RESUME[key] = int(address)
        _RESUME.move_to_end(key)
        while len(_RESUME) > MAX_CACHED_VIEWS:
            _RESUME.popitem(last=False)


@dataclass
class _Extents:
    """The code extents and executable segments of a view; what could not be read is counted, not fatal."""

    extents: List[Tuple[int, int]]
    segments: List[Tuple[int, int]]
    unknown_starts: List[int]  # functions whose address ranges could not be read, known by their start
    owned: List[Tuple[int, int, int]] = field(default_factory=list)  # (low, high, function number) per range
    unlisted: int = 0  # functions or segments that could not be read at all
    first: Optional[str] = None  # the first failure, for the log


def _element_failed(found: _Extents, what: str, exc: Exception) -> None:
    found.unlisted += 1
    if found.first is None:
        found.first = f"{what}: {type(exc).__name__}: {exc}"


def _collect_extents(bv: Any, progress: Optional[Progress]) -> _Extents:
    """Every function's address ranges and every executable segment, one element at a time.

    One function or segment whose properties raise is counted in ``unlisted`` and skipped; it never
    ends the scan.  A function whose ranges failed, came back empty (Binary Ninja skipped or has not
    finished its analysis) or held invalid entries is counted too; when its start is known it goes to
    ``unknown_starts``, so the gap that holds it is not examined (its code could be taken for filler).
    When the function or segment list itself cannot be read, it is counted once and taken as empty.
    """
    found = _Extents([], [], [])
    functions = _listed(found, bv, "functions")
    for number, function in enumerate(functions, 1):
        if progress is not None and number % 256 == 0:
            progress(f"collecting function {number} of {len(functions)}")  # a cancel is raised here
        try:
            extents, dropped = _checked_intervals(function.address_ranges)
        except Exception as exc:  # noqa: BLE001 - one function must not end the scan
            _element_failed(found, "function", exc)
            extents, dropped = [], 0
        else:
            found.extents += extents
            found.owned += [(low, high, number) for low, high in extents]
            if dropped or not extents:
                _element_failed(found, "function", ValueError(f"{dropped} invalid of {dropped + len(extents)} "
                                                              "address ranges"))
        if not extents:
            try:
                start = function.start
            except Exception:  # noqa: BLE001 - not even its start: the gaps cannot be checked for it
                start = None
            if is_address(start):
                found.unknown_starts.append(start)
    executable = []
    for segment in _listed(found, bv, "segments"):
        try:
            if segment.executable:
                executable.append(segment)
        except Exception as exc:  # noqa: BLE001 - one segment must not end the scan
            _element_failed(found, "segment", exc)
    for segment in executable:
        try:
            found.segments += _intervals([segment])
        except Exception as exc:  # noqa: BLE001
            _element_failed(found, "segment", exc)
    return found


def _listed(found: _Extents, bv: Any, name: str) -> List[Any]:
    """``list(bv.<name>)``; when the view cannot list them the failure is counted and the list is empty."""
    try:
        return list(getattr(bv, name))
    except Exception as exc:  # noqa: BLE001 - recorded in ``found``; the scan reports itself incomplete
        _element_failed(found, f"{name} list", exc)
        return []


def _first_marker(bv: Any, start: int, end: int, failures: Optional[ReadFailures] = None) -> Optional[int]:
    """The first symbol or data variable inside ``[start, end)``, or ``None``.

    When the view cannot answer, ``start`` is returned (and the failure recorded in
    ``failures``): the gap is then not treated as padding at all rather than risk hiding
    a variable.
    """
    try:
        found = [symbol.address for symbol in bv.get_symbols(start, end - start)]
        if bv.get_data_var_at(start) is not None:
            found.append(start)
        found.append(bv.get_next_data_var_start_after(start))
    except Exception as exc:  # noqa: BLE001
        log_once(f"{TITLE}: could not list symbols and data variables between functions "
                 f"({type(exc).__name__}: {exc}); such gaps are skipped")
        if failures is not None:
            failures.add(f"symbols at {start:#x}: {type(exc).__name__}: {exc}")
        return start
    inside = [address for address in found
              if isinstance(address, int) and not isinstance(address, bool) and start <= address < end]
    return min(inside) if inside else None


class ReadFailures:
    """Every failed or short read of one padding scan: counted here, logged at warn once at the end."""

    def __init__(self) -> None:
        self.count = 0
        self.first: Optional[str] = None

    def add(self, reason: str) -> None:
        self.count += 1
        if self.first is None:
            self.first = reason


def _read(bv: Any, address: int, length: int, failures: Optional[ReadFailures] = None) -> bytes:
    """Up to ``length`` bytes at ``address``; a failed or short read is recorded in ``failures``."""
    try:
        data = bytes(bv.read(address, length) or b"")[:length]
    except Exception as exc:  # noqa: BLE001 - recorded, never mistaken for "no padding"
        if failures is not None:
            failures.add(f"{address:#x}: {type(exc).__name__}: {exc}")
        return b""
    if len(data) < length and failures is not None:
        failures.add(f"{address:#x}: {len(data)} of {length} bytes")
    return data


class _Ticker:
    """Calls the progress callback (where a cancel is raised) per 256 gaps and per ``POLL_BYTES`` of work."""

    def __init__(self, progress: Optional[Progress], total: int) -> None:
        self.progress = progress
        self.total = total
        self.message = ""
        self.work = 0

    def gap(self, number: int) -> None:
        if self.progress is not None and number % 256 == 0:
            self.message = f"scanning gap {number + 1} of {self.total}"
            self.work = 0
            self.progress(self.message)

    def poll(self) -> None:
        if self.progress is not None:
            self.work = 0
            self.progress(self.message or "scanning")

    def count(self, size: int) -> None:
        self.work += size
        if self.work >= padding_core.POLL_BYTES:
            self.poll()


def _gap(bv: Any, start: int, end: int, limit: int, profile: padding_core.FillerProfile, zero: bool,
         ticker: _Ticker, failures: Optional[ReadFailures] = None) -> padding_core.Gap:
    """The bytes of one gap that decide its filler runs; only as much as needed is read (at most ``limit``
    from each end).  A gap with a failed or short read (or whose symbols could not be listed) is marked
    ``unread``, and the failure is recorded in ``failures``."""
    failures = failures if failures is not None else ReadFailures()
    before = failures.count

    def head(length: int) -> bytes:
        data = _read(bv, start, length, failures)
        ticker.count(len(data))
        return data

    def tail(length: int) -> bytes:
        data = _read(bv, end - length, length, failures)
        ticker.count(len(data))
        return data

    def gap(head_data: bytes, tail_data: bytes = b"", tail_allowed: bool = True, head_cut: bool = False,
            tail_cut: bool = False) -> padding_core.Gap:
        return padding_core.Gap(start, end, head_data, tail_data, tail_allowed, ticker.poll,
                                unread=failures.count > before, head_cut=head_cut, tail_cut=tail_cut)

    marker = _first_marker(bv, start, end, failures)
    if marker is not None:
        if marker == start:
            return gap(b"", b"", False)
        # the bytes before the marker, at most ``limit``: cut by the limit when the marker lies further
        before_marker = padding_core.read_head(head, min(marker - start, limit), profile, zero, ticker.poll)
        return gap(before_marker, b"", False, head_cut=marker - start > limit and len(before_marker) == limit)
    size = end - start
    available = min(size, limit)
    first = padding_core.read_head(head, available, profile, zero, ticker.poll)
    if len(first) == size:
        return gap(first)
    head_cut = available < size and len(first) == available
    last = padding_core.read_tail(tail, available, profile, zero, ticker.poll)
    if last is None:  # a short read would not end at the gap's end; recorded by tail()
        return gap(first, b"", False, head_cut=head_cut)
    return gap(first, last, head_cut=head_cut, tail_cut=available < size and len(last) == available)


def scan_padding(bv: Any, options: PaddingOptions, progress: Optional[Progress] = None,
                 start_at: int = 0) -> padding_core.PaddingScan:
    """The padding runs between the view's functions (runs hidden already are left out).

    Raises :class:`StoreError` up front when the stored ranges cannot be read: the result could
    not be hidden anyway.  ``progress`` is called per 256 gaps and per ``POLL_BYTES`` bytes read or
    examined (also inside one large gap); a cancel is raised from it.  ``start_at`` (an earlier
    scan's :attr:`~.core.padding.PaddingScan.resume_at`) continues after the gaps that scan examined;
    when this scan reaches the gap limit, its ``resume_at`` says where the next one continues.
    """
    hidden = writable_state(bv)
    arch = getattr(bv, "arch", None)
    profile = padding_core.profile_for(getattr(arch, "name", None))
    start_at = start_at if is_address(start_at) else 0
    found = _collect_extents(bv, progress)
    gaps, gaps_truncated = padding_core.function_gaps(padding_core.extents_from(found.extents, start_at),
                                                      found.segments)
    resume_at = gaps[-1][1] if gaps_truncated and gaps else None
    if gaps_truncated:
        log_warn(f"{TITLE}: only the first {len(gaps)} gaps between functions were scanned (at least "
                 f"{len(gaps) + 1} exist); padding after them is not looked for, so the runs found are a lower "
                 "bound; run Hide Padding again to scan the next gaps")
    gaps, skipped_gaps = padding_core.drop_gaps_containing(gaps, found.unknown_starts)
    # a hole between two address ranges of one function: only its leading int3/NOP run can be padding
    inner = padding_core.inner_gaps(gaps, found.owned)
    if found.unlisted:
        log_warn(f"{TITLE}: the address ranges of {found.unlisted} functions or segments of {view_name(bv)} could "
                 f"not be read (first: {found.first}); {skipped_gaps} gaps next to them were not examined, so the "
                 "runs found are a lower bound")
    limit = max(1, int(options.max_gap_read))
    ticker = _Ticker(progress, len(gaps))
    failures = ReadFailures()

    def gap_stream() -> Iterator[padding_core.Gap]:
        for number, (start, end) in enumerate(gaps):
            ticker.gap(number)
            gap = _gap(bv, start, end, limit, profile, options.zero, ticker, failures)
            yield replace(gap, inner=True) if (start, end) in inner else gap

    scan = padding_core.find_padding(gap_stream(), profile, options.min_size, options.zero, hidden=hidden.ranges)
    # the gap limit is part of the result, so every message about it says "at least" and why
    scan = scan.with_gaps_truncated(gaps_truncated)
    scan = replace(scan, unlisted=found.unlisted, start_at=start_at,
                   resume_at=resume_at if scan.gaps == len(gaps) and not scan.truncated else None)
    if start_at:
        log_info(f"{TITLE}: the padding scan continued after {start_at:#x}, where the previous scan reached its gap "
                 "limit")
    if scan.unread:
        log_warn(f"{TITLE}: {failures.count} reads failed or came back short in {scan.unread} gaps between "
                 f"functions of {view_name(bv)} (first: {failures.first}); padding there may be missed, so at "
                 f"least {len(scan.runs)} runs were found")
    if scan.partly_hidden:
        log_info(f"{TITLE}: {scan.partly_hidden} padding runs overlap ranges that are hidden already; only their "
                 "remaining bytes are reported")
    if scan.limited:
        log_warn(f"{TITLE}: in {scan.limited} gaps between functions of {view_name(bv)} the filler reached the end of "
                 f"the {limit} bytes read from each end and may continue (the Padding Gap Read Limit setting); the middle of those "
                 f"gaps was not examined, so at least {len(scan.runs)} runs were found")
    if scan.truncated:
        log_warn(f"{TITLE}: the padding scan stopped after at least {len(scan.runs)} runs; hide them and scan "
                 "again for the rest")
    count = str(len(scan.runs)) if scan.complete else f"at least {len(scan.runs)}"
    log_info(f"{TITLE}: {count} padding runs ({scan.total_bytes} bytes) in {scan.gaps} gaps of "
             f"{view_name(bv)} ({profile.name} filler)")
    return scan


# render layer


def _line_kind(line_type: Any) -> str:
    name = getattr(line_type, "name", "")
    if name == "CodeDisassemblyLineType":
        return render_core.KIND_CODE
    if name in ("DataVariableLineType", "HexDumpLineType"):
        return render_core.KIND_DATA
    return render_core.KIND_OTHER


def summary_line(summary: render_core.Summary, template: Any) -> Any:
    """A ``DisassemblyTextLine`` that stands for the hidden run, at the address of its first line."""
    kinds = bn.InstructionTextTokenType
    tokens = []
    for kind, text, value in render_core.summary_tokens(summary):
        if kind == "address":
            tokens.append(bn.InstructionTextToken(kinds.PossibleAddressToken, text, value))
        else:
            tokens.append(bn.InstructionTextToken(kinds.CommentToken, text))
    address = getattr(template, "address", None)
    if not is_address(address):
        address = summary.range.start
    return bn.DisassemblyTextLine(tokens, address)


def filter_block_lines(block: Any, lines: List[Any]) -> List[Any]:
    """Graph view: collapse the hidden lines of one disassembly block."""
    if not lines or block is None:
        return lines
    view = getattr(block, "view", None)
    if view is None:
        return lines
    state = state_for(view)
    if state.shown or not state.ranges:
        return lines
    infos = [render_core.LineInfo(getattr(line, "address", None), render_core.KIND_CODE) for line in lines]
    plan = render_core.plan_lines(infos, state.ranges)
    if not plan.changed:
        return lines
    return render_core.apply_plan(plan, lines, summary_line)


def _linear_view(lines: Sequence[Any]) -> Any:
    for line in lines:
        view = getattr(line, "view", None)
        if view is None:
            view = getattr(getattr(line, "function", None), "view", None)
        if view is not None:
            return view
    return None


def _linear_summary(summary: render_core.Summary, first: Any) -> Any:
    return bn.LinearDisassemblyLine(first.type, getattr(first, "function", None), getattr(first, "block", None),
                                    summary_line(summary, first.contents), getattr(first, "view", None))


def _object_name(obj: Any) -> Any:
    return getattr(getattr(obj, "identifier", None), "name", None)


def _neighbour_start(neighbour: Any, name: Any) -> Optional[int]:
    """Where ``neighbour`` starts, when it is a linear view object of the same kind (``name``) as the one drawn."""
    if neighbour is None or name is None or _object_name(neighbour) != name:
        return None
    start = getattr(neighbour, "start", None)
    return start if is_address(start) else None


def _with_data_ends(infos: List[render_core.LineInfo], obj: Any) -> List[render_core.LineInfo]:
    """``infos`` with the end of every data line: the next higher line address in the object, else the end of
    the object.  A hex-dump line covers several bytes, so whether it may be hidden depends on all of them."""
    try:
        object_end = getattr(obj, "end", None)
    except Exception:  # noqa: BLE001 - without it the last data line goes by its address alone
        object_end = None
    # walking up: ``above`` is the lowest line address seen so far, ``bound`` the end of a line at ``above``
    above: Optional[int] = None
    bound: Optional[int] = object_end if is_address(object_end) else None
    result = list(infos)
    for index in range(len(infos) - 1, -1, -1):
        info = infos[index]
        address = info.address
        if not is_address(address) or info.kind not in render_core.CONTENT_KINDS:
            continue
        if above is None or address < above:  # type: ignore[operator]
            if above is not None:
                bound = above
            above = address
        elif address > above:  # out of order: no end known
            continue
        if info.kind == render_core.KIND_DATA and bound is not None and bound > address:  # type: ignore[operator]
            result[index] = replace(info, end=bound)
    return result


def filter_linear_lines(obj: Any, lines: List[Any], prev_obj: Any = None, next_obj: Any = None) -> List[Any]:
    """Linear view: collapse the hidden code and data lines of one linear view object.

    Binary Ninja draws each hex-dump line between functions as its own object and calls the render layer once
    per object, so a data range over several of them would get one summary line per object.  ``prev_obj`` and
    ``next_obj`` (the objects drawn directly above and below) let the summary appear once, in the object where
    the range is first drawn, with the lines of the other objects hidden (see ``render_core.join_neighbours``).
    """
    if not lines:
        return lines
    name = _object_name(obj)
    if name in IL_BODY_OBJECTS:
        return lines
    view = _linear_view(lines)
    if view is None:
        return lines
    state = state_for(view)
    if state.shown or not state.ranges:
        return lines
    infos = []
    for line in lines:
        if getattr(getattr(line, "block", None), "is_il", False):
            return lines  # an IL linear view: only disassembly is collapsed
        contents = getattr(line, "contents", None)
        infos.append(render_core.LineInfo(getattr(contents, "address", None), _line_kind(getattr(line, "type", None))))
    infos = _with_data_ends(infos, obj)
    next_start = _neighbour_start(next_obj, name)
    plan = render_core.plan_lines(infos, state.ranges, next_start)
    if not plan.changed:
        return lines
    plan = render_core.join_neighbours(plan, infos, _neighbour_start(prev_obj, name), next_start)
    return render_core.apply_plan(plan, lines, _linear_summary)


def make_render_layer_class() -> Optional[type]:
    """A ``binaryninja.RenderLayer`` subclass, or ``None`` when the API has no render layers."""
    base = getattr(bn, "RenderLayer", None)
    if base is None:
        return None
    states = getattr(bn, "RenderLayerDefaultEnableState", None)
    enabled = getattr(states, "EnabledByDefaultRenderLayerDefaultEnableState", None)

    class HiddenRangesRenderLayer(base):  # type: ignore[misc, valid-type]
        name = LAYER_NAME
        if enabled is not None:
            default_enable_state = enabled

        def apply_to_disassembly_block(self, block: Any, lines: List[Any]) -> List[Any]:
            try:
                return filter_block_lines(block, lines)
            except Exception as exc:  # noqa: BLE001 - never break drawing
                log_once(f"{TITLE}: render layer failed on a graph block ({type(exc).__name__}: {exc}); "
                         "lines left unchanged")
                return lines

        def apply_to_linear_view_object(self, obj: Any, prev: Any, next: Any, lines: List[Any]) -> List[Any]:
            try:
                return filter_linear_lines(obj, lines, prev, next)
            except Exception as exc:  # noqa: BLE001
                log_once(f"{TITLE}: render layer failed in linear view ({type(exc).__name__}: {exc}); "
                         "lines left unchanged")
                return lines

    return HiddenRangesRenderLayer

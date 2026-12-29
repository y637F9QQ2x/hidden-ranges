"""Versioned JSON for the hidden ranges kept in a view's metadata.

The stored text is ``{"format": "hidden-ranges", "version": 1, "ranges":
[[start, end, label], ...]}``.  Reading never trusts it: anything that is not
that shape raises :class:`StoreError` (the caller then leaves the stored text
alone instead of overwriting it), and single malformed entries are skipped
and counted.  A version newer than :data:`FORMAT_VERSION` is refused so a
later release's data is never rewritten by this one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from json.decoder import scanstring
from typing import Any, List

from .errors import StoreError
from .ranges import ADDRESS_LIMIT, MAX_LABEL, MAX_RANGES, HiddenRange, RangeSet, clean_label

FORMAT_NAME = "hidden-ranges"
FORMAT_VERSION = 1
#: Longest stored text of one entry: ``[start,end,"label"],`` with both addresses at 20 digits and every
#: label character escaped as a surrogate pair (two ``\uXXXX`` escapes, 12 characters; ``serialize`` is ASCII).
MAX_ENTRY_TEXT = len('[,,""],') + 2 * len(str(ADDRESS_LIMIT)) + 12 * MAX_LABEL
#: Room for the header (``{"format":...,"version":...,"ranges":[...]}``).
HEADER_TEXT = 1024
#: Largest stored text read (characters): what :func:`serialize` writes for :data:`MAX_RANGES` ranges with the
#: longest possible labels, so whatever this release stores it also reads back.
MAX_TEXT = MAX_RANGES * MAX_ENTRY_TEXT + HEADER_TEXT
#: JSON values (strings, numbers, lists...) one stored entry adds: its list, two numbers, a label and the
#: separators; :func:`serialize` writes 5 tokens per entry (see :func:`_check_value_count`).
TOKENS_PER_ENTRY = 8
#: Separator and string tokens allowed for the header.
HEADER_TOKENS = 64


@dataclass(frozen=True)
class LoadResult:
    """The ranges read back, and what had to be dropped or repaired on the way."""

    ranges: RangeSet
    skipped: int = 0  # malformed entries
    over_limit: int = 0  # entries past the range limit, not read
    adjusted: int = 0  # entries trimmed or dropped because they overlapped another label

    def warnings(self) -> List[str]:
        notes = []
        if self.skipped:
            notes.append(f"{self.skipped} malformed stored entries were skipped")
        if self.over_limit:
            notes.append(f"{self.over_limit} stored entries past the limit of {self.ranges.max_ranges} ranges "
                         f"were not loaded")
        if self.adjusted:
            notes.append(f"{self.adjusted} stored entries overlapped another range and were trimmed")
        return notes


def max_tokens(max_ranges: int = MAX_RANGES) -> int:
    """Most JSON tokens (separators, brackets and strings) :func:`deserialize` parses for ``max_ranges``."""
    return TOKENS_PER_ENTRY * max(max_ranges, MAX_RANGES) + HEADER_TOKENS


def serialize(ranges: RangeSet) -> str:
    """The stored text for ``ranges`` (compact, ASCII-safe JSON).

    Raises :class:`StoreError` instead of returning text that :func:`deserialize` would refuse
    (more than :data:`MAX_RANGES` ranges, or text past :data:`MAX_TEXT`), so a save never writes
    state that cannot be read back after the database is reopened.
    """
    if len(ranges) > MAX_RANGES:
        raise StoreError(f"{len(ranges)} hidden ranges cannot be stored (at most {MAX_RANGES})")
    payload = {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "ranges": [[item.start, item.end, clean_label(item.label)] for item in ranges],
    }
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    if len(text) > MAX_TEXT:  # cannot happen with cleaned labels and valid addresses (tested by lowering the cap)
        raise StoreError(f"the hidden ranges would take {len(text)} characters, more than the {MAX_TEXT} "
                         "this release reads back; nothing was stored")
    return text


def _entry(value: Any) -> HiddenRange:
    if not isinstance(value, list) or len(value) != 3:
        raise StoreError("entry is not [start, end, label]")
    start, end, label = value
    if (isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int)
            or not isinstance(label, str)):
        raise StoreError("entry has the wrong types")
    if start < 0 or end <= start or end > (1 << 64):
        raise StoreError("entry is not a valid interval")
    return HiddenRange(start, end, clean_label(label))


def _parse_int(digits: str) -> int:
    """JSON integers longer than any address (40 digits) are refused before ``int()`` sees them."""
    if len(digits) > 40:
        raise ValueError("integer too long")
    return int(digits)


def _parse_float(digits: str) -> float:
    """JSON numbers with a fraction or exponent longer than 40 characters are refused like integers."""
    if len(digits) > 40:
        raise ValueError("number too long")
    return float(digits)


_STRUCTURAL = ",[{:"


def _check_value_count(text: str, budget: int) -> None:
    """Raise :class:`StoreError` when ``text`` holds more than ``budget`` JSON tokens.

    ``json.loads`` builds every value before the entries can be counted, and a value costs
    tens of bytes while ``[],`` takes three characters: a character cap alone lets a crafted
    text cost gigabytes.  Every JSON value is a string or follows one of ``, [ { :``, so
    those separators outside strings plus the strings bound the number of values.  The quick
    count over the whole text (separators inside strings included) settles ordinary text at
    C speed; only text full of separators is walked string by string, and the walk stops as
    soon as the budget is exceeded, so its work is bounded by the budget, not by the text.
    """
    if sum(text.count(char) for char in _STRUCTURAL) + text.count('"') // 2 <= budget:
        return
    tokens = 0
    position = 0
    size = len(text)
    while position < size:
        quote = text.find('"', position)
        stop = size if quote < 0 else quote
        tokens += sum(text.count(char, position, stop) for char in _STRUCTURAL)
        if quote >= 0:
            tokens += 1
        if tokens > budget:
            raise StoreError(f"stored state holds more than {budget} JSON values, more than {MAX_RANGES} "
                             "ranges can produce")
        if quote < 0:
            break
        try:
            position = scanstring(text, quote + 1, True)[1]
        except ValueError as exc:
            raise StoreError(f"stored state is not valid JSON ({type(exc).__name__})") from exc


def deserialize(text: Any, max_ranges: int = MAX_RANGES) -> LoadResult:
    """Read stored text back into a :class:`LoadResult`; raises :class:`StoreError` for unusable text."""
    if isinstance(text, (bytes, bytearray)):
        try:
            text = bytes(text).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise StoreError("stored state is not UTF-8") from exc
    if not isinstance(text, str):
        raise StoreError(f"stored state is a {type(text).__name__}, not text")
    if len(text) > MAX_TEXT:
        raise StoreError(f"stored state is larger than {MAX_TEXT} characters")
    _check_value_count(text, max_tokens(max_ranges))
    try:
        payload = json.loads(text, parse_int=_parse_int, parse_float=_parse_float)
    except (ValueError, RecursionError) as exc:
        raise StoreError(f"stored state is not valid JSON ({type(exc).__name__})") from exc
    if not isinstance(payload, dict):
        raise StoreError("stored state is not a JSON object")
    if payload.get("format") != FORMAT_NAME:
        raise StoreError("stored state is not hidden-range data")
    version = payload.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise StoreError("stored state has no valid version")
    if version > FORMAT_VERSION:
        raise StoreError(f"stored state has version {version}, newer than this release reads ({FORMAT_VERSION})")
    entries = payload.get("ranges")
    if not isinstance(entries, list):
        raise StoreError("stored state has no range list")
    parsed: List[HiddenRange] = []
    skipped = 0
    for value in entries[:max_ranges]:
        try:
            parsed.append(_entry(value))
        except StoreError:
            skipped += 1
    over_limit = max(0, len(entries) - max_ranges)
    # Every entry was validated and there are at most max_ranges of them, so this cannot raise.
    ranges, adjusted = RangeSet.from_ranges(parsed, max_ranges)
    return LoadResult(ranges, skipped, over_limit, adjusted)


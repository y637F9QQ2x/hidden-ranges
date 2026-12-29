"""The exceptions the core raises: every failure is a :class:`HiddenRangesError`."""

from __future__ import annotations


class HiddenRangesError(Exception):
    """Base class of every error the core raises on purpose."""


class RangeError(HiddenRangesError):
    """An address range that cannot be hidden (empty, outside the address space, or over the limit)."""


class StoreError(HiddenRangesError):
    """Stored hidden-range state that cannot be read (not JSON, wrong shape, newer format, too large)."""

"""Padding detection between functions."""

from __future__ import annotations

import random

import pytest

from hidden_ranges.core import padding
from hidden_ranges.core.errors import RangeError
from hidden_ranges.core.padding import (
    GENERIC,
    KIND_INT3,
    KIND_MIXED,
    KIND_NOP,
    KIND_ZERO,
    PROFILES,
    Gap,
    PaddingRun,
    find_padding,
    function_gaps,
    leading_run,
    profile_for,
    scan_gap,
    trailing_run,
)
from hidden_ranges.core.ranges import RangeSet

X64 = PROFILES["x86_64"]
X86 = PROFILES["x86"]


def test_profiles():
    assert profile_for("x86_64") is X64 and profile_for("x86") is X86
    assert profile_for("mips32") is GENERIC and profile_for(None) is GENERIC
    assert X64.longest == 15  # six 0x66 prefixes and the 9-byte nopw
    assert GENERIC.longest == 1
    for profile in PROFILES.values():
        assert len(set(profile.nops)) == len(profile.nops)
    # the x86 encodings are prefix free, so a forward match is unique
    for first in X86.nops:
        for second in X86.nops:
            if first != second:
                assert not second.startswith(first), (first, second)
        assert first[0] != 0xCC


@pytest.mark.parametrize("data, expected", [
    (b"\xcc\xcc\xcc\x55", (3, KIND_INT3)),
    (b"\x90\x90", (2, KIND_NOP)),
    (b"\x00\x00\x00\x00", (4, KIND_ZERO)),
    (b"\x66\x2e\x0f\x1f\x84\x00\x00\x00\x00\x00\x0f\x1f\x40\x00", (14, KIND_NOP)),
    (b"\x66\x66\x2e\x0f\x1f\x84\x00\x00\x00\x00\x00", (11, KIND_NOP)),
    (b"\xcc\x90\x00", (3, KIND_MIXED)),
    (b"\x55\xcc", (0, "")),
    (b"", (0, "")),
    (b"\x0f\x1f", (0, "")),  # a NOP cut short is not filler
])
def test_leading_run(data, expected):
    assert leading_run(data, X64) == expected


def test_zero_bytes_can_be_excluded():
    assert leading_run(b"\x00\x00\xcc", X64, zero=False) == (0, "")
    assert leading_run(b"\xcc\x00", X64, zero=False) == (1, KIND_INT3)
    assert trailing_run(b"\x55\x00\x00", X64, zero=False) == (0, "")
    assert leading_run(b"\x00\x00", GENERIC, zero=False) == (0, "")
    assert leading_run(b"\x00\x00\x01", GENERIC) == (2, KIND_ZERO)


@pytest.mark.parametrize("data, expected", [
    (b"\xc3\xcc\xcc", (2, KIND_INT3)),
    (b"\xc3\x0f\x1f\x44\x00\x00", (5, KIND_NOP)),
    (b"\xc3\x66\x0f\x1f\x44\x00\x00", (6, KIND_NOP)),
    (b"\xc3\x00\x00\x00", (3, KIND_ZERO)),
    (b"\xc3", (0, "")),
    (b"", (0, "")),
    (b"\xcc\xcc", (2, KIND_INT3)),
    (b"\xc3\x90\xcc", (2, KIND_MIXED)),
])
def test_trailing_run(data, expected):
    assert trailing_run(data, X64) == expected


def test_trailing_run_uses_the_longest_valid_split():
    # "0f 1f 00" is a NOP, and the zero before it is padding too
    assert trailing_run(b"\x55\x00\x0f\x1f\x00", X64) == (4, KIND_MIXED)
    # x86 32-bit forms
    assert trailing_run(b"\xc3\x8d\x76\x00\x8d\xb4\x26\x00\x00\x00\x00", X86) == (10, KIND_NOP)
    assert trailing_run(b"\xc3\x8d\x76\x00", X64) == (1, KIND_ZERO)  # the lea form is 32-bit padding only


def test_arm_profiles():
    aarch64 = PROFILES["aarch64"]
    nop = b"\x1f\x20\x03\xd5"
    assert leading_run(nop * 3 + b"\xc0\x03\x5f\xd6", aarch64) == (12, KIND_NOP)
    assert trailing_run(b"\xc0\x03\x5f\xd6" + nop * 2, aarch64) == (8, KIND_NOP)
    thumb = PROFILES["thumb2"]
    assert leading_run(b"\x00\xbf\x00\xbf\x70\x47", thumb) == (4, KIND_NOP)
    assert leading_run(b"\x00\x00\x00\xbf", thumb) == (4, KIND_MIXED)
    assert leading_run(b"\x00\xf0\x20\xe3\x00\x00\xa0\xe1", PROFILES["armv7"]) == (8, KIND_NOP)
    assert leading_run(b"\xe3\x20\xf0\x00", PROFILES["armv7eb"]) == (4, KIND_NOP)


def test_scan_gap_whole_gap_and_ends():
    assert scan_gap(Gap(0x100, 0x108, b"\xcc" * 8), X64) == [PaddingRun(0x100, 0x108, KIND_INT3)]
    runs = scan_gap(Gap(0x100, 0x110, b"\xcc\xcc" + b"\x48\x8d" * 4 + b"\x90" * 6), X64)
    assert runs == [PaddingRun(0x100, 0x102, KIND_INT3), PaddingRun(0x10A, 0x110, KIND_NOP)]
    assert runs[0].size == 2 and runs[0].label == "padding (int3)"
    assert scan_gap(Gap(0x100, 0x104, b"\x48\x8b\x05\x00"), X64, zero=False) == []


def test_scan_gap_head_and_tail_reads():
    # a large gap read only at its two ends
    head = b"\xcc" * 4 + b"\x11" * 12
    tail = b"\x22" * 10 + b"\x00" * 6
    assert scan_gap(Gap(0x1000, 0x2000, head, tail), X64) == [
        PaddingRun(0x1000, 0x1004, KIND_INT3), PaddingRun(0x1FFA, 0x2000, KIND_ZERO)]
    # head and tail overlap and are all filler: one run over the whole gap
    assert scan_gap(Gap(0x1000, 0x1018, b"\xcc" * 16, b"\xcc" * 16), X64) == [PaddingRun(0x1000, 0x1018, KIND_INT3)]
    # no trailing run when the caller forbids it (a variable inside the gap)
    assert scan_gap(Gap(0x1000, 0x1010, b"\xcc" * 4, b"", False), X64) == [PaddingRun(0x1000, 0x1004, KIND_INT3)]
    with pytest.raises(RangeError):
        scan_gap(Gap(0x1000, 0x1002, b"\xcc" * 3), X64)
    with pytest.raises(RangeError):
        scan_gap(Gap(0x1000, 0x1002, b"", b"\xcc" * 3), X64)
    with pytest.raises(RangeError):
        scan_gap(Gap(0x1000, 0x1000, b""), X64)


def test_function_gaps():
    extents = [(0x100, 0x120), (0x110, 0x130), (0x140, 0x150), (0x150, 0x160), (0x200, 0x210), (0x900, 0x910)]
    segments = [(0x0, 0x300), (0x800, 0x1000)]
    gaps, truncated = function_gaps(extents, segments)
    assert gaps == [(0x130, 0x140), (0x160, 0x200)] and not truncated
    gaps, truncated = function_gaps(extents, segments, max_gaps=1)
    assert gaps == [(0x130, 0x140)] and truncated
    assert function_gaps([], segments) == ([], False)
    with pytest.raises(RangeError):
        function_gaps([(5, 5)], segments)


def test_find_padding_threshold_cap_and_already_hidden():
    gaps = [Gap(0x100, 0x104, b"\xcc" * 4), Gap(0x200, 0x202, b"\xcc" * 2), Gap(0x300, 0x310, b"\x90" * 16),
            Gap(0x400, 0x408, b"\x00" * 8)]
    scan = find_padding(gaps, X64, min_size=4)
    assert [run.start for run in scan.runs] == [0x100, 0x300, 0x400]
    assert scan.total_bytes == 28 and scan.gaps == 4 and not scan.truncated and scan.already_hidden == 0
    capped = find_padding(gaps, X64, min_size=1, max_runs=2)
    assert len(capped.runs) == 2 and capped.truncated
    hidden = RangeSet()
    hidden.add(0x300, 0x310, "padding (nop)")
    again = find_padding(gaps, X64, min_size=4, hidden=hidden)
    assert [run.start for run in again.runs] == [0x100, 0x400] and again.already_hidden == 1
    for bad in (0, -1, True, 2.0):
        with pytest.raises(RangeError):
            find_padding(gaps, X64, min_size=bad)


def _reference_trailing(data, profile, zero):
    """Smallest ``i`` such that ``data[i:]`` splits into filler tokens (brute force)."""
    tokens = list(profile.nops) + [bytes([value]) for value in profile.int3] + ([b"\x00"] if zero else [])

    def splits(position):
        if position == len(data):
            return True
        return any(data.startswith(token, position) and splits(position + len(token)) for token in tokens)

    for start in range(len(data) + 1):
        if splits(start):
            return len(data) - start
    return 0  # pragma: no cover - the empty suffix always splits


@pytest.mark.parametrize("profile_name", ["x86_64", "x86", "thumb2", "armv7"])
def test_trailing_run_matches_a_brute_force_split(profile_name):
    profile = PROFILES[profile_name]
    rng = random.Random(5)
    alphabet = list(profile.nops) + [b"\xcc", b"\x00", b"\x55", b"\x1f", b"\x0f", b"\x66"]
    for _ in range(300):
        data = b"".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 6)))[:24]
        zero = rng.random() < 0.7
        assert trailing_run(data, profile, zero)[0] == _reference_trailing(data, profile, zero), data.hex()


def test_module_constants():
    assert padding.DEFAULT_MIN_SIZE >= 1 and padding.DEFAULT_MAX_RUNS >= 1000


@pytest.mark.parametrize("nop", [b"\x8b\xc0", b"\x8d\x49\x00", b"\x8d\x64\x24\x00", b"\x8d\x9b\x00\x00\x00\x00",
                                 b"\x8d\xa4\x24\x00\x00\x00\x00"])
def test_msvc_32_bit_alignment_forms_are_filler_on_x86_only(nop):
    data = b"\xc3" + nop * 3
    assert trailing_run(data, X86) == (len(nop) * 3, KIND_NOP)
    assert leading_run(nop * 3 + b"\x55", X86) == (len(nop) * 3, KIND_NOP)
    assert trailing_run(data, X64)[0] < len(nop) * 3


def test_mov_edi_edi_is_never_filler():
    """MSVC's hot-patch prologue (8B FF) starts real functions; it must not be swallowed by a run."""
    assert b"\x8b\xff" not in X86.nops and b"\x8b\xff" not in X64.nops
    assert leading_run(b"\xcc" * 5 + b"\x8b\xff\x55\x8b\xec", X86) == (5, KIND_INT3)

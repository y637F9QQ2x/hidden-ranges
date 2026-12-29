"""Work, memory and cancellation bounds of the padding scans, and their equivalence with the plain algorithm."""

from __future__ import annotations

import random
import tracemalloc

import pytest

from hidden_ranges.core import padding
from hidden_ranges.core.padding import (
    KIND_INT3,
    KIND_MIXED,
    KIND_NOP,
    KIND_ZERO,
    PROFILES,
    Gap,
    leading_run,
    read_head,
    read_tail,
    scan_gap,
    trailing_run,
)

X64 = PROFILES["x86_64"]
ALL_PROFILES = list(PROFILES.values()) + [padding.GENERIC]


# --------------------------------------------------------------------------
# the plain per-byte algorithm (the specification the fast scans must match)
# --------------------------------------------------------------------------


def _plain_token(data, position, profile, zero):
    best = (0, "")
    for nop in profile.nops:
        if len(nop) > best[0] and bytes(data[position:position + len(nop)]) == nop:
            best = (len(nop), KIND_NOP)
    if best[0]:
        return best
    if data[position] in profile.int3:
        return 1, KIND_INT3
    if zero and data[position] == 0:
        return 1, KIND_ZERO
    return best


def _kind(kinds):
    found = set(kinds)
    return found.pop() if len(found) == 1 else KIND_MIXED


def plain_leading(data, profile, zero=True):
    position, kinds = 0, []
    while position < len(data):
        size, kind = _plain_token(data, position, profile, zero)
        if not size:
            break
        position += size
        kinds.append(kind)
    return (position, _kind(kinds)) if position else (0, "")


def plain_trailing(data, profile, zero=True):
    size = len(data)
    ok = {size: ""}
    best, misses, position = size, 0, size - 1
    while position >= 0 and misses < profile.longest:
        found = ""
        for nop in profile.nops:
            if position + len(nop) in ok and bytes(data[position:position + len(nop)]) == nop:
                found = KIND_NOP
                break
        if not found and position + 1 in ok:
            if data[position] in profile.int3:
                found = KIND_INT3
            elif zero and data[position] == 0:
                found = KIND_ZERO
        if found:
            ok[position], best, misses = found, position, 0
        else:
            misses += 1
        position -= 1
    if best == size:
        return 0, ""
    kinds, position = [], best
    while position < size:
        kind = ok[position]
        kinds.append(kind)
        if kind == KIND_NOP:
            position += next(len(nop) for nop in sorted(profile.nops, key=len)
                             if position + len(nop) in ok and bytes(data[position:position + len(nop)]) == nop)
        else:
            position += 1
    return size - best, _kind(kinds)


def _random_data(rng, profile):
    pieces = list(profile.nops) + [b"\xcc", b"\x00", b"\x90", b"\x55", b"\x0f", b"\x66", b"\x1f", b"\xc3"]
    out = []
    for _ in range(rng.randrange(0, 12)):
        if rng.random() < 0.3:
            out.append(bytes([rng.choice([0x00, 0xCC, 0x90, 0x55])]) * rng.randrange(1, 200))
        else:
            out.append(rng.choice(pieces))
    return b"".join(out)


@pytest.mark.parametrize("profile", ALL_PROFILES, ids=lambda item: item.name)
def test_fast_scans_match_the_plain_algorithm(profile):
    rng = random.Random(profile.name)
    for _ in range(400):
        data = _random_data(rng, profile)
        zero = rng.random() < 0.7
        assert leading_run(data, profile, zero) == plain_leading(data, profile, zero), data.hex()
        assert trailing_run(data, profile, zero) == plain_trailing(data, profile, zero), data.hex()
        assert leading_run(bytearray(data), profile, zero) == plain_leading(data, profile, zero)


@pytest.mark.parametrize("data", [
    b"\xcc" * 40 + b"\x0f\x1f\x00",
    b"\x00" * 40 + b"\x00\xa0\xe1",
    b"\x55" + b"\x00" * 30 + b"\x0f\x1f\x00",
    b"\x90" * 50,
    b"\x00" * 17 + b"\x0f\x1f\x40\x00" + b"\x00" * 33,
    b"\x55" + b"\xcc" * 20 + b"\x00" * 20,
])
def test_run_edges_next_to_multi_byte_nops(data):
    for profile in ALL_PROFILES:
        assert leading_run(data, profile) == plain_leading(data, profile)
        assert trailing_run(data, profile) == plain_trailing(data, profile)


def test_large_uniform_filler_is_skipped_with_bounded_memory():
    zeros = b"\x00" * (2 << 20)
    after, before, int3 = b"\xc3" + zeros, zeros + b"\xc3", b"\xcc" * (1 << 20)
    tracemalloc.start()
    try:
        assert trailing_run(after, X64) == (len(zeros), KIND_ZERO)
        assert leading_run(before, X64) == (len(zeros), KIND_ZERO)
        assert leading_run(int3, X64) == (1 << 20, KIND_INT3)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1 << 20  # constant working memory: windows of at most POLL_BYTES, no per-byte table


def test_multi_byte_nop_sleds_keep_constant_memory():
    sled = b"\x0f\x1f\x40\x00" * 0x8000  # 128 KiB of 4-byte NOPs: the per-token path
    data = b"\xc3" + sled
    tracemalloc.start()
    try:
        assert trailing_run(data, X64) == (len(sled), KIND_NOP)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 256 << 10


@pytest.mark.parametrize("data", [
    b"\x00" * (1 << 20),
    b"\x0f\x1f\x40\x00" * 0x10000,
    b"\xcc\x90" * 0x20000,
])
def test_scans_poll_inside_one_large_run(data):
    calls = []
    leading_run(data, X64, poll=lambda: calls.append(1))
    assert len(calls) >= len(data) // padding.POLL_BYTES - 1
    calls.clear()
    trailing_run(data, X64, poll=lambda: calls.append(1))
    assert len(calls) >= len(data) // padding.POLL_BYTES - 1


def test_a_poll_that_raises_stops_the_scan():
    class Stop(Exception):
        pass

    def stop():
        raise Stop()

    for scan in (leading_run, trailing_run):
        with pytest.raises(Stop):
            scan(b"\x00" * (1 << 20), X64, poll=stop)
        with pytest.raises(Stop):
            scan(b"\x0f\x1f\x40\x00" * 0x10000, X64, poll=stop)
    with pytest.raises(Stop):
        scan_gap(Gap(0, 1 << 20, b"\x00" * (1 << 20), poll=stop), X64)


class Reader:
    def __init__(self, data, from_end=False, short=False):
        self.data, self.from_end, self.short, self.sizes = data, from_end, short, []

    def __call__(self, size):
        self.sizes.append(size)
        if self.short:
            size = min(size, 4)
        return self.data[len(self.data) - size:] if self.from_end else self.data[:size]


def test_read_head_and_tail_read_only_what_decides_the_run():
    gap = b"\xcc" * 10 + b"\x48" * (4 << 20) + b"\x00" * 7
    head = Reader(gap)
    data = read_head(head, len(gap), X64)
    assert head.sizes == [padding.FIRST_READ] and leading_run(data, X64) == leading_run(gap, X64)
    tail = Reader(gap, from_end=True)
    data = read_tail(tail, len(gap), X64)
    assert tail.sizes == [padding.FIRST_READ] and trailing_run(data, X64) == trailing_run(gap, X64)


def test_read_head_and_tail_grow_while_the_filler_continues():
    gap = b"\x00" * 300_000 + b"\x48" + b"\xcc" * 500_000
    head = Reader(gap)
    data = read_head(head, len(gap), X64, first=1024)
    assert head.sizes == [1024, 4096, 16384, 65536, 262144, len(gap)]
    assert leading_run(data, X64) == leading_run(gap, X64)
    tail = Reader(gap, from_end=True)
    data = read_tail(tail, len(gap), X64, first=1024)
    assert trailing_run(data, X64) == trailing_run(gap, X64)
    assert max(tail.sizes) <= len(gap)
    # the whole gap is filler: everything available is read, never more
    filler = b"\xcc" * 5000
    assert read_head(Reader(filler), 3000, X64, first=64) == filler[:3000]
    assert read_tail(Reader(filler, from_end=True), 3000, X64, first=64) == filler[-3000:]


def test_read_head_and_tail_short_reads():
    gap = b"\xcc" * 100
    assert read_head(Reader(gap, short=True), 100, X64, first=16) == b"\xcc" * 4
    assert read_tail(Reader(gap, short=True, from_end=True), 100, X64, first=16) is None


def test_random_gaps_through_bounded_reads_match_whole_gap_scans():
    rng = random.Random(11)
    for _ in range(200):
        profile = rng.choice(ALL_PROFILES)
        data = _random_data(rng, profile) + b"\x55" + _random_data(rng, profile)
        if not data:
            continue
        zero = rng.random() < 0.7
        first = rng.choice([1, 2, 16, 64])
        head = read_head(Reader(data), len(data), profile, zero, first=first)
        assert leading_run(head, profile, zero) == plain_leading(data, profile, zero)
        tail = read_tail(Reader(data, from_end=True), len(data), profile, zero, first=first)
        assert trailing_run(tail, profile, zero) == plain_trailing(data, profile, zero)

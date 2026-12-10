"""Bit-level extraction (Stages 1 & 2) and reconstruction for Ninth Notch Compression."""

from __future__ import annotations

from typing import Literal, Sequence

BitOrder = Literal["msb", "lsb"]

_VALID_BIT_ORDERS: tuple[str, ...] = ("msb", "lsb")


def validate_bit_order(bit_order: str) -> BitOrder:
    """Validate and narrow a bit-order string to 'msb' or 'lsb'."""
    if bit_order not in _VALID_BIT_ORDERS:
        raise ValueError(f"Unsupported bit_order {bit_order!r}; expected 'msb' or 'lsb'.")
    return bit_order  # type: ignore[return-value]


def _build_byte_table(
    bit_order: BitOrder,
) -> tuple[tuple[int, tuple[int, ...], int, int], ...]:
    """Precompute (leading_zeros, inner_intervals, trailing_zeros, ones_count) per byte."""
    table: list[tuple[int, tuple[int, ...], int, int]] = []
    for byte_val in range(256):
        if byte_val == 0:
            table.append((8, (), 0, 0))
            continue

        zero_run = 0
        leading_zeros = 0
        inner: list[int] = []
        ones = 0
        first_one_seen = False

        for pos in range(8):
            shift = 7 - pos if bit_order == "msb" else pos
            if (byte_val >> shift) & 1:
                if not first_one_seen:
                    leading_zeros = zero_run
                    first_one_seen = True
                else:
                    inner.append(zero_run)
                zero_run = 0
                ones += 1
            else:
                zero_run += 1

        table.append((leading_zeros, tuple(inner), zero_run, ones))
    return tuple(table)


_BYTE_TABLES: dict[BitOrder, tuple[tuple[int, tuple[int, ...], int, int], ...]] = {
    "msb": _build_byte_table("msb"),
    "lsb": _build_byte_table("lsb"),
}


def count_ones(data: bytes) -> int:
    """Stage 1: Count total number of 1-bits in the binary input."""
    return int.from_bytes(data, "big").bit_count() if data else 0


def extract_ones_and_intervals(
    data: bytes,
    bit_order: BitOrder = "msb",
) -> tuple[int, list[int]]:
    """
    Execute Stage 1 and Stage 2 on raw bytes.

    Returns `(ones_count, intervals)` where `len(intervals) == ones_count + 1`.
    `intervals[0]` counts leading 0-bits before the first 1-bit, intermediate
    entries count 0-bits between consecutive 1-bits, and `intervals[-1]` counts
    trailing 0-bits after the last 1-bit (or all 0-bits when `ones_count == 0`).
    """
    order = validate_bit_order(bit_order)
    table = _BYTE_TABLES[order]

    ones_count = 0
    intervals: list[int] = []
    zero_run = 0

    for byte_val in data:
        if byte_val == 0:
            zero_run += 8
            continue
        lead, inner, trail, byte_ones = table[byte_val]
        intervals.append(zero_run + lead)
        if inner:
            intervals.extend(inner)
        zero_run = trail
        ones_count += byte_ones

    intervals.append(zero_run)
    return ones_count, intervals


def reconstruct_bytes(
    ones_count: int,
    intervals: Sequence[int],
    bit_order: BitOrder = "msb",
) -> bytes:
    """
    Reconstruct raw bytes from `(ones_count, intervals)` using `bit_order`.

    Validates `len(intervals) == ones_count + 1`, non-negative intervals,
    and that total bit count is a multiple of 8.
    """
    order = validate_bit_order(bit_order)
    if ones_count < 0:
        raise ValueError(f"ones_count must be non-negative, got {ones_count}.")
    if len(intervals) != ones_count + 1:
        raise ValueError(
            f"Expected {ones_count + 1} intervals for ones_count={ones_count}, "
            f"got {len(intervals)}."
        )

    total_zeros = 0
    for idx, z in enumerate(intervals):
        if z < 0:
            raise ValueError(f"Interval at index {idx} is negative: {z}.")
        total_zeros += z

    total_bits = ones_count + total_zeros
    if total_bits % 8 != 0:
        raise ValueError(
            f"Total reconstructed bits ({total_bits}) is not byte-aligned."
        )

    if total_bits == 0:
        return b""

    out = bytearray()
    current_byte = 0
    bit_pos = 0
    msb = order == "msb"

    for idx, z in enumerate(intervals):
        if z:
            space = 8 - bit_pos
            if z >= space:
                out.append(current_byte)
                z -= space
                current_byte = 0
                full_zero_bytes, bit_pos = divmod(z, 8)
                if full_zero_bytes:
                    out.extend(b"\x00" * full_zero_bytes)
            else:
                bit_pos += z

        if idx < ones_count:
            current_byte |= 1 << (7 - bit_pos if msb else bit_pos)
            bit_pos += 1
            if bit_pos == 8:
                out.append(current_byte)
                current_byte = 0
                bit_pos = 0

    return bytes(out)


def encode_zero_rle(intervals: Sequence[int]) -> list[int]:
    """
    Collapse runs of consecutive 0-intervals into bijective non-negative codes.

    Mapping:
    - single `0` -> `0`
    - run of `k >= 2` consecutive `0`s -> `2 * (k - 2) + 1` (odd: 1, 3, 5, ...)
    - positive interval `v >= 1` -> `2 * v` (even: 2, 4, 6, ...)
    """
    out: list[int] = []
    zero_run = 0
    for val in intervals:
        if val < 0:
            raise ValueError(f"Interval must be non-negative, got {val}.")
        if val == 0:
            zero_run += 1
            continue
        if zero_run == 1:
            out.append(0)
        elif zero_run >= 2:
            out.append(2 * (zero_run - 2) + 1)
        zero_run = 0
        out.append(2 * val)

    if zero_run == 1:
        out.append(0)
    elif zero_run >= 2:
        out.append(2 * (zero_run - 2) + 1)

    return out


def decode_zero_rle(encoded: Sequence[int]) -> list[int]:
    """Invert `encode_zero_rle` back to raw zero-intervals."""
    out: list[int] = []
    for code in encoded:
        if code < 0:
            raise ValueError(f"Zero-RLE code must be non-negative, got {code}.")
        if code == 0:
            out.append(0)
        elif code & 1:
            run_len = ((code - 1) >> 1) + 2
            out.extend([0] * run_len)
        else:
            out.append(code >> 1)
    return out


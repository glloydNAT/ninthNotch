"""Canonical Huffman entropy coding for Stage 4 token streams."""

from __future__ import annotations

import heapq
from collections import Counter
from typing import Sequence

_MODE_SINGLE = 0x00
_MODE_DENSE = 0x01
_MODE_SPARSE = 0x02


class EntropyDecodeError(ValueError):
    """Raised when a Huffman-coded stream or code-length table is invalid."""


def _encode_varint(value: int, out: bytearray) -> None:
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return


def _decode_varint(buf: memoryview, offset: int) -> tuple[int, int]:
    value = 0
    shift = 0
    buf_len = len(buf)
    while True:
        if offset >= buf_len:
            raise EntropyDecodeError("Truncated varint in Huffman header.")
        byte = buf[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, offset
        shift += 7
        if shift > 63:
            raise EntropyDecodeError("Varint exceeds 64-bit limit in Huffman header.")


class _BitWriter:
    """MSB-first bit writer for variable-length codewords."""

    def __init__(self) -> None:
        self._out = bytearray()
        self._acc = 0
        self._bits = 0

    def write(self, value: int, width: int) -> None:
        if width == 0:
            return
        self._acc = (self._acc << width) | value
        self._bits += width
        while self._bits >= 8:
            self._bits -= 8
            self._out.append((self._acc >> self._bits) & 0xFF)
            self._acc &= (1 << self._bits) - 1

    def finish(self) -> bytes:
        if self._bits > 0:
            self._out.append((self._acc << (8 - self._bits)) & 0xFF)
            self._acc = 0
            self._bits = 0
        return bytes(self._out)


def _compute_huffman_lengths(counts: Counter[int]) -> dict[int, int]:
    """Compute deterministic Huffman bit lengths for >= 2 active symbols."""
    heap: list[tuple[int, int, object]] = []
    uid = 0
    for sym, freq in sorted(counts.items()):
        heapq.heappush(heap, (freq, uid, sym))
        uid += 1

    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap)
        f2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (f1 + f2, uid, (n1, n2)))
        uid += 1

    _, _, root = heap[0]
    lengths: dict[int, int] = {}
    stack: list[tuple[object, int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, int):
            lengths[node] = depth
        else:
            left, right = node  # type: ignore[misc]
            stack.append((right, depth + 1))
            stack.append((left, depth + 1))
    return lengths


def _build_canonical_codes(lengths: dict[int, int]) -> dict[int, tuple[int, int]]:
    """Assign canonical MSB-first `(code, bit_length)` pairs."""
    ordered = sorted((bit_len, sym) for sym, bit_len in lengths.items() if bit_len > 0)
    codes: dict[int, tuple[int, int]] = {}
    code = 0
    prev_len = 0
    for bit_len, sym in ordered:
        code <<= bit_len - prev_len
        codes[sym] = (code, bit_len)
        code += 1
        prev_len = bit_len
    return codes


def encode_huffman(tokens: Sequence[int], vocab_size: int) -> bytes:
    """Encode `tokens` (values in `0..vocab_size-1`) using Canonical Huffman."""
    if not tokens:
        return b""
    if vocab_size < 1:
        raise ValueError(f"vocab_size must be >= 1, got {vocab_size}.")

    counts = Counter(tokens)
    if len(counts) == 1:
        only_sym = next(iter(counts))
        out = bytearray([_MODE_SINGLE])
        _encode_varint(only_sym, out)
        return bytes(out)

    lengths = _compute_huffman_lengths(counts)
    codes = _build_canonical_codes(lengths)
    max_len = max(lengths.values())
    if max_len > 64:
        raise ValueError(f"Huffman code length {max_len} exceeds 64-bit limit.")

    len_bits = max(1, max_len.bit_length())
    sym_bits = max(1, (vocab_size - 1).bit_length())
    active_count = len(lengths)

    dense_bits = vocab_size * len_bits
    sparse_bits = 8 + active_count * (sym_bits + len_bits)

    out = bytearray()
    table_writer = _BitWriter()
    if dense_bits <= sparse_bits:
        out.append(_MODE_DENSE)
        out.append(max_len)
        for sym in range(vocab_size):
            table_writer.write(lengths.get(sym, 0), len_bits)
    else:
        out.append(_MODE_SPARSE)
        out.append(max_len)
        _encode_varint(active_count, out)
        for sym in sorted(lengths):
            table_writer.write(sym, sym_bits)
            table_writer.write(lengths[sym], len_bits)
    out.extend(table_writer.finish())

    stream_writer = _BitWriter()
    for sym in tokens:
        code, width = codes[sym]
        stream_writer.write(code, width)
    out.extend(stream_writer.finish())
    return bytes(out)


def decode_huffman(
    buf: memoryview,
    offset: int,
    token_count: int,
    vocab_size: int,
) -> tuple[list[int], int]:
    """Decode `token_count` Canonical Huffman symbols from `buf` starting at `offset`."""
    if token_count == 0:
        return [], offset
    if offset >= len(buf):
        raise EntropyDecodeError("Truncated Huffman stream.")

    mode = buf[offset]
    offset += 1

    if mode == _MODE_SINGLE:
        only_sym, offset = _decode_varint(buf, offset)
        if only_sym >= vocab_size:
            raise EntropyDecodeError(
                f"Huffman single symbol {only_sym} exceeds vocab_size {vocab_size}."
            )
        return [only_sym] * token_count, offset

    if mode not in (_MODE_DENSE, _MODE_SPARSE):
        raise EntropyDecodeError(f"Unsupported Huffman mode 0x{mode:02x}.")

    if offset >= len(buf):
        raise EntropyDecodeError("Truncated Huffman max_len byte.")
    max_len = buf[offset]
    offset += 1
    if not (1 <= max_len <= 64):
        raise EntropyDecodeError(f"Invalid Huffman max_len {max_len}.")

    len_bits = max(1, max_len.bit_length())
    sym_bits = max(1, (vocab_size - 1).bit_length())
    lengths: dict[int, int] = {}

    if mode == _MODE_DENSE:
        table_bytes = (vocab_size * len_bits + 7) // 8
        if offset + table_bytes > len(buf):
            raise EntropyDecodeError("Truncated dense Huffman length table.")
        acc = 0
        acc_bits = 0
        pos = offset
        mask = (1 << len_bits) - 1
        for sym in range(vocab_size):
            while acc_bits < len_bits:
                acc = (acc << 8) | buf[pos]
                pos += 1
                acc_bits += 8
            acc_bits -= len_bits
            bit_len = (acc >> acc_bits) & mask
            acc &= (1 << acc_bits) - 1
            if bit_len > max_len:
                raise EntropyDecodeError(
                    f"Huffman length {bit_len} exceeds max_len {max_len}."
                )
            if bit_len > 0:
                lengths[sym] = bit_len
        offset += table_bytes
    else:
        active_count, offset = _decode_varint(buf, offset)
        if active_count < 2 or active_count > vocab_size:
            raise EntropyDecodeError(
                f"Invalid sparse Huffman active_count {active_count}."
            )
        entry_bits = sym_bits + len_bits
        table_bytes = (active_count * entry_bits + 7) // 8
        if offset + table_bytes > len(buf):
            raise EntropyDecodeError("Truncated sparse Huffman length table.")
        acc = 0
        acc_bits = 0
        pos = offset
        sym_mask = (1 << sym_bits) - 1
        len_mask = (1 << len_bits) - 1
        for _ in range(active_count):
            while acc_bits < entry_bits:
                acc = (acc << 8) | buf[pos]
                pos += 1
                acc_bits += 8
            acc_bits -= sym_bits
            sym = (acc >> acc_bits) & sym_mask
            acc &= (1 << acc_bits) - 1
            acc_bits -= len_bits
            bit_len = (acc >> acc_bits) & len_mask
            acc &= (1 << acc_bits) - 1
            if sym >= vocab_size or sym in lengths:
                raise EntropyDecodeError(f"Invalid or duplicate Huffman symbol {sym}.")
            if bit_len == 0 or bit_len > max_len:
                raise EntropyDecodeError(
                    f"Invalid Huffman length {bit_len} for symbol {sym}."
                )
            lengths[sym] = bit_len
        offset += table_bytes

    if len(lengths) < 2:
        raise EntropyDecodeError("Huffman table must contain at least 2 active symbols.")

    kraft_sum = sum(1 << (max_len - bit_len) for bit_len in lengths.values())
    if kraft_sum != (1 << max_len):
        raise EntropyDecodeError("Invalid Huffman code lengths (Kraft sum mismatch).")

    counts_by_len = [0] * (max_len + 1)
    for bit_len in lengths.values():
        counts_by_len[bit_len] += 1

    sorted_syms = [
        sym for _, sym in sorted((bit_len, sym) for sym, bit_len in lengths.items())
    ]

    tokens: list[int] = []
    byte_pos = offset
    buf_len = len(buf)
    cur_byte = 0
    bits_left = 0

    for _ in range(token_count):
        code = 0
        first = 0
        index = 0
        decoded = -1
        for bit_len in range(1, max_len + 1):
            if bits_left == 0:
                if byte_pos >= buf_len:
                    raise EntropyDecodeError("Truncated Huffman bitstream.")
                cur_byte = buf[byte_pos]
                byte_pos += 1
                bits_left = 8
            bits_left -= 1
            bit = (cur_byte >> bits_left) & 1
            code = (code << 1) | bit
            cnt = counts_by_len[bit_len]
            if code - cnt < first:
                decoded = sorted_syms[index + (code - first)]
                break
            index += cnt
            first = (first + cnt) << 1
        if decoded < 0:
            raise EntropyDecodeError("Invalid Huffman codeword encountered.")
        tokens.append(decoded)

    return tokens, byte_pos

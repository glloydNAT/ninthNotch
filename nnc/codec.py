"""Stage 4: Compact NNC1 binary container serialization, chunked streaming, decoding, and inspection."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Literal, Sequence

from .bitstream import (
    BitOrder,
    count_ones,
    decode_zero_rle,
    encode_zero_rle,
    extract_ones_and_intervals,
    reconstruct_bytes,
    validate_bit_order,
)
from .entropy import EntropyDecodeError, decode_huffman, encode_huffman
from .tokenizer import (
    TokenizationResult,
    apply_pair_dictionary,
    expand_tokens,
    tokenize_intervals,
)

MAGIC = b"NNC1"
FLAG_LSB = 0x01
FLAG_RAW = 0x02
FLAG_HUFFMAN = 0x04
FLAG_ZERO_RLE = 0x08
FLAG_CHUNKED = 0x10
FLAG_REUSE_DICT = 0x20
FLAG_ZERO_ANCHOR = 0x40
FLAG_RESERVED_MASK = 0x80

DEFAULT_CHUNK_SIZE = 32768
_SUB_WINDOW_SIZE = 2048
_MIN_ADAPTIVE_CHUNK_SIZE = 4096

EncodingMode = Literal["nnc", "raw", "chunked"]
EntropyMode = Literal["fixed", "huffman", "raw", "mixed"]
AnchorMode = Literal["auto", "ones", "zeros"]
AnchorValue = Literal["ones", "zeros", "raw"]
AnchorSummary = Literal["ones", "zeros", "raw", "mixed"]

_INVERT_TABLE = bytes(range(255, -1, -1))


def validate_anchor_mode(anchor: str) -> AnchorMode:
    """Validate that `anchor` is 'auto', 'ones', or 'zeros'."""
    if anchor not in ("auto", "ones", "zeros"):
        raise ValueError(
            f"Unsupported anchor mode {anchor!r}; expected 'auto', 'ones', or 'zeros'."
        )
    return anchor  # type: ignore[return-value]


def _invert_bytes(data: bytes) -> bytes:
    """Bitwise-invert every byte (`b ^ 0xFF`)."""
    return data.translate(_INVERT_TABLE)


class NNCFormatError(ValueError):
    """Raised when an NNC1 payload is malformed, truncated, or corrupt."""


@dataclass(frozen=True)
class ChunkSummary:
    """Per-chunk summary recorded during chunked inspection."""

    index: int
    mode: Literal["nnc", "raw"]
    bit_order: BitOrder
    zero_rle: bool
    entropy_coding: Literal["fixed", "huffman", "raw"]
    ones_count: int
    compressed_bytes: int
    reconstructed_bytes: int
    unique_intervals: int
    dictionary_size: int
    token_stream_length: int
    bit_width: int
    reused_dict: bool = False
    anchor: AnchorValue = "ones"


@dataclass(frozen=True)
class CompressionMetrics:
    """Telemetry captured across all 4 compression stages (single-block or chunked)."""

    input_bytes: int
    compressed_bytes: int
    ratio: float
    bit_order: BitOrder
    mode: EncodingMode
    zero_rle: bool
    entropy_coding: EntropyMode
    ones_count: int
    interval_count: int
    unique_intervals: int
    dictionary_size: int
    token_stream_length: int
    bit_width: int
    extract_seconds: float
    tokenize_seconds: float
    serialize_seconds: float
    chunk_count: int = 1
    chunk_size: int | None = None
    anchor: AnchorSummary = "ones"


@dataclass(frozen=True)
class InspectReport:
    """Decoded NNC1 metadata and optional interval/dictionary/chunk details."""

    bit_order: BitOrder
    flags: int
    mode: EncodingMode
    zero_rle: bool
    entropy_coding: EntropyMode
    ones_count: int
    unique_intervals: int
    dictionary_size: int
    token_stream_length: int
    bit_width: int
    compressed_bytes: int
    reconstructed_bytes: int
    ratio: float
    base_intervals: list[int]
    pair_dictionary: list[tuple[int, int]]
    intervals: list[int] | None = None
    chunk_count: int = 1
    chunks: list[ChunkSummary] | None = None
    reused_dict: bool = False
    anchor: AnchorSummary = "ones"


@dataclass(frozen=True)
class _DictState:
    zero_rle: bool
    zero_anchor: bool
    base_intervals: list[int]
    pair_dictionary: list[tuple[int, int]]


def _encode_varint(value: int, out: bytearray) -> None:
    """Append unsigned LEB128 representation of `value` to `out`."""
    if value < 0:
        raise ValueError(f"Varint requires non-negative integer, got {value}.")
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return


def _encode_varint_bytes(value: int) -> bytes:
    buf = bytearray()
    _encode_varint(value, buf)
    return bytes(buf)


def _decode_varint(buf: memoryview, offset: int) -> tuple[int, int]:
    """Decode unsigned LEB128 from `buf` starting at `offset`."""
    value = 0
    shift = 0
    buf_len = len(buf)
    while True:
        if offset >= buf_len:
            raise NNCFormatError("Unexpected end of NNC1 data while reading varint.")
        byte = buf[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, offset
        shift += 7
        if shift > 63:
            raise NNCFormatError("Varint exceeds maximum supported 64-bit range.")


def _read_varint_from_stream(stream: BinaryIO) -> int:
    """Read an unsigned LEB128 varint from a binary file stream."""
    value = 0
    shift = 0
    while True:
        raw = stream.read(1)
        if not raw:
            raise NNCFormatError("Unexpected EOF while reading varint from NNC1 stream.")
        byte = raw[0]
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value
        shift += 7
        if shift > 63:
            raise NNCFormatError("Varint exceeds maximum supported 64-bit range.")


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    """Read `size` bytes from `stream`, raising NNCFormatError on short read."""
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        piece = stream.read(remaining)
        if not piece:
            raise NNCFormatError(
                f"Unexpected EOF in NNC1 stream: expected {size} bytes, got {size - remaining}."
            )
        chunks.append(piece)
        remaining -= len(piece)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _pack_tokens(tokens: Sequence[int], bit_width: int) -> bytes:
    """Pack `tokens` MSB-first using `bit_width` bits per symbol."""
    if not tokens:
        return b""
    out = bytearray()
    acc = 0
    acc_bits = 0
    for sym in tokens:
        acc = (acc << bit_width) | sym
        acc_bits += bit_width
        while acc_bits >= 8:
            acc_bits -= 8
            out.append((acc >> acc_bits) & 0xFF)
            acc &= (1 << acc_bits) - 1
    if acc_bits > 0:
        out.append((acc << (8 - acc_bits)) & 0xFF)
    return bytes(out)


def _unpack_tokens(
    buf: memoryview,
    offset: int,
    count: int,
    bit_width: int,
    vocab_size: int,
) -> tuple[list[int], int]:
    """Unpack `count` MSB-first `bit_width`-bit symbols and verify bounds."""
    expected_bytes = (count * bit_width + 7) // 8
    if offset + expected_bytes > len(buf):
        raise NNCFormatError(
            f"Truncated token stream: expected {expected_bytes} bytes, "
            f"found {len(buf) - offset}."
        )
    if count == 0:
        return [], offset

    mask = (1 << bit_width) - 1
    tokens: list[int] = []
    acc = 0
    acc_bits = 0
    end_offset = offset + expected_bytes

    for idx in range(offset, end_offset):
        acc = (acc << 8) | buf[idx]
        acc_bits += 8
        while acc_bits >= bit_width and len(tokens) < count:
            acc_bits -= bit_width
            sym = (acc >> acc_bits) & mask
            if sym >= vocab_size:
                raise NNCFormatError(
                    f"Decoded token ID {sym} exceeds vocabulary size {vocab_size}."
                )
            tokens.append(sym)
            acc &= (1 << acc_bits) - 1

    return tokens, end_offset


def _serialize_token_body(
    prefix: bytearray,
    token_stream: Sequence[int],
    vocab_size: int,
    use_huffman: bool | None,
) -> tuple[bytes, int, Literal["fixed", "huffman"]]:
    bit_width = max(1, (vocab_size - 1).bit_length())
    _encode_varint(len(token_stream), prefix)

    fixed_body = _pack_tokens(token_stream, bit_width)
    chosen_body = fixed_body
    entropy_mode: Literal["fixed", "huffman"] = "fixed"

    if use_huffman is not False and token_stream:
        huff_body = encode_huffman(token_stream, vocab_size)
        if use_huffman is True or len(huff_body) < len(fixed_body):
            prefix[4] |= FLAG_HUFFMAN
            chosen_body = huff_body
            entropy_mode = "huffman"

    prefix.extend(chosen_body)
    return bytes(prefix), bit_width, entropy_mode


def _serialize_nnc_candidate(
    bit_order: BitOrder,
    ones_count: int,
    tok: TokenizationResult,
    *,
    zero_rle: bool,
    zero_anchor: bool,
    use_huffman: bool | None,
) -> tuple[bytes, int, Literal["fixed", "huffman"]]:
    """Serialize a single NNC1 block, choosing fixed-width vs Huffman per `use_huffman`."""
    base_flags = (
        (FLAG_LSB if bit_order == "lsb" else 0)
        | (FLAG_ZERO_RLE if zero_rle else 0)
        | (FLAG_ZERO_ANCHOR if zero_anchor else 0)
    )
    prefix = bytearray(MAGIC)
    prefix.append(base_flags)
    _encode_varint(ones_count, prefix)

    u_size = len(tok.base_intervals)
    _encode_varint(u_size, prefix)
    for interval_val in tok.base_intervals:
        _encode_varint(interval_val, prefix)

    d_size = len(tok.pair_dictionary)
    _encode_varint(d_size, prefix)
    for left, right in tok.pair_dictionary:
        _encode_varint(left, prefix)
        _encode_varint(right, prefix)

    return _serialize_token_body(prefix, tok.token_stream, u_size + d_size, use_huffman)


def _serialize_reused_dict_block(
    bit_order: BitOrder,
    ones_count: int,
    token_stream: Sequence[int],
    vocab_size: int,
    *,
    zero_rle: bool,
    zero_anchor: bool,
    use_huffman: bool | None,
) -> tuple[bytes, int, Literal["fixed", "huffman"]]:
    base_flags = (
        FLAG_REUSE_DICT
        | (FLAG_LSB if bit_order == "lsb" else 0)
        | (FLAG_ZERO_RLE if zero_rle else 0)
        | (FLAG_ZERO_ANCHOR if zero_anchor else 0)
    )
    prefix = bytearray(MAGIC)
    prefix.append(base_flags)
    _encode_varint(ones_count, prefix)
    return _serialize_token_body(prefix, token_stream, vocab_size, use_huffman)


def _should_use_zero_rle(intervals: Sequence[int]) -> bool:
    """Single-pass O(N) heuristic: use zero-RLE when consecutive 0s shrink stream by >= 5%."""
    if len(intervals) < 2:
        return False
    saved = 0
    run = 0
    for val in intervals:
        if val == 0:
            run += 1
        else:
            if run >= 2:
                saved += run - 1
            run = 0
    if run >= 2:
        saved += run - 1
    return saved * 20 >= len(intervals)


def _validate_chunk_size(chunk_size: int | None) -> int | None:
    if chunk_size is None or chunk_size == 0:
        return None
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive or None/0, got {chunk_size}.")
    return chunk_size


def _is_likely_incompressible(data: bytes) -> bool:
    """
    Fast pre-check before Stage 1-3 to avoid spending Re-Pair work on random/encrypted chunks.

    Requires BOTH high order-0 byte Shannon entropy (>= 7.75 bits/byte) AND high
    2-byte bigram uniqueness (>= 94% on up to 4 KB sampled from head/tail) so uniform
    periodic data like `bytes(range(256)) * N` still proceeds to compression.
    """
    n = len(data)
    if n < 256:
        return False

    entropy = 0.0
    for byte_val in range(256):
        cnt = data.count(byte_val)
        if cnt:
            p = cnt / n
            entropy -= p * math.log2(p)
    if entropy < 7.75:
        return False

    sample = data if n <= 4096 else (data[:2048] + data[-2048:])
    total_bigrams = len(sample) - 1
    bigrams = {(sample[i] << 8) | sample[i + 1] for i in range(total_bigrams)}
    return (len(bigrams) / total_bigrams) >= 0.94


def _make_raw_fallback(
    data: bytes,
    order: BitOrder,
    ones_count: int,
    interval_count: int,
    extract_sec: float,
    tokenize_sec: float,
) -> tuple[bytes, CompressionMetrics]:
    ts0 = time.perf_counter()
    raw_flags = FLAG_RAW | (FLAG_LSB if order == "lsb" else 0)
    raw_payload = MAGIC + bytes([raw_flags]) + data
    serialize_sec = time.perf_counter() - ts0
    input_len = len(data)
    return raw_payload, CompressionMetrics(
        input_bytes=input_len,
        compressed_bytes=len(raw_payload),
        ratio=(len(raw_payload) / input_len) if input_len else 0.0,
        bit_order=order,
        mode="raw",
        zero_rle=False,
        entropy_coding="raw",
        ones_count=ones_count,
        interval_count=interval_count,
        unique_intervals=0,
        dictionary_size=0,
        token_stream_length=0,
        bit_width=8,
        extract_seconds=extract_sec,
        tokenize_seconds=tokenize_sec,
        serialize_seconds=serialize_sec,
        chunk_count=1,
        chunk_size=None,
        anchor="raw",
    )


def choose_anchor(
    ones_count: int,
    total_bits: int,
    anchor: AnchorMode,
    prev_dict: _DictState | None = None,
) -> bool:
    """
    Decide whether to use 0-anchor (`True`) or 1-anchor (`False`).

    In `"auto"` mode without a prior chunk dictionary, picks whichever bit is the
    minority (`ones_count > total_bits // 2`). When `prev_dict` is present,
    preserves `prev_dict.zero_anchor` unless the opposite bit exceeds 60% to
    avoid dictionary-reuse thrashing on near-50/50 chunks.
    """
    if anchor == "ones":
        return False
    if anchor == "zeros":
        return True
    if prev_dict is None:
        return ones_count > (total_bits // 2)
    if prev_dict.zero_anchor:
        zeros_count = total_bits - ones_count
        return not (zeros_count * 10 > total_bits * 6)
    return ones_count * 10 > total_bits * 6


def _compress_block_with_optional_dict(
    data: bytes,
    *,
    bit_order: BitOrder,
    anchor: AnchorMode,
    min_pair_count: int,
    max_merges: int | None,
    zero_rle: bool | None,
    use_huffman: bool | None,
    allow_raw_fallback: bool,
    prev_dict: _DictState | None,
) -> tuple[bytes, CompressionMetrics, _DictState | None]:
    """Compress `data` into a single NNC1 block, optionally reusing `prev_dict`."""
    input_len = len(data)
    if allow_raw_fallback and _is_likely_incompressible(data):
        t0 = time.perf_counter()
        ones_count = count_ones(data)
        t1 = time.perf_counter()
        payload, metrics = _make_raw_fallback(
            data, bit_order, ones_count, ones_count + 1, t1 - t0, 0.0
        )
        return payload, metrics, prev_dict

    t0 = time.perf_counter()
    if anchor == "auto":
        orig_ones = count_ones(data)
        zero_anchor = choose_anchor(orig_ones, input_len * 8, anchor, prev_dict)
        working_data = _invert_bytes(data) if zero_anchor else data
        anchor_ones, raw_intervals = extract_ones_and_intervals(
            working_data, bit_order=bit_order
        )
    else:
        zero_anchor = anchor == "zeros"
        working_data = _invert_bytes(data) if zero_anchor else data
        anchor_ones, raw_intervals = extract_ones_and_intervals(
            working_data, bit_order=bit_order
        )
        orig_ones = (input_len * 8 - anchor_ones) if zero_anchor else anchor_ones
    t1 = time.perf_counter()
    extract_sec = t1 - t0
    anchor_tag: AnchorValue = "zeros" if zero_anchor else "ones"

    use_rle = _should_use_zero_rle(raw_intervals) if zero_rle is None else zero_rle

    tt0 = time.perf_counter()
    seq = encode_zero_rle(raw_intervals) if use_rle else raw_intervals

    reuse_payload: bytes | None = None
    reuse_tok_len = 0
    reuse_bit_width = 1
    reuse_entropy: Literal["fixed", "huffman"] = "fixed"

    if (
        prev_dict is not None
        and use_rle == prev_dict.zero_rle
        and zero_anchor == prev_dict.zero_anchor
    ):
        reused_tokens = apply_pair_dictionary(
            seq, prev_dict.base_intervals, prev_dict.pair_dictionary
        )
        if reused_tokens is not None:
            reuse_tok_len = len(reused_tokens)
            vocab_size = len(prev_dict.base_intervals) + len(prev_dict.pair_dictionary)
            reuse_payload, reuse_bit_width, reuse_entropy = _serialize_reused_dict_block(
                bit_order,
                anchor_ones,
                reused_tokens,
                vocab_size,
                zero_rle=use_rle,
                zero_anchor=zero_anchor,
                use_huffman=use_huffman,
            )
            if len(reuse_payload) <= 128 or reuse_tok_len * 4 <= len(seq):
                t_done = time.perf_counter()
                if allow_raw_fallback and len(reuse_payload) >= 5 + input_len:
                    raw_p, raw_m = _make_raw_fallback(
                        data,
                        bit_order,
                        orig_ones,
                        orig_ones + 1,
                        extract_sec,
                        t_done - tt0,
                    )
                    return raw_p, raw_m, prev_dict
                return reuse_payload, CompressionMetrics(
                    input_bytes=input_len,
                    compressed_bytes=len(reuse_payload),
                    ratio=(len(reuse_payload) / input_len) if input_len else 0.0,
                    bit_order=bit_order,
                    mode="nnc",
                    zero_rle=use_rle,
                    entropy_coding=reuse_entropy,
                    ones_count=orig_ones,
                    interval_count=len(raw_intervals),
                    unique_intervals=0,
                    dictionary_size=0,
                    token_stream_length=reuse_tok_len,
                    bit_width=reuse_bit_width,
                    extract_seconds=extract_sec,
                    tokenize_seconds=t_done - tt0,
                    serialize_seconds=0.0,
                    chunk_count=1,
                    chunk_size=None,
                    anchor=anchor_tag,
                ), prev_dict

    tok = tokenize_intervals(
        seq,
        min_pair_count=min_pair_count,
        max_merges=max_merges,
    )
    tt1 = time.perf_counter()

    ts0 = time.perf_counter()
    payload, bit_width, entropy_mode = _serialize_nnc_candidate(
        bit_order,
        anchor_ones,
        tok,
        zero_rle=use_rle,
        zero_anchor=zero_anchor,
        use_huffman=use_huffman,
    )
    ts1 = time.perf_counter()

    if reuse_payload is not None and len(reuse_payload) <= len(payload):
        if allow_raw_fallback and len(reuse_payload) >= 5 + input_len:
            raw_p, raw_m = _make_raw_fallback(
                data, bit_order, orig_ones, orig_ones + 1, extract_sec, tt1 - tt0
            )
            return raw_p, raw_m, prev_dict
        return reuse_payload, CompressionMetrics(
            input_bytes=input_len,
            compressed_bytes=len(reuse_payload),
            ratio=(len(reuse_payload) / input_len) if input_len else 0.0,
            bit_order=bit_order,
            mode="nnc",
            zero_rle=use_rle,
            entropy_coding=reuse_entropy,
            ones_count=orig_ones,
            interval_count=len(raw_intervals),
            unique_intervals=0,
            dictionary_size=0,
            token_stream_length=reuse_tok_len,
            bit_width=reuse_bit_width,
            extract_seconds=extract_sec,
            tokenize_seconds=tt1 - tt0,
            serialize_seconds=ts1 - ts0,
            chunk_count=1,
            chunk_size=None,
            anchor=anchor_tag,
        ), prev_dict

    if allow_raw_fallback and len(payload) >= 5 + input_len:
        raw_p, raw_m = _make_raw_fallback(
            data, bit_order, orig_ones, orig_ones + 1, extract_sec, tt1 - tt0
        )
        return raw_p, raw_m, prev_dict

    new_dict = _DictState(
        zero_rle=use_rle,
        zero_anchor=zero_anchor,
        base_intervals=tok.base_intervals,
        pair_dictionary=tok.pair_dictionary,
    )
    compressed_len = len(payload)
    metrics = CompressionMetrics(
        input_bytes=input_len,
        compressed_bytes=compressed_len,
        ratio=(compressed_len / input_len) if input_len else 0.0,
        bit_order=bit_order,
        mode="nnc",
        zero_rle=use_rle,
        entropy_coding=entropy_mode,
        ones_count=orig_ones,
        interval_count=len(raw_intervals),
        unique_intervals=len(tok.base_intervals),
        dictionary_size=len(tok.pair_dictionary),
        token_stream_length=len(tok.token_stream),
        bit_width=bit_width,
        extract_seconds=extract_sec,
        tokenize_seconds=tt1 - tt0,
        serialize_seconds=ts1 - ts0,
        chunk_count=1,
        chunk_size=None,
        anchor=anchor_tag,
    )
    return payload, metrics, new_dict


def _classify_sub_window(
    win: bytes,
    allow_raw_fallback: bool,
) -> Literal["raw", "ones", "zeros", "neutral"]:
    if allow_raw_fallback and _is_likely_incompressible(win):
        return "raw"
    total_bits = len(win) * 8
    if total_bits == 0:
        return "neutral"
    ones = count_ones(win)
    if ones * 100 <= total_bits * 35:
        return "ones"
    if ones * 100 >= total_bits * 65:
        return "zeros"
    return "neutral"


def _next_adaptive_chunk_end(
    data: bytes,
    offset: int,
    max_chunk_size: int,
    allow_raw_fallback: bool,
    anchor: AnchorMode,
) -> int:
    limit = min(offset + max_chunk_size, len(data))
    adaptive = (
        allow_raw_fallback or anchor == "auto"
    ) and max_chunk_size >= _MIN_ADAPTIVE_CHUNK_SIZE
    if not adaptive or limit - offset <= _SUB_WINDOW_SIZE:
        return limit

    first_cls = _classify_sub_window(
        data[offset : offset + _SUB_WINDOW_SIZE], allow_raw_fallback
    )
    first_is_raw = first_cls == "raw"
    active_bias: Literal["ones", "zeros"] | None = (
        first_cls if first_cls in ("ones", "zeros") else None
    )
    for pos in range(offset + _SUB_WINDOW_SIZE, limit, _SUB_WINDOW_SIZE):
        win_end = min(pos + _SUB_WINDOW_SIZE, limit)
        if win_end - pos < 256:
            continue
        cls = _classify_sub_window(data[pos:win_end], allow_raw_fallback)
        if (cls == "raw") != first_is_raw:
            return pos
        if anchor == "auto" and cls in ("ones", "zeros"):
            if active_bias is None:
                active_bias = cls
            elif cls != active_bias:
                return pos
    return limit


def _read_adaptive_chunk_from_stream(
    in_f: BinaryIO,
    carry: bytes,
    max_chunk_size: int,
    allow_raw_fallback: bool,
    anchor: AnchorMode,
) -> tuple[bytes, bytes]:
    adaptive = (
        allow_raw_fallback or anchor == "auto"
    ) and max_chunk_size >= _MIN_ADAPTIVE_CHUNK_SIZE
    if not adaptive:
        return in_f.read(max_chunk_size), b""

    buf = bytearray()
    has_first = False
    first_is_raw = False
    active_bias: Literal["ones", "zeros"] | None = None

    def consume_window(win: bytes) -> bool:
        nonlocal has_first, first_is_raw, active_bias
        cls = _classify_sub_window(win, allow_raw_fallback)
        if not has_first:
            has_first = True
            first_is_raw = cls == "raw"
            if cls in ("ones", "zeros"):
                active_bias = cls
            buf.extend(win)
            return False
        if len(win) >= 256:
            if (cls == "raw") != first_is_raw:
                return True
            if anchor == "auto" and cls in ("ones", "zeros"):
                if active_bias is None:
                    active_bias = cls
                elif cls != active_bias:
                    return True
        buf.extend(win)
        return False

    if carry:
        if consume_window(carry):
            return b"", carry

    while len(buf) < max_chunk_size:
        to_read = min(_SUB_WINDOW_SIZE, max_chunk_size - len(buf))
        win = in_f.read(to_read)
        if not win:
            break
        if consume_window(win):
            return bytes(buf), win

    return bytes(buf), b""


def _parse_single_block_payload(
    payload: bytes,
    prev_dict: _DictState | None = None,
) -> tuple[
    BitOrder,
    int,
    Literal["nnc", "raw"],
    bool,
    bool,
    bool,
    Literal["fixed", "huffman", "raw"],
    int,
    TokenizationResult | None,
    int,
    bytes | None,
    _DictState | None,
]:
    """Parse and validate a single non-chunked NNC1 block."""
    if len(payload) < 5:
        raise NNCFormatError("Payload too short to be a valid NNC1 container.")
    if payload[:4] != MAGIC:
        raise NNCFormatError(f"Invalid magic header {payload[:4]!r}; expected {MAGIC!r}.")

    flags = payload[4]
    if flags & FLAG_RESERVED_MASK:
        raise NNCFormatError(f"Unsupported reserved flag bits in flags=0x{flags:02x}.")
    if flags & FLAG_CHUNKED:
        raise NNCFormatError("Nested chunked container is not allowed inside a chunk.")
    bit_order: BitOrder = "lsb" if (flags & FLAG_LSB) else "msb"

    if flags & FLAG_RAW:
        if flags & (FLAG_HUFFMAN | FLAG_ZERO_RLE | FLAG_REUSE_DICT | FLAG_ZERO_ANCHOR):
            raise NNCFormatError(
                f"Invalid raw container flags=0x{flags:02x}: compression flags cannot be set with raw fallback."
            )
        raw_bytes = payload[5:]
        return (
            bit_order,
            flags,
            "raw",
            False,
            False,
            False,
            "raw",
            count_ones(raw_bytes),
            None,
            8,
            raw_bytes,
            prev_dict,
        )

    zero_rle = bool(flags & FLAG_ZERO_RLE)
    use_huffman = bool(flags & FLAG_HUFFMAN)
    reused_dict = bool(flags & FLAG_REUSE_DICT)
    zero_anchor = bool(flags & FLAG_ZERO_ANCHOR)
    entropy_mode: Literal["fixed", "huffman"] = "huffman" if use_huffman else "fixed"

    buf = memoryview(payload)
    offset = 5
    ones_count, offset = _decode_varint(buf, offset)

    if reused_dict:
        if prev_dict is None:
            raise NNCFormatError("FLAG_REUSE_DICT set without a preceding chunk dictionary.")
        base_intervals = prev_dict.base_intervals
        pair_dictionary = prev_dict.pair_dictionary
        next_dict: _DictState | None = prev_dict
    else:
        u_size, offset = _decode_varint(buf, offset)
        if u_size < 1:
            raise NNCFormatError("NNC1 container must contain at least 1 base interval.")

        base_intervals = []
        for _ in range(u_size):
            val, offset = _decode_varint(buf, offset)
            base_intervals.append(val)

        d_size, offset = _decode_varint(buf, offset)
        pair_dictionary = []
        for idx in range(d_size):
            left, offset = _decode_varint(buf, offset)
            right, offset = _decode_varint(buf, offset)
            limit = u_size + idx
            if left >= limit or right >= limit:
                raise NNCFormatError(
                    f"Dictionary entry {idx} ({left}, {right}) out of acyclic range < {limit}."
                )
            pair_dictionary.append((left, right))
        next_dict = _DictState(
            zero_rle=zero_rle,
            zero_anchor=zero_anchor,
            base_intervals=base_intervals,
            pair_dictionary=pair_dictionary,
        )

    token_len, offset = _decode_varint(buf, offset)
    vocab_size = len(base_intervals) + len(pair_dictionary)
    bit_width = max(1, (vocab_size - 1).bit_length())

    if use_huffman:
        try:
            token_stream, offset = decode_huffman(buf, offset, token_len, vocab_size)
        except EntropyDecodeError as exc:
            raise NNCFormatError(str(exc)) from exc
    else:
        token_stream, offset = _unpack_tokens(buf, offset, token_len, bit_width, vocab_size)

    if offset != len(buf):
        raise NNCFormatError(
            f"Unexpected trailing bytes in NNC1 payload: {len(buf) - offset} bytes left."
        )

    tok = TokenizationResult(
        base_intervals=base_intervals,
        pair_dictionary=pair_dictionary,
        token_stream=token_stream,
    )
    return (
        bit_order,
        flags,
        "nnc",
        zero_rle,
        zero_anchor,
        reused_dict,
        entropy_mode,
        ones_count,
        tok,
        bit_width,
        None,
        next_dict,
    )


def _decompress_single_block(
    payload: bytes,
    prev_dict: _DictState | None = None,
) -> tuple[bytes, _DictState | None]:
    """Decompress a single non-chunked NNC1 block."""
    (
        bit_order,
        _,
        mode,
        zero_rle,
        zero_anchor,
        _,
        _,
        ones_count,
        tok,
        _,
        raw_bytes,
        next_dict,
    ) = _parse_single_block_payload(payload, prev_dict)

    if mode == "raw":
        assert raw_bytes is not None
        return raw_bytes, next_dict

    assert tok is not None
    try:
        seq = expand_tokens(
            tok.token_stream,
            tok.pair_dictionary,
            tok.base_intervals,
        )
        intervals = decode_zero_rle(seq) if zero_rle else seq
        out = reconstruct_bytes(ones_count, intervals, bit_order=bit_order)
        if zero_anchor:
            out = _invert_bytes(out)
        return out, next_dict
    except ValueError as exc:
        raise NNCFormatError(str(exc)) from exc


def _aggregate_chunk_metrics(
    chunk_metrics: Sequence[CompressionMetrics],
    *,
    input_bytes: int,
    compressed_bytes: int,
    bit_order: BitOrder,
    chunk_size: int,
    overhead_serialize_seconds: float,
) -> CompressionMetrics:
    """Aggregate metrics across multiple chunks."""
    entropy_modes = {m.entropy_coding for m in chunk_metrics}
    entropy: EntropyMode = (
        next(iter(entropy_modes)) if len(entropy_modes) == 1 else "mixed"
    )
    anchor_modes = {m.anchor for m in chunk_metrics}
    anchor_summary: AnchorSummary = (
        next(iter(anchor_modes)) if len(anchor_modes) == 1 else "mixed"  # type: ignore[assignment]
    )
    return CompressionMetrics(
        input_bytes=input_bytes,
        compressed_bytes=compressed_bytes,
        ratio=(compressed_bytes / input_bytes) if input_bytes else 0.0,
        bit_order=bit_order,
        mode="chunked",
        zero_rle=any(m.zero_rle for m in chunk_metrics),
        entropy_coding=entropy,
        ones_count=sum(m.ones_count for m in chunk_metrics),
        interval_count=sum(m.interval_count for m in chunk_metrics),
        unique_intervals=sum(m.unique_intervals for m in chunk_metrics),
        dictionary_size=sum(m.dictionary_size for m in chunk_metrics),
        token_stream_length=sum(m.token_stream_length for m in chunk_metrics),
        bit_width=max((m.bit_width for m in chunk_metrics), default=1),
        extract_seconds=sum(m.extract_seconds for m in chunk_metrics),
        tokenize_seconds=sum(m.tokenize_seconds for m in chunk_metrics),
        serialize_seconds=sum(m.serialize_seconds for m in chunk_metrics)
        + overhead_serialize_seconds,
        chunk_count=len(chunk_metrics),
        chunk_size=chunk_size,
        anchor=anchor_summary,
    )


def compress_bytes_with_stats(
    data: bytes,
    *,
    bit_order: BitOrder = "msb",
    anchor: AnchorMode = "auto",
    min_pair_count: int = 3,
    max_merges: int | None = None,
    zero_rle: bool | None = None,
    use_huffman: bool | None = None,
    allow_raw_fallback: bool = True,
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
) -> tuple[bytes, CompressionMetrics]:
    """Compress raw bytes through all 4 NNC stages, chunking when needed."""
    order = validate_bit_order(bit_order)
    anchor_mode = validate_anchor_mode(anchor)
    eff_chunk_size = _validate_chunk_size(chunk_size)

    if eff_chunk_size is None:
        payload, metrics, _ = _compress_block_with_optional_dict(
            data,
            bit_order=order,
            anchor=anchor_mode,
            min_pair_count=min_pair_count,
            max_merges=max_merges,
            zero_rle=zero_rle,
            use_huffman=use_huffman,
            allow_raw_fallback=allow_raw_fallback,
            prev_dict=None,
        )
        return payload, metrics

    first_end = _next_adaptive_chunk_end(
        data, 0, eff_chunk_size, allow_raw_fallback, anchor_mode
    )
    if first_end == len(data):
        payload, metrics, _ = _compress_block_with_optional_dict(
            data,
            bit_order=order,
            anchor=anchor_mode,
            min_pair_count=min_pair_count,
            max_merges=max_merges,
            zero_rle=zero_rle,
            use_huffman=use_huffman,
            allow_raw_fallback=allow_raw_fallback,
            prev_dict=None,
        )
        return payload, metrics

    t_ov_start = time.perf_counter()
    outer_flags = FLAG_CHUNKED | (FLAG_LSB if order == "lsb" else 0)
    out = bytearray(MAGIC)
    out.append(outer_flags)
    t_ov = time.perf_counter() - t_ov_start

    prev_dict: _DictState | None = None
    chunk_metrics: list[CompressionMetrics] = []
    offset = 0
    while offset < len(data):
        end = _next_adaptive_chunk_end(
            data, offset, eff_chunk_size, allow_raw_fallback, anchor_mode
        )
        chunk_payload, cm, prev_dict = _compress_block_with_optional_dict(
            data[offset:end],
            bit_order=order,
            anchor=anchor_mode,
            min_pair_count=min_pair_count,
            max_merges=max_merges,
            zero_rle=zero_rle,
            use_huffman=use_huffman,
            allow_raw_fallback=allow_raw_fallback,
            prev_dict=prev_dict,
        )
        t_frame0 = time.perf_counter()
        _encode_varint(len(chunk_payload), out)
        out.extend(chunk_payload)
        t_ov += time.perf_counter() - t_frame0
        chunk_metrics.append(cm)
        offset = end

    t_end0 = time.perf_counter()
    out.append(0x00)
    t_ov += time.perf_counter() - t_end0

    payload = bytes(out)
    metrics = _aggregate_chunk_metrics(
        chunk_metrics,
        input_bytes=len(data),
        compressed_bytes=len(payload),
        bit_order=order,
        chunk_size=eff_chunk_size,
        overhead_serialize_seconds=t_ov,
    )
    return payload, metrics


def compress_bytes(
    data: bytes,
    *,
    bit_order: BitOrder = "msb",
    anchor: AnchorMode = "auto",
    min_pair_count: int = 3,
    max_merges: int | None = None,
    zero_rle: bool | None = None,
    use_huffman: bool | None = None,
    allow_raw_fallback: bool = True,
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
) -> bytes:
    """Compress raw bytes into an NNC1 container."""
    payload, _ = compress_bytes_with_stats(
        data,
        bit_order=bit_order,
        anchor=anchor,
        min_pair_count=min_pair_count,
        max_merges=max_merges,
        zero_rle=zero_rle,
        use_huffman=use_huffman,
        allow_raw_fallback=allow_raw_fallback,
        chunk_size=chunk_size,
    )
    return payload


def compress_file(
    input_path: Path,
    output_path: Path,
    *,
    bit_order: BitOrder = "msb",
    anchor: AnchorMode = "auto",
    min_pair_count: int = 3,
    max_merges: int | None = None,
    zero_rle: bool | None = None,
    use_huffman: bool | None = None,
    allow_raw_fallback: bool = True,
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
) -> CompressionMetrics:
    """Stream-compress `input_path` to `output_path` in bounded `O(chunk_size)` memory."""
    order = validate_bit_order(bit_order)
    anchor_mode = validate_anchor_mode(anchor)
    eff_chunk_size = _validate_chunk_size(chunk_size)

    if eff_chunk_size is None:
        data = input_path.read_bytes()
        payload, metrics, _ = _compress_block_with_optional_dict(
            data,
            bit_order=order,
            anchor=anchor_mode,
            min_pair_count=min_pair_count,
            max_merges=max_merges,
            zero_rle=zero_rle,
            use_huffman=use_huffman,
            allow_raw_fallback=allow_raw_fallback,
            prev_dict=None,
        )
        output_path.write_bytes(payload)
        return metrics

    with input_path.open("rb") as in_f:
        first_chunk, carry = _read_adaptive_chunk_from_stream(
            in_f, b"", eff_chunk_size, allow_raw_fallback, anchor_mode
        )
        second_chunk, carry = (
            _read_adaptive_chunk_from_stream(
                in_f, carry, eff_chunk_size, allow_raw_fallback, anchor_mode
            )
            if (carry or first_chunk)
            else (b"", b"")
        )

        if not second_chunk:
            payload, metrics, _ = _compress_block_with_optional_dict(
                first_chunk,
                bit_order=order,
                anchor=anchor_mode,
                min_pair_count=min_pair_count,
                max_merges=max_merges,
                zero_rle=zero_rle,
                use_huffman=use_huffman,
                allow_raw_fallback=allow_raw_fallback,
                prev_dict=None,
            )
            output_path.write_bytes(payload)
            return metrics

        chunk_metrics: list[CompressionMetrics] = []
        total_input = 0
        total_compressed = 0
        t_ov = 0.0
        prev_dict: _DictState | None = None

        with output_path.open("wb") as out_f:
            t0 = time.perf_counter()
            outer_flags = FLAG_CHUNKED | (FLAG_LSB if order == "lsb" else 0)
            header = MAGIC + bytes([outer_flags])
            out_f.write(header)
            total_compressed += len(header)
            t_ov += time.perf_counter() - t0

            pending: bytes = first_chunk
            next_chunk: bytes = second_chunk
            while pending:
                total_input += len(pending)
                chunk_payload, cm, prev_dict = _compress_block_with_optional_dict(
                    pending,
                    bit_order=order,
                    anchor=anchor_mode,
                    min_pair_count=min_pair_count,
                    max_merges=max_merges,
                    zero_rle=zero_rle,
                    use_huffman=use_huffman,
                    allow_raw_fallback=allow_raw_fallback,
                    prev_dict=prev_dict,
                )
                tf = time.perf_counter()
                len_bytes = _encode_varint_bytes(len(chunk_payload))
                out_f.write(len_bytes)
                out_f.write(chunk_payload)
                total_compressed += len(len_bytes) + len(chunk_payload)
                t_ov += time.perf_counter() - tf
                chunk_metrics.append(cm)

                pending = next_chunk
                if pending:
                    next_chunk, carry = _read_adaptive_chunk_from_stream(
                        in_f, carry, eff_chunk_size, allow_raw_fallback, anchor_mode
                    )
                else:
                    next_chunk = b""

            te = time.perf_counter()
            out_f.write(b"\x00")
            total_compressed += 1
            t_ov += time.perf_counter() - te

    return _aggregate_chunk_metrics(
        chunk_metrics,
        input_bytes=total_input,
        compressed_bytes=total_compressed,
        bit_order=order,
        chunk_size=eff_chunk_size,
        overhead_serialize_seconds=t_ov,
    )


def _validate_outer_chunked_header(magic: bytes, flags: int) -> BitOrder:
    if magic != MAGIC:
        raise NNCFormatError(f"Invalid magic header {magic!r}; expected {MAGIC!r}.")
    if flags & FLAG_RESERVED_MASK:
        raise NNCFormatError(f"Unsupported reserved flag bits in flags=0x{flags:02x}.")
    if flags & (
        FLAG_RAW | FLAG_HUFFMAN | FLAG_ZERO_RLE | FLAG_REUSE_DICT | FLAG_ZERO_ANCHOR
    ):
        raise NNCFormatError(
            f"Invalid chunked container flags=0x{flags:02x}: block flags cannot be set on outer chunked header."
        )
    return "lsb" if (flags & FLAG_LSB) else "msb"


def _iter_chunk_payloads(payload: bytes) -> list[bytes]:
    """Parse chunk payloads from an in-memory chunked NNC1 container."""
    if len(payload) < 6:
        raise NNCFormatError("Truncated chunked NNC1 container.")
    _validate_outer_chunked_header(payload[:4], payload[4])

    buf = memoryview(payload)
    offset = 5
    chunks: list[bytes] = []
    while True:
        chunk_len, offset = _decode_varint(buf, offset)
        if chunk_len == 0:
            break
        if chunk_len < 5 or offset + chunk_len > len(buf):
            raise NNCFormatError(
                f"Invalid or truncated chunk length {chunk_len} at offset {offset}."
            )
        chunks.append(payload[offset : offset + chunk_len])
        offset += chunk_len

    if not chunks:
        raise NNCFormatError("Chunked NNC1 container contains zero chunks.")
    if offset != len(buf):
        raise NNCFormatError(
            f"Unexpected trailing bytes after chunk terminator: {len(buf) - offset}."
        )
    return chunks


def decompress_bytes(payload: bytes) -> bytes:
    """Decompress a single-block or chunked NNC1 container back to the original bytes."""
    if len(payload) < 5:
        raise NNCFormatError("Payload too short to be a valid NNC1 container.")
    if payload[:4] != MAGIC:
        raise NNCFormatError(f"Invalid magic header {payload[:4]!r}; expected {MAGIC!r}.")

    flags = payload[4]
    if not (flags & FLAG_CHUNKED):
        out, _ = _decompress_single_block(payload, None)
        return out

    chunks = _iter_chunk_payloads(payload)
    out_buf = bytearray()
    prev_dict: _DictState | None = None
    for chunk_payload in chunks:
        part, prev_dict = _decompress_single_block(chunk_payload, prev_dict)
        out_buf.extend(part)
    return bytes(out_buf)


def decompress_file(input_path: Path, output_path: Path) -> int:
    """Stream-decompress `input_path` to `output_path` in bounded `O(chunk_size)` memory."""
    with input_path.open("rb") as in_f:
        header = in_f.read(5)
        if len(header) < 5:
            raise NNCFormatError("Payload too short to be a valid NNC1 container.")
        magic, flags = header[:4], header[4]
        if magic != MAGIC:
            raise NNCFormatError(f"Invalid magic header {magic!r}; expected {MAGIC!r}.")

        if not (flags & FLAG_CHUNKED):
            rest = in_f.read()
            restored, _ = _decompress_single_block(header + rest, None)
            output_path.write_bytes(restored)
            return len(restored)

        _validate_outer_chunked_header(magic, flags)
        total_written = 0
        saw_chunk = False
        prev_dict: _DictState | None = None

        with output_path.open("wb") as out_f:
            while True:
                chunk_len = _read_varint_from_stream(in_f)
                if chunk_len == 0:
                    break
                if chunk_len < 5:
                    raise NNCFormatError(
                        f"Invalid chunk length {chunk_len}; minimum block size is 5 bytes."
                    )
                chunk_payload = _read_exact(in_f, chunk_len)
                restored_chunk, prev_dict = _decompress_single_block(
                    chunk_payload, prev_dict
                )
                out_f.write(restored_chunk)
                total_written += len(restored_chunk)
                saw_chunk = True

        if not saw_chunk:
            raise NNCFormatError("Chunked NNC1 container contains zero chunks.")
        if in_f.read(1):
            raise NNCFormatError("Unexpected trailing bytes after chunk terminator.")
        return total_written


def _inspect_single_block(
    payload: bytes,
    *,
    prev_dict: _DictState | None = None,
    include_intervals: bool,
) -> tuple[InspectReport, _DictState | None]:
    """Inspect a single non-chunked NNC1 block."""
    (
        bit_order,
        flags,
        mode,
        zero_rle,
        zero_anchor,
        reused_dict,
        entropy_mode,
        ones_count,
        tok,
        bit_width,
        raw_bytes,
        next_dict,
    ) = _parse_single_block_payload(payload, prev_dict)

    compressed_bytes = len(payload)
    if mode == "raw":
        assert raw_bytes is not None
        reconstructed_bytes = len(raw_bytes)
        ratio = (compressed_bytes / reconstructed_bytes) if reconstructed_bytes else 0.0
        intervals = (
            extract_ones_and_intervals(raw_bytes, bit_order=bit_order)[1]
            if include_intervals
            else None
        )
        return (
            InspectReport(
                bit_order=bit_order,
                flags=flags,
                mode="raw",
                zero_rle=False,
                entropy_coding="raw",
                ones_count=ones_count,
                unique_intervals=0,
                dictionary_size=0,
                token_stream_length=0,
                bit_width=8,
                compressed_bytes=compressed_bytes,
                reconstructed_bytes=reconstructed_bytes,
                ratio=ratio,
                base_intervals=[],
                pair_dictionary=[],
                intervals=intervals,
                chunk_count=1,
                chunks=None,
                reused_dict=False,
                anchor="raw",
            ),
            next_dict,
        )

    assert tok is not None
    try:
        seq = expand_tokens(
            tok.token_stream,
            tok.pair_dictionary,
            tok.base_intervals,
        )
        intervals = decode_zero_rle(seq) if zero_rle else seq
    except ValueError as exc:
        raise NNCFormatError(str(exc)) from exc

    if len(intervals) != ones_count + 1:
        raise NNCFormatError(
            f"Decoded {len(intervals)} intervals, expected {ones_count + 1}."
        )
    total_bits = ones_count + sum(intervals)
    if total_bits % 8 != 0:
        raise NNCFormatError(
            f"Decoded total bit length {total_bits} is not byte-aligned."
        )

    reconstructed_bytes = total_bits // 8
    ratio = (compressed_bytes / reconstructed_bytes) if reconstructed_bytes else 0.0
    orig_ones = (total_bits - ones_count) if zero_anchor else ones_count
    anchor_tag: AnchorValue = "zeros" if zero_anchor else "ones"

    out_intervals: list[int] | None = None
    if include_intervals:
        if zero_anchor:
            reconstructed = _invert_bytes(
                reconstruct_bytes(ones_count, intervals, bit_order=bit_order)
            )
            _, out_intervals = extract_ones_and_intervals(
                reconstructed, bit_order=bit_order
            )
        else:
            out_intervals = intervals

    return (
        InspectReport(
            bit_order=bit_order,
            flags=flags,
            mode="nnc",
            zero_rle=zero_rle,
            entropy_coding=entropy_mode,
            ones_count=orig_ones,
            unique_intervals=0 if reused_dict else len(tok.base_intervals),
            dictionary_size=0 if reused_dict else len(tok.pair_dictionary),
            token_stream_length=len(tok.token_stream),
            bit_width=bit_width,
            compressed_bytes=compressed_bytes,
            reconstructed_bytes=reconstructed_bytes,
            ratio=ratio,
            base_intervals=[] if reused_dict else tok.base_intervals,
            pair_dictionary=[] if reused_dict else tok.pair_dictionary,
            intervals=out_intervals,
            chunk_count=1,
            chunks=None,
            reused_dict=reused_dict,
            anchor=anchor_tag,
        ),
        next_dict,
    )


def inspect_nnc(
    payload: bytes,
    *,
    include_intervals: bool = False,
) -> InspectReport:
    """Parse and validate a single-block or chunked NNC1 payload."""
    if len(payload) < 5:
        raise NNCFormatError("Payload too short to be a valid NNC1 container.")
    if payload[:4] != MAGIC:
        raise NNCFormatError(f"Invalid magic header {payload[:4]!r}; expected {MAGIC!r}.")

    flags = payload[4]
    if not (flags & FLAG_CHUNKED):
        rep, _ = _inspect_single_block(payload, include_intervals=include_intervals)
        return rep

    bit_order = _validate_outer_chunked_header(payload[:4], flags)
    chunk_payloads = _iter_chunk_payloads(payload)

    summaries: list[ChunkSummary] = []
    all_intervals: list[int] | None = [] if include_intervals else None
    total_ones = 0
    total_reconstructed = 0
    total_unique = 0
    total_dict = 0
    total_tokens = 0
    max_bit_width = 1
    any_zero_rle = False
    any_reused = False
    entropy_modes: set[str] = set()
    anchor_modes: set[str] = set()
    prev_dict: _DictState | None = None

    for idx, chunk_payload in enumerate(chunk_payloads):
        sub, prev_dict = _inspect_single_block(
            chunk_payload, prev_dict=prev_dict, include_intervals=include_intervals
        )
        assert sub.mode in ("nnc", "raw")
        assert sub.entropy_coding in ("fixed", "huffman", "raw")
        assert sub.anchor in ("ones", "zeros", "raw")
        summaries.append(
            ChunkSummary(
                index=idx,
                mode=sub.mode,
                bit_order=sub.bit_order,
                zero_rle=sub.zero_rle,
                entropy_coding=sub.entropy_coding,
                ones_count=sub.ones_count,
                compressed_bytes=sub.compressed_bytes,
                reconstructed_bytes=sub.reconstructed_bytes,
                unique_intervals=sub.unique_intervals,
                dictionary_size=sub.dictionary_size,
                token_stream_length=sub.token_stream_length,
                bit_width=sub.bit_width,
                reused_dict=sub.reused_dict,
                anchor=sub.anchor,
            )
        )
        total_ones += sub.ones_count
        total_reconstructed += sub.reconstructed_bytes
        total_unique += sub.unique_intervals
        total_dict += sub.dictionary_size
        total_tokens += sub.token_stream_length
        max_bit_width = max(max_bit_width, sub.bit_width)
        any_zero_rle = any_zero_rle or sub.zero_rle
        any_reused = any_reused or sub.reused_dict
        entropy_modes.add(sub.entropy_coding)
        anchor_modes.add(sub.anchor)

        if all_intervals is not None and sub.intervals is not None:
            if not all_intervals:
                all_intervals.extend(sub.intervals)
            else:
                all_intervals[-1] += sub.intervals[0]
                all_intervals.extend(sub.intervals[1:])

    entropy_summary: EntropyMode = (
        next(iter(entropy_modes)) if len(entropy_modes) == 1 else "mixed"  # type: ignore[assignment]
    )
    anchor_summary: AnchorSummary = (
        next(iter(anchor_modes)) if len(anchor_modes) == 1 else "mixed"  # type: ignore[assignment]
    )
    compressed_bytes = len(payload)
    ratio = (compressed_bytes / total_reconstructed) if total_reconstructed else 0.0

    return InspectReport(
        bit_order=bit_order,
        flags=flags,
        mode="chunked",
        zero_rle=any_zero_rle,
        entropy_coding=entropy_summary,
        ones_count=total_ones,
        unique_intervals=total_unique,
        dictionary_size=total_dict,
        token_stream_length=total_tokens,
        bit_width=max_bit_width,
        compressed_bytes=compressed_bytes,
        reconstructed_bytes=total_reconstructed,
        ratio=ratio,
        base_intervals=[],
        pair_dictionary=[],
        intervals=all_intervals,
        chunk_count=len(summaries),
        chunks=summaries,
        reused_dict=any_reused,
        anchor=anchor_summary,
    )

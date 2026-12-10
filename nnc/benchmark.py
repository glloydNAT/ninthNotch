"""Benchmarking harness for Ninth Notch Compression (NNC)."""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from typing import Sequence

from .bitstream import BitOrder, validate_bit_order
from .codec import (
    DEFAULT_CHUNK_SIZE,
    AnchorMode,
    compress_bytes_with_stats,
    decompress_bytes,
    validate_anchor_mode,
)


@dataclass(frozen=True)
class BenchmarkResult:
    """Per-run benchmark metrics including per-stage timings and round-trip check."""

    dataset: str
    bit_order: BitOrder
    anchor_mode: AnchorMode
    anchor: str
    mode: str
    zero_rle: bool
    entropy_coding: str
    chunk_count: int
    chunk_size: int | None
    min_pair_count: int
    max_merges: int | None
    input_bytes: int
    compressed_bytes: int
    ratio: float
    savings_pct: float
    ones_count: int
    unique_intervals: int
    dictionary_size: int
    token_stream_length: int
    bit_width: int
    extract_ms: float
    tokenize_ms: float
    serialize_ms: float
    decompress_ms: float
    roundtrip_ok: bool

    def to_dict(self) -> dict[str, object]:
        """Return JSON-serializable dictionary representation."""
        return asdict(self)


def generate_synthetic_datasets() -> dict[str, bytes]:
    """Generate deterministic synthetic datasets spanning sparse, dense, structured, and random inputs."""
    repetitive_phrase = (
        b"Ninth Notch Compression encodes binary streams via zero-intervals and pair tokens. "
    )
    repetitive_text = (repetitive_phrase * 50)[:4096]

    structured_record = bytearray()
    for i in range(256):
        structured_record.extend(b"\xAA\x55\x00\x01")
        structured_record.extend(i.to_bytes(2, "big"))
        structured_record.extend(b"\x00\x00\x00\x00\x10\x20\x00\x00\xFF\x00")

    sparse_pattern = (b"\x00" * 31 + b"\x01") * 128
    sparse_zeros_pattern = (b"\xff" * 31 + b"\xfe") * 128

    rng = random.Random(42)
    pseudo_random = rng.randbytes(2048)

    return {
        "all_zeros": b"\x00" * 4096,
        "all_ones": b"\xff" * 4096,
        "sparse_ones": sparse_pattern,
        "sparse_zeros": sparse_zeros_pattern,
        "repetitive_text": repetitive_text,
        "structured_binary": bytes(structured_record),
        "pseudo_random": pseudo_random,
    }


def benchmark_dataset(
    name: str,
    data: bytes,
    *,
    bit_order: BitOrder = "msb",
    anchor: AnchorMode = "auto",
    min_pair_count: int = 3,
    max_merges: int | None = None,
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
) -> BenchmarkResult:
    """Compress and decompress `data`, recording ratios, counts, and stage timings."""
    order = validate_bit_order(bit_order)
    anchor_mode = validate_anchor_mode(anchor)
    payload, metrics = compress_bytes_with_stats(
        data,
        bit_order=order,
        anchor=anchor_mode,
        min_pair_count=min_pair_count,
        max_merges=max_merges,
        chunk_size=chunk_size,
    )

    t0 = time.perf_counter()
    restored = decompress_bytes(payload)
    t1 = time.perf_counter()

    savings_pct = (1.0 - metrics.ratio) * 100.0 if metrics.input_bytes else 0.0

    return BenchmarkResult(
        dataset=name,
        bit_order=order,
        anchor_mode=anchor_mode,
        anchor=metrics.anchor,
        mode=metrics.mode,
        zero_rle=metrics.zero_rle,
        entropy_coding=metrics.entropy_coding,
        chunk_count=metrics.chunk_count,
        chunk_size=metrics.chunk_size,
        min_pair_count=min_pair_count,
        max_merges=max_merges,
        input_bytes=metrics.input_bytes,
        compressed_bytes=metrics.compressed_bytes,
        ratio=metrics.ratio,
        savings_pct=savings_pct,
        ones_count=metrics.ones_count,
        unique_intervals=metrics.unique_intervals,
        dictionary_size=metrics.dictionary_size,
        token_stream_length=metrics.token_stream_length,
        bit_width=metrics.bit_width,
        extract_ms=metrics.extract_seconds * 1000.0,
        tokenize_ms=metrics.tokenize_seconds * 1000.0,
        serialize_ms=metrics.serialize_seconds * 1000.0,
        decompress_ms=(t1 - t0) * 1000.0,
        roundtrip_ok=(restored == data),
    )


def run_benchmarks(
    datasets: Sequence[tuple[str, bytes]],
    *,
    bit_orders: Sequence[BitOrder] = ("msb",),
    anchors: Sequence[AnchorMode] = ("auto",),
    min_pair_counts: Sequence[int] = (3,),
    max_merges: int | None = None,
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
) -> list[BenchmarkResult]:
    """Run benchmarks across every `(dataset, bit_order, anchor, min_pair_count)` combination."""
    results: list[BenchmarkResult] = []
    for name, data in datasets:
        for order in bit_orders:
            for anchor_mode in anchors:
                for min_cnt in min_pair_counts:
                    results.append(
                        benchmark_dataset(
                            name,
                            data,
                            bit_order=order,
                            anchor=anchor_mode,
                            min_pair_count=min_cnt,
                            max_merges=max_merges,
                            chunk_size=chunk_size,
                        )
                    )
    return results


def format_benchmark_table(results: Sequence[BenchmarkResult]) -> str:
    """Format benchmark results as an aligned ASCII table."""
    headers = (
        "Dataset",
        "Order",
        "Anchor",
        "Mode",
        "Chunks",
        "MinCnt",
        "InBytes",
        "OutBytes",
        "Ratio",
        "Saved",
        "1s",
        "U/D/L(W)",
        "Ext(ms)",
        "Tok(ms)",
        "Ser(ms)",
        "Dec(ms)",
        "OK",
    )
    rows: list[tuple[str, ...]] = [headers]
    for r in results:
        mode_tag = (
            "raw"
            if r.mode == "raw"
            else ("chunked:" + r.entropy_coding)
            if r.mode == "chunked"
            else ("rle+" if r.zero_rle else "") + r.entropy_coding
        )
        anchor_tag = (
            f"auto:{r.anchor}"
            if r.anchor_mode == "auto"
            else (r.anchor if r.anchor == r.anchor_mode else f"{r.anchor_mode}:{r.anchor}")
        )
        rows.append(
            (
                r.dataset,
                r.bit_order,
                anchor_tag,
                mode_tag,
                str(r.chunk_count),
                str(r.min_pair_count),
                str(r.input_bytes),
                str(r.compressed_bytes),
                f"{r.ratio:.3f}",
                f"{r.savings_pct:+.1f}%",
                str(r.ones_count),
                f"{r.unique_intervals}/{r.dictionary_size}/{r.token_stream_length}({r.bit_width}b)",
                f"{r.extract_ms:.2f}",
                f"{r.tokenize_ms:.2f}",
                f"{r.serialize_ms:.2f}",
                f"{r.decompress_ms:.2f}",
                "yes" if r.roundtrip_ok else "NO",
            )
        )

    widths = [max(len(row[col]) for row in rows) for col in range(len(headers))]
    left_aligned = {0, 1, 2, 3}

    lines: list[str] = []
    for row_idx, row in enumerate(rows):
        cells = [
            cell.ljust(widths[col]) if col in left_aligned else cell.rjust(widths[col])
            for col, cell in enumerate(row)
        ]
        lines.append("  ".join(cells))
        if row_idx == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)

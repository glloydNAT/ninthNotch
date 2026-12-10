"""Command-line interface for Ninth Notch Compression (NNC)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .benchmark import (
    format_benchmark_table,
    generate_synthetic_datasets,
    run_benchmarks,
)
from .bitstream import BitOrder, validate_bit_order
from .codec import (
    DEFAULT_CHUNK_SIZE,
    AnchorMode,
    NNCFormatError,
    compress_file,
    decompress_file,
    inspect_nnc,
    validate_anchor_mode,
)


def _default_compress_output(input_path: Path) -> Path:
    return Path(f"{input_path}.nnc")


def _default_decompress_output(input_path: Path) -> Path:
    if input_path.suffix == ".nnc":
        return input_path.with_suffix("")
    return Path(f"{input_path}.out")


def _parse_csv_ints(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("Expected at least one integer.")
    values: list[int] = []
    for part in parts:
        try:
            val = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid integer {part!r}.") from exc
        if val < 2:
            raise argparse.ArgumentTypeError(
                f"min-pair-count must be >= 2, got {val}."
            )
        values.append(val)
    return values


def _parse_csv_bit_orders(raw: str) -> list[BitOrder]:
    parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("Expected at least one bit order ('msb' or 'lsb').")
    orders: list[BitOrder] = []
    for part in parts:
        try:
            orders.append(validate_bit_order(part))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc
    return orders


def _parse_csv_anchors(raw: str) -> list[AnchorMode]:
    parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("Expected at least one anchor mode ('auto', 'ones', or 'zeros').")
    anchors: list[AnchorMode] = []
    for part in parts:
        try:
            anchors.append(validate_anchor_mode(part))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc
    return anchors


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="nnc",
        description="Ninth Notch Compression (NNC): bit-level zero-interval + pair-token compressor.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_comp = sub.add_parser("compress", help="Compress a file to .nnc format.")
    p_comp.add_argument("input", type=Path, help="Path to input file.")
    p_comp.add_argument("-o", "--output", type=Path, default=None, help="Output .nnc path.")
    p_comp.add_argument(
        "--bit-order",
        choices=("msb", "lsb"),
        default="msb",
        help="Bit order within each byte (default: msb).",
    )
    p_comp.add_argument(
        "--anchor",
        choices=("auto", "ones", "zeros"),
        default="auto",
        help="Interval anchor bit selection (default: auto).",
    )
    p_comp.add_argument(
        "--min-pair-count",
        type=int,
        default=3,
        help="Minimum non-overlapping pair frequency to tokenize (default: 3).",
    )
    p_comp.add_argument(
        "--max-merges",
        type=int,
        default=None,
        help="Optional cap on dictionary merge iterations.",
    )
    p_comp.add_argument(
        "--no-zero-rle",
        action="store_true",
        help="Disable zero-interval RLE pre-pass.",
    )
    p_comp.add_argument(
        "--no-huffman",
        action="store_true",
        help="Disable Canonical Huffman entropy coding.",
    )
    p_comp.add_argument(
        "--no-raw-fallback",
        action="store_true",
        help="Disable raw-block fallback on incompressible inputs.",
    )
    p_comp.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Chunk size in bytes for streaming blocks (0 disables chunking; default: {DEFAULT_CHUNK_SIZE}).",
    )
    p_comp.add_argument(
        "--stats",
        action="store_true",
        help="Print stage metrics and compression ratio.",
    )

    p_dec = sub.add_parser("decompress", help="Decompress a .nnc file.")
    p_dec.add_argument("input", type=Path, help="Path to .nnc file.")
    p_dec.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")

    p_insp = sub.add_parser("inspect", help="Inspect NNC1 metadata, dictionary, and intervals.")
    p_insp.add_argument("input", type=Path, help="Path to .nnc file.")
    p_insp.add_argument(
        "--dump-dict",
        action="store_true",
        help="Print base interval table and pair dictionary entries.",
    )
    p_insp.add_argument(
        "--dump-intervals",
        action="store_true",
        help="Print the reconstructed zero-interval sequence.",
    )
    p_insp.add_argument(
        "--dump-chunks",
        action="store_true",
        help="Print per-chunk breakdown for chunked NNC1 files.",
    )

    p_bench = sub.add_parser(
        "benchmark",
        help="Benchmark compression ratios, stage timings, and round-trip integrity.",
    )
    p_bench.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="Optional input files to benchmark (defaults to --synthetic when omitted).",
    )
    p_bench.add_argument(
        "--synthetic",
        action="store_true",
        help="Include built-in synthetic datasets.",
    )
    p_bench.add_argument(
        "--bit-orders",
        type=_parse_csv_bit_orders,
        default=["msb"],
        help="Comma-separated bit orders to sweep, e.g. msb,lsb (default: msb).",
    )
    p_bench.add_argument(
        "--anchors",
        type=_parse_csv_anchors,
        default=["auto"],
        help="Comma-separated anchor modes to sweep, e.g. auto,ones,zeros (default: auto).",
    )
    p_bench.add_argument(
        "--min-pair-counts",
        type=_parse_csv_ints,
        default=[3],
        help="Comma-separated min-pair-count values to sweep, e.g. 2,3,4 (default: 3).",
    )
    p_bench.add_argument(
        "--max-merges",
        type=int,
        default=None,
        help="Optional cap on dictionary merge iterations.",
    )
    p_bench.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Chunk size in bytes (0 disables chunking; default: {DEFAULT_CHUNK_SIZE}).",
    )
    p_bench.add_argument(
        "--json",
        action="store_true",
        help="Emit benchmark results as JSON.",
    )

    return parser


def _cmd_compress(args: argparse.Namespace) -> int:
    out_path = args.output or _default_compress_output(args.input)
    metrics = compress_file(
        args.input,
        out_path,
        bit_order=args.bit_order,
        anchor=args.anchor,
        min_pair_count=args.min_pair_count,
        max_merges=args.max_merges,
        zero_rle=False if args.no_zero_rle else None,
        use_huffman=False if args.no_huffman else None,
        allow_raw_fallback=not args.no_raw_fallback,
        chunk_size=args.chunk_size,
    )

    if args.stats:
        savings = (1.0 - metrics.ratio) * 100.0 if metrics.input_bytes else 0.0
        print(f"Input:           {args.input} ({metrics.input_bytes} bytes)")
        print(f"Output:          {out_path} ({metrics.compressed_bytes} bytes)")
        print(f"Ratio / Saved:   {metrics.ratio:.4f} ({savings:+.2f}%)")
        print(
            f"Mode / BitOrder: {metrics.mode} / {metrics.bit_order} "
            f"(anchor={metrics.anchor}, chunks={metrics.chunk_count}, "
            f"zero_rle={metrics.zero_rle}, entropy={metrics.entropy_coding})"
        )
        print(f"1s count:        {metrics.ones_count}")
        print(f"Intervals:       {metrics.interval_count} (unique={metrics.unique_intervals})")
        print(f"Dictionary:      {metrics.dictionary_size} pairs")
        print(
            f"Token stream:    {metrics.token_stream_length} symbols @ "
            f"{metrics.bit_width} bits/symbol"
        )
        print(
            "Timings (ms):    "
            f"extract={metrics.extract_seconds * 1000:.2f}, "
            f"tokenize={metrics.tokenize_seconds * 1000:.2f}, "
            f"serialize={metrics.serialize_seconds * 1000:.2f}"
        )
    return 0


def _cmd_decompress(args: argparse.Namespace) -> int:
    out_path = args.output or _default_decompress_output(args.input)
    decompress_file(args.input, out_path)
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    payload = args.input.read_bytes()
    report = inspect_nnc(payload, include_intervals=args.dump_intervals)
    savings = (1.0 - report.ratio) * 100.0 if report.reconstructed_bytes else 0.0

    print(f"File:                {args.input}")
    print(f"Bit order:           {report.bit_order} (flags=0x{report.flags:02x})")
    print(
        f"Mode / Entropy:      {report.mode} / {report.entropy_coding} "
        f"(anchor={report.anchor}, chunks={report.chunk_count}, zero_rle={report.zero_rle})"
    )
    print(f"Compressed size:     {report.compressed_bytes} bytes")
    print(f"Reconstructed size:  {report.reconstructed_bytes} bytes")
    print(f"Ratio / Saved:       {report.ratio:.4f} ({savings:+.2f}%)")
    print(f"1s count:            {report.ones_count}")
    print(f"Unique intervals U:  {report.unique_intervals}")
    print(f"Pair dictionary D:   {report.dictionary_size}")
    print(f"Token stream len L:  {report.token_stream_length} ({report.bit_width} bits/symbol)")
    preview = report.base_intervals[:16]
    suffix = "..." if len(report.base_intervals) > 16 else ""
    print(f"Top base intervals:  {preview}{suffix}")

    if args.dump_dict:
        print("\nBase interval table (id -> zero_count):")
        for idx, val in enumerate(report.base_intervals):
            print(f"  [{idx}] -> {val}")
        print("\nPair dictionary (token_id -> (left, right)):")
        base_offset = report.unique_intervals
        for idx, (left, right) in enumerate(report.pair_dictionary):
            print(f"  [{base_offset + idx}] -> ({left}, {right})")

    if args.dump_chunks and report.chunks is not None:
        print(f"\nChunks ({len(report.chunks)}):")
        for ch in report.chunks:
            print(
                f"  chunk[{ch.index}]: {ch.reconstructed_bytes}B -> {ch.compressed_bytes}B "
                f"mode={ch.mode} anchor={ch.anchor} rle={ch.zero_rle} reuse={ch.reused_dict} "
                f"entropy={ch.entropy_coding} 1s={ch.ones_count} "
                f"U/D/L={ch.unique_intervals}/{ch.dictionary_size}/{ch.token_stream_length}"
            )

    if args.dump_intervals and report.intervals is not None:
        print(f"\nReconstructed intervals ({len(report.intervals)}):")
        print(f"  {report.intervals}")

    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    datasets: list[tuple[str, bytes]] = []
    for path in args.inputs:
        datasets.append((str(path), path.read_bytes()))

    if args.synthetic or not args.inputs:
        for name, data in generate_synthetic_datasets().items():
            datasets.append((name, data))

    results = run_benchmarks(
        datasets,
        bit_orders=args.bit_orders,
        anchors=args.anchors,
        min_pair_counts=args.min_pair_counts,
        max_merges=args.max_merges,
        chunk_size=args.chunk_size,
    )

    if args.json:
        print(json.dumps([r.to_dict() for r in results], indent=2))
    else:
        print(format_benchmark_table(results))

    return 0 if all(r.roundtrip_ok for r in results) else 1


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "compress":
            return _cmd_compress(args)
        if args.command == "decompress":
            return _cmd_decompress(args)
        if args.command == "inspect":
            return _cmd_inspect(args)
        if args.command == "benchmark":
            return _cmd_benchmark(args)
    except (OSError, ValueError, NNCFormatError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    parser.print_help()
    return 2

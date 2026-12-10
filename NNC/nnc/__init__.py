"""Ninth Notch Compression (NNC) package."""

from .bitstream import (
    BitOrder,
    count_ones,
    decode_zero_rle,
    encode_zero_rle,
    extract_ones_and_intervals,
    reconstruct_bytes,
)
from .codec import (
    DEFAULT_CHUNK_SIZE,
    ChunkSummary,
    CompressionMetrics,
    InspectReport,
    NNCFormatError,
    compress_bytes,
    compress_bytes_with_stats,
    compress_file,
    decompress_bytes,
    decompress_file,
    inspect_nnc,
)

__all__ = [
    "BitOrder",
    "ChunkSummary",
    "CompressionMetrics",
    "DEFAULT_CHUNK_SIZE",
    "InspectReport",
    "NNCFormatError",
    "compress_bytes",
    "compress_bytes_with_stats",
    "compress_file",
    "count_ones",
    "decode_zero_rle",
    "decompress_bytes",
    "decompress_file",
    "encode_zero_rle",
    "extract_ones_and_intervals",
    "inspect_nnc",
    "reconstruct_bytes",
]

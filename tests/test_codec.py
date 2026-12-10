import random
import tempfile
import unittest
from pathlib import Path

from nnc.bitstream import extract_ones_and_intervals
from nnc.codec import (
    FLAG_CHUNKED,
    FLAG_RAW,
    FLAG_RESERVED_MASK,
    FLAG_REUSE_DICT,
    FLAG_ZERO_ANCHOR,
    MAGIC,
    NNCFormatError,
    choose_anchor,
    compress_bytes,
    compress_bytes_with_stats,
    compress_file,
    decompress_bytes,
    decompress_file,
    inspect_nnc,
)


class TestCodec(unittest.TestCase):
    def test_roundtrip_edge_cases_msb_and_lsb(self) -> None:
        samples = [
            b"",
            b"\x00",
            b"\xff",
            b"\x00" * 512,
            b"\xff" * 512,
            b"\x01" + b"\x00" * 100 + b"\x80",
            b"Hello, Ninth Notch Compression! " * 40,
            bytes(range(256)) * 3,
            random.Random(12345).randbytes(512),
        ]
        for data in samples:
            for order in ("msb", "lsb"):
                payload, metrics = compress_bytes_with_stats(data, bit_order=order)
                self.assertEqual(metrics.bit_order, order)
                self.assertEqual(metrics.input_bytes, len(data))
                self.assertEqual(metrics.compressed_bytes, len(payload))
                self.assertEqual(decompress_bytes(payload), data)

                report = inspect_nnc(payload, include_intervals=True)
                self.assertEqual(report.bit_order, order)
                self.assertEqual(report.reconstructed_bytes, len(data))
                self.assertEqual(report.ones_count, metrics.ones_count)
                self.assertIsNotNone(report.intervals)
                self.assertEqual(len(report.intervals), report.ones_count + 1)

    def test_sparse_and_dense_compression_ratios(self) -> None:
        zeros = b"\x00" * 4096
        ones = b"\xff" * 4096
        c_zeros = compress_bytes(zeros)
        c_ones = compress_bytes(ones)
        self.assertLess(len(c_zeros), 32)
        self.assertLess(len(c_ones), 128)
        self.assertEqual(decompress_bytes(c_zeros), zeros)
        self.assertEqual(decompress_bytes(c_ones), ones)

    def test_raw_fallback_and_explicit_modes(self) -> None:
        incompressible = random.Random(99).randbytes(1024)
        payload_raw, m_raw = compress_bytes_with_stats(incompressible)
        self.assertEqual(m_raw.mode, "raw")
        self.assertEqual(m_raw.tokenize_seconds, 0.0)
        self.assertEqual(len(payload_raw), 1029)
        self.assertEqual(decompress_bytes(payload_raw), incompressible)

        # Uniform 8-bit entropy (all 256 bytes equally frequent) but periodic -> MUST NOT skip to raw
        periodic_uniform = bytes(range(256)) * 16
        payload_per, m_per = compress_bytes_with_stats(periodic_uniform)
        self.assertEqual(m_per.mode, "nnc")
        self.assertLess(len(payload_per), len(periodic_uniform))
        self.assertEqual(decompress_bytes(payload_per), periodic_uniform)

        report_raw = inspect_nnc(payload_raw, include_intervals=True)
        self.assertEqual(report_raw.mode, "raw")
        self.assertEqual(report_raw.reconstructed_bytes, 1024)
        self.assertIsNotNone(report_raw.intervals)

        payload_nnc, m_nnc = compress_bytes_with_stats(
            incompressible, allow_raw_fallback=False
        )
        self.assertEqual(m_nnc.mode, "nnc")
        self.assertEqual(decompress_bytes(payload_nnc), incompressible)

        text = b"Ninth Notch Compression with Huffman and RLE! " * 60
        for zero_rle in (False, True):
            for use_huffman in (False, True):
                p, m = compress_bytes_with_stats(
                    text,
                    zero_rle=zero_rle,
                    use_huffman=use_huffman,
                    allow_raw_fallback=False,
                )
                self.assertEqual(m.zero_rle, zero_rle)
                self.assertEqual(
                    m.entropy_coding, "huffman" if use_huffman else "fixed"
                )
                self.assertEqual(decompress_bytes(p), text)

    def test_chunked_heterogeneous_blocks_and_interval_stitching(self) -> None:
        # 3 distinct 512-byte chunks: all-zeros, random (raw fallback), repetitive text
        c1 = b"\x00" * 512
        c2 = random.Random(77).randbytes(512)
        c3 = (b"NNC chunked stream! " * 30)[:512]
        data = c1 + c2 + c3

        for order in ("msb", "lsb"):
            payload, metrics = compress_bytes_with_stats(
                data, bit_order=order, chunk_size=512
            )
            self.assertEqual(metrics.mode, "chunked")
            self.assertEqual(metrics.chunk_count, 3)
            self.assertEqual(metrics.chunk_size, 512)
            self.assertEqual(decompress_bytes(payload), data)

            report = inspect_nnc(payload, include_intervals=True)
            self.assertEqual(report.mode, "chunked")
            self.assertEqual(report.chunk_count, 3)
            self.assertIsNotNone(report.chunks)
            assert report.chunks is not None
            self.assertEqual(report.chunks[0].mode, "nnc")
            self.assertEqual(report.chunks[1].mode, "raw")
            self.assertEqual(report.chunks[2].mode, "nnc")

            # Verify stitched global intervals match single-pass extraction
            expected_ones, expected_intervals = extract_ones_and_intervals(
                data, bit_order=order
            )
            self.assertEqual(report.ones_count, expected_ones)
            self.assertEqual(report.intervals, expected_intervals)

    def test_streaming_file_boundaries_and_chunked_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Boundary sizes around chunk_size=256: 255, 256, 257, 700
            for size in (0, 255, 256, 257, 700):
                raw = (b"ChunkBoundary!" * 60)[:size]
                in_p = tmp_dir / f"in_{size}.bin"
                nnc_p = tmp_dir / f"in_{size}.nnc"
                out_p = tmp_dir / f"out_{size}.bin"
                in_p.write_bytes(raw)

                m = compress_file(in_p, nnc_p, chunk_size=256)
                expected_chunks = 1 if size <= 256 else (size + 255) // 256
                self.assertEqual(m.chunk_count, expected_chunks)

                written = decompress_file(nnc_p, out_p)
                self.assertEqual(written, size)
                self.assertEqual(out_p.read_bytes(), raw)
                self.assertEqual(decompress_bytes(nnc_p.read_bytes()), raw)

        # Corrupt chunked containers
        with self.assertRaises(NNCFormatError):
            decompress_bytes(MAGIC + b"\x10\x00")  # 0 chunks
        with self.assertRaises(NNCFormatError):
            decompress_bytes(MAGIC + b"\x14\x05NNC1\x00\x00")  # compression flag on outer header
        single_chunk = compress_bytes(b"\x00" * 32, chunk_size=0)
        # Missing terminator
        with self.assertRaises(NNCFormatError):
            decompress_bytes(MAGIC + b"\x10" + bytes([len(single_chunk)]) + single_chunk)
        # Trailing garbage after terminator
        with self.assertRaises(NNCFormatError):
            decompress_bytes(
                MAGIC + b"\x10" + bytes([len(single_chunk)]) + single_chunk + b"\x00\xFF"
            )
        # Nested chunked container inside a chunk
        nested_outer = MAGIC + b"\x10" + bytes([len(single_chunk)]) + single_chunk + b"\x00"
        with self.assertRaises(NNCFormatError):
            decompress_bytes(
                MAGIC + b"\x10" + bytes([len(nested_outer)]) + nested_outer + b"\x00"
            )

    def test_transition_splitting_and_dict_reuse(self) -> None:
        # 16K zeros + 16K random inside 32K chunk_size should split cleanly
        mixed = (b"\x00" * 16384) + random.Random(11).randbytes(16384)
        payload, metrics = compress_bytes_with_stats(mixed, chunk_size=32768)
        self.assertEqual(metrics.mode, "chunked")
        self.assertGreaterEqual(metrics.chunk_count, 2)
        self.assertLess(len(payload), 16500)
        self.assertEqual(decompress_bytes(payload), mixed)

        # Repetitive multi-chunk payload should reuse Chunk 0's dictionary
        rep = (b"Ninth Notch Compression encodes binary streams via zero-intervals and pair tokens. " * 1700)[:131072]
        rep_payload, _ = compress_bytes_with_stats(rep, chunk_size=32768)
        self.assertLess(len(rep_payload), 800)
        rep_report = inspect_nnc(rep_payload)
        self.assertTrue(rep_report.reused_dict)
        self.assertEqual(decompress_bytes(rep_payload), rep)

        # FLAG_REUSE_DICT on standalone or first chunk must error
        with self.assertRaises(NNCFormatError):
            decompress_bytes(MAGIC + b"\x20\x00\x00")

    def test_corrupt_payload_errors(self) -> None:
        valid = compress_bytes(b"Ninth Notch Test Payload" * 10)

        # Too short / bad magic
        with self.assertRaises(NNCFormatError):
            decompress_bytes(b"NNC")
        with self.assertRaises(NNCFormatError):
            decompress_bytes(b"BAD1\x00\x00")

        # Reserved flag bits set (0x80)
        bad_flags = bytearray(valid)
        bad_flags[4] = FLAG_RESERVED_MASK
        with self.assertRaises(NNCFormatError):
            decompress_bytes(bytes(bad_flags))

        # Raw fallback combined with compression flags (including FLAG_ZERO_ANCHOR) is invalid
        for bad_flag in (0x06, FLAG_RAW | FLAG_ZERO_ANCHOR):
            bad_raw = bytearray(MAGIC + bytes([bad_flag]) + b"hello")
            with self.assertRaises(NNCFormatError):
                decompress_bytes(bytes(bad_raw))

        # Outer chunked header with FLAG_ZERO_ANCHOR is invalid
        with self.assertRaises(NNCFormatError):
            decompress_bytes(MAGIC + bytes([FLAG_CHUNKED | FLAG_ZERO_ANCHOR]) + b"\x05NNC1\x00\x00")

        # Truncated payload
        with self.assertRaises(NNCFormatError):
            decompress_bytes(valid[:-1])

        # Trailing garbage bytes
        with self.assertRaises(NNCFormatError):
            decompress_bytes(valid + b"\x00")

        # Corrupted ones_count
        bad_ones = bytearray(MAGIC + b"\x00")
        bad_ones.extend(b"\x05\x01\x00\x00\x01\x00")  # ones_count=5, but only 1 interval
        with self.assertRaises(NNCFormatError):
            decompress_bytes(bytes(bad_ones))

    def test_adaptive_zero_and_one_anchor_modes(self) -> None:
        sparse_zeros = (b"\xff" * 31 + b"\xfe") * 16
        inverted_text = bytes(b ^ 0xFF for b in (b"Zero anchor NNC test! " * 60))
        for sample in (b"\xff" * 512, sparse_zeros, inverted_text):
            for order in ("msb", "lsb"):
                p_auto, m_auto = compress_bytes_with_stats(
                    sample, bit_order=order, anchor="auto"
                )
                p_zeros, m_zeros = compress_bytes_with_stats(
                    sample, bit_order=order, anchor="zeros"
                )
                p_ones, m_ones = compress_bytes_with_stats(
                    sample, bit_order=order, anchor="ones"
                )
                self.assertEqual(m_auto.anchor, "zeros")
                self.assertEqual(m_zeros.anchor, "zeros")
                self.assertEqual(m_ones.anchor, "ones")
                self.assertEqual(p_auto, p_zeros)
                self.assertTrue(p_auto[4] & FLAG_ZERO_ANCHOR)
                self.assertFalse(p_ones[4] & FLAG_ZERO_ANCHOR)
                self.assertEqual(decompress_bytes(p_auto), sample)
                self.assertEqual(decompress_bytes(p_ones), sample)

                rep_auto = inspect_nnc(p_auto, include_intervals=True)
                self.assertEqual(rep_auto.anchor, "zeros")
                self.assertEqual(rep_auto.ones_count, m_auto.ones_count)
                self.assertEqual(len(rep_auto.intervals), rep_auto.ones_count + 1)

        # 128K sparse-zeros should match 1-anchor sparse_128k compactness via auto + dict reuse
        sparse_zeros_128k = (b"\xff" * 31 + b"\xfe") * 4096
        sz_payload, sz_metrics = compress_bytes_with_stats(sparse_zeros_128k, chunk_size=32768)
        self.assertEqual(sz_metrics.anchor, "zeros")
        self.assertLess(len(sz_payload), 150)
        self.assertEqual(decompress_bytes(sz_payload), sparse_zeros_128k)

    def test_anchor_hysteresis_preserves_dict_reuse(self) -> None:
        # 4-bit-ones-per-byte (0x0F -> 50%) vs 3-bit (0x07 -> 37.5%) vs 5-bit (0x1F -> 62.5%)
        from nnc.codec import _DictState

        self.assertFalse(choose_anchor(450, 1000, "auto", None))
        self.assertTrue(choose_anchor(550, 1000, "auto", None))

        dict_ones = _DictState(zero_rle=False, zero_anchor=False, base_intervals=[0], pair_dictionary=[])
        self.assertFalse(choose_anchor(550, 1000, "auto", dict_ones))  # <= 60%, keeps 1-anchor
        self.assertTrue(choose_anchor(601, 1000, "auto", dict_ones))   # > 60%, flips to 0-anchor

        dict_zeros = _DictState(zero_rle=False, zero_anchor=True, base_intervals=[0], pair_dictionary=[])
        self.assertTrue(choose_anchor(450, 1000, "auto", dict_zeros))   # 55% 0s <= 60%, keeps 0-anchor
        self.assertFalse(choose_anchor(399, 1000, "auto", dict_zeros))  # 60.1% 0s > 60%, flips to 1-anchor

        # End-to-end chunked near-50/50 alternating chunks sharing the same non-RLE interval alphabet:
        # 0x51 (3 ones = 37.5%), 0x5B (5 ones = 62.5%) -> zero_rle stays False
        # c0: ~47.1% 1s -> 1-anchor; c1: ~52.9% 1s -> hysteresis keeps 1-anchor & reuses chunk 0's dict!
        unit0 = b"\x51\x5b" * 16 + b"\x51\x51" * 8 + b"\x5b\x5b" * 2
        unit1 = b"\x51\x5b" * 16 + b"\x5b\x5b" * 8 + b"\x51\x51" * 2
        c0 = (unit0 * 200)[:8192]
        c1 = (unit1 * 200)[:8192]
        payload, metrics = compress_bytes_with_stats(c0 + c1, chunk_size=8192, anchor="auto")
        self.assertEqual(metrics.mode, "chunked")
        self.assertEqual(metrics.anchor, "ones")
        rep = inspect_nnc(payload)
        self.assertTrue(rep.reused_dict)
        self.assertEqual(decompress_bytes(payload), c0 + c1)

    def test_density_flip_window_splitting(self) -> None:
        # 16K of 0x00 followed by 16K of 0xFF inside 32K max chunk size should split at 16K
        data = (b"\x00" * 16384) + (b"\xff" * 16384)
        payload, metrics = compress_bytes_with_stats(data, chunk_size=32768, anchor="auto")
        self.assertEqual(metrics.mode, "chunked")
        self.assertEqual(metrics.chunk_count, 2)
        self.assertEqual(metrics.anchor, "mixed")
        self.assertLess(len(payload), 64)
        self.assertEqual(decompress_bytes(payload), data)

        rep = inspect_nnc(payload, include_intervals=True)
        assert rep.chunks is not None
        self.assertEqual(rep.chunks[0].anchor, "ones")
        self.assertEqual(rep.chunks[1].anchor, "zeros")
        expected_ones, expected_intervals = extract_ones_and_intervals(data, bit_order="msb")
        self.assertEqual(rep.ones_count, expected_ones)
        self.assertEqual(rep.intervals, expected_intervals)

        # Streaming file path must produce identical chunk split and bytes
        with tempfile.TemporaryDirectory() as tmp:
            in_p = Path(tmp) / "flip.bin"
            nnc_p = Path(tmp) / "flip.nnc"
            out_p = Path(tmp) / "flip.out"
            in_p.write_bytes(data)
            fm = compress_file(in_p, nnc_p, chunk_size=32768, anchor="auto")
            self.assertEqual(fm.chunk_count, 2)
            self.assertEqual(nnc_p.read_bytes(), payload)
            decompress_file(nnc_p, out_p)
            self.assertEqual(out_p.read_bytes(), data)


if __name__ == "__main__":
    unittest.main()

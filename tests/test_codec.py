import random
import tempfile
import unittest
from pathlib import Path

from nnc.bitstream import extract_ones_and_intervals
from nnc.codec import (
    MAGIC,
    NNCFormatError,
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

        # Reserved flag bits set
        bad_flags = bytearray(valid)
        bad_flags[4] = 0x20
        with self.assertRaises(NNCFormatError):
            decompress_bytes(bytes(bad_flags))

        # Raw fallback combined with compression flags is invalid
        bad_raw = bytearray(MAGIC + b"\x06hello")
        with self.assertRaises(NNCFormatError):
            decompress_bytes(bytes(bad_raw))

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


if __name__ == "__main__":
    unittest.main()

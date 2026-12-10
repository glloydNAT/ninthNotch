import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from nnc.cli import main


class TestCLI(unittest.TestCase):
    def test_compress_inspect_decompress_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / "sample.bin"
            nnc_file = tmp_dir / "sample.bin.nnc"
            restored = tmp_dir / "restored.bin"
            data = (b"Ninth Notch Compression CLI test! " * 30) + b"\x00\xff\x81"
            src.write_bytes(data)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(
                    [
                        "compress",
                        str(src),
                        "-o",
                        str(nnc_file),
                        "--bit-order",
                        "lsb",
                        "--stats",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("/ lsb", buf.getvalue())
            self.assertIn("anchor=", buf.getvalue())
            self.assertTrue(nnc_file.exists())

            insp_buf = io.StringIO()
            with redirect_stdout(insp_buf):
                rc = main(
                    [
                        "inspect",
                        str(nnc_file),
                        "--dump-dict",
                        "--dump-intervals",
                    ]
                )
            self.assertEqual(rc, 0)
            insp_out = insp_buf.getvalue()
            self.assertIn("Bit order:           lsb", insp_out)
            self.assertIn("Base interval table", insp_out)
            self.assertIn("Pair dictionary", insp_out)
            self.assertIn("Reconstructed intervals", insp_out)

            rc = main(["decompress", str(nnc_file), "-o", str(restored)])
            self.assertEqual(rc, 0)
            self.assertEqual(restored.read_bytes(), data)

    def test_cli_chunked_compress_inspect_decompress_and_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / "big.bin"
            nnc_file = tmp_dir / "big.bin.nnc"
            restored = tmp_dir / "big.restored.bin"
            data = (b"Chunked CLI roundtrip! " * 80) + (b"\x00" * 512)
            src.write_bytes(data)

            comp_buf = io.StringIO()
            with redirect_stdout(comp_buf):
                rc = main(
                    [
                        "compress",
                        str(src),
                        "-o",
                        str(nnc_file),
                        "--chunk-size",
                        "512",
                        "--stats",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("chunked", comp_buf.getvalue())

            insp_buf = io.StringIO()
            with redirect_stdout(insp_buf):
                rc = main(["inspect", str(nnc_file), "--dump-chunks"])
            self.assertEqual(rc, 0)
            self.assertIn("Chunks (", insp_buf.getvalue())
            self.assertIn("chunk[0]:", insp_buf.getvalue())
            self.assertIn("anchor=", insp_buf.getvalue())

            rc = main(["decompress", str(nnc_file), "-o", str(restored)])
            self.assertEqual(rc, 0)
            self.assertEqual(restored.read_bytes(), data)

            bench_buf = io.StringIO()
            with redirect_stdout(bench_buf):
                rc = main(["benchmark", str(src), "--chunk-size", "512"])
            self.assertEqual(rc, 0)
            self.assertIn("chunked:", bench_buf.getvalue())

    def test_benchmark_synthetic_and_file_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "tiny.txt"
            src.write_bytes(b"ABCD" * 64)

            json_buf = io.StringIO()
            with redirect_stdout(json_buf):
                rc = main(
                    [
                        "benchmark",
                        str(src),
                        "--synthetic",
                        "--bit-orders",
                        "msb,lsb",
                        "--anchors",
                        "auto,zeros",
                        "--min-pair-counts",
                        "2,3",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            records = json.loads(json_buf.getvalue())
            # (1 file + 7 synthetic datasets) * 2 bit orders * 2 anchors * 2 min_pair_counts = 64
            self.assertEqual(len(records), 64)
            self.assertTrue(all(r["roundtrip_ok"] for r in records))

            table_buf = io.StringIO()
            with redirect_stdout(table_buf):
                rc = main(["benchmark", str(src)])
            self.assertEqual(rc, 0)
            self.assertIn("Dataset", table_buf.getvalue())
            self.assertIn("Anchor", table_buf.getvalue())
            self.assertIn("yes", table_buf.getvalue())

    def test_cli_explicit_anchor_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / "ones.bin"
            nnc_file = tmp_dir / "ones.nnc"
            restored = tmp_dir / "ones.restored.bin"
            data = b"\xff" * 512
            src.write_bytes(data)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["compress", str(src), "-o", str(nnc_file), "--anchor", "zeros", "--stats"])
            self.assertEqual(rc, 0)
            self.assertIn("anchor=zeros", buf.getvalue())

            rc = main(["decompress", str(nnc_file), "-o", str(restored)])
            self.assertEqual(rc, 0)
            self.assertEqual(restored.read_bytes(), data)


if __name__ == "__main__":
    unittest.main()

import unittest

from nnc.bitstream import (
    count_ones,
    decode_zero_rle,
    encode_zero_rle,
    extract_ones_and_intervals,
    reconstruct_bytes,
)


class TestBitstream(unittest.TestCase):
    def test_empty_bytes(self) -> None:
        for order in ("msb", "lsb"):
            ones, intervals = extract_ones_and_intervals(b"", bit_order=order)
            self.assertEqual(ones, 0)
            self.assertEqual(intervals, [0])
            self.assertEqual(reconstruct_bytes(ones, intervals, bit_order=order), b"")

    def test_all_zeros_and_all_ones(self) -> None:
        for order in ("msb", "lsb"):
            ones_z, int_z = extract_ones_and_intervals(b"\x00\x00", bit_order=order)
            self.assertEqual(ones_z, 0)
            self.assertEqual(int_z, [16])
            self.assertEqual(
                reconstruct_bytes(ones_z, int_z, bit_order=order), b"\x00\x00"
            )

            ones_o, int_o = extract_ones_and_intervals(b"\xff", bit_order=order)
            self.assertEqual(ones_o, 8)
            self.assertEqual(int_o, [0] * 9)
            self.assertEqual(reconstruct_bytes(ones_o, int_o, bit_order=order), b"\xff")

    def test_msb_vs_lsb_intervals(self) -> None:
        # 0x80 = 10000000 in MSB, 00000001 in LSB
        ones_msb, int_msb = extract_ones_and_intervals(b"\x80", bit_order="msb")
        self.assertEqual((ones_msb, int_msb), (1, [0, 7]))
        self.assertEqual(reconstruct_bytes(ones_msb, int_msb, bit_order="msb"), b"\x80")

        ones_lsb, int_lsb = extract_ones_and_intervals(b"\x80", bit_order="lsb")
        self.assertEqual((ones_lsb, int_lsb), (1, [7, 0]))
        self.assertEqual(reconstruct_bytes(ones_lsb, int_lsb, bit_order="lsb"), b"\x80")

        # 0x01 0x80 -> MSB: 7 zeros, 1, 0 zeros, 1, 7 zeros
        ones_pair, int_pair = extract_ones_and_intervals(b"\x01\x80", bit_order="msb")
        self.assertEqual((ones_pair, int_pair), (2, [7, 0, 7]))
        self.assertEqual(
            reconstruct_bytes(ones_pair, int_pair, bit_order="msb"), b"\x01\x80"
        )

    def test_alternating_patterns_roundtrip(self) -> None:
        for data in (b"\xAA\x55\xAA\x55", bytes(range(256))):
            self.assertEqual(
                count_ones(data), sum(b.bit_count() for b in data)
            )
            for order in ("msb", "lsb"):
                ones, intervals = extract_ones_and_intervals(data, bit_order=order)
                self.assertEqual(ones, count_ones(data))
                self.assertEqual(len(intervals), ones + 1)
                self.assertEqual(ones + sum(intervals), len(data) * 8)
                self.assertEqual(reconstruct_bytes(ones, intervals, bit_order=order), data)

    def test_reconstruct_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            reconstruct_bytes(-1, [])
        with self.assertRaises(ValueError):
            reconstruct_bytes(1, [0])  # expected len 2
        with self.assertRaises(ValueError):
            reconstruct_bytes(1, [-1, 8])
        with self.assertRaises(ValueError):
            reconstruct_bytes(1, [0, 6])  # 7 bits, not byte-aligned
        with self.assertRaises(ValueError):
            extract_ones_and_intervals(b"\x00", bit_order="invalid")  # type: ignore[arg-type]

    def test_zero_rle_roundtrip(self) -> None:
        cases = [
            [0],
            [0, 0],
            [0, 0, 0, 0, 0],
            [1, 2, 3],
            [0, 5, 0, 0, 3, 0, 0, 0, 1, 0],
        ]
        for seq in cases:
            encoded = encode_zero_rle(seq)
            self.assertEqual(decode_zero_rle(encoded), seq)
        with self.assertRaises(ValueError):
            encode_zero_rle([-1])
        with self.assertRaises(ValueError):
            decode_zero_rle([-1])


if __name__ == "__main__":
    unittest.main()

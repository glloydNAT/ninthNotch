import random
import unittest

from nnc.entropy import EntropyDecodeError, decode_huffman, encode_huffman


class TestEntropy(unittest.TestCase):
    def test_empty_and_single_symbol(self) -> None:
        self.assertEqual(encode_huffman([], 4), b"")
        tokens, off = decode_huffman(memoryview(b""), 0, 0, 4)
        self.assertEqual((tokens, off), ([], 0))

        single = [3] * 100
        encoded = encode_huffman(single, 8)
        self.assertLessEqual(len(encoded), 3)
        decoded, off = decode_huffman(memoryview(encoded), 0, len(single), 8)
        self.assertEqual((decoded, off), (single, len(encoded)))

    def test_dense_and_sparse_huffman_roundtrip(self) -> None:
        # Skewed distribution -> dense table (small vocab)
        skewed = [0] * 120 + [1] * 40 + [2] * 15 + [3] * 5 + [4, 5]
        random.Random(7).shuffle(skewed)
        enc_dense = encode_huffman(skewed, 6)
        dec_dense, off = decode_huffman(memoryview(enc_dense), 0, len(skewed), 6)
        self.assertEqual((dec_dense, off), (skewed, len(enc_dense)))

        # Sparse active symbols in large vocab -> sparse table
        sparse = [5] * 60 + [200] * 25 + [400] * 10
        enc_sparse = encode_huffman(sparse, 512)
        dec_sparse, off2 = decode_huffman(memoryview(enc_sparse), 0, len(sparse), 512)
        self.assertEqual((dec_sparse, off2), (sparse, len(enc_sparse)))

    def test_corrupt_huffman_errors(self) -> None:
        valid = encode_huffman([0, 0, 1, 2, 0, 3, 0, 1], 4)
        with self.assertRaises(EntropyDecodeError):
            decode_huffman(memoryview(b"\x99\x01"), 0, 4, 4)  # bad mode
        with self.assertRaises(EntropyDecodeError):
            decode_huffman(memoryview(valid[:-1]), 0, 8, 4)  # truncated stream

        # Over-subscribed dense table (all 4 symbols given length 1 => Kraft sum = 2 != 1)
        bad_kraft = bytes([0x01, 0x01, 0b01010101])
        with self.assertRaises(EntropyDecodeError):
            decode_huffman(memoryview(bad_kraft), 0, 2, 4)


if __name__ == "__main__":
    unittest.main()

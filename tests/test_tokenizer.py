import unittest

from nnc.tokenizer import expand_tokens, tokenize_intervals


class TestTokenizer(unittest.TestCase):
    def test_overlapping_identical_runs(self) -> None:
        # 65 identical symbols -> multiple non-overlapping merges down to compact stream
        intervals = [0] * 65
        res = tokenize_intervals(intervals, min_pair_count=3)
        self.assertGreaterEqual(len(res.pair_dictionary), 1)
        self.assertLess(len(res.token_stream), len(intervals))
        self.assertEqual(
            expand_tokens(res.token_stream, res.pair_dictionary, res.base_intervals),
            intervals,
        )

    def test_skips_unprofitable_tiny_merge(self) -> None:
        # 12 symbols @ 2 bits/symbol (24 bits) wouldn't pay for a 16-bit dict entry (6*2 <= 16)
        intervals = [5, 7] * 6
        res = tokenize_intervals(intervals, min_pair_count=2)
        self.assertEqual(res.pair_dictionary, [])
        self.assertEqual(
            expand_tokens(res.token_stream, res.pair_dictionary, res.base_intervals),
            intervals,
        )

    def test_odd_run_of_three_with_min_pair_count_two(self) -> None:
        # [4, 4, 4] has only 1 non-overlapping pair (4, 4), so it must NOT merge when min_pair_count=2
        intervals = [4, 4, 4]
        res = tokenize_intervals(intervals, min_pair_count=2)
        self.assertEqual(res.pair_dictionary, [])
        self.assertEqual(
            expand_tokens(res.token_stream, res.pair_dictionary, res.base_intervals),
            intervals,
        )

    def test_multi_level_nested_merges(self) -> None:
        pattern = [1, 2, 3, 4] * 25
        res = tokenize_intervals(pattern, min_pair_count=3)
        self.assertGreaterEqual(len(res.pair_dictionary), 2)
        self.assertLess(len(res.token_stream), len(pattern))
        self.assertEqual(
            expand_tokens(res.token_stream, res.pair_dictionary, res.base_intervals),
            pattern,
        )

    def test_max_merges_cap(self) -> None:
        pattern = [5, 7] * 20
        res_zero = tokenize_intervals(pattern, min_pair_count=2, max_merges=0)
        self.assertEqual(res_zero.pair_dictionary, [])
        self.assertEqual(
            expand_tokens(
                res_zero.token_stream, res_zero.pair_dictionary, res_zero.base_intervals
            ),
            pattern,
        )

        res_one = tokenize_intervals(pattern, min_pair_count=2, max_merges=1)
        self.assertEqual(len(res_one.pair_dictionary), 1)
        self.assertEqual(
            expand_tokens(
                res_one.token_stream, res_one.pair_dictionary, res_one.base_intervals
            ),
            pattern,
        )

    def test_expand_validation_rejects_cycles_and_oob(self) -> None:
        with self.assertRaises(ValueError):
            expand_tokens([1], [(1, 0)], [7])  # self-cycle at index 0
        with self.assertRaises(ValueError):
            expand_tokens([5], [], [7])  # token out of bounds


if __name__ == "__main__":
    unittest.main()

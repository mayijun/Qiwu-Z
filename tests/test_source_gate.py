import unittest

from dev.eval_source_gate import (
    MIN_EFFECT_NATS,
    competition_rank,
    decide_gate,
    is_own_top1,
    paired_delta,
    permutation_null_top1,
    window_gate,
)


def _record(own, zero, shuffled, donors):
    return {"own_ce": own, "zero_ce": zero, "shuffled_ce": shuffled,
            "donors": [{"row": i, "ce": c} for i, c in enumerate(donors)]}


def _window(own_values, null_value, donors_value=None):
    donors_value = null_value if donors_value is None else donors_value
    return [_record(own, null_value, null_value, [donors_value] * 5)
            for own in own_values]


class RankTests(unittest.TestCase):
    """Strict source ranking: equal CE is the null case, never a win."""

    def test_equal_source_is_not_top1(self):
        self.assertFalse(is_own_top1(5.0, [5.0]))
        self.assertEqual(competition_rank(5.0, [5.0, 5.0]), 1)

    def test_lower_own_is_top1(self):
        self.assertTrue(is_own_top1(4.0, [5.0, 6.0]))
        self.assertEqual(competition_rank(4.0, [5.0, 6.0]), 1)

    def test_rank_counts_only_strictly_better(self):
        self.assertEqual(competition_rank(5.0, [4.0, 5.0, 6.0]), 2)

    def test_empty_candidates_rejected(self):
        with self.assertRaises(ValueError):
            is_own_top1(1.0, [])


class PermutationNullTests(unittest.TestCase):
    def test_identical_columns_give_zero_top1(self):
        matrix = [[3.0] * 4 for _ in range(8)]
        out = permutation_null_top1(matrix, permutations=50, seed=1)
        self.assertEqual(out["observed_top1"], 0.0)
        self.assertEqual(out["null_mean_top1"], 0.0)
        self.assertAlmostEqual(out["chance_top1"], 0.25)

    def test_own_best_gives_top1_one_and_low_null(self):
        matrix = [[1.0] + [2.0 + 0.1 * i for i in range(5)] for _ in range(16)]
        out = permutation_null_top1(matrix, permutations=200, seed=2)
        self.assertEqual(out["observed_top1"], 1.0)
        self.assertLess(out["null_q"], 1.0)
        self.assertGreater(out["observed_top1"], out["null_q"])

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            permutation_null_top1([[1.0, float("nan")]], permutations=5, seed=0)


class PairedDeltaTests(unittest.TestCase):
    def test_positive_delta_ci_excludes_zero(self):
        out = paired_delta([4.0] * 16, [5.0] * 16, bootstrap=200, seed=3)
        self.assertAlmostEqual(out["mean"], 1.0)
        self.assertEqual(out["positive_count"], 16)
        self.assertGreater(out["ci95"][0], 0.0)

    def test_zero_bootstrap_reports_no_interval(self):
        out = paired_delta([5.0, 5.0], [5.0, 5.0], bootstrap=0, seed=3)
        self.assertEqual(out["mean"], 0.0)
        self.assertIsNone(out["ci95"])


class WindowGateTests(unittest.TestCase):
    def test_owned_source_better_than_nulls_passes(self):
        rows = _window([3.0] * 16, 5.0)
        out = window_gate(rows, MIN_EFFECT_NATS, bootstrap=0, seed=4)
        self.assertTrue(out["criteria"]["effect_pass"])
        self.assertTrue(out["criteria"]["ranking_pass"])
        self.assertTrue(out["passed"])
        self.assertAlmostEqual(out["zero_minus_own"]["mean"], 2.0)

    def test_no_source_information_keeps_gate_closed(self):
        rows = _window([5.0] * 16, 5.0)
        out = window_gate(rows, MIN_EFFECT_NATS, bootstrap=0, seed=5)
        self.assertFalse(out["criteria"]["effect_pass"])
        self.assertFalse(out["criteria"]["ranking_pass"])
        self.assertFalse(out["passed"])
        self.assertFalse(out["criteria"]["direction_positive"])

    def test_below_min_effect_stays_closed(self):
        rows = _window([4.99] * 16, 5.0)
        out = window_gate(rows, MIN_EFFECT_NATS, bootstrap=0, seed=6)
        self.assertFalse(out["criteria"]["effect_pass"])
        self.assertTrue(out["criteria"]["ranking_pass"])
        self.assertFalse(out["passed"])

    def test_own_worse_than_nulls_stays_closed(self):
        rows = _window([6.0] * 16, 5.0)
        out = window_gate(rows, MIN_EFFECT_NATS, bootstrap=0, seed=7)
        self.assertFalse(out["criteria"]["effect_pass"])
        self.assertFalse(out["passed"])

    def test_empty_window_rejected(self):
        with self.assertRaises(ValueError):
            window_gate([], MIN_EFFECT_NATS, bootstrap=0, seed=0)


class DecideGateTests(unittest.TestCase):
    def test_both_windows_must_pass(self):
        good = window_gate(_window([3.0] * 8, 5.0), MIN_EFFECT_NATS, 0, 8)
        bad = window_gate(_window([6.0] * 8, 5.0), MIN_EFFECT_NATS, 0, 9)
        out = decide_gate({"window_a": good, "window_b": bad})
        self.assertFalse(out["source_gate"])
        self.assertTrue(out["windows_passed"]["window_a"])
        self.assertFalse(out["windows_passed"]["window_b"])
        self.assertFalse(out["direction_consistent"])

    def test_default_missing_gate_is_closed(self):
        # 缺省没有真实评测时不得误开：只有一个全等窗口也必须为 False。
        flat = window_gate(_window([5.0] * 8, 5.0), MIN_EFFECT_NATS, 0, 10)
        self.assertFalse(decide_gate({"window_a": flat})["source_gate"])

    def test_consistent_windows_open(self):
        a = window_gate(_window([3.0] * 8, 5.0), MIN_EFFECT_NATS, 0, 11)
        b = window_gate(_window([3.5] * 8, 5.0), MIN_EFFECT_NATS, 0, 12)
        out = decide_gate({"window_a": a, "window_b": b})
        self.assertTrue(out["source_gate"])
        self.assertTrue(out["direction_consistent"])


if __name__ == "__main__":
    unittest.main()

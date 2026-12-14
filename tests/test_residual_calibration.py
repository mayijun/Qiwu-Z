import tempfile
import unittest
from pathlib import Path

import torch

from dev.common.residual_calibration import (
    evaluate_direction, evaluate_model, fit_covariance, length_stratum,
    score_rows, sequence_samples_from_row,
)


def sample(sid, length, rows):
    x = rows.detach().clone().float() if torch.is_tensor(rows) else torch.tensor(rows, dtype=torch.float32)
    return {
        "sample_id": sid, "window": sid, "length": length,
        "query_length": x.shape[0], "r": x,
        "energy": torch.zeros(x.shape[0]),
    }


class LowRankMathTests(unittest.TestCase):
    def test_woodbury_matches_direct_covariance_inverse(self):
        torch.manual_seed(4)
        rows = torch.randn(40, 6, dtype=torch.float64)
        est, info = fit_covariance(rows, method="lowrank_diag", rank=2, ridge=0.1)
        self.assertTrue(info["valid"])
        test = torch.randn(7, 6, dtype=torch.float64)
        q, logdet = score_rows(test, est)
        sigma = torch.diag(est["v"]) + est["u"] @ torch.diag(est["lam"]) @ est["u"].t()
        direct = (test @ torch.linalg.inv(sigma) * test).sum(1)
        sign, direct_logdet = torch.linalg.slogdet(sigma)
        self.assertGreater(int(sign), 0)
        torch.testing.assert_close(q, direct, atol=1e-9, rtol=1e-8)
        self.assertAlmostEqual(logdet, float(direct_logdet), places=8)
        self.assertTrue((q >= 0).all())

    def test_scalar_and_diag_match_explicit_quadratic(self):
        rows = torch.randn(12, 4, dtype=torch.float64) + 0.3
        test = torch.randn(3, 4, dtype=torch.float64)
        for method in ("scalar", "diag"):
            est, _ = fit_covariance(rows, method=method, ridge=0.0, floor=0.0)
            q, _ = score_rows(test, est)
            expected = (test.square() / est["v"]).sum(1)
            torch.testing.assert_close(q, expected)

    def test_zero_energy_is_invalid_not_fake_perfect_score(self):
        est, info = fit_covariance(torch.zeros(5, 3), method="diag")
        self.assertIsNone(est)
        self.assertEqual(info["reason"], "ZERO_ENERGY")

    def test_global_center_uses_train_mean(self):
        train = [sample(0, 4, [[3.0, -2.0], [3.0, 2.0]])]
        test = [sample(1, 4, [[3.0, 0.0], [3.0, 4.0]])]
        out = evaluate_model(train, test, method="diag", center="global", ridge=0.0)
        self.assertTrue(out["valid"])
        self.assertAlmostEqual(float(out["fit"]["n_rows"]), 2.0)
        # 训练均值为 (3,0)；测试第一坐标无偏差，第二坐标为 0/4。
        # 第二坐标训练二阶矩为 4，因此两行 Q 为 0/4，均值为 2。
        self.assertAlmostEqual(out["overall"]["q_token_weighted_mean"], 2.0)

    def test_sequence_center_skips_singleton_and_disables_reference_d(self):
        train = [sample(0, 4, [[1.0, 0.0], [1.0, 2.0]])]
        test = [
            sample(1, 4, [[4.0, 0.0], [4.0, 2.0]]),
            sample(2, 2, [[9.0, 9.0]]),
        ]
        out = evaluate_model(train, test, method="diag", center="sequence")
        self.assertTrue(out["valid"])
        self.assertEqual(out["overall"]["n_sequences"], 1)
        self.assertIsNone(out["overall"]["reference_d"])
        self.assertIsNone(out["overall"]["nll_token_weighted_mean"])

    def test_train_only_length_edges_and_strata(self):
        train = [
            sample(i, length, torch.randn(4, 3))
            for i, length in enumerate((4, 5, 6, 10, 11, 12))
        ]
        test = [sample(100 + i, length, torch.randn(3, 3))
                for i, length in enumerate((4, 8, 20))]
        out = evaluate_direction("A", train, "B", test, methods=("diag",),
                                  centers=("none",), rank=2)
        self.assertIsNotNone(out["length_edges_valid_length"])
        model = out["models"]["diag_none"]
        self.assertEqual(set(model["length_strata"]), {"short", "middle", "long"})
        counts = {k: v.get("n_sequences") for k, v in model["length_strata"].items()}
        self.assertEqual(counts, {"short": 1, "middle": 1, "long": 1})
        self.assertEqual(length_stratum(4, out["length_edges_valid_length"]), "short")

    def test_overlapping_sample_ids_fail_closed(self):
        train = [sample(0, 4, torch.randn(3, 3))]
        test = [sample(0, 4, torch.randn(3, 3))]
        with self.assertRaisesRegex(ValueError, "overlap"):
            evaluate_direction("A", train, "B", test,
                               methods=("diag",), centers=("none",))

    def test_sequence_rows_keep_global_eval_ids_and_length(self):
        row = {
            "r": torch.randn(5, 4),
            "energy": torch.rand(5),
            "batch_ids": torch.tensor([0, 0, 1, 1, 1]),
            "positions": torch.tensor([1, 3, 0, 2, 4]),
            "valid_lengths": torch.tensor([6, 5]),
            "n_rows": 5,
            "d": 4,
        }
        samples = sequence_samples_from_row(row, {"index_start": 256, "window": 8})
        self.assertEqual([s["sample_id"] for s in samples], [256, 257])
        self.assertEqual([s["length"] for s in samples], [6, 5])
        self.assertEqual([s["query_length"] for s in samples], [2, 3])
        self.assertTrue(torch.equal(samples[1]["positions"], torch.tensor([0, 2, 4])))


if __name__ == "__main__":
    unittest.main()

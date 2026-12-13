import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.probe_dual_teacher_geometry import (
    _scores,
    direct_z_baseline,
    fit_maps,
    mean_caption_teacher,
    prediction_error_decomposition,
)


class DualTeacherGeometryTests(unittest.TestCase):
    def test_fit_maps_predict_raw_teacher_coordinates_not_standardized(self):
        gen = torch.Generator().manual_seed(7)
        n, d, teacher_dim = 36, 5, 7
        x = torch.randn(n, d, generator=gen, dtype=torch.float64)
        y = x[:, :3] @ torch.randn(3, teacher_dim, generator=gen,
                                   dtype=torch.float64)
        # Deliberately large offset/scale so standardized predictions cannot
        # be mistaken for raw teacher coordinates.
        y = y * 8.0 + 12.0
        arrays = {"x": x, "teacher": y}
        train = torch.arange(0, 24)
        val = torch.arange(24, 30)
        test = torch.arange(30, 36)
        maps = fit_maps(arrays, train, val, test, "teacher", ["x"], [0.1, 1.0])
        result = maps["x"]
        self.assertGreater(result["r2_raw"], 0.99)
        self.assertGreater(result["self_vs_true"]["mean_top1"], 1.0 / 6.0)
        self.assertTrue(torch.allclose(result["center"], y[train].mean(0)))

    def test_refit_trainval_uses_all_fit_rows_and_same_holdout_truth(self):
        gen = torch.Generator().manual_seed(19)
        n, d, dy = 30, 4, 6
        x = torch.randn(n, d, generator=gen, dtype=torch.float64)
        y = x[:, :2] @ torch.randn(2, dy, generator=gen, dtype=torch.float64)
        arrays = {"x": x, "teacher": y}
        train, val, test = torch.arange(18), torch.arange(18, 24), torch.arange(24, 30)
        out = fit_maps(arrays, train, val, test, "teacher", ["x"], [1.0],
                       refit_trainval=True)["x"]
        self.assertTrue(out["refit_trainval"])
        self.assertEqual(out["fit_rows"], 24)
        self.assertTrue(torch.equal(out["true"], y[test]))
        self.assertEqual(out["pred"].shape, (6, dy))

    def test_direct_z_baseline_reports_same_holdout(self):
        gen = torch.Generator().manual_seed(3)
        arrays = {
            "image_source": torch.randn(20, 4, generator=gen),
            "text_source": torch.randn(20, 4, generator=gen),
            "image_prez": torch.randn(20, 4, generator=gen),
            "text_prez": torch.randn(20, 4, generator=gen),
        }
        out = direct_z_baseline(arrays, torch.arange(12), torch.arange(12, 20))
        self.assertEqual(out["image_source__VS__text_source"]
                         ["raw_cosine"]["n"], 8)

    def test_mean_caption_teacher_offsets_and_rejects_wrong_window(self):
        caps = torch.arange(60 * 2, dtype=torch.float64).reshape(60, 2)
        rows = torch.arange(3, 9).repeat_interleave(5)
        idx = torch.arange(5).repeat(6)
        mean = mean_caption_teacher(
            caps[15:45], rows, idx, row_offset=3, n=6)
        expected = caps[15:45].reshape(6, 5, 2).mean(1)
        self.assertTrue(torch.allclose(mean, expected))
        with self.assertRaises(ValueError):
            mean_caption_teacher(
                caps[15:45], rows, idx, row_offset=4, n=6)
        bad_idx = idx.clone()
        bad_idx[0], bad_idx[1] = bad_idx[1], bad_idx[0]
        with self.assertRaises(ValueError):
            mean_caption_teacher(
                caps[15:45], rows, bad_idx, row_offset=3, n=6)

    def test_error_decomposition_exact_and_oracle_perfect_for_perfect_maps(self):
        gen = torch.Generator().manual_seed(11)
        # Eight orthonormal rows in the zero-sum subspace of R^9 give
        # yy^T=I and y.mean(0)=0, so true-teacher retrieval is exactly 1.
        a = torch.randn(9, 8, generator=gen, dtype=torch.float64)
        a = a - a.mean(dim=0, keepdim=True)
        q, _ = torch.linalg.qr(a, mode="reduced")
        y = 4.0 * q.t()
        center = y.mean(0)
        # Perfect predictions: residuals are zero and true teacher retrieval
        # must be 1, including both directions.
        image = {"pred": y.clone(), "true": y.clone(), "center": center}
        text = {"pred": y.clone(), "true": y.clone(), "center": center}
        out = prediction_error_decomposition(image, text, permutations=1)
        self.assertLess(out["own_score_decomposition"]
                        ["reconstruction_max_abs_error"], 1e-10)
        self.assertEqual(out["true_true"]["mean_top1"], 1.0)
        self.assertEqual(out["full_pred_pred"]["mean_top1"], 1.0)
        self.assertEqual(out["residual_residual"]["i2t"]["top1_count"], 0)
        self.assertEqual(out["conditional_i2t"]["both_top1"]["n"], 8)

    def test_error_decomposition_rejects_misaligned_true_rows(self):
        y = torch.randn(4, 3, dtype=torch.float64)
        center = y.mean(0)
        image = {"pred": y, "true": y, "center": center}
        text = {"pred": y, "true": y.roll(1, 0), "center": center}
        with self.assertRaises(ValueError):
            prediction_error_decomposition(image, text, permutations=0)

    def test_centered_scores_use_supplied_center(self):
        a = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
        b = a.clone()
        raw = _scores(a, b, torch.zeros(2), mode="centered_dot")
        shifted = _scores(a, b, torch.tensor([10.0, 0.0]),
                          mode="centered_dot")
        self.assertFalse(torch.allclose(raw, shifted))


if __name__ == "__main__":
    unittest.main()

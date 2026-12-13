import unittest

import torch

from dev.audit_prediction_readout import (
    directional_rows, fit_affine, predict, retrieval, split_rows,
)


class PredictionReadoutDirectionTests(unittest.TestCase):
    def test_prediction_directions_are_target_not_source_modality(self):
        xi, xt, pi, pt = [torch.full((1, 1), float(i + 1)) for i in range(4)]
        rows = directional_rows(xi, xt, pi, pt)
        self.assertIs(rows["source"]["i2t"], xi)
        self.assertIs(rows["source"]["t2i"], xt)
        # pred_t predicts the text target from image context (i2t);
        # pred_i predicts the image target from text context (t2i).
        self.assertIs(rows["pred"]["i2t"], pt)
        self.assertIs(rows["pred"]["t2i"], pi)
        self.assertIs(rows["pred"]["dual_i"], pi)
        self.assertIs(rows["pred"]["dual_t"], pt)

    def test_split_is_disjoint_and_deterministic(self):
        a = split_rows(512)
        b = split_rows(512)
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)))
        joined = torch.cat(a)
        self.assertEqual(len(joined.unique()), 512)
        self.assertEqual([len(x) for x in a], [307, 102, 103])

    def test_retrieval_names_follow_query_direction(self):
        a = torch.eye(4)
        b = torch.eye(4).roll(1, dims=0)
        out = retrieval(a, b, torch.arange(4))
        self.assertEqual(out["a_to_b_top1"], 0)
        self.assertEqual(out["b_to_a_top1"], 0)
        self.assertEqual(out["a_to_b"]["n"], 4)
        self.assertIn("own_cos_mean", out["b_to_a"])

    def test_affine_fit_uses_only_selected_rows(self):
        # y=2x+1 on fit; a huge offset on held-out rows must not enter fit.
        x = torch.tensor([[0.], [1.], [2.], [100.]])
        y = 2 * x + 1
        w, b = fit_affine(x[:3], y[:3], 1e-8)
        pred = predict(x[3:], (w, b))
        self.assertAlmostEqual(float(pred), 201.0, places=3)


if __name__ == "__main__":
    unittest.main()

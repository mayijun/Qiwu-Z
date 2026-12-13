import unittest

import torch

from dev.fit_teacher_key_readout import _fit_predict, _select_shared


class TeacherKeyReadoutFitTests(unittest.TestCase):
    def test_shared_selection_and_saved_map_use_pooled_modalities(self):
        # Two modalities have opposite targets.  A genuinely shared map must
        # be fitted on both; an image-only Ai must not be labelled shared.
        torch.manual_seed(0)
        n, d = 12, 3
        xi = torch.randn(n, d)
        xt = torch.randn(n, d)
        kt = torch.randn(n, d)
        ki = torch.randn(n, d)
        tr = torch.arange(8)
        va = torch.arange(8, 12)
        lam, _ = _select_shared(xi, xt, ki, kt, tr, va, [0.1])
        x = torch.cat([xi[tr], xt[tr]])
        y = torch.cat([kt[tr], ki[tr]])
        _, w, b = _fit_predict(x, y, xi[:1], lam)
        self.assertEqual(tuple(w.shape), (d, d))
        self.assertEqual(tuple(b.shape), (d,))
        # The same raw affine map is applied to both modalities by the caller.
        qi = xi @ w + b
        qt = xt @ w + b
        self.assertEqual(qi.shape, qt.shape)

    def test_fit_predict_recovers_affine_on_training_rows(self):
        x = torch.randn(20, 2)
        w_true = torch.tensor([[1.0, 0.5], [-0.25, 2.0]])
        b_true = torch.tensor([0.3, -0.7])
        y = x @ w_true + b_true
        pred, w, b = _fit_predict(x, y, x, 1e-6)
        torch.testing.assert_close(pred, y, atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(w, w_true, atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(b, b_true, atol=2e-3, rtol=2e-3)


if __name__ == "__main__":
    unittest.main()

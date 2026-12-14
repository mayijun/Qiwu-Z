"""DEV §2.2.106 谱带投影（特征值地板）单元测试。"""

import unittest

import torch

from model.spectral_floor import spectral_floor


def _pr_over_d(x: torch.Tensor) -> float:
    c = x.float() - x.float().mean(0, keepdim=True)
    lam = torch.linalg.svdvals(c).pow(2)
    s = float(lam.sum())
    return float(s * s / (lam.pow(2).sum() * c.size(1))) if s > 0 else 0.0


class SpectralFloorTests(unittest.TestCase):
    def test_rel_zero_is_bitwise_identity(self):
        x = torch.randn(4, 16, 8)
        out, info = spectral_floor(x, rel=0.0)
        self.assertTrue(torch.equal(out, x))
        self.assertFalse(info["enabled"])

    def test_floor_guarantees_pr_and_preserves_mean(self):
        torch.manual_seed(0)
        d, n = 8, 6
        base = torch.randn(d)
        # rank-1 + 极小噪声：PR/d 很低
        y = torch.outer(torch.randn(n), base) + 1e-6 * torch.randn(n, d)
        x = y.unsqueeze(0)  # [1,n,d]
        rel = 0.25
        out, info = spectral_floor(x, rel=rel)
        pr = _pr_over_d(out[0])
        self.assertGreaterEqual(pr, rel ** 2 - 1e-6)
        self.assertAlmostEqual(float((out[0].mean(0) - x[0].mean(0)).abs().max()), 0.0, places=6)
        self.assertEqual(info["rows"], 1)
        self.assertGreater(info["frac_floored"], 0.0)

    def test_spectrum_after_projection_lies_in_band(self):
        torch.manual_seed(1)
        x = torch.randn(2, 12, 6)
        rel = 0.3
        out, _ = spectral_floor(x, rel=rel)
        for i in range(2):
            c = out[i] - out[i].mean(0, keepdim=True)
            lam = torch.linalg.eigvalsh((c.t() @ c) / c.size(0)).clamp_min(0)
            lam_max = float(lam[-1])
            self.assertGreaterEqual(float(lam[0]), rel * lam_max - 1e-5)
            self.assertLessEqual(lam_max, float(lam[-1]) + 1e-6)

    def test_invalid_rows_untouched(self):
        torch.manual_seed(2)
        x = torch.randn(1, 8, 4)
        valid = torch.tensor([[True, True, True, True, False, False, False, False]])
        out, info = spectral_floor(x, valid=valid, rel=0.5)
        self.assertTrue(torch.equal(out[0][~valid[0]], x[0][~valid[0]]))
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(info["rows"], 1)

    def test_gradient_is_finite_and_flows(self):
        torch.manual_seed(3)
        x = torch.randn(1, 10, 5, requires_grad=True)
        out, _ = spectral_floor(x, rel=0.4)
        out.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(float(x.grad.abs().sum()), 0.0)

    def test_rejects_bad_rel(self):
        with self.assertRaises(ValueError):
            spectral_floor(torch.randn(1, 4, 3), rel=-0.1)
        with self.assertRaises(ValueError):
            spectral_floor(torch.randn(1, 4, 3), rel=float("nan"))

    def test_2d_and_3d_shapes(self):
        x2 = torch.randn(8, 5)
        o2, i2 = spectral_floor(x2, rel=0.25)
        self.assertEqual(tuple(o2.shape), (8, 5))
        self.assertEqual(i2["rows"], 1)
        x3 = torch.randn(3, 8, 5)
        o3, i3 = spectral_floor(x3, rel=0.25)
        self.assertEqual(tuple(o3.shape), (3, 8, 5))
        self.assertEqual(i3["rows"], 3)


if __name__ == "__main__":
    unittest.main()

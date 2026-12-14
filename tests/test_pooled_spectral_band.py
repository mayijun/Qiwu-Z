"""DEV §2.2.111 池化谱带：闭式 PR、目标反解与实现约定测试。"""

import unittest

import torch

from model.pooled_spectral_band import PooledSpectralBand


def _pr_over_d(z: torch.Tensor) -> float:
    c = z.float() - z.float().mean(0, keepdim=True)
    lam = torch.linalg.svdvals(c).pow(2)
    s = float(lam.sum())
    return float(s * s / (lam.pow(2).sum() * c.size(1))) if s > 0 else 0.0


def _low_rank_rows(n=128, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(d, generator=g)
    return torch.outer(torch.randn(n, generator=g), base) + 0.01 * torch.randn(n, d, generator=g)


class PooledSpectralBandTests(unittest.TestCase):
    def test_disabled_is_identity(self):
        band = PooledSpectralBand(8, target_pr=0.0, min_rows=2, solve_every=1)
        z = torch.randn(4, 8)
        self.assertTrue(torch.equal(band.apply(z), z))
        info = band.solve()
        self.assertFalse(info["ready"])
        self.assertFalse(band.enabled)

    def test_solve_hits_target_and_preserves_mean(self):
        z = _low_rank_rows()
        band = PooledSpectralBand(8, target_pr=0.5, ridge_rel=0.0, min_rows=2, solve_every=1)
        band.observe(z)
        info = band.solve()
        self.assertTrue(info["ready"])
        self.assertGreater(info["t"], 0.0)
        self.assertLess(abs(info["pr_after"] - 0.5), 1e-6)
        out = band.apply(z)
        self.assertLess(abs(_pr_over_d(out) - 0.5), 2e-3)
        self.assertLess(float((out.mean(0) - z.mean(0)).abs().max()), 1e-5)

    def test_target_below_current_is_noop(self):
        z = _low_rank_rows(seed=1)
        band = PooledSpectralBand(8, target_pr=0.001, ridge_rel=0.0, min_rows=2, solve_every=1)
        band.observe(z)
        info = band.solve()
        self.assertEqual(info["t"], 0.0)
        self.assertLess(float((band.map - torch.eye(8)).abs().max()), 1e-8)
        self.assertLess(float((band.apply(z) - z).abs().max()), 1e-6)

    def test_rank_deficient_with_ridge_is_finite(self):
        z = torch.randn(4, 8)  # n < d：样本协方差秩亏
        band = PooledSpectralBand(8, target_pr=0.6, ridge_rel=0.1, min_rows=2, solve_every=1)
        band.observe(z)
        info = band.solve()
        self.assertTrue(info["ready"])
        self.assertTrue(torch.isfinite(band.map).all())
        out = band.apply(z)
        self.assertTrue(torch.isfinite(out).all())

    def test_should_solve_respects_rows_and_period(self):
        band = PooledSpectralBand(8, target_pr=0.5, min_rows=64, solve_every=25)
        band.observe(torch.randn(32, 8))
        self.assertFalse(band.should_solve(25))     # 行数不够
        band.observe(torch.randn(64, 8))
        self.assertFalse(band.should_solve(26))     # 周期不到
        self.assertTrue(band.should_solve(50))

    def test_state_dict_roundtrip(self):
        z = _low_rank_rows(seed=2)
        band = PooledSpectralBand(8, target_pr=0.4, ridge_rel=0.0, min_rows=2, solve_every=1)
        band.observe(z)
        band.solve()
        other = PooledSpectralBand(8, target_pr=0.4, ridge_rel=0.0, min_rows=2, solve_every=1)
        other.load_state_dict(band.state_dict())
        self.assertTrue(torch.equal(other.map, band.map))
        self.assertTrue(torch.equal(other.mu, band.mu))
        self.assertEqual(int(other.n), int(band.n))
        self.assertTrue(bool(other.ready))

    def test_apply_matches_closed_form_spectrum(self):
        z = _low_rank_rows(n=256, d=8, seed=3)
        band = PooledSpectralBand(8, target_pr=0.7, ridge_rel=0.0, min_rows=2, solve_every=1)
        band.observe(z)
        band.solve()
        out = band.apply(z)
        # 变换后的经验谱应等于 (1-t)λ + t λ̄（Reinhard 收缩）
        c0 = z - z.mean(0, keepdim=True)
        lam0 = torch.linalg.svdvals(c0).pow(2) / z.size(0)
        lam1 = torch.linalg.svdvals(out - out.mean(0, keepdim=True)).pow(2) / z.size(0)
        lam_bar = float(lam0.mean())
        t = float(band.shrink_t)
        expected = (1.0 - t) * lam0.flip(0) + t * lam_bar
        err = float((lam1.flip(0) - expected).abs().max())
        self.assertLess(err, 5e-3)


if __name__ == "__main__":
    unittest.main()

"""几何塌缩类型学与共享谱/R² 原语的有限见证/边界测试（DEV §2.2.346）。

只断言与具体 ckpt/run/数据无关的有限样本代数、守卫与 JSON 字段兼容：
好见证 z=s（PR=1、R²=1）、常值零迹守卫、同 PR/能量正交坏码、二维各向同性
噪声（PR=2、任意线性读数 R²=0）、n=1/n=2/零迹/相对迹守卫/未归一化/负特征值
边界、descriptive 方向与 principal-angle 秩/支撑报告。
"""
from __future__ import annotations

import math
import unittest

import torch

from dev.common import ce_triple, geometry, psco_diag, retrieval_geometry, stats
from dev import toy_token_anchor


def _full_ols_r2(z: torch.Tensor, target: torch.Tensor) -> float:
    """全样本中心化 OLS R²（用于验证 Lean 有限见证的精确代数）。"""
    zc = z.double() - z.double().mean(dim=0, keepdim=True)
    tc = target.double() - target.double().mean(dim=0, keepdim=True)
    w = torch.linalg.lstsq(zc, tc).solution
    resid = tc - zc @ w
    return float(1.0 - resid.square().sum() / tc.square().sum().clamp_min(1e-12))


class GeometryTypologyTest(unittest.TestCase):
    def test_good_scalar_copy_is_good_geometry_collapse(self):
        s = torch.tensor([[1.0], [1.0], [-1.0], [-1.0]], dtype=torch.float64)
        spec = geometry.spectrum_report(s)
        self.assertTrue(spec['valid'])
        self.assertAlmostEqual(spec['participation_ratio'], 1.0, places=12)
        self.assertAlmostEqual(spec['pr_over_d'], 1.0, places=12)
        self.assertAlmostEqual(spec['trace'], 1.0, places=12)
        self.assertAlmostEqual(spec['min_eigenvalue_raw'], 1.0, places=12)
        self.assertEqual(spec['negative_eigenvalues'], 0)

        r2 = geometry.held_out_linear_r2(s, s, ridge=0.0, seed=1, min_n=2)
        self.assertTrue(r2['valid'], r2)
        self.assertAlmostEqual(r2['r2'], 1.0, places=10)

        typ = geometry.collapse_typology(
            s, s, sufficient_n=4, pr_low=1.0, r2_high=0.9, ridge=0.0, seed=1,
        )
        self.assertEqual(typ['typology'], 'GOOD_GEOMETRY_COLLAPSE')
        self.assertIn('LOW_PR_HIGH_R2', typ['reason_codes'])
        self.assertAlmostEqual(typ['linear_r2'], 1.0, places=10)
        self.assertAlmostEqual(typ['order'], 1.0, places=10)

    def test_constant_collapse_guarded_and_no_decoder_gain(self):
        c = torch.ones(8, 4, dtype=torch.float64)
        spec = geometry.spectrum_report(c)
        self.assertFalse(spec['valid'])
        self.assertEqual(spec['reason'], 'ZERO_TRACE')
        target = torch.tensor([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0], dtype=torch.float64).reshape(-1, 1)
        typ = geometry.collapse_typology(c, target, ridge=1e-8, seed=0)
        self.assertEqual(typ['typology'], 'BAD_CONSTANT_COLLAPSE')
        self.assertIn('INVALID_ZERO_TRACE', typ['reason_codes'])
        self.assertTrue(typ['constant_collapse'])
        self.assertLessEqual(typ['linear_r2'], 0.0 + 1e-9)
        # 未中心化 second moment 仍可报告，但相对迹守卫与中心化视图分开
        raw = geometry.spectrum_report(c, center=False)
        self.assertTrue(raw['valid'])
        self.assertAlmostEqual(raw['trace'], 4.0, places=12)

    def test_same_pr_same_energy_good_vs_orthogonal_noise(self):
        s = torch.tensor([[1.0], [1.0], [-1.0], [-1.0]], dtype=torch.float64)
        bad = torch.tensor([[1.0], [-1.0], [1.0], [-1.0]], dtype=torch.float64)
        spec_good = geometry.spectrum_report(s)
        spec_bad = geometry.spectrum_report(bad)
        self.assertAlmostEqual(spec_good['trace'], spec_bad['trace'], places=12)
        self.assertAlmostEqual(spec_good['participation_ratio'], spec_bad['participation_ratio'], places=12)
        self.assertAlmostEqual(spec_good['participation_ratio'], 1.0, places=12)
        self.assertAlmostEqual(_full_ols_r2(s, s), 1.0, places=12)
        self.assertAlmostEqual(_full_ols_r2(bad, s), 0.0, places=12)

        good_typ = geometry.collapse_typology(
            s, s, sufficient_n=4, pr_low=1.0, r2_high=0.9, ridge=0.0, seed=1,
        )
        bad_typ = geometry.collapse_typology(
            bad, s, sufficient_n=4, pr_low=1.0, r2_high=0.9, ridge=0.0, seed=1,
        )
        self.assertEqual(good_typ['typology'], 'GOOD_GEOMETRY_COLLAPSE')
        self.assertNotEqual(bad_typ['typology'], 'GOOD_GEOMETRY_COLLAPSE')
        self.assertEqual(bad_typ['participation_ratio'], good_typ['participation_ratio'])

    def test_isotropic_2d_noise_high_pr_zero_info(self):
        s = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)
        u = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float64)
        v = torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float64)
        z = torch.stack([u, v], dim=1)
        spec = geometry.spectrum_report(z)
        self.assertTrue(spec['valid'])
        self.assertAlmostEqual(spec['participation_ratio'], 2.0, places=12)
        self.assertAlmostEqual(spec['trace'], 2.0, places=12)
        for w0, w1 in ((1.0, 0.0), (0.0, 1.0), (0.7, -1.3), (-2.0, 0.4)):
            readout = (w0 * u + w1 * v).reshape(-1, 1)
            if float(readout.square().sum()) > 1e-12:
                self.assertAlmostEqual(_full_ols_r2(readout, s.reshape(-1, 1)), 0.0, places=12)
        typ = geometry.collapse_typology(
            z, s.reshape(-1, 1), sufficient_n=4, pr_low=1.5, r2_high=0.5,
            ridge=1e-8, seed=1,
        )
        self.assertEqual(typ['typology'], 'BAD_NOISE_HIGH_PR')
        self.assertIn('HIGH_PR_LOW_R2', typ['reason_codes'])
        self.assertLess(typ['linear_r2'], 0.5)

    def test_boundaries_n1_n2_zero_trace_relative_guard_scale_and_negative_eigs(self):
        # n=1
        x1 = torch.ones(1, 3, dtype=torch.float64)
        self.assertEqual(geometry.spectrum_report(x1)['reason'], 'N_LT_2_OR_EMPTY')
        self.assertFalse(geometry.held_out_linear_r2(x1, torch.ones(1, 1), min_n=1)['valid'])
        self.assertEqual(geometry.collapse_typology(x1, torch.ones(1, 1))['typology'], 'INVALID_LOW_N')

        # n=2: 可计算但记录退化标记；sufficient_n 显式不足时判 INVALID_LOW_N
        x2 = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=torch.float64)
        spec2 = geometry.spectrum_report(x2, n_eff=1.5)
        self.assertTrue(spec2['valid'])
        self.assertEqual(spec2['rank_cap'], 1)
        self.assertTrue(spec2['degeneracy']['n_le_2'])
        self.assertTrue(spec2['degeneracy']['rank_cap_lt_d'])
        self.assertTrue(spec2['degeneracy']['n_eff_lt_2'])
        self.assertEqual(geometry.collapse_typology(x2, x2[:, :1], min_n=3)['typology'], 'INVALID_LOW_N')

        # 零迹（常值）
        c = torch.ones(6, 3, dtype=torch.float64)
        self.assertEqual(geometry.spectrum_report(c)['reason'], 'ZERO_TRACE')
        # 相对迹守卫：大幅共模 + 极小中心化变化
        xr = 1e6 + 1e-6 * torch.arange(32, dtype=torch.float64).reshape(8, 4)
        rel = geometry.spectrum_report(xr)
        self.assertFalse(rel['valid'])
        self.assertEqual(rel['reason'], 'TRACE_BELOW_RELATIVE_TOL')

        # 未归一化尺度不变：PR 不变、trace 按 c^2 缩放、R² 近似不变
        s = torch.tensor([[1.0], [1.0], [-1.0], [-1.0]], dtype=torch.float64)
        scaled = 10.0 * s
        sp = geometry.spectrum_report(s)
        sp10 = geometry.spectrum_report(scaled)
        self.assertAlmostEqual(sp['participation_ratio'], sp10['participation_ratio'], places=12)
        self.assertAlmostEqual(sp10['trace'], 100.0 * sp['trace'], places=10)
        r1 = geometry.held_out_linear_r2(s, s, ridge=0.0, seed=1, min_n=2)['r2']
        r10 = geometry.held_out_linear_r2(scaled, scaled, ridge=0.0, seed=1, min_n=2)['r2']
        self.assertAlmostEqual(r1, r10, places=10)

        # 原始负特征值与负质量不再被 clamp_min(0) 隐藏
        cov = torch.tensor([[1.0, 0.0], [0.0, -0.25]], dtype=torch.float64)
        nr = geometry.spectrum_from_covariance(cov)
        self.assertTrue(nr['valid'])
        self.assertAlmostEqual(nr['min_eigenvalue_raw'], -0.25, places=12)
        self.assertEqual(nr['negative_eigenvalues'], 1)
        self.assertAlmostEqual(nr['negative_mass'], 0.25, places=12)
        self.assertAlmostEqual(nr['negative_mass_over_abs_spectral_mass'], 0.2, places=12)
        self.assertGreaterEqual(nr['psd_negative_count_above_tolerance'], 1)
        old = stats.covariance_spectrum(cov * 4.0, 4)
        self.assertTrue(old['valid'])
        self.assertAlmostEqual(old['min_eigenvalue'], -0.25, places=12)
        self.assertAlmostEqual(old['negative_mass'], 0.25, places=12)

    def test_descriptive_directions_for_spectrum_shape_metrics(self):
        for name in ce_triple.SPECTRUM_DESCRIPTIVE_METRICS:
            self.assertEqual(ce_triple.METRIC_DEFAULT_DIRECTION[name], 'descriptive', name)
        self.assertEqual(ce_triple.METRIC_DEFAULT_DIRECTION['paired_ce'], 'lower_is_better')
        self.assertEqual(ce_triple.METRIC_DEFAULT_DIRECTION['retrieval_top1'], 'higher_is_better')
        self.assertEqual(ce_triple.METRIC_DEFAULT_DIRECTION['centered_rms_over_mean_norm'], 'higher_is_better')
        self.assertEqual(ce_triple.METRIC_DEFAULT_DIRECTION['mean_energy_fraction'], 'lower_is_better')
        self.assertNotIn('descriptive', ce_triple.DIRECTIONS)

    def test_shared_pr_implementations_and_manifold_candidate_flag(self):
        g = torch.Generator().manual_seed(0)
        x = torch.randn(40, 6, generator=g, dtype=torch.float64)
        direct = geometry.spectrum_report(x, center=True, topk=())
        energy = retrieval_geometry.energy_diagnostics(x)
        self.assertTrue(energy['valid'])
        self.assertAlmostEqual(energy['centered_pr'], direct['participation_ratio'], places=12)
        self.assertAlmostEqual(energy['centered_pr_over_d'], direct['pr_over_d'], places=12)
        self.assertAlmostEqual(toy_token_anchor.pr_over_d(x), direct['pr_over_d'], places=6)
        self.assertAlmostEqual(
            toy_token_anchor.pr_over_d(x),
            geometry.spectrum_report(x.float(), center=True, topk=())['pr_over_d'],
            places=12,
        )
        self.assertAlmostEqual(psco_diag._pr_over_d(x), direct['pr_over_d'], places=12)
        rg = stats.representation_geometry(x)
        self.assertTrue(rg['valid'])
        self.assertAlmostEqual(rg['participation_ratio'], direct['participation_ratio'], places=10)
        self.assertIn('negative_mass', rg)

        membership = torch.zeros(40, 3, dtype=torch.bool)
        for k in range(3):
            membership[k::3, k] = True
        no_cand = geometry.manifold_audit(x, membership, ['a', 'b', 'c'], min_samples=4, folds=4, seed=0)
        self.assertIn('ridge_macro_auc', no_cand)
        self.assertNotIn('nc1', no_cand)
        self.assertFalse(no_cand['candidate_readout']['evaluated'])
        with_cand = geometry.manifold_audit(
            x, membership, ['a', 'b', 'c'], min_samples=4, folds=4, seed=0,
            candidate_pr_low=1.0, candidate_auc_high=0.5, candidate_min_n=12,
        )
        self.assertTrue(with_cand['candidate_readout']['evaluated'])
        self.assertIn(with_cand['candidate_readout']['flag'], (True, False))
        self.assertEqual(with_cand['candidate_readout']['thresholds']['pr_low'], 1.0)

    def test_principal_angle_alignment_reports_rank_and_support(self):
        g = torch.Generator().manual_seed(1)
        latent = torch.randn(64, 3, generator=g, dtype=torch.float64)
        proj = torch.randn(3, 6, generator=g, dtype=torch.float64)
        a = latent @ proj + 0.05 * torch.randn(64, 6, generator=g, dtype=torch.float64)
        b = latent @ proj + 0.05 * torch.randn(64, 6, generator=g, dtype=torch.float64)
        pa = geometry.principal_angle_alignment(a, b, rank=3)
        self.assertTrue(pa['valid'])
        self.assertEqual(pa['x_rank'], 3)
        self.assertEqual(pa['y_rank'], 3)
        self.assertGreater(pa['x_support_energy_fraction'], 0.0)
        self.assertLessEqual(pa['x_support_energy_fraction'], 1.0)
        self.assertGreater(pa['mean_principal_cosine'], 0.9)
        auto = geometry.principal_angle_alignment(a, b, energy_threshold=0.99)
        self.assertTrue(auto['valid'])
        self.assertGreaterEqual(auto['x_rank'], 1)
        self.assertGreaterEqual(auto['y_rank'], 1)
        # sample 模式：同 N，不同 d
        same = torch.cat([a[:, :2], b[:, :3]], dim=1)
        ps = geometry.principal_angle_alignment(a, same, subspace='sample', rank=2)
        self.assertTrue(ps['valid'])
        self.assertEqual(ps['x_rank'], 2)


if __name__ == '__main__':
    unittest.main()

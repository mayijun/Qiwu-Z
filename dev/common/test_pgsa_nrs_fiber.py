"""PGSA-NRS fiber-preserving extension tests (opt-in; defaults preserve legacy path).

Run: uv run python dev/common/test_pgsa_nrs_fiber.py
"""

import unittest

import torch

from model.config import build_config
from model.optin.pgsa_nrs import (
    PGSANRSState,
    pgsa_coupling_proxy,
    pgsa_fiber_share_penalties,
    pgsa_nrs_loss,
)


class TestPgsaFiberExtensions(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        b, l, d = 2, 4, 6
        self.img_anchor = torch.randn(b, d)
        self.txt_anchor = torch.randn(b, d)
        self.img_tokens = torch.randn(b, l, d)
        self.txt_tokens = torch.randn(b, l, d)
        self.valid_i = torch.ones(b, l, dtype=torch.bool)
        self.valid_t = torch.ones(b, l, dtype=torch.bool)
        self.base = dict(
            pgsa_nrs_enabled=True,
            pgsa_nrs_align_weight=0.3,
            pgsa_nrs_noise_weight=0.2,
            pgsa_nrs_lambda=0.5,
            pgsa_nrs_anneal_steps=0,
            pgsa_nrs_semantic_rank=2,
            pgsa_nrs_noise_rank=2,
            pgsa_nrs_update_every=1,
        )

    def _state(self):
        st = PGSANRSState(
            6, ema_decay=0.9, gamma=2.0, gate_ema_beta=0.9,
            semantic_rank=2, noise_rank=2, update_every=1)
        st.observe(self.img_anchor, self.txt_anchor,
                   self.img_tokens, self.valid_i,
                   self.txt_tokens, self.valid_t)
        return st

    def test_legacy_default_path_unchanged(self):
        cfg = build_config("tiny", **self.base)
        st = self._state()
        out = pgsa_nrs_loss(
            st, cfg, self.img_anchor, self.txt_anchor,
            self.img_tokens, self.valid_i,
            self.txt_tokens, self.valid_t,
            step=0, training=False)
        info = out["info"]
        self.assertTrue(bool(st.basis_valid.item()))
        self.assertAlmostEqual(
            info["pgsa_nrs_noise_classic"], info["pgsa_nrs_noise"], places=7)
        self.assertEqual(info["pgsa_nrs_fiber_target"], 0.0)
        self.assertEqual(info["pgsa_nrs_fiber_noncollapse"], 0.0)
        self.assertEqual(info["pgsa_nrs_coupling"], 0.0)
        self.assertEqual(info["pgsa_nrs_coupling_proxy"], 0.0)
        self.assertEqual(info["pgsa_nrs_fiber_calibrated"], 0.0)
        self.assertAlmostEqual(
            info["pgsa_nrs_fiber_target_share_eff"],
            info["pgsa_nrs_fiber_target_share"])
        self.assertAlmostEqual(
            info["pgsa_nrs_fiber_floor_share_eff"],
            info["pgsa_nrs_fiber_floor_share"])
        self.assertGreaterEqual(info["pgsa_nrs_fiber_cov_trace"], 0.0)
        self.assertGreaterEqual(info["pgsa_nrs_semantic_cov_trace"], 0.0)
        self.assertGreaterEqual(info["pgsa_nrs_residual_energy_trace"], 0.0)

    def test_fiber_regularizers_and_coupling_are_active_and_finite(self):
        cfg = build_config(
            "tiny",
            **{
                **self.base,
                "pgsa_nrs_fiber_target_weight": 1.0,
                "pgsa_nrs_fiber_target_share": 0.5,
                "pgsa_nrs_fiber_noncollapse_weight": 0.7,
                "pgsa_nrs_fiber_floor_share": 0.4,
                "pgsa_nrs_coupling_weight": 0.3,
            })
        st = self._state()
        out = pgsa_nrs_loss(
            st, cfg, self.img_anchor, self.txt_anchor,
            self.img_tokens, self.valid_i,
            self.txt_tokens, self.valid_t,
            step=0, training=False)
        info = out["info"]
        self.assertTrue(torch.isfinite(out["total"]))
        self.assertGreaterEqual(info["pgsa_nrs_coupling_proxy"], 0.0)
        self.assertLessEqual(info["pgsa_nrs_coupling_proxy"], 1.0)
        self.assertGreaterEqual(info["pgsa_nrs_fiber_target"], 0.0)
        self.assertGreaterEqual(info["pgsa_nrs_fiber_noncollapse"], 0.0)
        self.assertGreaterEqual(info["pgsa_nrs_coupling"], 0.0)

    def test_fiber_penalty_bounds(self):
        share = torch.tensor(0.2)
        ft, fnc = pgsa_fiber_share_penalties(
            share, target_weight=2.0, target_share=0.5,
            noncollapse_weight=3.0, floor_share=0.4)
        self.assertAlmostEqual(float(ft), 2.0 * 0.3 ** 2, places=6)
        self.assertAlmostEqual(float(fnc), 3.0 * 0.2 ** 2, places=6)
        ft0, fnc0 = pgsa_fiber_share_penalties(
            torch.tensor(0.5), 0.0, 0.5, 0.0, 0.4)
        self.assertEqual(float(ft0), 0.0)
        self.assertEqual(float(fnc0), 0.0)

    def test_coupling_proxy_bounded_and_metric_path(self):
        rows = self.txt_tokens.reshape(-1, 6)
        sem = torch.eye(6)[:, :2]
        noi = torch.eye(6)[:, 2:4]
        val = pgsa_coupling_proxy(rows, sem, noi)
        self.assertIsNotNone(val)
        self.assertGreaterEqual(float(val), 0.0)
        self.assertLessEqual(float(val), 1.0)
        g = torch.diag(torch.tensor([1.0, 2.0, 1.5, 0.5, 1.0, 1.0]))
        val_g = pgsa_coupling_proxy(rows, sem, noi, metric=g)
        self.assertIsNotNone(val_g)
        self.assertGreaterEqual(float(val_g), 0.0)
        self.assertLessEqual(float(val_g), 1.0)
        zero = torch.zeros_like(rows)
        self.assertEqual(float(pgsa_coupling_proxy(zero, sem, noi)), 0.0)
        self.assertIsNone(pgsa_coupling_proxy(None, sem, noi))

    def test_fiber_calibration_target_ge_floor_and_collapse_anchor(self):
        cfg = build_config(
            "tiny",
            **{
                **self.base,
                "pgsa_nrs_fiber_target_weight": 0.5,
                "pgsa_nrs_fiber_target_share": 0.05,
                "pgsa_nrs_fiber_noncollapse_weight": 0.5,
                "pgsa_nrs_fiber_floor_share": 0.1,
                "pgsa_nrs_coupling_weight": 0.2,
                "pgsa_nrs_fiber_calibrate_enabled": True,
                "pgsa_nrs_fiber_calibrate_decay": 0.5,
                "pgsa_nrs_fiber_calibrate_min_share": 0.02,
            })
        st = PGSANRSState(
            6, ema_decay=0.9, gamma=2.0, gate_ema_beta=0.9,
            semantic_rank=2, noise_rank=2, update_every=1,
            fiber_calibrate_enabled=True, fiber_calibrate_decay=0.5,
            fiber_calibrate_min_share=0.02)
        st.observe(self.img_anchor, self.txt_anchor,
                   self.img_tokens, self.valid_i,
                   self.txt_tokens, self.valid_t)
        out = pgsa_nrs_loss(
            st, cfg, self.img_anchor, self.txt_anchor,
            self.img_tokens, self.valid_i,
            self.txt_tokens, self.valid_t, step=0, training=True)
        info = out["info"]
        self.assertEqual(info["pgsa_nrs_fiber_calibrated"], 1.0)
        self.assertAlmostEqual(info["pgsa_nrs_fiber_target_share"], 0.05)
        self.assertAlmostEqual(info["pgsa_nrs_fiber_floor_share"], 0.1)
        self.assertGreaterEqual(info["pgsa_nrs_fiber_target_share_eff"],
                                info["pgsa_nrs_fiber_floor_share_eff"])
        self.assertGreaterEqual(info["pgsa_nrs_fiber_share_ref"], 0.02)
        self.assertEqual(info["pgsa_nrs_fiber_share_ref_updates"], 1)
        self.assertGreaterEqual(info["pgsa_nrs_fiber_cov_trace"], 0.0)
        self.assertTrue(torch.isfinite(out["total"]))
        # 塌缩 share=0 仍被正下界 clamp 锚住，参考不会被拉低到 0。
        zero_tokens = torch.zeros_like(self.img_tokens)
        out_zero = pgsa_nrs_loss(
            st, cfg, self.img_anchor, self.txt_anchor,
            zero_tokens, self.valid_i, zero_tokens, self.valid_t,
            step=1, training=True)
        info_z = out_zero["info"]
        self.assertGreaterEqual(info_z["pgsa_nrs_fiber_share_ref"], 0.02)
        self.assertGreaterEqual(info_z["pgsa_nrs_fiber_target_share_eff"],
                                info_z["pgsa_nrs_fiber_floor_share_eff"])
        self.assertGreaterEqual(info_z["pgsa_nrs_fiber_share_ref_updates"], 2)
        self.assertGreaterEqual(info_z["pgsa_nrs_fiber_noncollapse"], 0.0)
        self.assertTrue(torch.isfinite(out_zero["total"]))

    def test_config_validation_rejects_invalid_new_fields(self):
        with self.assertRaises(ValueError):
            build_config("tiny", **{
                **self.base, "pgsa_nrs_fiber_target_weight": -0.1})
        with self.assertRaises(ValueError):
            build_config("tiny", **{
                **self.base, "pgsa_nrs_fiber_target_share": 1.2})
        with self.assertRaises(ValueError):
            build_config("tiny", **{
                **self.base, "pgsa_nrs_fiber_floor_share": -0.1})
        with self.assertRaises(ValueError):
            build_config("tiny", **{
                **self.base, "pgsa_nrs_coupling_weight": -1.0})
        with self.assertRaises(ValueError):
            build_config("tiny", **{
                **self.base,
                "pgsa_nrs_fiber_calibrate_enabled": True,
                "pgsa_nrs_fiber_calibrate_min_share": 0.0})
        with self.assertRaises(ValueError):
            build_config("tiny", **{
                **self.base, "pgsa_nrs_fiber_calibrate_decay": 0.0})
        with self.assertRaises(ValueError):
            build_config("tiny", pgsa_nrs_enabled=False,
                         pgsa_nrs_fiber_calibrate_enabled=True)
        cfg_cal = build_config("tiny", **{
            **self.base, "pgsa_nrs_fiber_calibrate_enabled": True,
            "pgsa_nrs_fiber_calibrate_decay": 0.5,
            "pgsa_nrs_fiber_calibrate_min_share": 0.02})
        self.assertTrue(cfg_cal.pgsa_nrs_fiber_calibrate_enabled)

    def test_metric_head_bounds_fallback_and_gradients(self):
        cfg = build_config(
            "tiny",
            **{
                **self.base,
                "pgsa_nrs_metric_head_enabled": True,
                "pgsa_nrs_metric_head_hidden": 8,
                "pgsa_nrs_metric_head_cond_max": 25.0,
            })
        st = PGSANRSState(
            6, ema_decay=0.9, gamma=2.0, gate_ema_beta=0.9,
            semantic_rank=2, noise_rank=2, update_every=1,
            metric_head_enabled=True, metric_head_hidden=8,
            metric_head_cond_max=25.0)
        st.observe(self.img_anchor, self.txt_anchor,
                   self.img_tokens, self.valid_i,
                   self.txt_tokens, self.valid_t)
        ia = self.img_anchor.clone().requires_grad_(True)
        ta = self.txt_anchor.clone().requires_grad_(True)
        it = self.img_tokens.clone().requires_grad_(True)
        tt = self.txt_tokens.clone().requires_grad_(True)
        out = pgsa_nrs_loss(
            st, cfg, ia, ta, it, self.valid_i, tt, self.valid_t,
            step=0, training=False)
        info = out["info"]
        self.assertEqual(info["pgsa_nrs_metric_head"], 1.0)
        self.assertAlmostEqual(info["pgsa_nrs_metric_trace"], 6.0, places=5)
        self.assertLessEqual(info["pgsa_nrs_metric_cond_max"], 25.0 + 1e-4)
        self.assertGreater(info["pgsa_nrs_metric_diag_min"], 0.0)
        out["total"].backward()
        grads = [p.grad for p in st.metric_head.parameters()
                 if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))
        self.assertTrue(any(float(g.abs().sum()) > 0.0 for g in grads))

        # 非有限 anchor 行 fail-closed 回退单位阵。
        bad_i = ia.detach().clone()
        bad_i[0, 0] = float("nan")
        m = st.metric_head(
            bad_i, ta.detach(),
            img_tokens=it.detach(), valid_i=self.valid_i,
            txt_tokens=tt.detach(), valid_t=self.valid_t)
        eye = torch.eye(6)
        torch.testing.assert_close(m[0], eye, atol=1e-6, rtol=0.0)
        diag = torch.diagonal(m[1])
        self.assertAlmostEqual(float(diag.detach().sum()), 6.0, places=5)
        self.assertLessEqual(
            float(diag.detach().max() / diag.detach().min()), 25.0 + 1e-4)

    def test_metric_head_config_validation(self):
        with self.assertRaises(ValueError):
            build_config("tiny", **{
                **self.base,
                "pgsa_nrs_metric_head_enabled": True,
                "pgsa_nrs_metric_head_cond_max": 1.0})
        with self.assertRaises(ValueError):
            build_config("tiny", **{
                **self.base,
                "pgsa_nrs_metric_head_enabled": True,
                "pgsa_nrs_metric_head_hidden": 0})
        with self.assertRaises(ValueError):
            build_config("tiny", pgsa_nrs_enabled=False,
                         pgsa_nrs_metric_head_enabled=True)

    def test_metric_head_bf16_nonidentity_gradient_and_update(self):
        """E053 bugfix 回归：bf16 权重下 G_theta 不得被误判为单位阵而零梯度。"""
        from model.optin.geometry import is_identity_metric, metric_cosine

        cfg = build_config(
            "tiny",
            **{
                **self.base,
                "pgsa_nrs_metric_head_enabled": True,
                "pgsa_nrs_metric_head_hidden": 8,
                "pgsa_nrs_metric_head_cond_max": 25.0,
            })
        st = PGSANRSState(
            6, ema_decay=0.9, gamma=2.0, gate_ema_beta=0.9,
            semantic_rank=2, noise_rank=2, update_every=1,
            metric_head_enabled=True, metric_head_hidden=8,
            metric_head_cond_max=25.0)
        st.metric_head = st.metric_head.to(torch.bfloat16)
        st.observe(self.img_anchor, self.txt_anchor,
                   self.img_tokens, self.valid_i,
                   self.txt_tokens, self.valid_t)
        out = pgsa_nrs_loss(
            st, cfg, self.img_anchor, self.txt_anchor,
            self.img_tokens, self.valid_i,
            self.txt_tokens, self.valid_t,
            step=0, training=False)
        info = out["info"]
        self.assertGreater(info["pgsa_nrs_metric_dev_max"], 1e-4)
        self.assertGreater(info["pgsa_nrs_metric_cond_max"], 1.0 + 1e-4)
        self.assertEqual(info["pgsa_nrs_metric_out_weight_norm"], 0.0)
        out["total"].backward()
        wgrad = st.metric_head.out_proj.weight.grad
        self.assertIsNotNone(wgrad)
        self.assertTrue(bool(torch.isfinite(wgrad).all()))
        self.assertGreater(float(wgrad.float().abs().sum()), 0.0)
        # 一次更新后 out_proj.weight 必须离开零初始化。
        with torch.no_grad():
            st.metric_head.out_proj.weight.sub_(
                wgrad * torch.tensor(0.5, dtype=wgrad.dtype))
        m_after = st.metric_head(
            self.img_anchor, self.txt_anchor,
            img_tokens=self.img_tokens, valid_i=self.valid_i,
            txt_tokens=self.txt_tokens, valid_t=self.valid_t)
        self.assertTrue(isinstance(m_after, torch.Tensor))
        md = torch.diagonal(m_after.detach().float(), dim1=-2, dim2=-1)
        self.assertGreater(float((md - 1.0).abs().max()), 1e-4)
        self.assertGreater(float(torch.diagonal(m_after.detach()).sum()), 0.0)

        # requires_grad 的恒等度量也必须走可微通用分支。
        g = torch.eye(6, requires_grad=True)
        a, b = self.img_anchor.clone(), self.txt_anchor.clone()
        self.assertFalse(is_identity_metric(g, 6))
        cos = metric_cosine(a, b, metric=g)
        cos.sum().backward()
        self.assertIsNotNone(g.grad)
        self.assertTrue(bool(torch.isfinite(g.grad).all()))
        self.assertGreater(float(g.grad.abs().sum()), 0.0)

    def test_fiber_floor_active_diagnostics(self):
        cfg = build_config(
            "tiny",
            **{
                **self.base,
                "pgsa_nrs_fiber_noncollapse_weight": 1.0,
                "pgsa_nrs_fiber_floor_share": 0.95,
            })
        st = self._state()
        out = pgsa_nrs_loss(
            st, cfg, self.img_anchor, self.txt_anchor,
            self.img_tokens, self.valid_i,
            self.txt_tokens, self.valid_t,
            step=0, training=False)
        info = out["info"]
        self.assertEqual(info["pgsa_nrs_fiber_floor_active"], 1.0)
        self.assertGreater(info["pgsa_nrs_fiber_floor_gap"], 0.0)
        self.assertGreater(info["pgsa_nrs_fiber_noncollapse"], 0.0)

    def test_b1_gradients_finite(self):
        cfg = build_config(
            "tiny",
            **{
                **self.base,
                "pgsa_nrs_fiber_target_weight": 0.5,
                "pgsa_nrs_fiber_target_share": 0.1,
                "pgsa_nrs_fiber_noncollapse_weight": 0.5,
                "pgsa_nrs_fiber_floor_share": 0.05,
                "pgsa_nrs_coupling_weight": 0.5,
            })
        st = PGSANRSState(
            6, ema_decay=0.9, gamma=2.0, gate_ema_beta=0.9,
            semantic_rank=2, noise_rank=2, update_every=1)
        ia = self.img_anchor[:1].clone().requires_grad_(True)
        ta = self.txt_anchor[:1].clone().requires_grad_(True)
        it = self.img_tokens[:1].clone().requires_grad_(True)
        tt = self.txt_tokens[:1].clone().requires_grad_(True)
        out = pgsa_nrs_loss(
            st, cfg, ia, ta, it, torch.ones(1, 4, dtype=torch.bool),
            tt, torch.ones(1, 4, dtype=torch.bool), step=0, training=True)
        out["total"].backward()
        for t in (ia, ta, it, tt):
            self.assertIsNotNone(t.grad)
            self.assertTrue(torch.isfinite(t.grad).all())


if __name__ == "__main__":
    unittest.main()

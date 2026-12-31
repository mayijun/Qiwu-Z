"""SPT 语义目标 + decoder 侧 fiber 细节流测试（DEV §2.2.329，opt-in）。

Run: PYTHONPATH=. uv run python dev/common/test_spt_fiber_decoder.py
"""

import unittest

import torch

from model.config import build_config
from model.optin.spt_fiber_decoder import (
    SptFiberDecoder,
    fiber_geometry_metrics,
)


class TestSptFiberDecoder(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def _mod(self, **kw):
        defaults = dict(
            readout="identity", depth=1, heads=2, mlp_ratio=2.0,
            use_adaln=True, grad_checkpoint=False, stopgrad_cond=True,
            fiber_floor=0.25, noncollapse_weight=0.5, euler_steps=4)
        defaults.update(kw)
        semantic_dim = defaults.pop("semantic_dim", 6)
        fiber_dim = defaults.pop("fiber_dim", 8)
        out_dim = defaults.pop("out_dim", 8)
        return SptFiberDecoder(semantic_dim, fiber_dim, out_dim, **defaults)

    def test_flow_loss_cfm_and_stopgrad_boundaries(self):
        mod = self._mod()
        z = torch.randn(2, 3, 6, requires_grad=True)
        target = torch.randn(2, 3, 8, requires_grad=True)
        r0 = torch.randn(2, 3, 8)
        t = torch.tensor([0.25, 0.75])
        loss, info = mod.flow_loss(
            z, target, r0=r0, t=t, return_info=True)
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertEqual(float(info["base_to_fiber_distance_sq"]), 0.0)
        self.assertGreaterEqual(float(info["cfm"].detach()), 0.0)
        loss.backward()
        # 目标细节与条件都已 detach（默认 stopgrad_cond=True）：共享 Z/目标无梯度。
        self.assertIsNone(z.grad)
        self.assertIsNone(target.grad)
        grads = [p.grad for p in mod.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))
        self.assertTrue(any(float(g.abs().sum()) > 0.0 for g in grads))

    def test_flow_loss_stopgrad_cond_false_allows_cond_gradient(self):
        mod = self._mod(stopgrad_cond=False)
        z = torch.randn(2, 3, 6, requires_grad=True)
        target = torch.randn(2, 3, 8)
        loss = mod.flow_loss(
            z, target, r0=torch.randn(2, 3, 8), t=torch.full((2,), 0.5))
        loss.backward()
        self.assertIsNotNone(z.grad)
        self.assertTrue(bool(torch.isfinite(z.grad).all()))
        self.assertGreater(float(z.grad.abs().sum()), 0.0)

    def test_noncollapse_penalty_on_zero_fiber_path(self):
        mod = self._mod(fiber_floor=0.25, noncollapse_weight=0.5)
        z = torch.randn(2, 3, 6)
        target = torch.zeros(2, 3, 8)
        _, info = mod.flow_loss(
            z, target, r0=torch.zeros(2, 3, 8), t=torch.zeros(2),
            return_info=True)
        expected = 0.25 ** 2
        self.assertAlmostEqual(float(info["noncollapse"]), expected, places=6)
        self.assertAlmostEqual(float(info["fiber_energy"]), 0.0, places=6)
        self.assertGreaterEqual(float(info["loss"].detach()), 0.0)

    def test_sample_fiber_stays_on_fiber_and_away_from_noiseless_point(self):
        mod = self._mod()
        # 头部置零 ⇒ 速度场 v=0，采样轨迹保持初始 r0（纯纤维常数路径）。
        with torch.no_grad():
            mod.velocity.head.weight.zero_()
            mod.velocity.head.bias.zero_()
        z = torch.randn(2, 3, 6)
        r0 = torch.ones(2, 3, 8)
        res, info = mod.sample_fiber(
            z, r0=r0, steps=4, enforce_floor=True,
            return_trajectory=True, return_info=True)
        self.assertEqual(tuple(res.shape), (2, 3, 8))
        self.assertEqual(len(info["trajectory"]), 5)
        for state in info["trajectory"]:
            torch.testing.assert_close(state, r0)
        self.assertEqual(float(info["base_sq"]), 0.0)
        self.assertEqual(float(info["fiber_distance_sq"]), 0.0)
        self.assertGreater(float(info["fiber_sq"].detach()), 0.0)
        self.assertGreater(float(info["ambient_noiseless_sq"].detach()), 0.0)
        self.assertGreaterEqual(
            float(info["min_fiber_energy"].detach()), 0.25 - 1e-5)
        self.assertTrue(info["base_projection_equals_spt_target"])
        self.assertFalse(info["fiber_injected_into_shared_z"])

    def test_fiber_geometry_distance_identities(self):
        z_base = torch.randn(2, 3, 6)
        z_target = torch.randn(2, 3, 6)
        noise_fiber = torch.randn(2, 3, 8)
        geom = fiber_geometry_metrics(
            z_base, noise_fiber, z_target=z_target)
        self.assertAlmostEqual(
            float(geom["fiber_distance_sq"]), float(geom["base_sq"]), places=6)
        self.assertAlmostEqual(
            float(geom["ambient_noiseless_sq"]),
            float(geom["base_sq"]) + float(geom["fiber_sq"]), places=6)
        same = fiber_geometry_metrics(
            z_target, noise_fiber, z_target=z_target)
        self.assertEqual(float(same["fiber_distance_sq"]), 0.0)
        self.assertGreater(float(same["ambient_noiseless_sq"]), 0.0)

    def test_linear_readout_zero_init_and_decode_image_text(self):
        # 线性读出头零初始化：初始残差严格为零（回退到语义 decoder 基线）。
        linear = self._mod(fiber_dim=8, out_dim=10, readout="linear")
        z = torch.randn(1, 3, 6)
        res = linear.sample_fiber(z, r0=torch.randn(1, 3, 8), steps=2)
        self.assertEqual(tuple(res.shape), (1, 3, 10))
        self.assertEqual(int(torch.count_nonzero(res)), 0)

        # 图像：identity fiber 直接作为 patch 残差，base 投影恒为 z*。
        dimg = self._mod(
            semantic_dim=6, fiber_dim=48, out_dim=48, fiber_floor=0.1)
        with torch.no_grad():
            dimg.velocity.head.weight.zero_()
            dimg.velocity.head.bias.zero_()
        base_image = torch.randn(1, 3, 8, 8)
        z_img = torch.randn(1, 4, 6)
        r0_img = torch.ones(1, 4, 48)
        out, info = dimg.decode_image(
            base_image, z_img, patch_size=4, r0=r0_img, return_info=True)
        self.assertEqual(tuple(out.shape), tuple(base_image.shape))
        torch.testing.assert_close(out, base_image + 1.0)
        self.assertEqual(float(info["base_dist_sq"]), 0.0)
        self.assertGreater(float(info["fiber_residual_energy"].detach()), 0.0)

        # 文本：fiber 位于 decoder hidden 空间，经 detached readout_weight 映射 logits。
        dtxt = self._mod(semantic_dim=6, fiber_dim=6, out_dim=6)
        with torch.no_grad():
            dtxt.velocity.head.weight.zero_()
            dtxt.velocity.head.bias.zero_()
        base_logits = torch.randn(1, 4, 8)
        readout_weight = torch.randn(8, 6)
        z_txt = torch.randn(1, 4, 6)
        r0_txt = torch.ones(1, 4, 6)
        out_txt, info_txt = dtxt.decode_text(
            base_logits, z_txt, readout_weight=readout_weight,
            r0=r0_txt, return_info=True)
        expected = base_logits + torch.ones(1, 4, 6) @ readout_weight.t()
        torch.testing.assert_close(out_txt, expected)
        self.assertEqual(float(info_txt["base_dist_sq"]), 0.0)
        # hidden fiber 形状与词表 logits 不一致时必须显式传 readout_weight。
        with self.assertRaises(ValueError):
            dtxt.decode_text(base_logits, z_txt, r0=r0_txt)

    def test_sample_fiber_floor_default_and_exact_zero_fallback(self):
        mod = self._mod(fiber_floor=0.25)
        with torch.no_grad():
            mod.velocity.head.weight.zero_()
            mod.velocity.head.bias.zero_()
        z = torch.randn(1, 3, 6)
        res, info = mod.sample_fiber(
            z, r0=torch.zeros(1, 3, 8), steps=2,
            return_trajectory=True, return_info=True)
        self.assertEqual(tuple(res.shape), (1, 3, 8))
        energy = res.pow(2).mean(dim=-1)
        torch.testing.assert_close(
            energy, torch.full_like(energy, 0.25), atol=1e-6, rtol=0.0)
        self.assertTrue(bool((res[..., 0] > 0).all()))
        self.assertTrue(bool((res[..., 1:].abs().max() == 0)))
        self.assertGreaterEqual(
            float(info["min_fiber_energy"].detach()), 0.25 - 1e-5)
        valid = torch.tensor([[True, False, True]])
        res_v, _ = mod.sample_fiber(
            z, valid=valid, r0=torch.zeros(1, 3, 8), steps=1,
            return_trajectory=True, return_info=True)
        self.assertAlmostEqual(float(res_v[0, 0].pow(2).mean()), 0.25, places=6)
        self.assertAlmostEqual(float(res_v[0, 2].pow(2).mean()), 0.25, places=6)
        self.assertEqual(float(res_v[0, 1].pow(2).mean()), 0.0)

    def test_bottleneck_velocity_parameter_reduction_and_gradient(self):
        full = self._mod(semantic_dim=6, fiber_dim=16, out_dim=16)
        tuned = self._mod(
            semantic_dim=6, fiber_dim=16, out_dim=16, velocity_dim=4,
            heads=2, endpoint_weight=0.5)
        full_n = sum(p.numel() for p in full.parameters())
        tuned_n = sum(p.numel() for p in tuned.parameters())
        self.assertLess(tuned_n, full_n)
        self.assertIsNotNone(tuned.vel_in)
        self.assertIsNotNone(tuned.vel_out)
        self.assertEqual(tuple(tuned.vel_out.weight.shape), (16, 4))
        self.assertEqual(int(torch.count_nonzero(tuned.vel_out.weight)), 0)
        self.assertEqual(int(torch.count_nonzero(tuned.vel_out.bias)), 0)
        z = torch.randn(2, 3, 6)
        target = torch.randn(2, 3, 16)
        loss, info = tuned.flow_loss(
            z, target, r0=torch.randn(2, 3, 16),
            t=torch.full((2,), 0.5), return_info=True)
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertGreaterEqual(float(info["endpoint"].detach()), 0.0)
        loss.backward()
        self.assertIsNotNone(tuned.vel_out.weight.grad)
        self.assertTrue(bool(torch.isfinite(tuned.vel_out.weight.grad).all()))
        self.assertGreater(float(tuned.vel_out.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(tuned.vel_in.weight.grad)
        # 零输出投影 ⇒ 初始速度为 0，采样保持 r0（不经过 (z*,0)）。
        tuned2 = self._mod(
            semantic_dim=6, fiber_dim=16, out_dim=16, velocity_dim=4, heads=2)
        r0 = torch.ones(2, 3, 16)
        res = tuned2.sample_fiber(z, r0=r0, steps=2)
        torch.testing.assert_close(res, r0)

    def test_endpoint_loss_supervises_linear_readout_head(self):
        no_ep = self._mod(
            semantic_dim=6, fiber_dim=8, out_dim=8, readout="linear",
            endpoint_weight=0.0)
        with_ep = self._mod(
            semantic_dim=6, fiber_dim=8, out_dim=8, readout="linear",
            endpoint_weight=1.0)
        z = torch.randn(1, 3, 6)
        target = torch.randn(1, 3, 8)
        r0 = torch.randn(1, 3, 8)
        t = torch.tensor([0.5])
        loss0 = no_ep.flow_loss(z, target, r0=r0, t=t)
        loss0.backward()
        self.assertIsNone(no_ep.head.weight.grad)
        loss1, info = with_ep.flow_loss(
            z, target, r0=r0, t=t, return_info=True)
        self.assertGreater(float(info["endpoint"].detach()), 0.0)
        loss1.backward()
        self.assertIsNotNone(with_ep.head.weight.grad)
        self.assertTrue(bool(torch.isfinite(with_ep.head.weight.grad).all()))
        self.assertGreater(float(with_ep.head.weight.grad.abs().sum()), 0.0)

    def test_decode_image_infers_patch_size(self):
        dimg = self._mod(
            semantic_dim=6, fiber_dim=48, out_dim=48, fiber_floor=0.1)
        with torch.no_grad():
            dimg.velocity.head.weight.zero_()
            dimg.velocity.head.bias.zero_()
        base_image = torch.randn(1, 3, 8, 8)
        z_img = torch.randn(1, 4, 6)
        r0_img = torch.ones(1, 4, 48)
        out_infer, info = dimg.decode_image(
            base_image, z_img, r0=r0_img, return_info=True)
        out_explicit = dimg.decode_image(
            base_image, z_img, patch_size=4, r0=r0_img)
        torch.testing.assert_close(out_infer, out_explicit)
        self.assertEqual(info["patch_size"], 4)

    def test_spt_state_path_noiseless_deterministic_target(self):
        from model.optin.spt import SPTStatePath

        spt = SPTStatePath(
            8, depth=1, heads=2, mlp_ratio=2.0,
            max_steps=2, step_min=0.01, step_max=0.25,
            step_param="linear", gate_enabled=False, z0_blend=False)
        spt.eval()
        z0 = torch.randn(2, 3, 8)
        c = torch.randn(2, 2, 8)
        sv = torch.ones(2, 2, dtype=torch.bool)
        tv = torch.ones(2, 3, dtype=torch.bool)
        out1 = spt(z0, c=c, steps=2, source_valid=sv, target_valid=tv)
        out2 = spt(z0, c=c, steps=2, source_valid=sv, target_valid=tv)
        self.assertEqual(tuple(out1["z_final"].shape), (2, 3, 8))
        self.assertTrue(bool(torch.isfinite(out1["z_final"]).all()))
        torch.testing.assert_close(out1["z_final"], out2["z_final"])
        self.assertEqual(tuple(out1["trajectory"].shape), (2, 2, 3, 8))
        torch.testing.assert_close(out1["trajectory"][-1], out1["z_final"])

    def test_config_validation(self):
        self.assertFalse(build_config("tiny").spt_fiber_decoder_enabled)
        with self.assertRaises(ValueError):
            build_config("tiny", spt_fiber_decoder_enabled=True)
        with self.assertRaises(ValueError):
            build_config("tiny", spt_fiber_image_weight=-0.1)
        with self.assertRaises(ValueError):
            build_config("tiny", spt_fiber_text_weight=-0.1)
        with self.assertRaises(ValueError):
            build_config("tiny", spt_fiber_floor=-0.1)
        with self.assertRaises(ValueError):
            build_config("tiny", spt_fiber_noncollapse_weight=-0.1)
        with self.assertRaises(ValueError):
            build_config("tiny", spt_fiber_steps=0)
        with self.assertRaises(ValueError):
            build_config("tiny", spt_fiber_depth=0)
        with self.assertRaises(ValueError):
            build_config("tiny", spt_fiber_mlp_ratio=0.0)
        with self.assertRaises(ValueError):
            build_config("tiny", spt_fiber_velocity_dim=-1)
        with self.assertRaises(ValueError):
            build_config("tiny", spt_fiber_endpoint_weight=-0.1)
        with self.assertRaises(ValueError):
            build_config(
                "tiny", spt_enabled=True, spt_fiber_decoder_enabled=True,
                spt_fiber_heads=7)
        with self.assertRaises(ValueError):
            build_config(
                "tiny", spt_enabled=True, spt_fiber_decoder_enabled=True,
                dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
                patch_size=8, spt_fiber_heads=4, spt_fiber_velocity_dim=6)
        cfg = build_config(
            "tiny", spt_enabled=True, spt_fiber_decoder_enabled=True,
            dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=8, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, flow_enabled=False,
            score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, cross_mask_weight=0.0,
            spt_fiber_velocity_dim=8, spt_fiber_endpoint_weight=0.5)
        self.assertTrue(cfg.spt_fiber_decoder_enabled)
        self.assertEqual(cfg.spt_fiber_steps, 10)
        self.assertEqual(cfg.spt_fiber_velocity_dim, 8)
        self.assertAlmostEqual(cfg.spt_fiber_endpoint_weight, 0.5)

    def test_tiny_model_integration_optin_and_default_off(self):
        from model.jepa import MultimodalJEPA

        base = dict(
            dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=8, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, flow_enabled=False,
            score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, cross_mask_weight=0.0,
        )
        torch.manual_seed(0)
        cfg_off = build_config("tiny", **base)
        off_model = MultimodalJEPA(cfg_off, 32)
        self.assertIsNone(off_model.spt_fiber_image)
        self.assertIsNone(off_model.spt_fiber_text)
        self.assertFalse(any("spt_fiber" in k for k in off_model.state_dict()))

        cfg_on = build_config(
            "tiny", **base, spt_enabled=True, spt_depth=1,
            spt_mlp_ratio=2.0, spt_max_steps=2, spt_steps=2,
            spt_fiber_decoder_enabled=True, spt_fiber_depth=1,
            spt_fiber_heads=4, spt_fiber_mlp_ratio=2.0, spt_fiber_steps=2,
            spt_fiber_velocity_dim=8, spt_fiber_endpoint_weight=0.2)
        torch.manual_seed(0)
        model = MultimodalJEPA(cfg_on, 32)
        model.train()
        self.assertIsNotNone(model.spt)
        self.assertIsNotNone(model.spt_fiber_image)
        self.assertIsNotNone(model.spt_fiber_text)
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 0, 0, 0, 0]])
        total, parts, stats = model(
            img, txt, pad_id=0, mask_id=10, step=1, total_steps=10)
        self.assertTrue(bool(torch.isfinite(total)))
        self.assertIn("spt_fiber_image", parts)
        self.assertIn("spt_fiber_text", parts)
        for key in (
                "spt_fiber_image_loss", "spt_fiber_image_cfm",
                "spt_fiber_image_noncollapse",
                "spt_fiber_image_fiber_energy",
                "spt_fiber_text_loss", "spt_fiber_text_cfm",
                "spt_fiber_text_noncollapse",
                "spt_fiber_text_fiber_energy"):
            self.assertIn(key, stats)
            self.assertTrue(torch.isfinite(torch.tensor(stats[key])))
        self.assertEqual(float(parts["spt_fiber_image"]),
                         float(stats["spt_fiber_image_loss"]))
        self.assertEqual(float(parts["spt_fiber_text"]),
                         float(stats["spt_fiber_text_loss"]))
        self.assertEqual(stats["spt_fiber_image_base_to_fiber_distance_sq"], 0.0)
        self.assertEqual(stats["spt_fiber_text_base_to_fiber_distance_sq"], 0.0)
        total.backward()
        for modname in ("spt_fiber_image", "spt_fiber_text"):
            mod = getattr(model, modname)
            grads = [p.grad for p in mod.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))
            self.assertTrue(any(float(g.abs().sum()) > 0.0 for g in grads))


if __name__ == "__main__":
    unittest.main(verbosity=2)

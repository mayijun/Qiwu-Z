"""SPT 闭式 OU 平稳高斯纤维头测试（DEV §2.2.333，opt-in）。

Run: PYTHONPATH=. .venv/bin/python dev/common/test_spt_ou_fiber.py
"""

import math
import unittest

import torch

from model.config import build_config
from model.optin.spt_ou_fiber import SptOuFiberHead


class TestSptOuFiber(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def _mod(self, **kw):
        defaults = dict(
            cond_dim=6, fiber_dim=8, hidden_dim=8, init_var=1.0,
            logvar_min=-8.0, logvar_max=4.0, stopgrad_cond=True)
        defaults.update(kw)
        return SptOuFiberHead(**defaults)

    def test_init_zero_mean_constant_var_and_rng_isolated(self):
        torch.manual_seed(123)
        ref = torch.rand(5)
        torch.manual_seed(123)
        mod = self._mod(init_var=0.25)
        got = torch.rand(5)
        torch.testing.assert_close(got, ref)
        z = torch.randn(2, 3, 6)
        mean, logvar = mod(z)
        self.assertEqual(tuple(mean.shape), (2, 3, 8))
        self.assertEqual(tuple(logvar.shape), (2, 3, 8))
        self.assertEqual(int(torch.count_nonzero(mean)), 0)
        self.assertTrue(bool(torch.isfinite(logvar).all()))
        torch.testing.assert_close(
            logvar,
            torch.full_like(logvar, math.log(0.25)),
            atol=1e-6, rtol=0.0)

    def test_loss_formula_at_init_and_valid_mask(self):
        mod = self._mod(init_var=0.5)
        z = torch.randn(2, 3, 6)
        target = torch.randn(2, 3, 8)
        valid = torch.tensor([
            [True, False, True],
            [False, False, False],
        ])
        loss, info = mod.loss(z, target, valid=valid, return_info=True)
        sel = target[valid]
        expected = 0.5 * (sel.pow(2).mean() / 0.5 + math.log(0.5))
        self.assertAlmostEqual(float(loss.detach()), float(expected), places=5)
        self.assertAlmostEqual(
            float(info["target_energy"].detach()),
            float(sel.pow(2).mean()), places=6)
        self.assertAlmostEqual(
            float(info["var_mean"].detach()), 0.5, places=6)
        self.assertEqual(int(info["n_valid"]), 2)
        # 全 invalid 返回连通零且不退化。
        loss0, info0 = mod.loss(
            z, target, valid=torch.zeros(2, 3, dtype=torch.bool),
            return_info=True)
        self.assertEqual(float(loss0.detach()), 0.0)
        self.assertEqual(int(info0["n_valid"]), 0)
        self.assertTrue(bool(torch.isfinite(loss0)))

    def test_stopgrad_and_zero_init_head_gets_gradient(self):
        mod = self._mod()
        z = torch.randn(2, 3, 6, requires_grad=True)
        target = torch.randn(2, 3, 8, requires_grad=True)
        loss = mod.loss(z, target)
        loss.backward()
        self.assertIsNone(z.grad)
        self.assertIsNone(target.grad)
        grads = [p.grad for p in mod.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))
        self.assertTrue(any(float(g.abs().sum()) > 0.0 for g in grads))
        # logvar 头在 init_var 与目标能量不一致时也应有梯度。
        self.assertIsNotNone(mod.out.bias.grad)
        self.assertGreater(
            float(mod.out.bias.grad[mod.fiber_dim:].abs().sum()), 0.0)

    def test_stopgrad_cond_false_allows_condition_gradient(self):
        mod = self._mod(stopgrad_cond=False)
        with torch.no_grad():
            mod.out.weight.normal_(0.0, 0.05)
        z = torch.randn(2, 3, 6, requires_grad=True)
        target = torch.randn(2, 3, 8)
        loss = mod.loss(z, target)
        loss.backward()
        self.assertIsNotNone(z.grad)
        self.assertTrue(bool(torch.isfinite(z.grad).all()))
        self.assertGreater(float(z.grad.abs().sum()), 0.0)

    def test_gaussian_nll_mean_and_var_optima(self):
        mod = self._mod(cond_dim=3, fiber_dim=2, hidden_dim=4, init_var=1.0)
        z = torch.randn(1, 1, 3, requires_grad=False)
        target = torch.tensor([[[0.5, -1.5]]])
        var_fixed = 0.25
        with torch.no_grad():
            mod.out.weight.zero_()
            mod.out.bias.zero_()
            mod.out.bias[2:] = math.log(var_fixed)
        # 均值最优：m=target 严格优于 m=0。
        loss_m0 = mod.loss(z, target)
        with torch.no_grad():
            mod.out.bias[:2] = target[0, 0]
        loss_mopt = mod.loss(z, target)
        expected_opt = 0.5 * math.log(var_fixed)
        self.assertAlmostEqual(float(loss_mopt.detach()), expected_opt, places=6)
        self.assertLess(float(loss_mopt.detach()), float(loss_m0.detach()))
        # 方差最优：v=(r-m)^2 严格优于 v=2*(r-m)^2。
        with torch.no_grad():
            mod.out.bias[:2] = 0.0
            mod.out.bias[2:] = torch.log(target[0, 0].pow(2))
        loss_vopt = mod.loss(z, target)
        with torch.no_grad():
            mod.out.bias[2:] = torch.log(2.0 * target[0, 0].pow(2))
        loss_vsub = mod.loss(z, target)
        self.assertLess(float(loss_vopt.detach()), float(loss_vsub.detach()))
        self.assertGreater(float(loss_vsub.detach()) - float(loss_vopt.detach()), 0.0)

    def test_logvar_clamp_and_positive_variance(self):
        mod = self._mod(logvar_min=-2.0, logvar_max=1.0)
        with torch.no_grad():
            mod.out.weight.zero_()
            mod.out.bias.zero_()
            mod.out.bias[mod.fiber_dim:] = 100.0
        _, logvar = mod(torch.randn(1, 2, 6))
        torch.testing.assert_close(
            logvar, torch.ones_like(logvar), atol=0.0, rtol=0.0)
        with torch.no_grad():
            mod.out.bias[mod.fiber_dim:] = -100.0
        _, logvar = mod(torch.randn(1, 2, 6))
        torch.testing.assert_close(
            logvar, torch.full_like(logvar, -2.0), atol=0.0, rtol=0.0)
        self.assertTrue(bool((torch.exp(logvar) > 0).all()))

    def test_closed_form_sample_moments_and_valid_mask(self):
        mod = self._mod(cond_dim=3, fiber_dim=2, hidden_dim=4, init_var=1.0)
        z = torch.zeros(1, 1, 3)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(99)
        samples = mod.sample(z, generator=gen)
        # 大样本矩近似：均值 0、方差 1、非零纤维。
        many = SptOuFiberHead(
            cond_dim=3, fiber_dim=2, hidden_dim=4, init_var=1.0)
        with torch.no_grad():
            many.out.weight.zero_()
            many.out.bias.zero_()
        z_big = torch.zeros(1, 20000, 3)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(99)
        big = many.sample(z_big, generator=gen).detach()
        self.assertLess(float(big.mean().abs()), 0.08)
        self.assertGreater(float(big.pow(2).mean()), 0.85)
        self.assertLess(float(big.pow(2).mean()), 1.15)
        self.assertGreater(float(samples.detach().pow(2).sum()), 0.0)
        # valid 外置零。
        z2 = torch.zeros(2, 3, 3)
        valid = torch.tensor([[True, False, True], [False, False, False]])
        res = mod.sample(z2, valid=valid, generator=gen)
        self.assertEqual(float(res[~valid].abs().sum()), 0.0)

    def test_decode_image_and_patch_inference(self):
        mod = self._mod(cond_dim=6, fiber_dim=48, hidden_dim=8, init_var=0.25)
        with torch.no_grad():
            mod.out.weight.zero_()
            mod.out.bias.zero_()
            mod.out.bias[48:] = -20.0  # logvar clamp -8 => 极小但正方差
        base = torch.randn(1, 3, 8, 8)
        z = torch.randn(1, 4, 6)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(3)
        out = mod.decode_image(base, z, generator=gen)
        self.assertEqual(tuple(out.shape), tuple(base.shape))
        self.assertTrue(bool(torch.isfinite(out).all()))
        # 全 invalid => 采样残差为零 => 输出等于 base。
        out0 = mod.decode_image(
            base, z, valid=torch.zeros(1, 4, dtype=torch.bool),
            generator=gen)
        torch.testing.assert_close(out0, base)
        # 显式 patch_size 与推断一致。
        out_explicit = mod.decode_image(base, z, patch_size=4, generator=gen)
        self.assertEqual(tuple(out_explicit.shape), tuple(base.shape))

    def test_config_validation_and_tiny_integration(self):
        from model.jepa import MultimodalJEPA

        self.assertFalse(build_config("tiny").spt_ou_fiber_enabled)
        with self.assertRaises(ValueError):
            build_config("tiny", spt_ou_fiber_enabled=True)
        with self.assertRaises(ValueError):
            build_config("tiny", spt_ou_fiber_image_weight=-0.1)
        with self.assertRaises(ValueError):
            build_config("tiny", spt_ou_fiber_hidden=0)
        with self.assertRaises(ValueError):
            build_config("tiny", spt_ou_fiber_init_var=0.0)
        with self.assertRaises(ValueError):
            build_config("tiny", spt_ou_fiber_logvar_min=1.0,
                         spt_ou_fiber_logvar_max=1.0)
        with self.assertRaises(ValueError):
            build_config(
                "tiny", spt_enabled=True, spt_ou_fiber_enabled=True,
                spt_fiber_decoder_enabled=True)
        cfg = build_config(
            "tiny", spt_enabled=True, spt_ou_fiber_enabled=True,
            spt_ou_fiber_hidden=16, spt_ou_fiber_image_weight=0.5)
        self.assertTrue(cfg.spt_ou_fiber_enabled)
        self.assertEqual(cfg.spt_ou_fiber_hidden, 16)
        self.assertAlmostEqual(cfg.spt_ou_fiber_image_weight, 0.5)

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
        self.assertIsNone(off_model.spt_ou_image)
        self.assertFalse(any("spt_ou" in k for k in off_model.state_dict()))

        cfg_on = build_config(
            "tiny", **base, spt_enabled=True, spt_depth=1,
            spt_mlp_ratio=2.0, spt_max_steps=2, spt_steps=2,
            spt_ou_fiber_enabled=True, spt_ou_fiber_hidden=16)
        torch.manual_seed(0)
        model = MultimodalJEPA(cfg_on, 32)
        model.train()
        self.assertIsNotNone(model.spt_ou_image)
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 0, 0, 0, 0]])
        total, parts, stats = model(
            img, txt, pad_id=0, mask_id=10, step=1, total_steps=10)
        self.assertTrue(bool(torch.isfinite(total)))
        self.assertIn("spt_ou_fiber_image", parts)
        for key in (
                "spt_ou_fiber_image_loss", "spt_ou_fiber_image_mean_energy",
                "spt_ou_fiber_image_var_mean",
                "spt_ou_fiber_image_target_energy",
                "spt_ou_fiber_image_residual_mse"):
            self.assertIn(key, stats)
            self.assertTrue(torch.isfinite(torch.tensor(stats[key])))
        self.assertAlmostEqual(
            float(parts["spt_ou_fiber_image"]),
            float(stats["spt_ou_fiber_image_loss"]), places=6)
        total.backward()
        grads = [p.grad for p in model.spt_ou_image.parameters()
                 if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))
        self.assertTrue(any(float(g.abs().sum()) > 0.0 for g in grads))


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""DEV §2.2.317 图像 masked-region 补全（I2I）工具级不变量测试。

覆盖默认关闭路径（无 image_comp 键/统计）、opt-in 路径（parts/stats/contrib 对账、
B=1 与 B=2、backward 有限梯度）、masked-region MSE 只依赖 mask 位与 reduction
口径、config 校验以及 CLI 参数接线。
"""
from __future__ import annotations

import argparse
import unittest

import torch

from model.config import build_config
from model import MultimodalJEPA
from model.image_recon import normalize_image_target
from training import losses as losses_mod
from training.optin.cli import add_optin_arguments, optin_config_kwargs
from training.optin.image_comp import (
    masked_image_reconstruction_mse,
    patch_mask_to_pixel_mask,
)

BASE_KW = dict(
    dim=16, hidden_dim=16, depth=1, heads=4, image_size=32, patch_size=8,
    text_max_len=8, flow_heads=2, flow_depth=1, psi_enabled=False,
    flow_enabled=False, score_enabled=False,
)


class ImageCompLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.img = torch.randn(1, 3, 32, 32)
        self.txt = torch.tensor([[1, 4, 5, 6, 7, 2, 0, 0]])
        self.align = torch.tensor(
            [[False, False, True, True, True, True, False, False]])
        self.cond = torch.tensor(
            [[False, True, False, False, False, False, False, False]])

    def _cfg(self, **kw):
        return build_config("tiny", **BASE_KW, **kw)

    def test_masked_mse_only_depends_on_masked_pixels(self):
        cfg = self._cfg()
        torch.manual_seed(7)
        pred = torch.randn(1, 3, 32, 32)
        target = torch.randn(1, 3, 32, 32)
        patch_mask = torch.zeros(1, 16, dtype=torch.bool)
        patch_mask[0, :8] = True
        loss = masked_image_reconstruction_mse(cfg, pred, target, patch_mask)

        pm = patch_mask_to_pixel_mask(patch_mask, 8, 32, 32).to(pred.dtype)
        self.assertEqual(pm.shape, (1, 1, 32, 32))
        expected = ((pred - normalize_image_target(cfg, target)).square() * pm).sum() \
            / (pm.sum() * 3.0)
        torch.testing.assert_close(loss, expected)

        pred_unmasked = pred.clone()
        pred_unmasked = pred_unmasked.masked_fill(pm == 0, 123.0)
        loss_unmasked = masked_image_reconstruction_mse(
            cfg, pred_unmasked, target, patch_mask)
        torch.testing.assert_close(loss_unmasked, loss)

        pred_masked = pred.clone()
        pred_masked = pred_masked.masked_fill(pm == 1, 123.0)
        loss_masked = masked_image_reconstruction_mse(
            cfg, pred_masked, target, patch_mask)
        self.assertGreater(float((loss_masked - loss).abs()), 1e-4)

    def test_patch_sum_mean_reduction(self):
        cfg = self._cfg(image_recon_reduction="patch_sum_mean")
        pred = torch.randn(1, 3, 32, 32)
        target = torch.randn(1, 3, 32, 32)
        patch_mask = torch.zeros(1, 16, dtype=torch.bool)
        patch_mask[0, :8] = True
        loss = masked_image_reconstruction_mse(cfg, pred, target, patch_mask)
        pm = patch_mask_to_pixel_mask(patch_mask, 8, 32, 32).to(pred.dtype)
        expected = ((pred - normalize_image_target(cfg, target)).square() * pm).sum() \
            / patch_mask.sum().to(pred.dtype)
        torch.testing.assert_close(loss, expected)

    def test_default_off_path_has_no_image_comp_key(self):
        cfg = self._cfg()
        self.assertEqual(cfg.image_comp_weight, 0.0)
        self.assertEqual(cfg.image_comp_ratio, 0.5)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        total, parts, stats = model(
            self.img, self.txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False, text_alignment_mask=self.align,
            text_condition_mask=self.cond)
        self.assertTrue(torch.isfinite(total))
        self.assertNotIn("image_comp", parts)
        self.assertNotIn("image_comp_mse", stats)
        self.assertNotIn("image_comp_masked_patches", stats)

    def test_optin_parts_stats_contrib_and_backward(self):
        cfg = self._cfg(image_comp_weight=0.5, image_comp_ratio=0.5)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        torch.manual_seed(123)
        total, parts, stats, contrib = losses_mod.forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False, return_contrib=True,
            text_alignment_mask=self.align, text_condition_mask=self.cond)
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(parts["image_comp"]))
        self.assertGreater(stats["image_comp_masked_patches"], 0.0)
        self.assertAlmostEqual(
            parts["image_comp"].detach().item(), stats["image_comp_mse"], places=5)
        self.assertIn("loss_contrib_image_comp", contrib)
        self.assertAlmostEqual(
            float(contrib["loss_contrib_image_comp"]),
            0.5 * stats["image_comp_mse"], places=5)
        total.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertTrue(any(g.abs().sum() > 0 for g in grads))

    def test_b2_forward_backward(self):
        cfg = self._cfg(image_comp_weight=0.5)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        img2 = torch.randn(2, 3, 32, 32)
        txt2 = self.txt.repeat(2, 1)
        align2 = self.align.repeat(2, 1)
        cond2 = self.cond.repeat(2, 1)
        total, parts, stats = model(
            img2, txt2, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False, text_alignment_mask=align2,
            text_condition_mask=cond2)
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(parts["image_comp"]))
        self.assertGreater(stats["image_comp_masked_patches"], 0.0)
        total.backward()

    def test_config_validation(self):
        for kw in (
            dict(image_comp_weight=-1.0),
            dict(image_comp_weight=float("nan")),
            dict(image_comp_weight=float("inf")),
            dict(image_comp_ratio=0.0),
            dict(image_comp_ratio=1.0),
            dict(image_comp_ratio=float("inf")),
        ):
            with self.subTest(**kw):
                with self.assertRaises(ValueError):
                    build_config("tiny", **kw)

    def test_cli_args_wiring(self):
        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args = parser.parse_args([
            "--image-comp-weight", "0.3",
            "--image-comp-ratio", "0.4",
        ])
        kw = optin_config_kwargs(args)
        self.assertEqual(kw["image_comp_weight"], 0.3)
        self.assertEqual(kw["image_comp_ratio"], 0.4)
        cfg = build_config("tiny", **kw)
        self.assertEqual(cfg.image_comp_weight, 0.3)
        self.assertEqual(cfg.image_comp_ratio, 0.4)


if __name__ == "__main__":
    unittest.main()

"""DEV §2.2.315 图像接地文本补全（grounded prefix→suffix）工具级不变量测试。

覆盖默认关闭路径（无 grounded_text_comp 键/统计）、opt-in 路径（parts/stats/contrib
对账与总损失增量）、图像源敏感性、B=1/B=2、空 content、单 content 边界、legacy 无
condition mask、与 text_comp 共存、config 校验以及 CLI 参数接线。
"""
from __future__ import annotations

import argparse
import unittest

import torch

from model.config import build_config
from model import MultimodalJEPA
from training import losses as losses_mod
from training.optin.cli import add_optin_arguments, optin_config_kwargs

BASE_KW = dict(
    dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8,
    text_max_len=8, flow_heads=2, flow_depth=1, psi_enabled=False,
    flow_enabled=False, score_enabled=False,
)


class GroundedTextCompLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.img = torch.randn(1, 3, 16, 16)
        self.txt = torch.tensor([[1, 4, 5, 6, 7, 2, 0, 0]])
        self.align = torch.tensor(
            [[False, False, True, True, True, True, False, False]])
        self.cond = torch.tensor(
            [[False, True, False, False, False, False, False, False]])

    def _cfg(self, **kw):
        return build_config("tiny", **BASE_KW, **kw)

    def test_default_off_path_has_no_grounded_key(self):
        cfg = self._cfg()
        self.assertEqual(cfg.grounded_text_comp_weight, 0.0)
        self.assertEqual(cfg.grounded_text_comp_ratio, 0.5)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        total, parts, stats = model(
            self.img, self.txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False, text_alignment_mask=self.align,
            text_condition_mask=self.cond)
        self.assertTrue(torch.isfinite(total))
        self.assertNotIn("grounded_text_comp", parts)
        self.assertNotIn("grounded_text_comp_ce", stats)
        self.assertNotIn("grounded_text_comp_suffix_tokens", stats)

    def test_optin_parts_stats_contrib_and_total_delta(self):
        cfg = self._cfg(grounded_text_comp_weight=0.5,
                        grounded_text_comp_ratio=0.5)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        torch.manual_seed(123)
        total, parts, stats, contrib = losses_mod.forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False, return_contrib=True,
            text_alignment_mask=self.align, text_condition_mask=self.cond)
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(parts["grounded_text_comp"]))
        self.assertAlmostEqual(
            stats["grounded_text_comp_suffix_tokens"], 2.0, places=6)
        self.assertAlmostEqual(
            parts["grounded_text_comp"].detach().item(),
            stats["grounded_text_comp_ce"], places=5)
        self.assertIn("loss_contrib_grounded_text_comp", contrib)
        self.assertAlmostEqual(
            float(contrib["loss_contrib_grounded_text_comp"]),
            0.5 * stats["grounded_text_comp_ce"], places=5)
        total.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertTrue(any(g.abs().sum() > 0 for g in grads))

        # loss_scope 隔离：total 恰为 w * grounded CE（其余损失全部清零）。
        cfg.loss_scope = "grounded_text_comp"
        torch.manual_seed(123)
        total_iso, _, stats_iso = losses_mod.forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False,
            text_alignment_mask=self.align, text_condition_mask=self.cond)
        self.assertAlmostEqual(
            float(total_iso.detach()),
            0.5 * stats_iso["grounded_text_comp_ce"], places=4)

    def test_image_source_sensitivity(self):
        cfg = self._cfg(grounded_text_comp_weight=0.5)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        torch.manual_seed(123)
        _, _, stats_a = losses_mod.forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False,
            text_alignment_mask=self.align, text_condition_mask=self.cond)
        img_b = torch.randn_like(self.img)
        torch.manual_seed(123)
        _, _, stats_b = losses_mod.forward_losses(
            model, img_b, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False,
            text_alignment_mask=self.align, text_condition_mask=self.cond)
        self.assertNotAlmostEqual(
            stats_a["grounded_text_comp_ce"],
            stats_b["grounded_text_comp_ce"], places=6)

    def test_b2_empty_single_content_and_legacy(self):
        cfg = self._cfg(grounded_text_comp_weight=0.5)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        txt2 = self.txt.repeat(2, 1)
        align2 = self.align.repeat(2, 1)
        cond2 = self.cond.repeat(2, 1)
        total, parts, stats = model(
            torch.randn(2, 3, 16, 16), txt2, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False, text_alignment_mask=align2,
            text_condition_mask=cond2)
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(parts["grounded_text_comp"]))
        self.assertAlmostEqual(
            stats["grounded_text_comp_suffix_tokens"], 4.0, places=6)
        total.backward()

        empty = torch.zeros_like(self.align)
        model2 = MultimodalJEPA(cfg, 11)
        model2.train()
        total2, parts2, stats2 = model2(
            self.img, self.txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False, text_alignment_mask=empty,
            text_condition_mask=self.cond)
        self.assertTrue(torch.isfinite(total2))
        self.assertEqual(parts2["grounded_text_comp"].detach().item(), 0.0)
        self.assertEqual(stats2["grounded_text_comp_suffix_tokens"], 0.0)
        total2.backward()

        # n_content=1, ratio=0.5 -> k=0：前缀为空、后缀 1 token。
        single = torch.tensor(
            [[False, False, True, False, False, False, False, False]])
        model3 = MultimodalJEPA(cfg, 11)
        model3.train()
        total3, parts3, stats3 = model3(
            self.img, self.txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False, text_alignment_mask=single,
            text_condition_mask=self.cond)
        self.assertTrue(torch.isfinite(total3))
        self.assertTrue(torch.isfinite(parts3["grounded_text_comp"]))
        self.assertAlmostEqual(
            stats3["grounded_text_comp_suffix_tokens"], 1.0, places=6)
        total3.backward()

        model4 = MultimodalJEPA(cfg, 11)
        model4.train()
        total4, parts4, stats4 = model4(
            self.img, self.txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False, text_alignment_mask=self.align)
        self.assertTrue(torch.isfinite(total4))
        self.assertTrue(torch.isfinite(parts4["grounded_text_comp"]))
        self.assertAlmostEqual(
            stats4["grounded_text_comp_suffix_tokens"], 2.0, places=6)
        total4.backward()

    def test_coexists_with_text_comp(self):
        cfg = self._cfg(text_comp_weight=0.5, grounded_text_comp_weight=0.25)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        total, parts, stats, contrib = losses_mod.forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False, return_contrib=True,
            text_alignment_mask=self.align, text_condition_mask=self.cond)
        self.assertTrue(torch.isfinite(total))
        for key in ("text_comp", "grounded_text_comp"):
            self.assertIn(key, parts)
            self.assertTrue(torch.isfinite(parts[key]))
            self.assertIn(f"loss_contrib_{key}", contrib)
        self.assertAlmostEqual(stats["text_comp_suffix_tokens"], 2.0, places=6)
        self.assertAlmostEqual(
            stats["grounded_text_comp_suffix_tokens"], 2.0, places=6)
        self.assertAlmostEqual(
            float(contrib["loss_contrib_text_comp"]),
            0.5 * stats["text_comp_ce"], places=5)
        self.assertAlmostEqual(
            float(contrib["loss_contrib_grounded_text_comp"]),
            0.25 * stats["grounded_text_comp_ce"], places=5)
        total.backward()

    def test_config_validation(self):
        for kw in (
            dict(grounded_text_comp_weight=-1.0),
            dict(grounded_text_comp_weight=float("nan")),
            dict(grounded_text_comp_weight=float("inf")),
            dict(grounded_text_comp_ratio=0.0),
            dict(grounded_text_comp_ratio=1.0),
            dict(grounded_text_comp_ratio=float("inf")),
        ):
            with self.subTest(**kw):
                with self.assertRaises(ValueError):
                    build_config("tiny", **kw)

    def test_cli_args_wiring(self):
        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args = parser.parse_args([
            "--grounded-text-comp-weight", "0.3",
            "--grounded-text-comp-ratio", "0.4",
        ])
        kw = optin_config_kwargs(args)
        self.assertEqual(kw["grounded_text_comp_weight"], 0.3)
        self.assertEqual(kw["grounded_text_comp_ratio"], 0.4)
        cfg = build_config("tiny", **kw)
        self.assertEqual(cfg.grounded_text_comp_weight, 0.3)
        self.assertEqual(cfg.grounded_text_comp_ratio, 0.4)


if __name__ == "__main__":
    unittest.main()

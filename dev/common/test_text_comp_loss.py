"""DEV §2.2.314 文本补全任务（prefix→suffix）工具级不变量测试。

覆盖默认关闭路径（无 text_comp 键/统计）、opt-in 路径（parts/stats/contrib 对账、
B=1 与 B=2、空 content 旁路、legacy 无 condition mask）以及 config 校验边界。
"""
from __future__ import annotations

import unittest

import torch

from model.config import build_config
from model import MultimodalJEPA
from training import losses as losses_mod

BASE_KW = dict(
    dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8,
    text_max_len=8, flow_heads=2, flow_depth=1, psi_enabled=False,
    flow_enabled=False, score_enabled=False,
)


class TextCompLossTests(unittest.TestCase):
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

    def test_default_off_path_has_no_text_comp_key(self):
        cfg = self._cfg()
        self.assertEqual(cfg.text_comp_weight, 0.0)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        total, parts, stats = model(
            self.img, self.txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False, text_alignment_mask=self.align,
            text_condition_mask=self.cond)
        self.assertTrue(torch.isfinite(total))
        self.assertNotIn("text_comp", parts)
        self.assertNotIn("text_comp_ce", stats)

    def test_optin_parts_stats_contrib_and_backward(self):
        cfg = self._cfg(text_comp_weight=0.5, text_comp_ratio=0.5)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        total, parts, stats, contrib = losses_mod.forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False, return_contrib=True,
            text_alignment_mask=self.align, text_condition_mask=self.cond)
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(parts["text_comp"]))
        self.assertAlmostEqual(stats["text_comp_suffix_tokens"], 2.0, places=6)
        self.assertAlmostEqual(parts["text_comp"].detach().item(), stats["text_comp_ce"], places=5)
        self.assertIn("loss_contrib_text_comp", contrib)
        self.assertAlmostEqual(
            float(contrib["loss_contrib_text_comp"]), 0.5 * stats["text_comp_ce"], places=5)
        total.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertTrue(any(g.abs().sum() > 0 for g in grads))

    def test_b2_and_empty_content_and_legacy_no_cond(self):
        cfg = self._cfg(text_comp_weight=0.5)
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
        self.assertTrue(torch.isfinite(parts["text_comp"]))
        self.assertAlmostEqual(stats["text_comp_suffix_tokens"], 4.0, places=6)
        total.backward()

        empty = torch.zeros_like(self.align)
        model2 = MultimodalJEPA(cfg, 11)
        model2.train()
        total2, parts2, stats2 = model2(
            self.img, self.txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False, text_alignment_mask=empty,
            text_condition_mask=self.cond)
        self.assertTrue(torch.isfinite(total2))
        self.assertEqual(parts2["text_comp"].detach().item(), 0.0)
        self.assertEqual(stats2["text_comp_suffix_tokens"], 0.0)
        total2.backward()

        model3 = MultimodalJEPA(cfg, 11)
        model3.train()
        total3, parts3, stats3 = model3(
            self.img, self.txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False, text_alignment_mask=self.align)
        self.assertTrue(torch.isfinite(total3))
        self.assertTrue(torch.isfinite(parts3["text_comp"]))
        self.assertAlmostEqual(stats3["text_comp_suffix_tokens"], 2.0, places=6)
        total3.backward()

    def test_config_validation(self):
        for kw in (
            dict(text_comp_weight=-1.0),
            dict(text_comp_weight=float("nan")),
            dict(text_comp_ratio=0.0),
            dict(text_comp_ratio=1.0),
            dict(text_comp_ratio=float("inf")),
        ):
            with self.subTest(**kw):
                with self.assertRaises(ValueError):
                    build_config("tiny", **kw)


if __name__ == "__main__":
    unittest.main()

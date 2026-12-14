"""C326 cloze 机制驱动的最小 CPU 冒烟：前向、受限候选 CE、评测与 token 健康。"""

import importlib.util
import math
import sys
import unittest
from pathlib import Path

import torch
from PIL import Image

from model.config import build_config
from model.jepa import MultimodalJEPA

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "experiments/2026-12-14_c326-local-context-cloze-phase0/scripts/train_cloze_probe.py"


def load_driver():
    spec = importlib.util.spec_from_file_location("c326_driver", DRIVER)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["c326_driver"] = mod
    spec.loader.exec_module(mod)
    return mod


def tiny_cfg():
    return build_config(
        "tiny", dim=8, hidden_dim=8, depth=1, heads=2, image_size=16,
        patch_size=8, text_max_len=8, flow_heads=2, flow_depth=1,
        psi_enabled=False, anchor_frozen=False, flow_enabled=False,
        score_enabled=False, token_spectral_weight=0.0, escape_loss_weight=0.0,
        higher_order_weight=0.0, gram_anchor_weight=0.0,
        curriculum_enabled=False, pac_enabled=False, cross_mask=False,
        sample_contrast_weight=0.0)


class FakeTok:
    pad_id = 0
    mask_id = 1


def sample(row, gold=6):
    cands = [5, 6, 7]
    return {"row": row, "query_ids": [1, 2, 3, 4, 0, 0, 0, 0],
            "candidate_ids": cands, "target_id": gold,
            "gold_index": cands.index(gold)}


class ClozeProbeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.driver = load_driver()
        self.cfg = tiny_cfg()
        self.model = MultimodalJEPA(self.cfg, 32)
        self.model.train()
        self.tok = FakeTok()
        self.images = {i: Image.fromarray(
            (torch.rand(16, 16, 3) * 255).byte().numpy()) for i in range(4)}
        self.samples = [sample(0), sample(1), sample(2, gold=5), sample(3)]

    def _forward_loss(self, r):
        img = self.driver.image_batch(
            self.images, [r["row"]], self.cfg.image_size, torch.device("cpu"))
        img_tokens, valid_i = self.model.image_online(img)
        txt = torch.tensor([r["query_ids"]], dtype=torch.long)
        txt_tokens, valid_t = self.model.text_online(txt, pad_id=self.tok.pad_id)
        cand = torch.tensor([r["candidate_ids"]], dtype=torch.long)
        cl = self.driver.candidate_logits(
            self.model, img_tokens, valid_i, txt_tokens, valid_t, cand,
            torch.device("cpu"))
        gold = torch.tensor([r["gold_index"]], dtype=torch.long)
        return cl, torch.nn.functional.cross_entropy(cl, gold)

    def test_forward_loss_is_finite_and_candidate_shaped(self):
        cl, loss = self._forward_loss(self.samples[0])
        self.assertEqual(tuple(cl.shape), (1, 3))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grads = [p.grad for p in self.model.parameters()
                 if p.requires_grad and p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(any(g.abs().sum() > 0 for g in grads))

    def test_evaluate_modes(self):
        out = self.driver.evaluate(
            self.model, self.samples, self.images, self.cfg, self.tok,
            torch.device("cpu"), 4,
            ["own", "shuffled", "zero", "query_only"])
        for mode in ("own", "shuffled", "zero", "query_only"):
            self.assertIn(mode, out)
            self.assertGreaterEqual(out[mode]["top1"], 0.0)
            self.assertLessEqual(out[mode]["top1"], 1.0)
        self.assertGreater(out["token_pr_over_d"], 0.0)
        self.assertGreater(out["token_rms"], 0.0)

    def test_evaluate_handles_ragged_candidate_sets(self):
        """真实数据 K 逐样本不同（5–16），评测必须按样本 mask 而不是堆叠。"""
        ragged = [
            {"row": 0, "query_ids": [1, 2, 3, 4, 0, 0, 0, 0],
             "candidate_ids": [5, 6], "target_id": 6, "gold_index": 1},
            {"row": 1, "query_ids": [1, 2, 3, 4, 0, 0, 0, 0],
             "candidate_ids": [7, 8, 9, 10, 11], "target_id": 10, "gold_index": 3},
            {"row": 2, "query_ids": [1, 2, 3, 4, 0, 0, 0, 0],
             "candidate_ids": [12, 13, 14], "target_id": 12, "gold_index": 0},
        ]
        out = self.driver.evaluate(
            self.model, ragged, self.images, self.cfg, self.tok,
            torch.device("cpu"), 3,
            ["own", "shuffled", "zero", "query_only"])
        for mode in ("own", "shuffled", "zero", "query_only"):
            self.assertEqual(out[mode]["n"], 3)
            self.assertGreaterEqual(out[mode]["top1"], 0.0)
            self.assertLessEqual(out[mode]["top1"], 1.0)
            self.assertTrue(math.isfinite(out[mode]["margin"]))

    def test_pr_helper(self):
        x = torch.randn(16, 8)
        pr = self.driver.pr_over_d(x)
        self.assertTrue(0.0 < pr <= 1.0)

    def test_one_optimizer_step(self):
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-4)
        _, loss = self._forward_loss(self.samples[0])
        loss.backward()
        before = params[0].detach().clone()
        opt.step()
        self.assertFalse(torch.allclose(before, params[0].detach()))


if __name__ == "__main__":
    unittest.main()

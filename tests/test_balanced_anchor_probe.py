"""C329 驱动的最小 CPU 冒烟：受限候选 CE、变长候选评测与一步更新。"""

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch
from PIL import Image

from model.config import build_config
from model.jepa import MultimodalJEPA

ROOT = Path(__file__).resolve().parents[1]
DRIVER = (ROOT / "experiments/2026-12-14_c329-balanced-frozen-anchor/scripts/"
                 "train_balanced_anchor_probe.py")


def load_driver():
    spec = importlib.util.spec_from_file_location("c329_driver", DRIVER)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["c329_driver"] = mod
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


class BalancedAnchorProbeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.driver = load_driver()
        self.cfg = tiny_cfg()
        self.model = MultimodalJEPA(self.cfg, 32)
        self.model.train()
        self.images = {i: Image.fromarray(
            (torch.rand(16, 16, 3) * 255).byte().numpy()) for i in range(6)}
        self.words = ["red", "blue", "green", "dog", "cat", "car"]
        self.weight = torch.randn(len(self.words), self.cfg.dim)
        self.anchor = (self.weight, 0.07, self.words)
        self.args = types.SimpleNamespace(loss_mode="balanced")

    def _samples(self):
        return [
            {"row": 0, "cand": [0, 1], "gold": 0, "target_class": 0},
            {"row": 1, "cand": [2, 3, 4], "gold": 1, "target_class": 3},
            {"row": 2, "cand": [5, 0], "gold": 0, "target_class": 5},
            {"row": 3, "cand": [1, 4], "gold": 1, "target_class": 4},
        ]

    def test_pack_candidates_handles_ragged_k(self):
        cand, mask, gold = self.driver.pack_candidates(self._samples())
        self.assertEqual(tuple(cand.shape), (4, 3))
        self.assertTrue(bool(mask[0, :2].all()))
        self.assertFalse(bool(mask[0, 2]))
        self.assertEqual(gold.tolist(), [0, 1, 0, 1])

    def test_loss_and_one_step(self):
        batch = self._samples()[:2]
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-4)
        before = [p.detach().clone() for p in params[:3]]
        total, loss_v = self.driver.loss_for_batch(
            self.model, self.images, batch, self.cfg, self.anchor,
            self.args, torch.device("cpu"))
        self.assertTrue(torch.isfinite(total))
        total.backward()
        grads = [p.grad for p in params if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(any(float(g.abs().sum()) > 0 for g in grads))
        opt.step()
        changed = any(not torch.allclose(b, p.detach())
                      for b, p in zip(before, params[:3]))
        self.assertTrue(changed)

    def test_evaluate_modes(self):
        out = self.driver.evaluate(
            self.model, self._samples(), self.images, self.cfg, self.anchor,
            self.args, 4, torch.device("cpu"))
        for mode in ("own", "shuffled", "zero"):
            self.assertIn(mode, out)
            self.assertGreaterEqual(out[mode]["top1"], 0.0)
            self.assertLessEqual(out[mode]["top1"], 1.0)
        self.assertGreater(out["token_pr_over_d"], 0.0)
        self.assertGreater(out["token_rms"], 0.0)
        self.assertGreater(out["chance"], 0.0)

    def test_full_arm_runs(self):
        self.args.loss_mode = "full"
        total, _ = self.driver.loss_for_batch(
            self.model, self.images, self._samples()[:2], self.cfg,
            self.anchor, self.args, torch.device("cpu"))
        self.assertTrue(torch.isfinite(total))

    def test_load_samples_maps_words_and_drops_unknown(self):
        rows = [
            {"row": 7, "candidate_ids": [1, 2], "target_id": 2,
             "candidate_strs": ["red", "blue"], "target_str": "blue"},
            {"row": 8, "candidate_ids": [1, 2], "target_id": 2,
             "candidate_strs": ["red", "zebra"], "target_str": "zebra"},
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
            path = f.name
        try:
            parsed, dropped = self.driver.load_samples(
                path, {w: i for i, w in enumerate(self.words)})
        finally:
            Path(path).unlink()
        self.assertEqual(len(parsed), 1)
        self.assertEqual(dropped, 1)
        self.assertEqual(parsed[0]["cand"], [0, 1])
        self.assertEqual(parsed[0]["gold"], 1)


if __name__ == "__main__":
    unittest.main()

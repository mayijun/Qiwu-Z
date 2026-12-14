"""C328 fixed-vocab cloze 驱动的 CPU 冒烟：平衡切分、评测 CE、source 诊断。"""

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
DRIVER = ROOT / ("experiments/2026-12-14_c328-fixed-vocab-cloze-phase0/"
                 "scripts/train_fixed_cloze_probe.py")


def load_driver():
    spec = importlib.util.spec_from_file_location("c328_driver", DRIVER)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["c328_driver"] = mod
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


CANDS = [5, 6, 7, 8]


def sample(row, gold):
    return {"row": row, "query_ids": [1, 0, 0, 0, 0, 0, 0, 0],
            "candidate_ids": list(CANDS), "target_id": gold,
            "gold_index": CANDS.index(gold)}


class FixedClozeProbeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.driver = load_driver()
        self.cfg = tiny_cfg()
        self.model = MultimodalJEPA(self.cfg, 32)
        self.model.train()
        self.tok = FakeTok()
        self.images = {i: Image.fromarray(
            (torch.rand(16, 16, 3) * 255).byte().numpy()) for i in range(8)}
        self.samples = [sample(r, CANDS[r % len(CANDS)]) for r in range(8)]

    def test_stratified_split_is_balanced_and_disjoint(self):
        tr, va, meta = self.driver.stratified_balanced_split(
            self.samples, val_per_class=1, seed=0)
        self.assertEqual({r["row"] for r in tr} & {r["row"] for r in va}, set())
        from collections import Counter
        self.assertEqual(set(Counter(r["gold_index"] for r in va).values()), {1})
        self.assertEqual(set(Counter(r["gold_index"] for r in tr).values()),
                         {meta["train_per_class"]})
        self.assertEqual(meta["val_rows"], 4)
        self.assertEqual(meta["train_rows"], 4)

    def test_evaluate_reports_ce_and_chance(self):
        out = self.driver.evaluate(
            self.model, self.samples, self.images, self.cfg, self.tok,
            torch.device("cpu"), ["own", "shuffled", "zero", "query_only"],
            tag="test")
        for mode in ("own", "shuffled", "zero", "query_only"):
            self.assertEqual(out[mode]["n"], 8)
            self.assertTrue(math.isfinite(out[mode]["ce"]))
            self.assertGreaterEqual(out[mode]["top1"], 0.0)
            self.assertLessEqual(out[mode]["top1"], 1.0)
        self.assertAlmostEqual(out["chance"], 1.0 / len(CANDS))
        self.assertEqual(out["tag"], "test")
        self.assertGreater(out["token_pr_over_d"], 0.0)

    def test_source_logit_effect_returns_bounded_diffs(self):
        out = self.driver.source_logit_effect(
            self.model, self.samples[:4], self.images, self.cfg, self.tok,
            torch.device("cpu"))
        for key in ("own_minus_shuffled_max_abs", "own_minus_zero_max_abs",
                    "logit_std_across_samples"):
            self.assertGreaterEqual(out[key], 0.0)
            self.assertTrue(math.isfinite(out[key]))

    def test_one_optimizer_step(self):
        r = self.samples[0]
        img = self.driver.image_batch(self.images, [r["row"]], self.cfg.image_size,
                                      torch.device("cpu"))
        img_tokens, valid_i = self.model.image_online(img)
        txt = torch.tensor([r["query_ids"]], dtype=torch.long)
        txt_tokens, valid_t = self.model.text_online(txt, pad_id=self.tok.pad_id)
        cand = torch.tensor([r["candidate_ids"]], dtype=torch.long)
        cl = self.driver.candidate_logits(self.model, img_tokens, valid_i,
                                          txt_tokens, valid_t, cand,
                                          torch.device("cpu"))
        loss = torch.nn.functional.cross_entropy(
            cl, torch.tensor([r["gold_index"]], dtype=torch.long))
        params = [p for p in self.model.parameters() if p.requires_grad]
        before = params[0].detach().clone()
        loss.backward()
        torch.optim.AdamW(params, lr=1e-4).step()
        self.assertFalse(torch.allclose(before, params[0].detach()))


if __name__ == "__main__":
    unittest.main()

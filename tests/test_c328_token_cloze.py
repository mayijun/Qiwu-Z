"""C328 token 读出驱动的 CPU 冒烟：缓存、P 拟合、own/shuffled/zero 评测。"""

import argparse
import importlib.util
import math
import sys
import unittest
from pathlib import Path

import torch
from PIL import Image

from model.config import build_config
from model.jepa import MultimodalJEPA
from model.token_cloze import TokenClozeHead

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / ("experiments/2026-12-14_c328-fixed-vocab-cloze-phase0/"
                 "scripts/train_fixed_token_cloze.py")


def load_driver():
    spec = importlib.util.spec_from_file_location("c328_token_driver", DRIVER)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["c328_token_driver"] = mod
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


CANDS = [5, 6, 7, 8]


def sample(row, gold):
    return {"row": row, "query_ids": [1, 0, 0, 0, 0, 0, 0, 0],
            "candidate_ids": list(CANDS), "target_id": gold,
            "gold_index": CANDS.index(gold)}


class FixedTokenClozeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.driver = load_driver()
        self.cfg = tiny_cfg()
        self.model = MultimodalJEPA(self.cfg, 32)
        self.model.eval()
        self.images = {i: Image.fromarray(
            (torch.rand(16, 16, 3) * 255).byte().numpy()) for i in range(8)}
        self.samples = [sample(r, CANDS[r % len(CANDS)]) for r in range(8)]
        self.head_weight = self.model.text_decoder.head.weight.detach()

    def test_candidate_rows_shape(self):
        rows = self.driver.candidate_rows(
            self.head_weight, self.samples[:3], torch.device("cpu"))
        self.assertEqual(tuple(rows.shape), (3, len(CANDS), self.cfg.dim))
        self.assertEqual(rows.dtype, torch.float32)

    def test_cache_tokens_shape(self):
        toks, valid = self.driver.cache_tokens(
            self.model, self.samples, self.images, self.cfg,
            torch.device("cpu"), 4)
        self.assertEqual(toks.shape[0], len(self.samples))
        self.assertEqual(valid.shape, toks.shape[:2])
        self.assertTrue(torch.isfinite(toks).all())

    def test_eval_token_modes(self):
        head = TokenClozeHead(self.cfg.dim)
        out = self.driver.eval_token(
            self.model, head, self.samples, self.images, self.cfg,
            torch.device("cpu"), self.head_weight, batch_size=4)
        for mode in ("own", "shuffled", "zero"):
            self.assertEqual(out[mode]["n"], len(self.samples))
            self.assertTrue(math.isfinite(out[mode]["ce"]))
            self.assertGreaterEqual(out[mode]["top1"], 0.0)
            self.assertLessEqual(out[mode]["top1"], 1.0)
        self.assertAlmostEqual(out["chance"], 1.0 / len(CANDS))
        self.assertGreater(out["token_pr_over_d"], 0.0)

    def test_split_by_target_id_for_random_candidates(self):
        data = []
        for r in range(8):
            word = CANDS[r % len(CANDS)]
            cands = [word] + [c for c in (5, 6, 7, 8) if c != word]
            data.append({"row": r, "query_ids": [1, 0, 0, 0, 0, 0, 0, 0],
                         "candidate_ids": cands, "target_id": word,
                         "gold_index": cands.index(word)})
        tr, va, meta = self.driver.stratified_split(
            data, val_per_class=1, seed=0, key="target_id")
        from collections import Counter
        self.assertEqual(set(Counter(r["target_id"] for r in va).values()), {1})
        self.assertEqual(meta["classes"], len(CANDS))
        self.assertEqual({r["row"] for r in tr} & {r["row"] for r in va}, set())

    def test_three_way_split_is_disjoint_and_balanced(self):
        self.samples = [sample(r, CANDS[r % len(CANDS)]) for r in range(24)]
        tr, va, te, meta = self.driver.stratified_three_way(
            self.samples, val_per_class=2, test_per_class=2, seed=0)
        rows = [{r["row"] for r in part} for part in (tr, va, te)]
        self.assertEqual(rows[0] & rows[1], set())
        self.assertEqual(rows[0] & rows[2], set())
        self.assertEqual(rows[1] & rows[2], set())
        from collections import Counter
        self.assertEqual(set(Counter(r["gold_index"] for r in te).values()), {2})
        self.assertEqual(set(Counter(r["gold_index"] for r in va).values()), {2})
        self.assertEqual(meta["test_rows"], 8)
        self.assertEqual(meta["val_rows"], 8)
        self.assertEqual(meta["train_rows"], 8)

    def test_fit_projection_runs(self):
        cache_tr = self.driver.cache_tokens(
            self.model, self.samples, self.images, self.cfg,
            torch.device("cpu"), 4)
        cache_va = self.driver.cache_tokens(
            self.model, self.samples, self.images, self.cfg,
            torch.device("cpu"), 4)
        head = TokenClozeHead(self.cfg.dim)
        args = argparse.Namespace(fit_epochs=2, fit_batch=4, fit_lr=1e-2,
                                  seed=0)
        best = self.driver.fit_projection(
            head, cache_tr, cache_va, self.samples, self.samples, args,
            self.head_weight, torch.device("cpu"))
        self.assertGreaterEqual(best["val_acc"], 0.0)
        self.assertLessEqual(best["val_acc"], 1.0)
        self.assertIn("proj.weight", best["state"])


if __name__ == "__main__":
    unittest.main()

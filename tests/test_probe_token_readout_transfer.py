"""token 读出迁移探针的 CPU 冒烟：分层切分、缓存、拟合与评测。"""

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
PROBE = ROOT / "dev/probe_token_readout_transfer.py"


def load_probe():
    spec = importlib.util.spec_from_file_location("transfer_probe", PROBE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["transfer_probe"] = mod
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


FIT_CANDS = [5, 6, 7, 8]
TR_CANDS = [9, 10, 11, 12]


def rows(n, cands):
    return [{"row": i, "query_ids": [1, 0, 0, 0, 0, 0, 0, 0],
             "candidate_ids": list(cands), "target_id": cands[i % len(cands)],
             "gold_index": i % len(cands)} for i in range(n)]


class TransferProbeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.probe = load_probe()
        self.cfg = tiny_cfg()
        self.model = MultimodalJEPA(self.cfg, 32)
        self.model.eval()
        self.images = {i: Image.fromarray(
            (torch.rand(16, 16, 3) * 255).byte().numpy()) for i in range(16)}
        self.head_weight = self.model.text_decoder.head.weight.detach()

    def test_stratified_split_is_balanced_and_disjoint(self):
        data = rows(16, FIT_CANDS)
        tr, va, meta = self.probe.stratified(data, val_per_class=2, seed=0)
        self.assertEqual({r["row"] for r in tr} & {r["row"] for r in va}, set())
        self.assertEqual(meta["val_per_class"], 2)
        self.assertEqual(len(va), 8)
        self.assertEqual(len(tr), 8)

    def test_cache_fit_eval(self):
        tr = rows(8, FIT_CANDS)
        va = rows(8, TR_CANDS)
        cache_tr = self.probe.cache_tokens(
            self.model, tr, self.images, self.cfg.image_size,
            torch.device("cpu"), 4)
        cache_va = self.probe.cache_tokens(
            self.model, va, self.images, self.cfg.image_size,
            torch.device("cpu"), 4)
        self.assertEqual(cache_tr[0].shape[0], len(tr))
        head = TokenClozeHead(self.cfg.dim)
        self.probe.fit_readout(head, cache_tr, tr, self.head_weight,
                               epochs=2, batch=4, lr=1e-2,
                               device=torch.device("cpu"))
        out = self.probe.evaluate(head, cache_va, va, self.head_weight,
                                  torch.device("cpu"))
        self.assertEqual(out["n"], len(va))
        self.assertTrue(math.isfinite(out["ce"]))
        self.assertGreaterEqual(out["top1"], 0.0)
        self.assertLessEqual(out["top1"], 1.0)


if __name__ == "__main__":
    unittest.main()

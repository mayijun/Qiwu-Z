"""C348 冻结源重复 SFT 驱动的 CPU 冒烟：冻结、训练范围、循环与教师拟合。"""

import importlib.util
import sys
import unittest
from pathlib import Path

import torch
from PIL import Image

from model.config import build_config
from model.jepa import MultimodalJEPA

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / ("experiments/2026-12-14_c348-frozen-source-rehearsal/"
                 "scripts/train_cloze_frozen.py")


def load_driver():
    spec = importlib.util.spec_from_file_location("c348_driver", DRIVER)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["c348_driver"] = mod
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


class FrozenSourceRehearsalTest(unittest.TestCase):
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
        self.device = torch.device("cpu")

    def _img(self, row):
        return self.driver.image_batch(
            self.images, [row], self.cfg.image_size, self.device, train=False)

    def test_frozen_tokens_detach_and_restore_mode(self):
        self.model.train()
        tok, valid = self.driver.image_tokens(self.model, self._img(0), True)
        self.assertFalse(tok.requires_grad)
        self.assertFalse(valid.requires_grad)
        self.assertTrue(self.model.image_online.training)

    def test_train_scope_only_reader_and_decoder(self):
        params = self.driver.select_trainable(self.model, "decoder")
        names = {n for n, p in self.model.named_parameters() if p.requires_grad}
        self.assertTrue(names)
        self.assertTrue(all(n.startswith(("txt_from_img.", "text_decoder."))
                            for n in names))
        self.assertFalse(any(n.startswith("image_online.") for n in names))
        self.assertEqual(len(params), len(names))

    def test_iter_rehearsal_covers_rows_and_length(self):
        rows = [{"row": i} for i in range(8)]
        got = list(self.driver.iter_rehearsal_rows(rows, steps=3, grad_accum=4,
                                                   seed=7))
        self.assertEqual(len(got), 12)
        self.assertEqual(sorted(r["row"] for r, _ in got[:8]), list(range(8)))

    def test_teacher_fit_final_returns_logits_for_all_rows(self):
        class Args:
            teacher_lr = 1e-2
            teacher_epochs = 2
            teacher_batch = 4
            teacher_tau = 1.0
            teacher_select = "final"
        head, teacher, val_top1, train_top1 = self.driver.fit_teacher(
            self.model, self.samples, self.samples, self.images, self.cfg,
            self.device, Args())
        self.assertEqual(set(teacher), {r["row"] for r in self.samples})
        self.assertIsInstance(head, torch.nn.Module)
        self.assertTrue(0.0 <= val_top1 <= 1.0)
        self.assertTrue(0.0 <= train_top1 <= 1.0)

    def test_frozen_step_backprops_only_trainable(self):
        params = self.driver.select_trainable(self.model, "decoder")
        opt = torch.optim.AdamW(params, lr=1e-3)
        r = self.samples[0]
        tok, valid = self.driver.image_tokens(self.model, self._img(r["row"]), True)
        txt = torch.tensor([r["query_ids"]], dtype=torch.long)
        txt_tokens, valid_t = self.model.text_online(txt, pad_id=1)
        cand = torch.tensor([r["candidate_ids"]], dtype=torch.long)
        cl = self.driver.candidate_logits(
            self.model, tok, valid, txt_tokens, valid_t, cand, self.device,
            "append")
        loss = torch.nn.functional.cross_entropy(
            cl, torch.tensor([r["gold_index"]]))
        loss.backward()
        img_param = next(self.model.image_online.parameters())
        self.assertIsNone(img_param.grad)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in params))
        opt.step()


if __name__ == "__main__":
    unittest.main()

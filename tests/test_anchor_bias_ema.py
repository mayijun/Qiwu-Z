"""DEV §2.2.89：跨 step EMA 类均值 logit 偏置的单元测试。"""

import unittest

import torch

from model.config import build_config
from model.jepa import MultimodalJEPA
from model.shared_concept import (
    _concept_logits, masked_mean, shared_concept_loss,
)


class AnchorBiasEmaLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.head = torch.nn.Linear(6, 6, bias=False)
        self.txt = torch.randn(3, 5, 6, requires_grad=True)
        self.valid_i = torch.ones(3, 4, dtype=torch.bool)
        self.txt_ids = torch.tensor([[4, 5, 0, 0, 0], [6, 0, 0, 0, 0], [1, 2, 3, 0, 0]])
        self.valid_t = self.txt_ids != 0
        self.lex = torch.tensor([4, 5, 6, 7, 8, 9])
        self.tau = 0.07

    def _expected_mean(self, img):
        return _concept_logits(masked_mean(img, self.valid_i),
                               self.head.weight.detach(), self.tau).detach().mean(0)

    def _run(self, img, state, ready, ema, update=True):
        return shared_concept_loss(
            self.head, img, self.txt, self.valid_i, self.valid_t,
            self.txt_ids, self.lex, tau=self.tau, text_weight=0.0,
            logit_bias_ema=ema, logit_bias_state=state,
            logit_bias_ready=ready, update_bias=update)

    def test_first_update_initializes_from_batch_mean(self):
        img = torch.randn(3, 4, 6, requires_grad=True)
        state = torch.zeros(6)
        ready = torch.zeros(1, dtype=torch.bool)
        _, _, _, info = self._run(img, state, ready, 0.5)
        self.assertTrue(bool(ready.item()))
        self.assertTrue(torch.allclose(state, self._expected_mean(img), atol=1e-6))
        self.assertIn("bias_ema_norm", info)

    def test_second_update_is_convex_combination(self):
        img1 = torch.randn(3, 4, 6, requires_grad=True)
        img2 = torch.randn(3, 4, 6, requires_grad=True)
        state = torch.zeros(6)
        ready = torch.ones(1, dtype=torch.bool)
        self._run(img1, state, ready, 0.5)
        old = state.clone()
        self._run(img2, state, ready, 0.5)
        want = 0.5 * old + 0.5 * self._expected_mean(img2)
        self.assertTrue(torch.allclose(state, want, atol=1e-6))

    def test_ema_zero_matches_uncalibrated_and_leaves_state(self):
        img = torch.randn(3, 4, 6, requires_grad=True)
        base, *_ = shared_concept_loss(
            self.head, img, self.txt, self.valid_i, self.valid_t,
            self.txt_ids, self.lex, tau=self.tau, text_weight=0.0)
        state = torch.zeros(6)
        ready = torch.ones(1, dtype=torch.bool)
        got, *_ = self._run(img, state, ready, 0.0)
        self.assertTrue(torch.allclose(base, got, atol=0.0))
        self.assertTrue(torch.equal(state, torch.zeros(6)))

    def test_update_false_reads_state_without_writing(self):
        img = torch.randn(3, 4, 6, requires_grad=True)
        state = torch.full((6,), 0.25)
        ready = torch.ones(1, dtype=torch.bool)
        before = state.clone()
        _, _, _, info = self._run(img, state, ready, 0.5, update=False)
        self.assertTrue(torch.equal(state, before))
        self.assertAlmostEqual(info["bias_ema_norm"], float(before.norm()), places=6)

    def test_missing_state_raises(self):
        img = torch.randn(3, 4, 6, requires_grad=True)
        with self.assertRaises(ValueError):
            self._run(img, None, None, 0.5)


class AnchorBiasEmaModelTests(unittest.TestCase):
    def _cfg(self, **kw):
        base = dict(dim=8, hidden_dim=8, depth=1, heads=2, image_size=16,
                    patch_size=8, text_max_len=8, flow_heads=2, flow_depth=1,
                    psi_enabled=False, anchor_frozen=False, flow_enabled=False,
                    score_enabled=False, token_spectral_weight=0.0,
                    escape_loss_weight=0.0, higher_order_weight=0.0,
                    gram_anchor_weight=0.0, curriculum_enabled=False,
                    pac_enabled=False, cross_mask=False,
                    sample_contrast_weight=0.0)
        base.update(kw)
        return build_config("tiny", **base)

    def test_buffers_exist_and_roundtrip(self):
        cfg = self._cfg(shared_concept_weight=0.1,
                        shared_concept_lexicon_ids=(4, 5, 6, 7, 8, 9))
        model = MultimodalJEPA(cfg, 32)
        self.assertTrue(hasattr(model, "shared_concept_bias_ema"))
        self.assertTrue(hasattr(model, "shared_concept_bias_ema_ready"))
        self.assertEqual(tuple(model.shared_concept_bias_ema.shape), (6,))
        sd = model.state_dict()
        self.assertIn("shared_concept_bias_ema", sd)
        self.assertIn("shared_concept_bias_ema_ready", sd)

    def test_old_checkpoint_without_buffers_loads(self):
        cfg = self._cfg(shared_concept_weight=0.1,
                        shared_concept_lexicon_ids=(4, 5, 6, 7, 8, 9))
        src = MultimodalJEPA(cfg, 32)
        sd = {k: v for k, v in src.state_dict().items()
              if not k.startswith("shared_concept_bias_ema")}
        dst = MultimodalJEPA(cfg, 32)
        dst.load_state_dict_for_restore(sd, strict=False)  # 旧 ckpt 缺新 buffer：允许

    def test_config_rejects_bad_ema(self):
        with self.assertRaises(ValueError):
            self._cfg(shared_concept_weight=0.1,
                      shared_concept_lexicon_ids=(4, 5, 6),
                      shared_concept_logit_bias_ema=-0.1)
        with self.assertRaises(ValueError):
            self._cfg(shared_concept_weight=0.1,
                      shared_concept_lexicon_ids=(4, 5, 6),
                      shared_concept_logit_bias_ema=1.5)
        with self.assertRaises(ValueError):
            self._cfg(shared_concept_weight=0.0,
                      shared_concept_logit_bias_ema=0.5)


if __name__ == "__main__":
    unittest.main()

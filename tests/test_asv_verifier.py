"""ASV-D 最小 masked-view 验证器：默认关闭、B=1、零集与 detach 边界。"""
import unittest

import torch

from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA
from training.losses import asv_masked_view_verifier_loss


def _cfg(**overrides):
    values = dict(
        dim=8, hidden_dim=8, depth=1, heads=2, image_size=16, patch_size=8,
        text_max_len=8, flow_heads=2, flow_depth=1, psi_enabled=False,
        anchor_frozen=False, flow_enabled=False, score_enabled=False,
        token_spectral_weight=0.0, escape_loss_weight=0.0,
        higher_order_weight=0.0, gram_anchor_weight=0.0,
        curriculum_enabled=False, pac_enabled=False, cross_mask=False,
        sample_contrast_weight=0.0, asv_verifier_weight=0.1,
        asv_verifier_margin=0.1)
    values.update(overrides)
    return build_config("tiny", **values)


def _row(vector, requires_grad=False):
    return torch.tensor([[vector]], dtype=torch.float32,
                        requires_grad=requires_grad)


class ASVVerifierTests(unittest.TestCase):
    def test_default_off_and_old_checkpoint_compat(self):
        off = _cfg(asv_verifier_weight=0.0)
        self.assertEqual(off.asv_verifier_weight, 0.0)
        raw = {k: v for k, v in vars(off).items()
               if k not in ("asv_verifier_weight", "asv_verifier_margin",
                            "asv_verifier_eps")}
        restored = config_from_checkpoint(raw)
        self.assertEqual(restored.asv_verifier_weight, 0.0)
        self.assertEqual(restored.asv_verifier_margin, 0.1)
        self.assertEqual(restored.asv_verifier_eps, 1e-6)

    def test_aligned_view_has_zero_loss(self):
        cfg = _cfg()
        image = _row([1.0, 0.0])
        text = _row([1.0, 0.0])
        corrupt = _row([0.0, 1.0])
        valid = torch.ones(1, 1, dtype=torch.bool)
        loss, info = asv_masked_view_verifier_loss(
            image, text, corrupt, valid, valid, cfg)
        self.assertTrue(info["valid"])
        self.assertEqual(info["rows"], 1)
        self.assertAlmostEqual(float(loss), 0.0, places=6)
        self.assertAlmostEqual(float(info["gap"]), 1.0, places=5)

    def test_constant_scores_give_margin(self):
        cfg = _cfg()
        image = torch.ones(1, 1, 2)
        text = torch.ones(1, 1, 2)
        corrupt = torch.ones(1, 1, 2)
        valid = torch.ones(1, 1, dtype=torch.bool)
        loss, info = asv_masked_view_verifier_loss(
            image, text, corrupt, valid, valid, cfg)
        self.assertAlmostEqual(float(loss), 0.1, places=6)

    def test_empty_text_and_zero_norm_are_invalid(self):
        cfg = _cfg()
        image = _row([1.0, 0.0])
        text = _row([1.0, 0.0])
        corrupt = _row([0.0, 1.0])
        image_valid = torch.ones(1, 1, dtype=torch.bool)
        empty_text = torch.zeros(1, 1, dtype=torch.bool)
        loss, info = asv_masked_view_verifier_loss(
            image, text, corrupt, image_valid, empty_text, cfg)
        self.assertFalse(info["valid"])
        self.assertEqual(float(loss), 0.0)
        zero_text = torch.zeros(1, 1, 2)
        valid = torch.ones(1, 1, dtype=torch.bool)
        loss, info = asv_masked_view_verifier_loss(
            image, zero_text, corrupt, image_valid, valid, cfg)
        self.assertFalse(info["valid"])
        self.assertEqual(float(loss), 0.0)

    def test_gradients_only_flow_to_clean_paths(self):
        cfg = _cfg()
        image = _row([1.0, 0.0], requires_grad=True)
        text = _row([0.0, 1.0], requires_grad=True)
        corrupt = _row([1.0, 0.0], requires_grad=True)
        valid = torch.ones(1, 1, dtype=torch.bool)
        loss, _ = asv_masked_view_verifier_loss(
            image, text, corrupt, valid, valid, cfg)
        self.assertGreater(float(loss.detach()), 0.0)
        loss.backward()
        self.assertIsNotNone(image.grad)
        self.assertIsNotNone(text.grad)
        self.assertTrue(torch.isfinite(image.grad).all())
        self.assertTrue(torch.isfinite(text.grad).all())
        self.assertIsNone(corrupt.grad)

    def test_invalid_margin_rejected(self):
        cfg = _cfg(asv_verifier_margin=-0.1)
        image = _row([1.0, 0.0])
        valid = torch.ones(1, 1, dtype=torch.bool)
        with self.assertRaises(ValueError):
            asv_masked_view_verifier_loss(
                image, image, image, valid, valid, cfg)

    def test_b1_g4_training_update(self):
        from training.train import train
        torch.manual_seed(255)
        model = MultimodalJEPA(_cfg(), 32)
        before = model.text_online.frontend.blocks[-1].mlp[-1].weight.detach().clone()
        image = torch.randn(1, 3, 16, 16)
        text = torch.tensor([[1, 2, 3, 4, 0, 0, 0, 0]])

        def batch():
            return image, text

        train(model, batch, pad_id=0, mask_id=10, device=torch.device("cpu"),
              steps=1, lr=1e-4, optim="adamw", max_grad_norm=1.0,
              grad_accum=4, diag_every=1, schedule_steps=1)
        self.assertFalse(torch.equal(
            before, model.text_online.frontend.blocks[-1].mlp[-1].weight.detach()))


if __name__ == "__main__":
    unittest.main()

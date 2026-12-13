import unittest

import torch

from model.config import build_config
from training.losses import pooled_residual_cosine_loss


class PooledResidualLossTests(unittest.TestCase):
    def test_zero_when_prediction_matches_target_residual(self):
        tgt = torch.randn(4, 8)
        center = torch.randn(8)
        pred = (tgt - center).clone().requires_grad_(True)
        loss, info = pooled_residual_cosine_loss(
            pred + center, tgt, center, torch.ones(4, dtype=torch.bool))
        self.assertTrue(info["valid"])
        self.assertAlmostEqual(float(loss.detach()), 0.0, places=6)
        loss.backward()
        self.assertIsNotNone(pred.grad)
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_constant_prediction_on_centered_target_is_not_zero(self):
        # 目标残差均值为零；常数预测的平均余弦为零，损失应为 1。
        tgt = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        center = torch.zeros(2)
        pred = torch.ones(2, 2)
        loss, info = pooled_residual_cosine_loss(
            pred, tgt, center, torch.ones(2, dtype=torch.bool))
        self.assertTrue(info["valid"])
        self.assertAlmostEqual(float(loss.detach()), 1.0, places=6)
        self.assertAlmostEqual(info["cos_mean"], 0.0, places=6)

    def test_common_offset_invariance(self):
        torch.manual_seed(3)
        tgt = torch.randn(5, 8)
        pred = torch.randn(5, 8, requires_grad=True)
        center = torch.randn(8)
        valid = torch.ones(5, dtype=torch.bool)
        base, _ = pooled_residual_cosine_loss(pred, tgt, center, valid)
        shift = torch.randn(8) * 10.0
        shifted, _ = pooled_residual_cosine_loss(
            pred + shift, tgt + shift, center + shift, valid)
        self.assertAlmostEqual(float(base.detach()), float(shifted.detach()), places=5)

    def test_invalid_rows_bypass_with_finite_zero_gradient(self):
        pred = torch.randn(2, 8, requires_grad=True)
        tgt = torch.zeros(2, 8)
        loss, info = pooled_residual_cosine_loss(
            pred, tgt, torch.zeros(8), torch.zeros(2, dtype=torch.bool))
        self.assertEqual(float(loss), 0.0)
        self.assertFalse(info["valid"])
        loss.backward()
        self.assertIsNotNone(pred.grad)
        self.assertEqual(float(pred.grad.abs().sum()), 0.0)

    def test_config_validation(self):
        cfg = build_config(
            "tiny", cross_pred_pool_residual_weight=0.5,
            cross_pred_pool_queue=64, cross_pred_pool_min_rows=2)
        self.assertEqual(cfg.cross_pred_pool_residual_weight, 0.5)
        with self.assertRaisesRegex(ValueError, "cross_mask=True"):
            build_config("tiny", cross_mask=False,
                         cross_pred_pool_residual_weight=0.5)
        with self.assertRaises(ValueError):
            build_config("tiny", cross_pred_pool_queue=1,
                         cross_pred_pool_residual_weight=0.5)
        with self.assertRaises(ValueError):
            build_config("tiny", cross_pred_pool_queue=8,
                         cross_pred_pool_min_rows=9,
                         cross_pred_pool_residual_weight=0.5)
        with self.assertRaises(ValueError):
            build_config("tiny", cross_pred_pool_eps=0.0,
                         cross_pred_pool_residual_weight=0.5)


if __name__ == "__main__":
    unittest.main()

"""C324 / DEV §2.2.85：残差 VICReg 的有限代数与训练接线。

覆盖：默认关闭与配置校验、对齐零值、方差铰链的常量残差见证与达标零值、
协方差去相关、文本 stop-grad、队列用当前 μ 重算残差、置换不变、
B=1/g=4 的 pending/commit 时序、状态保存恢复。
"""
import unittest

import torch

from model.config import build_config, validate_cross_modal_config
from model.jepa import MultimodalJEPA
from model.residual_queue import ResidualQueueVICReg


class ResidualVICRegAlgebraTests(unittest.TestCase):
    def _module(self, **kw):
        values = dict(dim=2, num_classes=3, capacity=8, beta=0.5,
                      align_weight=0.1, var_weight=1.0, var_target=0.5,
                      cov_weight=0.04, eps=1e-6)
        values.update(kw)
        return ResidualQueueVICReg(**values)

    def test_alignment_zero_and_text_stop_grad(self):
        module = self._module()
        z = torch.tensor([[1.0, 0.0]], requires_grad=True)
        zt = z.detach().clone().requires_grad_(True)
        loss, info = module.loss(z, zt, torch.tensor([0]), torch.tensor([True]))
        self.assertAlmostEqual(float(info["align"]), 0.0, places=5)
        self.assertAlmostEqual(float(info["align_cos"]), 1.0, places=5)
        loss.backward()
        self.assertIsNotNone(z.grad)
        self.assertIsNone(zt.grad)

    def test_constant_residual_variance_witness(self):
        module = self._module()
        c = torch.tensor([[1.0, 0.0]])
        module._enqueue(c.repeat(4, 1), c.repeat(4, 1),
                        torch.zeros(4, dtype=torch.long))
        loss, info = module.loss(c, c, torch.tensor([0]), torch.tensor([True]))
        # 常量残差：每维 std=sqrt(eps)≈.001 → 方差铰链≈γ；协方差为 0。
        self.assertAlmostEqual(float(info["queue_var_loss"]), 0.5, places=2)
        self.assertAlmostEqual(float(info["queue_cov_loss"]), 0.0, places=5)
        self.assertAlmostEqual(float(loss), 0.5, places=2)

    def test_spread_at_or_above_target_has_zero_hinge(self):
        module = self._module()
        rows = torch.tensor([[1.0, 1.0], [-1.0, -1.0]])
        module._enqueue(rows, rows, torch.zeros(2, dtype=torch.long))
        _, info = module.loss(rows[:1], rows[:1], torch.tensor([0]),
                              torch.tensor([True]))
        self.assertEqual(float(info["queue_var_loss"]), 0.0)
        # 两维完全相关：off-diagonal 平方和 / d > 0。
        self.assertGreater(float(info["queue_cov_loss"]), 0.0)

    def test_uncorrelated_dims_have_zero_cov(self):
        module = self._module()
        rows = torch.tensor([[1.0, 1.0], [-1.0, -1.0],
                             [1.0, -1.0], [-1.0, 1.0]])
        module._enqueue(rows, rows, torch.zeros(4, dtype=torch.long))
        _, info = module.loss(rows[:1], rows[:1], torch.tensor([0]),
                              torch.tensor([True]))
        self.assertAlmostEqual(float(info["queue_cov_loss"]), 0.0, places=5)
        self.assertEqual(float(info["queue_var_loss"]), 0.0)

    def test_queue_residual_uses_current_class_mean(self):
        module = self._module()
        z = torch.tensor([[1.0, 0.0]])
        module.commit(z, z, torch.tensor([0]))
        self.assertAlmostEqual(float(module.class_mean[0, 0]), 0.5, places=6)
        # 队列存原始 z；用当前 μ 重算后残差为 z-μ。
        qi, _, _ = module._queue_residuals()
        self.assertAlmostEqual(float(qi[0, 0]), 0.5, places=6)

    def test_queue_order_invariance(self):
        module = self._module()
        rows = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, -1.0]])
        z = torch.tensor([[0.7, 0.2]])
        module._enqueue(rows, rows, torch.zeros(4, dtype=torch.long))
        a, _ = module.loss(z, z, torch.tensor([0]), torch.tensor([True]))
        other = self._module()
        perm = torch.tensor([2, 0, 3, 1])
        other._enqueue(rows[perm], rows[perm], torch.zeros(4, dtype=torch.long))
        b, _ = other.loss(z, z, torch.tensor([0]), torch.tensor([True]))
        self.assertAlmostEqual(float(a), float(b), places=6)

    def test_bad_config(self):
        with self.assertRaises(ValueError):
            self._module(capacity=1)
        with self.assertRaises(ValueError):
            self._module(beta=0.0)
        with self.assertRaises(ValueError):
            self._module(var_target=0.0)
        with self.assertRaises(ValueError):
            self._module(var_weight=-1.0)
        with self.assertRaises(ValueError):
            self._module(eps=0.0)


class ResidualVICRegTrainingTests(unittest.TestCase):
    def _model(self, **overrides):
        cfg = build_config(
            "tiny", image_size=16, patch_size=8, text_max_len=8, heads=2, dim=8,
            hidden_dim=8, depth=1, core_depth=1, core_attn_layers=1,
            share_trunk=True, anchor_frozen=False, flow_enabled=False,
            score_enabled=False, psi_enabled=False, curriculum_enabled=False,
            **overrides)
        model = MultimodalJEPA(cfg, 32)
        model.train()
        return cfg, model

    def _batch(self):
        img = torch.randn(1, 3, 16, 16)
        ids = torch.tensor([[2, 5, 8, 3, 0, 0, 0, 0]])
        return img, ids

    def test_default_off_and_validation(self):
        cfg, model = self._model()
        self.assertEqual(cfg.residual_vicreg_weight, 0.0)
        self.assertIsNone(model.residual_vicreg)
        img, ids = self._batch()
        _, parts, _ = model(img, ids, pad_id=0, mask_id=4, step=1, total_steps=10)
        self.assertEqual(float(parts["residual_vicreg"]), 0.0)
        with self.assertRaises(ValueError):
            self._model(residual_vicreg_weight=0.1)
        with self.assertRaises(ValueError):
            validate_cross_modal_config(
                self._model(residual_vicreg_weight=0.1,
                            shared_concept_lexicon_ids=(5,))[0],
                require_content_ids=True)
        for bad in ({"residual_vicreg_capacity": 1}, {"residual_vicreg_beta": 0.0},
                    {"residual_vicreg_var_target": 0.0},
                    {"residual_vicreg_cov_weight": -1.0},
                    {"residual_vicreg_eps": 0.0}):
            with self.assertRaises(ValueError):
                self._model(**bad)

    def test_b1_g4_pending_commits_after_step(self):
        cfg, model = self._model(
            residual_vicreg_weight=0.1, residual_vicreg_capacity=16,
            shared_concept_lexicon_ids=(5, 6, 7))
        opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                              lr=0.01)
        sizes = []
        for micro in range(4):
            img, ids = self._batch()
            total, parts, stats = model(
                img, ids, pad_id=0, mask_id=4, step=1, total_steps=10,
                diagnostics=True)
            self.assertTrue(torch.isfinite(total))
            self.assertTrue(torch.isfinite(parts["residual_vicreg"]))
            sizes.append(int(stats["residual_vicreg_queue_size"]))
            self.assertEqual(int(stats["residual_vicreg_active_rows"]), 1)
            (total / 4).backward()
        self.assertEqual(sizes, [0, 0, 0, 0])
        self.assertEqual(len(model._residual_vicreg_pending), 4)
        opt.step()
        opt.zero_grad(set_to_none=True)
        model.commit_residual_queue()
        self.assertEqual(int(model.residual_vicreg.size), 4)
        self.assertEqual(len(model._residual_vicreg_pending), 0)
        self.assertEqual(int(model.residual_vicreg.class_rows.sum()), 4)
        model._reset_ac_buffer()
        img, ids = self._batch()
        total, parts, stats = model(
            img, ids, pad_id=0, mask_id=4, step=2, total_steps=10, diagnostics=True)
        self.assertEqual(int(stats["residual_vicreg_queue_size"]), 4)
        self.assertIn("residual_vicreg_queue_var_loss", stats)
        self.assertTrue(0.0 <= float(stats["residual_vicreg_queue_var_loss"]) <= 0.25)
        total.backward()
        self.assertIsNone(model.residual_vicreg.queue_image.grad)
        self.assertIsNone(model.residual_vicreg.class_mean.grad)

    def test_no_lexicon_word_rows_are_skipped(self):
        cfg, model = self._model(
            residual_vicreg_weight=0.1, shared_concept_lexicon_ids=(5, 6, 7))
        img = torch.randn(1, 3, 16, 16)
        ids = torch.tensor([[2, 8, 9, 3, 0, 0, 0, 0]])
        total, _, stats = model(
            img, ids, pad_id=0, mask_id=4, step=1, total_steps=10, diagnostics=True)
        self.assertTrue(torch.isfinite(total))
        self.assertEqual(int(stats["residual_vicreg_active_rows"]), 0)
        self.assertEqual(len(model._residual_vicreg_pending), 0)


if __name__ == "__main__":
    unittest.main()

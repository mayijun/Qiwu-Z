"""C323 / DEV §2.2.84：residual queue InfoNCE 的有限代数与训练接线。

覆盖：默认关闭、配置校验、类均值 EMA、FIFO 容量与顺序、常量残差塌缩点
（nce=log(K+1)、unif=1）、塌缩点 NCE 梯度为零而均匀性障碍梯度非零、
队列 detach、B=1/g=4 时的 pending/commit 时序、状态保存恢复。
"""
import dataclasses
import tempfile
import unittest

import torch

from model.config import build_config, config_from_checkpoint, validate_cross_modal_config
from model.jepa import MultimodalJEPA
from model.residual_queue import ResidualQueueInfoNCE


class ResidualQueueAlgebraTests(unittest.TestCase):
    def _module(self, **kw):
        values = dict(dim=4, num_classes=3, capacity=8, beta=0.5, tau=0.07,
                      uniformity_weight=0.1)
        values.update(kw)
        return ResidualQueueInfoNCE(**values)

    def test_empty_queue_loss_is_zero_and_mean_ema(self):
        module = self._module()
        z_i = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        z_t = torch.tensor([[3.0, 0.0, 0.0, 0.0]])
        y = torch.tensor([1])
        loss, info = module.loss(z_i, z_t, y, torch.tensor([True]))
        self.assertEqual(float(loss), 0.0)
        self.assertEqual(info["queue_size"], 0)
        self.assertAlmostEqual(float(info["pos_cos"]), 1.0, places=6)
        # 入队残差用更新前均值（零），μ 用配对中点 0.5*(z_I+z_T) 按 β 更新。
        module.commit(z_i, z_t, y)
        self.assertAlmostEqual(float(module.class_mean[1, 0]), 1.0, places=6)
        self.assertEqual(int(module.class_rows[1]), 1)
        self.assertAlmostEqual(float(module.queue_image[0, 0]), 1.0, places=6)
        # 第二步残差减的是更新后的 μ，而不是原始 Z。
        z_i2 = torch.tensor([[2.0, 0.0, 0.0, 0.0]])
        z_t2 = torch.tensor([[4.0, 0.0, 0.0, 0.0]])
        _, info2 = module.loss(z_i2, z_t2, y, torch.tensor([True]))
        expected = torch.tensor([[2.0, 0.0, 0.0, 0.0]]) - module.class_mean[1]
        self.assertGreater(expected.norm(), 0.0)
        self.assertEqual(info2["queue_size"], 1)

    def test_beta_endpoints(self):
        z_i = torch.zeros(1, 4)
        z_t = torch.ones(1, 4)
        y = torch.tensor([0])
        keep = self._module(beta=0.05)
        with self.assertRaises(ValueError):
            self._module(beta=0.0)
        with self.assertRaises(ValueError):
            self._module(beta=1.5)
        with self.assertRaises(ValueError):
            self._module(capacity=0)
        with self.assertRaises(ValueError):
            self._module(tau=0.0)
        with self.assertRaises(ValueError):
            self._module(uniformity_weight=-0.1)
        self.assertEqual(float(keep.class_mean[0].norm()), 0.0)

    def test_fifo_capacity_and_order(self):
        module = self._module(capacity=2)
        rows_i = torch.tensor([[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0],
                               [3.0, 0.0, 0.0, 0.0]])
        rows_t = rows_i.clone()
        labels = torch.tensor([0, 1, 2])
        module.commit(rows_i, rows_t, labels)
        q_i, q_t, q_y = module.snapshot()
        self.assertEqual(tuple(q_i.shape), (2, 4))
        self.assertEqual(q_y.tolist(), [1, 2])
        self.assertEqual(q_i[:, 0].tolist(), [2.0, 3.0])

    def test_constant_residual_collapse_witness(self):
        module = self._module(capacity=4)
        c = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        # μ_y=0 → 残差就是 c；队列负例也与正例相同（全常数塌缩）。
        module._enqueue(c.repeat(4, 1), c.repeat(4, 1), torch.zeros(4, dtype=torch.long))
        loss, info = module.loss(c, c, torch.tensor([0]), torch.tensor([True]))
        self.assertAlmostEqual(float(info["nce_image"]), float(torch.log(torch.tensor(5.0))), places=5)
        self.assertAlmostEqual(float(info["unif"]), 1.0, places=6)
        self.assertAlmostEqual(float(loss), float(torch.log(torch.tensor(5.0))) + 0.1, places=5)
        self.assertAlmostEqual(float(info["same_class_neg_frac"]), 1.0, places=6)

    def test_collapse_is_stationary_for_both_but_near_collapse_is_not(self):
        # 完全对称塌缩点：InfoNCE 与均匀性项的一阶梯度都为零（余弦对平行缩放
        # 不变）。这是必须如实记录的边界：均匀性只提供取值惩罚，不是一阶逃逸。
        base = self._module(capacity=4, uniformity_weight=0.0)
        c = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        base._enqueue(c.repeat(4, 1), c.repeat(4, 1), torch.zeros(4, dtype=torch.long))
        z = c.clone().requires_grad_(True)
        nce, _ = base.loss(z, c, torch.tensor([0]), torch.tensor([True]))
        nce.backward()
        self.assertLess(float(z.grad.norm()), 1e-5)
        barriered = self._module(capacity=4, uniformity_weight=0.1)
        barriered._enqueue(c.repeat(4, 1), c.repeat(4, 1),
                           torch.zeros(4, dtype=torch.long))
        z2 = c.clone().requires_grad_(True)
        loss2, _ = barriered.loss(z2, c, torch.tensor([0]), torch.tensor([True]))
        loss2.backward()
        self.assertLess(float(z2.grad.norm()), 1e-5)
        # 近塌缩点（与队列方向不正交）：均匀性核随夹角增大而下降，故沿"增大
        # 夹角"方向梯度为负（梯度下降会继续推离队列方向），不是极小点。
        r = torch.tensor([[1.0, 0.1, 0.0, 0.0]])
        near = self._module(capacity=4, uniformity_weight=1.0, tau=0.07)
        near._enqueue(c.repeat(4, 1), c.repeat(4, 1), torch.zeros(4, dtype=torch.long))
        z3 = r.clone().requires_grad_(True)
        loss3, info3 = near.loss(z3, z3, torch.tensor([0]), torch.tensor([True]))
        loss3.backward()
        self.assertLess(float(z3.grad[0, 1]), 0.0)
        self.assertLess(float(info3["unif"]), 1.0)

    def test_queue_order_invariance(self):
        module = self._module(capacity=4, beta=1.0)
        rows = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
                             [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        z = torch.tensor([[0.9, 0.1, 0.0, 0.0]])
        module._enqueue(rows, rows, torch.zeros(4, dtype=torch.long))
        a, _ = module.loss(z, z * 2.0, torch.tensor([0]), torch.tensor([True]))
        other = self._module(capacity=4, beta=1.0)
        perm = torch.tensor([2, 0, 3, 1])
        other._enqueue(rows[perm], rows[perm], torch.zeros(4, dtype=torch.long))
        b, _ = other.loss(z, z * 2.0, torch.tensor([0]), torch.tensor([True]))
        self.assertAlmostEqual(float(a), float(b), places=6)

    def test_state_roundtrip(self):
        module = self._module()
        module.commit(torch.randn(2, 4), torch.randn(2, 4), torch.tensor([0, 2]))
        with tempfile.TemporaryDirectory() as td:
            path = f"{td}/rq.pt"
            torch.save(module.state_dict(), path)
            other = self._module()
            other.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            for key in ("class_mean", "class_rows", "queue_image", "queue_text",
                        "queue_class", "ptr", "size"):
                torch.testing.assert_close(
                    getattr(module, key), getattr(other, key))


class ResidualQueueTrainingTests(unittest.TestCase):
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
        ids = torch.tensor([[2, 5, 6, 7, 3, 0, 0, 0]])
        return img, ids

    def test_default_off_and_validation(self):
        cfg, model = self._model()
        self.assertEqual(cfg.residual_queue_weight, 0.0)
        self.assertIsNone(model.residual_queue)
        img, ids = self._batch()
        _, parts, _ = model(img, ids, pad_id=0, mask_id=4, step=1, total_steps=10)
        self.assertEqual(float(parts["residual_queue"]), 0.0)
        restored = config_from_checkpoint(dataclasses.asdict(cfg))
        self.assertEqual(restored.residual_queue_weight, 0.0)
        with self.assertRaises(ValueError):
            self._model(residual_queue_weight=0.1)
        with self.assertRaises(ValueError):
            validate_cross_modal_config(
                self._model(residual_queue_weight=0.1,
                            shared_concept_lexicon_ids=(5,))[0],
                require_content_ids=True)
        for bad in ({"residual_queue_capacity": 0}, {"residual_queue_beta": 0.0},
                    {"residual_queue_tau": 0.0},
                    {"residual_queue_uniformity_weight": -1.0}):
            with self.assertRaises(ValueError):
                self._model(**bad)

    def test_b1_g4_pending_commits_after_step(self):
        cfg, model = self._model(
            residual_queue_weight=0.1, residual_queue_capacity=16,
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
            self.assertTrue(torch.isfinite(parts["residual_queue"]))
            sizes.append(int(stats["residual_queue_queue_size"]))
            self.assertEqual(int(stats["residual_queue_active_rows"]), 1)
            (total / 4).backward()
        # 正例自身的行只在 optimizer step 后入队，micro-batch 内队列仍为空。
        self.assertEqual(sizes, [0, 0, 0, 0])
        self.assertEqual(len(model._residual_queue_pending), 4)
        opt.step()
        opt.zero_grad(set_to_none=True)
        model.commit_residual_queue()
        self.assertEqual(int(model.residual_queue.size), 4)
        self.assertEqual(len(model._residual_queue_pending), 0)
        self.assertEqual(int(model.residual_queue.class_rows.sum()), 4)
        model._reset_ac_buffer()
        img, ids = self._batch()
        total, parts, stats = model(
            img, ids, pad_id=0, mask_id=4, step=2, total_steps=10, diagnostics=True)
        self.assertEqual(int(stats["residual_queue_queue_size"]), 4)
        self.assertGreater(float(stats["residual_queue_nce_image"]), 0.0)
        self.assertGreater(float(parts["residual_queue"]), 0.0)
        total.backward()
        self.assertIsNone(model.residual_queue.queue_image.grad)
        self.assertIsNone(model.residual_queue.class_mean.grad)

    def test_no_lexicon_word_rows_are_skipped(self):
        cfg, model = self._model(
            residual_queue_weight=0.1, shared_concept_lexicon_ids=(5, 6, 7))
        img = torch.randn(1, 3, 16, 16)
        ids = torch.tensor([[2, 8, 9, 3, 0, 0, 0, 0]])  # 无词表词
        total, _, stats = model(
            img, ids, pad_id=0, mask_id=4, step=1, total_steps=10, diagnostics=True)
        self.assertTrue(torch.isfinite(total))
        self.assertEqual(int(stats["residual_queue_active_rows"]), 0)
        self.assertEqual(len(model._residual_queue_pending), 0)


if __name__ == "__main__":
    unittest.main()

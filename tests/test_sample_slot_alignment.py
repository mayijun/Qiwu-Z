"""§2.2.52 共享槽读出：槽形状、FIFO、常数槽损失与模型接线回归。"""
import math
import unittest

import torch
import torch.nn.functional as F

from model.config import build_config
from model.jepa import MultimodalJEPA
from model.sample_contrast import (
    SampleSlotQueue,
    sample_slot_contrast_loss,
)
from model.sample_pool import SampleCrossAttentionPool


class SampleSlotReadoutTests(unittest.TestCase):
    def test_slots_shape_mask_and_backward(self):
        torch.manual_seed(61)
        pool = SampleCrossAttentionPool(8, num_queries=2, heads=2, cond_rank=4)
        tokens = torch.randn(1, 7, 8, requires_grad=True)
        valid = torch.tensor([[1, 1, 0, 1, 0, 0, 1]], dtype=torch.bool)
        slots = pool(tokens, valid, return_slots=True)
        self.assertEqual(tuple(slots.shape), (1, 2, 8))
        empty = torch.zeros_like(valid)
        self.assertEqual(float(pool(tokens, empty, return_slots=True).abs().sum()), 0.0)
        slots.square().sum().backward()
        self.assertTrue(torch.isfinite(tokens.grad).all())
        self.assertIsNotNone(pool.query.grad)
        with self.assertRaises(ValueError):
            pool(tokens, valid, return_weights=True, return_slots=True)

    def test_slot_queue_capacity_and_order(self):
        queue = SampleSlotQueue(4, 2, 3)
        rows = torch.arange(5 * 2 * 3, dtype=torch.float32).reshape(5, 2, 3)
        queue.enqueue(rows)
        snap = queue.snapshot()
        self.assertEqual(tuple(snap.shape), (4, 2, 3))
        torch.testing.assert_close(snap, rows[-4:])
        self.assertEqual(int(queue.size), 4)

    def test_min_queue_bypass_returns_pending(self):
        qi, qt = SampleSlotQueue(8, 2, 4), SampleSlotQueue(8, 2, 4)
        si = torch.randn(1, 2, 4, requires_grad=True)
        st = torch.randn(1, 2, 4, requires_grad=True)
        loss, var, info, pi, pt = sample_slot_contrast_loss(
            si, st, torch.ones(1, dtype=torch.bool), qi, qt, min_queue=2)
        self.assertEqual(float(loss.detach()), 0.0)
        self.assertEqual(float(var.detach()), 0.0)
        self.assertFalse(info["valid"])
        self.assertEqual(tuple(pi.shape), (1, 2, 4))
        self.assertEqual(tuple(pt.shape), (1, 2, 4))

    def test_constant_slots_loss_is_log_n(self):
        k, d, q = 2, 4, 4
        qi, qt = SampleSlotQueue(8, k, d), SampleSlotQueue(8, k, d)
        qi.enqueue(torch.zeros(q, k, d))
        qt.enqueue(torch.zeros(q, k, d))
        si = torch.zeros(1, k, d, requires_grad=True)
        st = torch.zeros(1, k, d, requires_grad=True)
        loss, _, info, _, _ = sample_slot_contrast_loss(
            si, st, torch.ones(1, dtype=torch.bool), qi, qt, min_queue=2)
        self.assertTrue(info["valid"])
        torch.testing.assert_close(
            loss, torch.tensor(math.log(q + 1)), atol=1e-5, rtol=1e-5)

    def test_variance_hinge_constant_is_one(self):
        k, d, q = 2, 4, 4
        qi, qt = SampleSlotQueue(8, k, d), SampleSlotQueue(8, k, d)
        qi.enqueue(torch.zeros(q, k, d))
        qt.enqueue(torch.zeros(q, k, d))
        si = torch.zeros(1, k, d, requires_grad=True)
        st = torch.zeros(1, k, d, requires_grad=True)
        _, var, _, _, _ = sample_slot_contrast_loss(
            si, st, torch.ones(1, dtype=torch.bool), qi, qt,
            min_queue=2, var_weight=1.0)
        torch.testing.assert_close(var, torch.tensor(1.0), atol=1e-6, rtol=1e-6)

    def test_batch_positive_is_same_row_not_always_zero(self):
        k, d, q = 1, 2, 2
        qi, qt = SampleSlotQueue(8, k, d), SampleSlotQueue(8, k, d)
        qi.enqueue(torch.zeros(q, k, d))
        qt.enqueue(torch.zeros(q, k, d))
        si = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
        st = torch.tensor([[[0.0, 1.0]], [[1.0, 0.0]]])
        paired = torch.ones(2, dtype=torch.bool)

        def value(a, b):
            loss, _, info, _, _ = sample_slot_contrast_loss(
                a, b, paired, qi, qt, min_queue=2,
                temperature=0.1, center=False)
            self.assertTrue(info["valid"])
            return loss

        base = value(si, st)
        # Independently derive the expected paired CE from row-wise cosines.
        # Queue rows are zero after centering is disabled; their normalized
        # vectors are zero and contribute zero logits.
        keys_t = F.normalize(st, dim=-1)
        keys_i = F.normalize(si, dim=-1)
        logits_i = torch.einsum("nkd,mkd->nkm", F.normalize(si, dim=-1), keys_t) / 0.1
        logits_t = torch.einsum("nkd,mkd->nkm", F.normalize(st, dim=-1), keys_i) / 0.1
        # Two zero-history keys append two zero logits per row in the real
        # loss; include them in the expectation.
        zeros = torch.zeros(2, 1, 2)
        full_i = torch.cat([logits_i, zeros], dim=-1)
        full_t = torch.cat([logits_t, zeros], dim=-1)
        expected = 0.5 * (
            F.cross_entropy(full_i[:, 0], torch.tensor([0, 1]))
            + F.cross_entropy(full_t[:, 0], torch.tensor([0, 1])))
        torch.testing.assert_close(base, expected, atol=1e-6, rtol=1e-6)

    def test_aligned_slots_beat_constant(self):
        torch.manual_seed(62)
        k, d, q = 2, 8, 8
        qi, qt = SampleSlotQueue(16, k, d), SampleSlotQueue(16, k, d)
        qi.enqueue(torch.randn(q, k, d))
        qt.enqueue(torch.randn(q, k, d))
        pair = torch.randn(1, k, d)
        aligned, _, ainfo, _, _ = sample_slot_contrast_loss(
            pair.clone().requires_grad_(True), pair.clone().requires_grad_(True),
            torch.ones(1, dtype=torch.bool), qi, qt, min_queue=2)
        const = torch.zeros(1, k, d, requires_grad=True)
        constant, _, cinfo, _, _ = sample_slot_contrast_loss(
            const, const, torch.ones(1, dtype=torch.bool), qi, qt, min_queue=2)
        self.assertTrue(ainfo["valid"] and cinfo["valid"])
        self.assertLess(float(aligned.detach()), float(constant.detach()))


class SampleSlotModelTests(unittest.TestCase):
    def _cfg(self, **overrides):
        base = dict(
            dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=6, flow_enabled=False,
            score_enabled=False, psi_enabled=False, pac_enabled=False,
            curriculum_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, sample_contrast_weight=0.0,
            sample_pool_kind="crossattn", sample_pool_num_queries=2,
            sample_pool_heads=4, sample_pool_slot_weight=1.0,
            sample_pool_slot_queue=8, sample_pool_slot_min_queue=2)
        base.update(overrides)
        return build_config("tiny", **base)

    def test_config_requires_crossattn(self):
        with self.assertRaises(ValueError):
            build_config("tiny", sample_pool_kind="mean",
                         sample_pool_slot_weight=1.0)

    def test_model_creates_queues_and_commits(self):
        cfg = self._cfg()
        model = MultimodalJEPA(cfg, 32)
        self.assertIsNotNone(model.sample_pool)
        self.assertIsNotNone(model.sample_slot_queue_image)
        self.assertIsNotNone(model.sample_slot_queue_text)
        model._sample_slot_pending["image"].append(torch.randn(1, 2, 16))
        model._sample_slot_pending["text"].append(torch.randn(1, 2, 16))
        model.commit_sample_slot_queue()
        self.assertEqual(int(model.sample_slot_queue_image.size), 1)
        self.assertEqual(int(model.sample_slot_queue_text.size), 1)


if __name__ == "__main__":
    unittest.main()

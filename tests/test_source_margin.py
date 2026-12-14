"""C325 / DEV §2.2.86：源交换 margin 与 donor bank 的有限代数与接线。"""
import unittest

import torch

from model.config import build_config, validate_cross_modal_config
from model.jepa import MultimodalJEPA
from model.representation import CrossModalReader
from model.source_margin import SourceDonorBank, source_swap_margin


class SourceDonorBankTests(unittest.TestCase):
    def test_fifo_sample_and_state(self):
        bank = SourceDonorBank(capacity=2, tokens=3, dim=2, seed=7)
        self.assertEqual(bank.sample(), (None, None))
        rows = torch.arange(18, dtype=torch.float32).reshape(3, 3, 2)
        valid = torch.ones(3, 3, dtype=torch.bool)
        bank.enqueue(rows[:1], valid[:1])
        bank.enqueue(rows[1:2], valid[1:2])
        bank.enqueue(rows[2:3], valid[2:3])
        self.assertEqual(int(bank.size), 2)
        donor, dv = bank.sample()
        self.assertEqual(tuple(donor.shape), (1, 3, 2))
        self.assertTrue(bool(dv.all()))
        self.assertFalse(donor.requires_grad)
        # 最新两行：rows[1], rows[2]；row2 覆盖 slot0。
        self.assertEqual(int(bank.rows[0, 0, 0]), 12)
        self.assertEqual(int(bank.rows[1, 0, 0]), 6)
        with self.assertRaises(ValueError):
            bank.enqueue(torch.zeros(1, 4, 2), torch.ones(1, 4, dtype=torch.bool))

    def test_margin_value_and_gradient_direction(self):
        own = torch.tensor(5.0)
        donor = torch.tensor(5.0, requires_grad=True)
        loss = source_swap_margin(donor, own, 0.2)
        self.assertAlmostEqual(float(loss), float(torch.nn.functional.softplus(
            torch.tensor(0.2))), places=6)
        loss.backward()
        # 最小化 softplus(m + own - donor) 必须抬高 donor CE：梯度为负。
        self.assertIsNotNone(donor.grad)
        self.assertLess(float(donor.grad), 0.0)
        own2 = torch.tensor(5.0, requires_grad=True)
        loss2 = source_swap_margin(torch.tensor(5.0), own2, 0.2)
        # own 分支也连通：压低 own CE 是目标的另一半。
        self.assertTrue(loss2.requires_grad)
        loss2.backward()
        self.assertGreater(float(own2.grad), 0.0)

    def test_margin_decreases_with_donor_gap(self):
        own = torch.tensor(5.0)
        a = source_swap_margin(torch.tensor(5.1), own, 0.2)
        b = source_swap_margin(torch.tensor(5.5), own, 0.2)
        self.assertGreater(float(a), float(b))
        # 铰链在 gap>=m 后饱和：donor 更差不再显著降低 loss。
        c = source_swap_margin(torch.tensor(10.0), own, 0.2)
        self.assertLess(float(c), 0.01)

    def test_old_sign_was_anti_contrastive(self):
        # 旧写法 softplus(m + donor - own) 对 donor 严格递增：最小化它会压低
        # donor CE（奖励源不变性），因此不能再用。
        m = 0.2
        own = torch.tensor(5.0)
        old_a = torch.nn.functional.softplus(m + torch.tensor(5.1) - own)
        old_b = torch.nn.functional.softplus(m + torch.tensor(5.5) - own)
        self.assertLess(float(old_a), float(old_b))


class ReaderScaleTests(unittest.TestCase):
    def test_scale_zero_changes_output_but_stays_finite(self):
        torch.manual_seed(0)
        q = torch.randn(1, 4, 8)
        src = torch.randn(1, 6, 8)
        sv = torch.ones(1, 6, dtype=torch.bool)
        r1 = CrossModalReader(8, 2, query_residual_scale=1.0)
        r0 = CrossModalReader(8, 2, query_residual_scale=0.0)
        r0.load_state_dict(r1.state_dict())
        r1.eval(); r0.eval()
        with torch.no_grad():
            a = r1(q, src, source_valid=sv)
            b = r0(q, src, source_valid=sv)
        self.assertTrue(torch.isfinite(b).all())
        self.assertGreater(float((a - b).abs().max()), 1e-4)
        with self.assertRaises(ValueError):
            CrossModalReader(8, 2, query_residual_scale=1.5)


class SourceMarginTrainingTests(unittest.TestCase):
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
        self.assertEqual(cfg.source_swap_margin_weight, 0.0)
        self.assertIsNone(model.source_donor_bank)
        self.assertEqual(cfg.cross_txt_query_residual_scale, 1.0)
        img, ids = self._batch()
        _, parts, _ = model(img, ids, pad_id=0, mask_id=4, step=1, total_steps=10)
        self.assertEqual(float(parts["source_swap_margin"]), 0.0)
        with self.assertRaises(ValueError):
            self._model(cross_txt_query_residual_scale=1.5)
        with self.assertRaises(ValueError):
            self._model(source_swap_margin_weight=-1.0)
        with self.assertRaises(ValueError):
            self._model(source_swap_margin_capacity=0)
        with self.assertRaises(ValueError):
            self._model(source_swap_margin_m=float("nan"))

    def test_b1_g4_margin_after_bank_fills(self):
        cfg, model = self._model(
            source_swap_margin_weight=0.1, source_swap_margin_capacity=8,
            cross_txt_query_residual_scale=0.0)
        opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                              lr=0.01)
        for micro in range(4):
            img, ids = self._batch()
            total, parts, stats = model(
                img, ids, pad_id=0, mask_id=4, step=1, total_steps=10,
                diagnostics=True)
            self.assertEqual(float(parts["source_swap_margin"]), 0.0)
            self.assertEqual(int(stats["source_swap_margin_valid"]), 0)
            (total / 4).backward()
        self.assertEqual(len(model._source_donor_pending), 4)
        opt.step()
        opt.zero_grad(set_to_none=True)
        model.commit_source_donor()
        self.assertEqual(int(model.source_donor_bank.size), 4)
        self.assertEqual(len(model._source_donor_pending), 0)
        model._reset_ac_buffer()
        img, ids = self._batch()
        total, parts, stats = model(
            img, ids, pad_id=0, mask_id=4, step=2, total_steps=10, diagnostics=True)
        self.assertEqual(int(stats["source_swap_margin_valid"]), 1)
        self.assertTrue(torch.isfinite(parts["source_swap_margin"]))
        self.assertGreater(float(parts["source_swap_margin"]), 0.0)
        total.backward()
        self.assertIsNone(model.source_donor_bank.rows.grad)


if __name__ == "__main__":
    unittest.main()

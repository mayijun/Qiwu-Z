"""DEV §2.2.88：冻结锚 + 平衡候选受限 CE 的单元测试。"""

import math
import unittest

import torch
import torch.nn.functional as F

from model.shared_concept import (
    balanced_candidate_concept_loss,
    balanced_candidate_logits,
)


class BalancedCandidateAnchorTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.dim = 8
        self.head = torch.nn.Linear(self.dim, 5, bias=False)

    def _tokens(self, pooled):
        # [B,1,d] 单 token：masked_mean 退化为该 token。
        return pooled.unsqueeze(1)

    def test_gather_matches_manual_cosine(self):
        pooled = torch.randn(2, self.dim)
        cand = torch.tensor([[0, 2], [3, 1]])
        tau = 0.07
        got = balanced_candidate_logits(pooled, self.head.weight, cand, tau=tau)
        z = F.normalize(pooled, dim=-1)
        w = F.normalize(self.head.weight, dim=-1)
        full = (z @ w.t()) / tau
        want = torch.stack([full[0, cand[0]], full[1, cand[1]]])
        self.assertTrue(torch.allclose(got, want, atol=1e-6))

    def test_mask_fills_neg_large(self):
        pooled = torch.randn(2, self.dim)
        cand = torch.tensor([[0, 2], [3, 1]])
        mask = torch.tensor([[True, False], [True, True]])
        got = balanced_candidate_logits(pooled, self.head.weight, cand,
                                        cand_mask=mask)
        self.assertLess(float(got[0, 1]), -1e3)
        self.assertTrue(torch.isfinite(got[0, 0]))

    def test_gradient_flows_to_pooled_not_weight(self):
        pooled = torch.randn(1, self.dim, requires_grad=True)
        cand = torch.tensor([[0, 1, 2, 3, 4]])
        # gold=0；随机锚行下 gold 一般不是 argmax，梯度非零。
        gold = torch.tensor([0])
        self.head.weight.requires_grad_(True)
        total, loss, _ = balanced_candidate_concept_loss(
            self.head, self._tokens(pooled), torch.ones(1, 1, dtype=torch.bool),
            cand, gold, tau=0.07)
        total.backward()
        self.assertIsNotNone(pooled.grad)
        self.assertGreater(float(pooled.grad.abs().sum()), 0.0)
        self.assertIsNone(self.head.weight.grad)

    def test_identical_rows_give_log_k(self):
        weight = torch.randn(1, self.dim).repeat(4, 1)
        pooled = torch.randn(1, self.dim)
        cand = torch.tensor([[0, 1, 2, 3]])
        got = balanced_candidate_logits(pooled, weight, cand, tau=0.07)
        # 行相同 ⇒ logits 全等 ⇒ CE = log K。
        self.assertTrue(torch.allclose(got, got[:, :1].expand_as(got), atol=1e-6))
        self.assertAlmostEqual(float(F.cross_entropy(got, torch.tensor([2]))),
                               math.log(4), places=5)

    def test_balanced_two_candidate_floor(self):
        # 两个样本共享同一 pooled、gold 分别 0/1：平均 CE ≥ log 2。
        weight = torch.randn(2, self.dim)
        pooled = torch.randn(1, self.dim).repeat(2, 1)
        cand = torch.tensor([[0, 1], [0, 1]])
        gold = torch.tensor([0, 1])
        logits = balanced_candidate_logits(pooled, weight, cand, tau=0.07)
        mean_ce = float(F.cross_entropy(logits, gold))
        self.assertGreaterEqual(mean_ce, math.log(2) - 1e-6)

    def test_invalid_inputs_raise(self):
        pooled = torch.randn(1, self.dim)
        cand = torch.tensor([[0, 1]])
        with self.assertRaises(ValueError):
            balanced_candidate_logits(pooled, self.head.weight, cand, tau=0.0)
        with self.assertRaises(ValueError):
            balanced_candidate_logits(pooled, self.head.weight,
                                      torch.tensor([[0, 9]]))
        with self.assertRaises(ValueError):
            balanced_candidate_logits(
                pooled, self.head.weight, cand,
                cand_mask=torch.tensor([[True, True, True]]))
        with self.assertRaises(ValueError):
            balanced_candidate_concept_loss(
                self.head, self._tokens(pooled), torch.ones(1, 1, dtype=torch.bool),
                cand, torch.tensor([2]))


if __name__ == "__main__":
    unittest.main()

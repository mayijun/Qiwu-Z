import math
import unittest

import torch
import torch.nn.functional as F

from dev.probe_moment_bank_readout import (
    compare_readouts,
    evaluate_stream,
)
from model.sample_contrast import SampleContrastiveHead, SampleQueue
from dev.probe_moment_bank_readout import evaluate_ckpt_queue


class MomentBankReadoutTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.d = 8
        self.s = 1.0 / 0.07
        self.q = F.normalize(torch.randn(self.d, dtype=torch.float64), dim=0)
        self.kp = F.normalize(torch.randn(self.d, dtype=torch.float64), dim=0)
        self.neg = F.normalize(
            torch.randn(16, self.d, dtype=torch.float64), dim=1)

    def test_bk2_exact_gradient_matches_autograd(self):
        q = self.q.clone().requires_grad_(True)
        logits = self.s * (self.neg @ q)
        lse_neg = torch.logsumexp(logits, dim=0)
        loss = -self.s * (q @ self.kp) + torch.logaddexp(
            self.s * (q @ self.kp), lse_neg)
        (g_auto,) = torch.autograd.grad(loss, q)
        p = torch.softmax(logits, dim=0)
        p_pos = torch.sigmoid(lse_neg - self.s * (q @ self.kp))
        g_formula = self.s * p_pos * (p @ self.neg - self.kp)
        self.assertTrue(torch.allclose(g_auto, g_formula, atol=1e-10))

    def test_bk7_moment_gradient_matches_autograd(self):
        mu = self.neg.mean(dim=0)
        sigma = (self.neg - mu).t() @ (self.neg - mu) / self.neg.size(0)
        q = self.q.clone().requires_grad_(True)
        m = (math.log(self.neg.size(0)) + self.s * (q @ mu)
             + 0.5 * self.s ** 2 * (q @ sigma @ q)
             - self.s * (q @ self.kp))
        loss = F.softplus(m)
        (g_auto,) = torch.autograd.grad(loss, q)
        g_formula = self.s * torch.sigmoid(m) * (
            mu + self.s * sigma @ q - self.kp)
        self.assertTrue(torch.allclose(g_auto, g_formula, atol=1e-10))

    def test_permutation_invariance_and_finite_metrics(self):
        a = compare_readouts(self.q, self.kp, self.neg, scale=self.s)
        perm = torch.randperm(self.neg.size(0))
        b = compare_readouts(self.q, self.kp, self.neg[perm], scale=self.s)
        for key in ("exact_loss", "moment_loss", "g_exact_norm",
                    "g_moment_norm", "ess_neg"):
            self.assertAlmostEqual(a[key], b[key], places=9, msg=key)
        self.assertGreater(a["ess_neg"], 1.0)
        self.assertIsNotNone(a["moment_exact_cos_tan"])

    def test_collapse_is_positive_loss_but_zero_gradient(self):
        k = F.normalize(torch.randn(self.d, dtype=torch.float64), dim=0)
        neg = k.unsqueeze(0).repeat(8, 1)
        out = compare_readouts(self.q, k, neg, scale=self.s)
        self.assertGreater(out["exact_loss"], 0.0)
        self.assertGreater(out["moment_loss"], 0.0)
        self.assertLess(out["g_exact_norm"], 1e-10)
        self.assertLess(out["g_moment_norm"], 1e-10)
        self.assertLess(out["g_mean_norm"], 1e-10)

    def test_moment_collision_same_bank_different_exact(self):
        # 四个键的均值为 0、协方差相同，但 q 对其中一个方向的 logit 不同。
        e1 = torch.zeros(self.d, dtype=torch.float64)
        e2 = torch.zeros(self.d, dtype=torch.float64)
        e1[0], e2[1] = 1.0, 1.0
        a = torch.stack([e1, -e1, e2, -e2])
        rot = torch.nn.functional.normalize(
            torch.tensor([1.0, 1.0] + [0.0] * (self.d - 2),
                         dtype=torch.float64), dim=0)
        r1 = rot
        r2 = torch.stack([-rot[1], rot[0]])
        r2 = F.pad(r2, (0, self.d - 2))
        b = torch.stack([r1, -r1, r2, -r2])
        q = e1
        kp = -e1
        oa = compare_readouts(q, kp, a, scale=self.s)
        ob = compare_readouts(q, kp, b, scale=self.s)
        self.assertAlmostEqual(oa["moment_loss"], ob["moment_loss"], places=9)
        self.assertAlmostEqual(oa["g_moment_norm"], ob["g_moment_norm"], places=9)
        self.assertNotAlmostEqual(oa["exact_loss"], ob["exact_loss"], places=3)

    def test_causal_stream_never_uses_future_rows(self):
        image = F.normalize(torch.randn(12, self.d), dim=1)
        text = F.normalize(torch.randn(12, self.d), dim=1)
        first = evaluate_stream(image, text, scale=self.s, queue_sizes=[4])
        text_changed = text.clone()
        text_changed[9:] += 5.0
        second = evaluate_stream(
            image, text_changed, scale=self.s, queue_sizes=[4])
        r1 = [r for r in first["records"] if r["direction"] == "i2t"]
        r2 = [r for r in second["records"] if r["direction"] == "i2t"]
        self.assertEqual([r["index"] for r in r1], list(range(4, 12)))
        for a, b in zip(r1, r2):
            if a["index"] < 9:
                self.assertAlmostEqual(
                    a["exact_loss"], b["exact_loss"], places=6)

    def test_ckpt_queue_readout(self):
        head = SampleContrastiveHead(self.d, self.d, shared=True, kind="linear")
        queue_i, queue_t = SampleQueue(8, self.d), SampleQueue(8, self.d)
        queue_i.enqueue(torch.randn(6, self.d))
        queue_t.enqueue(torch.randn(6, self.d))
        raw_i = torch.randn(3, self.d)
        raw_t = torch.randn(3, self.d)
        out = evaluate_ckpt_queue(
            head, raw_i, raw_t, queue_i, queue_t,
            scale=self.s, center=True, max_queries=2)
        self.assertEqual(out["queue_image"], 6)
        self.assertEqual(out["n_queries"], 2)
        self.assertIn("i2t", out["directions"])
        self.assertTrue(out["directions"]["i2t"]["moment_exact_cos_tan"]["n"] == 2)


if __name__ == "__main__":
    unittest.main()

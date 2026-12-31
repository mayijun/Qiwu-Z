"""Tests for generic sca_attention probe (dev/probe.py sca_attention)."""
from __future__ import annotations

import math
import unittest

import torch

from dev.common import sca_attention as sa


class SCAAttentionTest(unittest.TestCase):
    def test_synthetic_self_test(self):
        out = sa.synthetic_test()
        self.assertTrue(out["ok"])

    def test_compute_probs_formula_cosine_and_raw_dot(self):
        torch.manual_seed(0)
        mod = torch.nn.Module()
        mod.dim = 8
        mod.heads = 2
        mod.head_dim = 4
        mod.qk_norm = "cosine"
        mod.source_dot_alpha = 0.0
        mod.source_dot_mode = "raw"
        mod.norm = torch.nn.LayerNorm(8)
        mod.q_proj = torch.nn.Linear(8, 8)
        mod.kv_proj = torch.nn.Linear(8, 16)
        h = torch.randn(1, 3, 8)
        src = torch.randn(1, 5, 8)
        sv = torch.tensor([[True, True, True, False, True]])
        for mode in ("raw", "bounded_debias"):
            mod.source_dot_mode = mode
            for alpha in (0.0, 1.0):
                mod.source_dot_alpha = alpha
                st = sa.compute_attn_probs(mod, h, src, sv)
                q = mod.q_proj(mod.norm(h)).view(1, 3, 2, 4).transpose(1, 2)
                k, _ = mod.kv_proj(src).chunk(2, dim=-1)
                k = k.view(1, 5, 2, 4).transpose(1, 2)
                qf = q.float()
                kf = k.float()
                qn = torch.nn.functional.normalize(qf, p=2, dim=-1, eps=1e-6)
                kn = torch.nn.functional.normalize(kf, p=2, dim=-1, eps=1e-6)
                logits = torch.einsum("bhqd,bhkd->bhqk", qn, kn)
                mask = sv[:, None, None, :].expand(1, 2, 3, 5)
                if alpha > 0 and mode == "raw":
                    logits = logits + alpha * torch.einsum(
                        "bhqd,bhkd->bhqk", qf, kf) / math.sqrt(4)
                elif alpha > 0:
                    knorm = kf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    debias = (torch.einsum("bhqd,bhkd->bhqk", qf, kf)
                              / (knorm.transpose(-2, -1) * math.sqrt(4)))
                    mf = mask.float()
                    rho = ((debias.pow(2) * mf).sum(
                        -1, keepdim=True) / mf.sum(-1, keepdim=True)).sqrt()
                    logits = logits + alpha * torch.tanh(debias / rho)
                logits = logits.masked_fill(~mask, float("-inf"))
                p = torch.softmax(logits, dim=-1)
                self.assertLess((st["probs"] - p).abs().max().item(), 1e-6)
                self.assertTrue(torch.allclose(st["probs"].sum(-1),
                                               torch.ones(1, 2, 3), atol=1e-5))
                self.assertEqual(
                    float(st["probs"][..., 3].detach().abs().max()), 0.0)
        mod.qk_norm = "none"
        st_none = sa.compute_attn_probs(mod, h, src, sv)
        self.assertTrue(torch.isfinite(st_none["probs"]).all())

    def test_paired_compare_and_metric_split(self):
        rows_a = [
            {"record_id": "r1", "sd_own_max_prob_mean": 0.1,
             "sd_own_norm_entropy_mean": 0.98},
            {"record_id": "r2", "sd_own_max_prob_mean": 0.2,
             "sd_own_norm_entropy_mean": 0.99},
        ]
        rows_b = [
            {"record_id": "r1", "sd_own_max_prob_mean": 0.15,
             "sd_own_norm_entropy_mean": 0.97},
            {"record_id": "r2", "sd_own_max_prob_mean": 0.25,
             "sd_own_norm_entropy_mean": 0.98},
        ]
        out = sa.paired_compare(rows_a, rows_b, reps=50, seed=0)
        self.assertEqual(out["schema"], sa.PAIRED_SCHEMA)
        self.assertEqual(out["n_common_records"], 2)
        self.assertAlmostEqual(
            out["stats"]["sd_own_max_prob_mean"]["diff"]["mean"], 0.05)
        self.assertAlmostEqual(
            out["stats"]["sd_own_norm_entropy_mean"]["diff"]["mean"], -0.01)


if __name__ == "__main__":
    unittest.main(verbosity=2)

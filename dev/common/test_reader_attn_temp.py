"""CPU tests for DEV §2.2.340 reader attention temperature (cross_txt_attn_temp)."""
import math
import unittest

import torch
import torch.nn.functional as F

from model.config import build_config, config_from_checkpoint
from model.representation import CrossModalReader


def _attention_probs(reader, q, source, source_valid, temp):
    B, Lq, d = q.shape
    Ls = source.size(1)
    w = reader.qkv.weight
    b = reader.qkv.bias
    q_proj = F.linear(q, w[:d], b[:d])
    k_proj = F.linear(source, w[d:2 * d], b[d:2 * d])
    v_proj = F.linear(source, w[2 * d:], b[2 * d:])
    qv = q_proj.view(B, Lq, reader.heads, reader.head_dim).transpose(1, 2)
    kv = k_proj.view(B, Ls, reader.heads, reader.head_dim).transpose(1, 2)
    vv = v_proj.view(B, Ls, reader.heads, reader.head_dim).transpose(1, 2)
    logits = torch.matmul(qv, kv.transpose(-1, -2)) / math.sqrt(
        float(reader.head_dim)) / temp
    if source_valid is not None:
        sv = source_valid.bool()
        has = sv.any(dim=1)
        safe = torch.where(has.unsqueeze(1), sv, torch.ones_like(sv))
        logits = logits.masked_fill(~safe.unsqueeze(1).unsqueeze(1),
                                    float("-inf"))
    p = torch.softmax(logits, dim=-1)
    ent = -(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum(-1).mean()
    return p, vv, ent


class ReaderAttnTempTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.reader = CrossModalReader(dim=16, heads=2, mlp_ratio=2.0)
        self.reader.eval()
        self.q = torch.randn(1, 4, 16)
        self.source = torch.randn(1, 8, 16)
        self.sv = torch.ones(1, 8, dtype=torch.bool)

    def test_default_is_temp_one_and_no_new_params(self):
        keys = set(CrossModalReader(dim=16, heads=2).state_dict().keys())
        self.assertEqual(keys, set(self.reader.state_dict().keys()))
        cfg = build_config("tiny")
        self.assertEqual(float(cfg.cross_txt_attn_temp), 1.0)
        cfg2 = build_config("tiny", cross_txt_attn_temp=0.5)
        self.assertEqual(float(cfg2.cross_txt_attn_temp), 0.5)
        old_cfg = config_from_checkpoint({"dim": 16})
        self.assertEqual(float(old_cfg.cross_txt_attn_temp), 1.0)

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            build_config("tiny", cross_txt_attn_temp=0.0)
        with self.assertRaises(ValueError):
            build_config("tiny", cross_txt_attn_temp=-1.0)
        with self.assertRaises(ValueError):
            build_config("tiny", cross_txt_attn_temp=float("nan"))
        with self.assertRaises(ValueError):
            build_config("tiny", cross_txt_reader="linear",
                         cross_txt_attn_temp=0.5)
        with self.assertRaises(ValueError):
            CrossModalReader(dim=16, heads=2, attn_temp=0.0)

    def test_temp_one_matches_sdpa_and_temp_sharpens(self):
        with torch.no_grad():
            y1 = self.reader(self.q, self.source, source_valid=self.sv)
            _, _, ent1 = _attention_probs(
                self.reader, self.q, self.source, self.sv, 1.0)
            # manual SDPA baseline
            p1, vv, _ = _attention_probs(
                self.reader, self.q, self.source, self.sv, 1.0)
            h = torch.matmul(p1, vv).transpose(1, 2).contiguous().view(1, 4, 16)
            h = self.reader.out(h)
            sv = self.sv.bool()
            has = sv.any(dim=1)
            h = h * has.view(1, 1, 1).float()
            q_ = self.q
            if self.reader.q_adapter is not None:
                q_ = self.reader.q_adapter(q_)
            x_ref = q_ + self.reader.norm1(h)
            x_ref = x_ref + self.reader.mlp(self.reader.norm2(x_ref))
            x_ref = x_ref * has.view(-1, 1, 1).float()
            self.assertTrue(torch.allclose(y1, x_ref, atol=1e-5),
                            (y1 - x_ref).abs().max().item())
            self.reader.attn_temp = 0.5
            y_half = self.reader(self.q, self.source, source_valid=self.sv)
            _, _, ent_half = _attention_probs(
                self.reader, self.q, self.source, self.sv, 0.5)
        self.assertEqual(y1.shape, y_half.shape)
        self.assertGreater((y1 - y_half).abs().max().item(), 1e-4)
        self.assertLess(float(ent_half), float(ent1))

    def test_invalid_source_zero_and_backward_finite(self):
        zero_sv = torch.zeros(1, 8, dtype=torch.bool)
        with torch.no_grad():
            y = self.reader(self.q, self.source, source_valid=zero_sv)
        self.assertTrue(torch.isfinite(y).all())
        self.assertEqual(float(y.abs().max()), 0.0)
        self.reader.attn_temp = 0.5
        self.reader.train()
        q = self.q.clone().requires_grad_(True)
        src = self.source.clone().requires_grad_(True)
        y = self.reader(q, src, source_valid=self.sv)
        loss = (y ** 2).mean()
        loss.backward()
        for t in (q, src):
            self.assertIsNotNone(t.grad)
            self.assertTrue(torch.isfinite(t.grad).all())
        for p in self.reader.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())


if __name__ == "__main__":
    unittest.main()

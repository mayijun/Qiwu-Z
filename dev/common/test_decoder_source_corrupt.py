"""DEV §2.2.336 decoder cross-attn 错源 token 替换（DSC）CPU 测试。

Run: PYTHONPATH=. .venv/bin/python dev/common/test_decoder_source_corrupt.py
"""
from __future__ import annotations

import argparse
import unittest

import torch

from model.config import build_config
from model import MultimodalJEPA
from training import losses as losses_mod
from training.optin.cli import add_optin_arguments, optin_config_kwargs
from training.optin.decoder_source_corrupt import (
    DSC_QUEUE_CAPACITY,
    SourceTokenQueue,
    decoder_crossattn_source_corrupt,
)

BASE_KW = dict(
    dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8,
    text_max_len=8, flow_heads=2, flow_depth=1, psi_enabled=False,
    flow_enabled=False, score_enabled=False,
)


class DecoderSourceCorruptTests(unittest.TestCase):
    def test_disabled_or_eval_is_identity_and_rng_untouched(self):
        src = torch.randn(2, 4, 8)
        valid = torch.ones(2, 4, dtype=torch.bool)
        valid[1, 2:] = False
        q = SourceTokenQueue(capacity=4)
        state = torch.get_rng_state()
        out_src, out_valid, event, frac, qlen = decoder_crossattn_source_corrupt(
            src, valid, 0.0, q, training=True, step=3, seed=42)
        self.assertIs(out_src, src)
        self.assertIs(out_valid, valid)
        self.assertEqual(float(event), 0.0)
        self.assertEqual(float(frac), 0.0)
        self.assertEqual(qlen, 0)
        self.assertEqual(len(q), 0)
        out_src2, out_valid2, event2, frac2, qlen2 = decoder_crossattn_source_corrupt(
            src, valid, 1.0, q, training=False, step=3, seed=42)
        self.assertIs(out_src2, src)
        self.assertIs(out_valid2, valid)
        self.assertEqual(float(event2), 0.0)
        self.assertEqual(qlen2, 0)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))

    def test_empty_queue_then_wrong_source_replacement(self):
        q = SourceTokenQueue(capacity=8)
        src1 = torch.tensor([[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]])
        valid1 = torch.tensor([[True, True, False]])
        out_src, out_valid, event, frac, qlen = decoder_crossattn_source_corrupt(
            src1, valid1, 1.0, q, training=True, step=1, seed=42)
        # 首轮队列为空：不替换，但原始源入队。
        self.assertIs(out_src, src1)
        self.assertIs(out_valid, valid1)
        self.assertEqual(float(event), 0.0)
        self.assertEqual(qlen, 1)

        src2 = torch.tensor([[[9.0, 9.0], [8.0, 8.0], [7.0, 7.0]]])
        valid2 = torch.tensor([[True, True, True]])
        out2, outv2, event2, frac2, qlen2 = decoder_crossattn_source_corrupt(
            src2, valid2, 1.0, q, training=True, step=2, seed=42)
        self.assertEqual(float(event2), 1.0)
        self.assertAlmostEqual(float(frac2), 1.0, places=6)
        self.assertEqual(qlen2, 2)
        # 整行替换为队列中的第一来源（token 与 valid 都替换）。
        self.assertTrue(torch.equal(
            out2, torch.tensor([[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]])))
        self.assertTrue(torch.equal(
            outv2, torch.tensor([[True, True, False]])))
        # 队列保存的是本轮原始源（不是被替换后的错源）。
        stored_t, stored_v = q.get(1)
        self.assertTrue(torch.equal(stored_t, src2[0]))
        self.assertTrue(torch.equal(stored_v, valid2[0]))
        self.assertEqual(stored_t.device.type, "cpu")
        self.assertFalse(stored_t.requires_grad)

    def test_queue_bounded_and_detached_no_grad(self):
        q = SourceTokenQueue(capacity=3)
        for i in range(5):
            src = torch.randn(1, 2, 4, requires_grad=True)
            valid = torch.ones(1, 2, dtype=torch.bool)
            decoder_crossattn_source_corrupt(
                src, valid, 0.5, q, training=True, step=i + 1, seed=7)
        self.assertEqual(len(q), 3)
        self.assertEqual(DSC_QUEUE_CAPACITY, 64)
        for i in range(len(q)):
            t, v = q.get(i)
            self.assertEqual(t.device.type, "cpu")
            self.assertFalse(t.requires_grad)
            self.assertEqual(v.dtype, torch.bool)

    def test_valid_none_and_1d_shapes(self):
        q = SourceTokenQueue(capacity=4)
        src = torch.randn(2, 3, 4)
        t1, v1, _, _, _ = decoder_crossattn_source_corrupt(
            src, None, 0.0, q, training=True, step=1, seed=0)
        self.assertIsNone(v1)
        # p=1 with queue empty: no replacement and None valid preserved.
        _, v2, e2, _, _ = decoder_crossattn_source_corrupt(
            src, None, 1.0, q, training=True, step=2, seed=0)
        self.assertIsNone(v2)
        self.assertEqual(float(e2), 0.0)
        # 1D valid expands to [B,L] on 命中；队列满后再次命中。
        src2 = torch.randn(2, 3, 4)
        out_t, out_v, e3, _, _ = decoder_crossattn_source_corrupt(
            src2, torch.ones(3, dtype=torch.bool), 1.0, q,
            training=True, step=3, seed=0)
        self.assertEqual(tuple(out_v.shape), (2, 3))
        self.assertEqual(float(e3), 1.0)
        self.assertEqual(tuple(out_t.shape), (2, 3, 4))

    def test_bernoulli_rate_and_global_rng_isolation(self):
        src = torch.randn(1, 3, 4)
        valid = torch.ones(1, 3, dtype=torch.bool)
        q = SourceTokenQueue(capacity=16)
        state = torch.get_rng_state()
        hits = 0
        n = 600
        for step in range(1, n + 1):
            _, _, event, _, _ = decoder_crossattn_source_corrupt(
                src, valid, 0.5, q, training=True, step=step, seed=42)
            hits += int(float(event) > 0.0)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        # 首轮队列空必不命中；其余约 0.5。
        self.assertGreater(hits, 250)
        self.assertLess(hits, 350)
        with self.assertRaises(ValueError):
            decoder_crossattn_source_corrupt(
                src, valid, 0.5, q, training=True, step=None, seed=42)
        # 无有效源的行不替换（即使 p=1），但仍入队。
        q2 = SourceTokenQueue(capacity=4)
        q2.push(torch.ones(1, 3, 4), torch.ones(1, 3, dtype=torch.bool))
        src0 = torch.randn(1, 3, 4)
        valid0 = torch.zeros(1, 3, dtype=torch.bool)
        o0, ov0, e0, _, _ = decoder_crossattn_source_corrupt(
            src0, valid0, 1.0, q2, training=True, step=1, seed=42)
        self.assertIs(o0, src0)
        self.assertIs(ov0, valid0)
        self.assertEqual(float(e0), 0.0)

    def test_config_validation_and_cli_wiring(self):
        for bad in (-0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    build_config(
                        "tiny", **BASE_KW,
                        decoder_crossattn_source_corrupt_prob=bad)
        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args = parser.parse_args(
            ["--decoder-crossattn-source-corrupt-prob", "0.5"])
        kw = optin_config_kwargs(args)
        self.assertEqual(kw["decoder_crossattn_source_corrupt_prob"], 0.5)
        cfg = build_config("tiny", **BASE_KW, **kw)
        self.assertEqual(cfg.decoder_crossattn_source_corrupt_prob, 0.5)
        with self.assertRaises(ValueError):
            build_config(
                "tiny", **BASE_KW, decoder_source_cross_attn=False,
                decoder_cross_attn_gate_value=1.0,
                decoder_cross_attn_qk_norm="none",
                decoder_cross_attn_bound_out_unit=False,
                decoder_cross_attn_bound_out_norm=False,
                decoder_cross_attn_bounded_linear=False,
                decoder_block_source_attn=False,
                decoder_crossattn_source_corrupt_prob=0.5)
        with self.assertRaises(ValueError):
            build_config(
                "tiny", **BASE_KW, decoder_source_cross_attn=False,
                decoder_cross_attn_gate_value=1.0,
                decoder_cross_attn_qk_norm="none",
                decoder_cross_attn_bound_out_unit=False,
                decoder_cross_attn_bound_out_norm=False,
                decoder_cross_attn_bounded_linear=False,
                decoder_block_source_attn=False,
                cross_text_source_access="append",
                decoder_crossattn_source_corrupt_prob=0.5)


class DecoderSourceCorruptModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.img = torch.randn(1, 3, 16, 16)
        self.img2 = torch.randn(1, 3, 16, 16)
        self.txt = torch.tensor([[1, 4, 5, 6, 7, 2, 0, 0]])
        self._cfg = lambda **kw: build_config(
            "tiny", **BASE_KW, cross_txt_weight=1.0, **kw)

    def test_default_off_no_keys_no_queue_and_forward_finite(self):
        cfg = self._cfg()
        self.assertEqual(float(cfg.decoder_crossattn_source_corrupt_prob), 0.0)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        torch.manual_seed(1)
        total, parts, stats = losses_mod.forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False)
        self.assertTrue(torch.isfinite(total))
        self.assertFalse(any(
            k.startswith("decoder_crossattn_source_corrupt") for k in stats))
        self.assertFalse(hasattr(model, "_decoder_source_corrupt_queue"))

    def test_prob_one_second_step_corrupts_and_grads_finite(self):
        cfg = self._cfg(decoder_crossattn_source_corrupt_prob=1.0)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        torch.manual_seed(2)
        captured = []
        handle = model.text_decoder.source_cross_attn.register_forward_hook(
            lambda mod, inp, out: captured.append(inp[1].detach().clone()))
        # 首轮队列空：不替换但入队。
        total1, _, stats1 = losses_mod.forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False)
        self.assertTrue(torch.isfinite(total1))
        self.assertEqual(
            stats1["decoder_crossattn_source_corrupt_event"], 0.0)
        self.assertEqual(
            stats1["decoder_crossattn_source_corrupt_queue"], 1.0)
        self.assertEqual(len(captured), 1)
        donor_src = captured[0]
        captured.clear()
        # 第二轮起命中：传给 SCA 的源 token 整行替换为首轮错源（img2 的真源不用）。
        total2, _, stats2 = losses_mod.forward_losses(
            model, self.img2, self.txt, pad_id=0, mask_id=10, step=2,
            total_steps=10, diagnostics=False)
        handle.remove()
        self.assertTrue(torch.isfinite(total2))
        self.assertEqual(
            stats2["decoder_crossattn_source_corrupt_event"], 1.0)
        self.assertEqual(
            stats2["decoder_crossattn_source_corrupt_frac"], 1.0)
        self.assertEqual(
            stats2["decoder_crossattn_source_corrupt_prob"], 1.0)
        self.assertEqual(
            stats2["decoder_crossattn_source_corrupt_queue"], 2.0)
        self.assertEqual(len(captured), 1)
        self.assertTrue(torch.allclose(captured[0], donor_src))
        total2.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertTrue(any(g.abs().sum() > 0 for g in grads))
        self.assertIsInstance(
            model._decoder_source_corrupt_queue, SourceTokenQueue)


if __name__ == "__main__":
    unittest.main(verbosity=2)

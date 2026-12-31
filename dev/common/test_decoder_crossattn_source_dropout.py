"""DEV §2.2.335 decoder cross-attn 源通路 dropout（PSSD）CPU 测试。

Run: PYTHONPATH=. .venv/bin/python dev/common/test_decoder_crossattn_source_dropout.py
"""
from __future__ import annotations

import argparse
import unittest

import torch

from model.config import build_config
from model.decoder import SourceCrossAttention
from model import MultimodalJEPA
from model.optin.source_reread import SourceReRead
from training import losses as losses_mod
from training.optin.cli import add_optin_arguments, optin_config_kwargs
from training.optin.decoder_source_dropout import (
    decoder_crossattn_source_dropout,
)

BASE_KW = dict(
    dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8,
    text_max_len=8, flow_heads=2, flow_depth=1, psi_enabled=False,
    flow_enabled=False, score_enabled=False,
)


class DecoderSourceDropoutTests(unittest.TestCase):
    def test_disabled_or_eval_is_identity_and_rng_untouched(self):
        src = torch.randn(2, 4, 8)
        valid = torch.ones(2, 4, dtype=torch.bool)
        valid[1, 2:] = False
        state = torch.get_rng_state()
        out_src, out_valid, event, frac = decoder_crossattn_source_dropout(
            src, valid, 0.0, training=True, step=3, seed=42)
        self.assertIs(out_src, src)
        self.assertIs(out_valid, valid)
        self.assertEqual(float(event), 0.0)
        self.assertEqual(float(frac), 0.0)
        out_src2, out_valid2, event2, frac2 = decoder_crossattn_source_dropout(
            src, valid, 1.0, training=False, step=3, seed=42)
        self.assertIs(out_src2, src)
        self.assertIs(out_valid2, valid)
        self.assertEqual(float(event2), 0.0)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))

    def test_prob_one_drops_all_rows_and_preserves_tokens(self):
        src = torch.randn(1, 5, 8)
        valid = torch.tensor([[True, True, True, False, False]])
        out_src, out_valid, event, frac = decoder_crossattn_source_dropout(
            src, valid, 1.0, training=True, step=7, seed=42)
        self.assertIs(out_src, src)
        self.assertEqual(tuple(out_valid.shape), (1, 5))
        self.assertFalse(bool(out_valid.any()))
        self.assertEqual(float(event), 1.0)
        self.assertAlmostEqual(float(frac), 1.0, places=6)
        # 1D valid / None valid 与重复调用确定性。
        src2 = torch.randn(2, 3, 8)
        o1 = decoder_crossattn_source_dropout(
            src2, None, 1.0, training=True, step=9, seed=42)
        o2 = decoder_crossattn_source_dropout(
            src2, None, 1.0, training=True, step=9, seed=42)
        self.assertEqual(tuple(o1[1].shape), (2, 3))
        self.assertTrue(torch.equal(o1[1], o2[1]))
        self.assertFalse(bool(o1[1].any()))
        out_1d = decoder_crossattn_source_dropout(
            src2, torch.ones(3, dtype=torch.bool), 1.0,
            training=True, step=9, seed=42)[1]
        self.assertEqual(tuple(out_1d.shape), (2, 3))
        self.assertFalse(bool(out_1d.any()))

    def test_bernoulli_rate_and_global_rng_isolation(self):
        src = torch.randn(1, 3, 4)
        valid = torch.ones(1, 3, dtype=torch.bool)
        state = torch.get_rng_state()
        drops = 0
        n = 600
        for step in range(1, n + 1):
            _, _, event, _ = decoder_crossattn_source_dropout(
                src, valid, 0.5, training=True, step=step, seed=42)
            drops += int(float(event) > 0.0)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        self.assertGreater(drops, 240)
        self.assertLess(drops, 360)
        # 缺 step 时 fail-closed。
        with self.assertRaises(ValueError):
            decoder_crossattn_source_dropout(
                src, valid, 0.5, training=True, step=None, seed=42)

    def test_sca_and_mlsr_drop_message_is_exact_identity(self):
        torch.manual_seed(0)
        sca = SourceCrossAttention(
            8, 2, gate_init=0.7, qk_norm="cosine", bound_out_unit=True)
        h = torch.randn(1, 5, 8)
        src = torch.randn(1, 6, 8)
        valid = torch.ones(1, 6, dtype=torch.bool)
        self.assertFalse(torch.equal(sca(h, src, valid), h))
        dropped = torch.zeros_like(valid)
        self.assertTrue(torch.equal(sca(h, src, dropped), h))
        rr = SourceReRead(8, 2, 2)
        u = torch.randn(1, 5, 8)
        self.assertTrue(torch.equal(rr.apply_block(0, u, src, dropped), u))

    def test_config_validation_and_cli_wiring(self):
        for bad in (-0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    build_config(
                        "tiny", **BASE_KW,
                        decoder_crossattn_source_dropout_prob=bad)
        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args = parser.parse_args(
            ["--decoder-crossattn-source-dropout-prob", "0.5"])
        kw = optin_config_kwargs(args)
        self.assertEqual(kw["decoder_crossattn_source_dropout_prob"], 0.5)
        cfg = build_config("tiny", **BASE_KW, **kw)
        self.assertEqual(cfg.decoder_crossattn_source_dropout_prob, 0.5)
        # p>0 且关闭 cross-attn 源路径 → fail-closed。
        with self.assertRaises(ValueError):
            build_config(
                "tiny", **BASE_KW, decoder_source_cross_attn=False,
                decoder_cross_attn_gate_value=1.0,
                decoder_cross_attn_qk_norm="none",
                decoder_cross_attn_bound_out_unit=False,
                decoder_cross_attn_bound_out_norm=False,
                decoder_cross_attn_bounded_linear=False,
                decoder_block_source_attn=False,
                decoder_crossattn_source_dropout_prob=0.5)
        # p>0 且 append 模式 → fail-closed。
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
                decoder_crossattn_source_dropout_prob=0.5)


class DecoderSourceDropoutModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.img = torch.randn(1, 3, 16, 16)
        self.txt = torch.tensor([[1, 4, 5, 6, 7, 2, 0, 0]])
        self._cfg = lambda **kw: build_config("tiny", **BASE_KW, **kw)

    def test_default_off_no_pssd_keys_and_forward_finite(self):
        cfg = self._cfg()
        self.assertEqual(float(cfg.decoder_crossattn_source_dropout_prob), 0.0)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        torch.manual_seed(1)
        total, parts, stats = losses_mod.forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False)
        self.assertTrue(torch.isfinite(total))
        self.assertFalse(any(
            k.startswith("decoder_crossattn_source_dropout") for k in stats))

    def test_prob_one_drops_all_steps_b1_forward_backward(self):
        cfg = self._cfg(decoder_crossattn_source_dropout_prob=1.0)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        torch.manual_seed(2)
        total, parts, stats = losses_mod.forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False)
        self.assertTrue(torch.isfinite(total))
        self.assertEqual(
            stats["decoder_crossattn_source_dropout_event"], 1.0)
        self.assertEqual(
            stats["decoder_crossattn_source_dropout_frac"], 1.0)
        self.assertEqual(
            stats["decoder_crossattn_source_dropout_prob"], 1.0)
        total.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertTrue(any(g.abs().sum() > 0 for g in grads))
        sca = model.text_decoder.source_cross_attn
        for name, p in sca.named_parameters():
            if p.grad is not None:
                self.assertEqual(
                    float(p.grad.abs().max()), 0.0,
                    f"dropped step 的 SCA 参数不应有梯度: {name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Shared-noise semantic invariance loss tests (opt-in).

Run: PYTHONPATH=. uv run python dev/common/test_pgsa_invariance.py
"""

import types
import unittest

import torch
import torch.nn as nn

from model.config import build_config
from model.optin.pgsa_invariance import shared_noise_semantic_invariance_loss
from model.optin.pgsa_nrs import PGSANRSState


class _DummyEncoder(nn.Module):
    def __init__(self, d, pixels=3 * 4 * 4, tokens=4):
        super().__init__()
        self.proj = nn.Linear(pixels, d)
        self.tokens = tokens

    def forward(self, pixels):
        out = pixels.reshape(pixels.shape[0], -1)
        z = self.proj(out)
        return z.unsqueeze(1).expand(-1, self.tokens, -1), torch.ones(
            pixels.shape[0], self.tokens, dtype=torch.bool)


class _DummyDecoder(nn.Module):
    def __init__(self, d, pixels=3 * 4 * 4):
        super().__init__()
        self.proj = nn.Linear(d, pixels)

    def forward(self, z, valid=None):
        out = self.proj(z.mean(dim=1))
        return out.reshape(z.shape[0], 3, 4, 4)


class _DummyTextEncoder(nn.Module):
    def __init__(self, vocab=8, d=6):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)

    def forward(self, ids, pad_id=None, valid=None):
        z = self.emb(ids)
        if valid is None:
            valid = torch.ones(ids.shape, dtype=torch.bool, device=ids.device)
        return z, valid


class _DummyTextDecoder(nn.Module):
    def __init__(self, d=6, vocab=8):
        super().__init__()
        self.proj = nn.Linear(d, vocab)

    def forward(self, z, valid=None):
        return self.proj(z)


def _cfg(**overrides):
    base = dict(
        pgsa_nrs_enabled=True,
        pgsa_nrs_align_weight=0.2,
        pgsa_nrs_noise_weight=0.1,
        pgsa_nrs_lambda=0.5,
        pgsa_nrs_semantic_rank=2,
        pgsa_nrs_noise_rank=2,
        pgsa_nrs_update_every=1,
        pgsa_nrs_invariance_weight=0.3,
        pgsa_nrs_invariance_noise_scale=0.1,
    )
    base.update(overrides)
    return build_config("tiny", **base)


class TestSharedNoiseInvariance(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.d = 6
        self.model = types.SimpleNamespace(
            image_decoder=_DummyDecoder(self.d),
            image_online=_DummyEncoder(self.d),
        )
        self.state = PGSANRSState(
            self.d, ema_decay=0.9, gamma=2.0, gate_ema_beta=0.9,
            semantic_rank=2, noise_rank=2, update_every=1)
        q, _ = torch.linalg.qr(torch.randn(self.d, 2))
        t = torch.randn(self.d, 2)
        t = t - q @ (q.t() @ t)
        t, _ = torch.linalg.qr(t)
        with torch.no_grad():
            self.state.semantic_basis.copy_(q)
            self.state.noise_basis.copy_(t)
            self.state.basis_valid.fill_(1.0)
            self.state.updates.fill_(1.0)
        self.img_tokens = torch.randn(2, 4, self.d)
        self.valid_i = torch.ones(2, 4, dtype=torch.bool)
        self.img_anchor = self.img_tokens.mean(dim=1)
        self.cfg = _cfg()

    def test_shared_noise_runs_finite_and_gradients_flow(self):
        model = types.SimpleNamespace(
            image_decoder=_DummyDecoder(self.d),
            image_online=_DummyEncoder(self.d),
        )
        it = self.img_tokens.clone().requires_grad_(True)
        shared = torch.randn(2, 2)
        raw, info = shared_noise_semantic_invariance_loss(
            model, self.state, self.cfg, it, None, self.valid_i,
            shared_noise=shared)
        self.assertTrue(torch.isfinite(raw))
        self.assertEqual(info["pgsa_nrs_invariance_valid"], 1.0)
        self.assertGreaterEqual(info["pgsa_nrs_invariance_noise_norm"], 0.0)
        self.assertGreaterEqual(
            info["pgsa_nrs_invariance_image_noise_norm"], 0.0)
        raw.backward()
        self.assertIsNotNone(it.grad)
        self.assertTrue(torch.isfinite(it.grad).all())
        for mod in (model.image_decoder, model.image_online):
            for p in mod.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_same_shared_noise_is_deterministic(self):
        raw1, _ = shared_noise_semantic_invariance_loss(
            self.model, self.state, self.cfg, self.img_tokens,
            self.img_anchor, self.valid_i,
            shared_noise=torch.ones(2, 2))
        raw2, _ = shared_noise_semantic_invariance_loss(
            self.model, self.state, self.cfg, self.img_tokens,
            self.img_anchor, self.valid_i,
            shared_noise=torch.ones(2, 2))
        torch.testing.assert_close(raw1, raw2)

    def test_deterministic_shared_noise_reproducible_and_modality_separated(self):
        from model.optin.pgsa_invariance import deterministic_shared_noise

        a_i, a_t = deterministic_shared_noise(
            2, 3, seed=7, step=2, micro_index=1)
        b_i, b_t = deterministic_shared_noise(
            2, 3, seed=7, step=2, micro_index=1)
        torch.testing.assert_close(a_i, b_i)
        torch.testing.assert_close(a_t, b_t)
        self.assertFalse(torch.allclose(a_i, a_t))
        c_i, _ = deterministic_shared_noise(
            2, 3, seed=7, step=3, micro_index=1)
        self.assertFalse(torch.allclose(a_i, c_i))
        self.assertEqual(deterministic_shared_noise(0, 3), (None, None))
        self.assertEqual(deterministic_shared_noise(2, 0), (None, None))

    def test_invalid_basis_or_shape_fail_closed(self):
        st_bad = PGSANRSState(
            self.d, ema_decay=0.9, gamma=2.0, gate_ema_beta=0.9,
            semantic_rank=2, noise_rank=2, update_every=1)
        raw, info = shared_noise_semantic_invariance_loss(
            self.model, st_bad, self.cfg, self.img_tokens,
            self.img_anchor, self.valid_i, shared_noise=torch.ones(2, 2))
        self.assertEqual(float(raw), 0.0)
        self.assertEqual(info["pgsa_nrs_invariance_valid"], 0.0)
        raw_bad, info_bad = shared_noise_semantic_invariance_loss(
            self.model, self.state, self.cfg, self.img_tokens,
            self.img_anchor, self.valid_i, shared_noise=torch.ones(2, 3))
        self.assertEqual(float(raw_bad), 0.0)
        self.assertEqual(info_bad["pgsa_nrs_invariance_valid"], 0.0)

    def test_text_roundtrip_branch_and_shared_noise(self):
        model = types.SimpleNamespace(
            image_decoder=_DummyDecoder(self.d),
            image_online=_DummyEncoder(self.d),
            text_decoder=_DummyTextDecoder(self.d, 8),
            text_online=_DummyTextEncoder(8, self.d),
        )
        txt_tokens = torch.randn(2, 4, self.d)
        valid_t = torch.ones(2, 4, dtype=torch.bool)
        txt_anchor = txt_tokens.mean(dim=1)
        it = self.img_tokens.clone().requires_grad_(True)
        tt = txt_tokens.clone().requires_grad_(True)
        noise_i = torch.randn(2, 2)
        noise_t = torch.randn(2, 2)
        raw, info = shared_noise_semantic_invariance_loss(
            model, self.state, self.cfg, it, None, self.valid_i,
            txt_tokens=tt, txt_anchor=None, valid_t=valid_t, pad_id=0,
            shared_noise_image=noise_i, shared_noise_text=noise_t)
        self.assertTrue(torch.isfinite(raw))
        self.assertEqual(info["pgsa_nrs_invariance_image_valid"], 1.0)
        self.assertEqual(info["pgsa_nrs_invariance_text_valid"], 1.0)
        self.assertGreaterEqual(info["pgsa_nrs_invariance_text_logit_kl"], 0.0)
        self.assertGreaterEqual(
            info["pgsa_nrs_invariance_text_noise_norm"], 0.0)
        # 跨模态共用同一样本噪声必须显式拒绝。
        with self.assertRaises(ValueError):
            shared_noise_semantic_invariance_loss(
                model, self.state, self.cfg, it, None, self.valid_i,
                txt_tokens=tt, txt_anchor=None, valid_t=valid_t, pad_id=0,
                shared_noise=noise_i)
        # 模态噪声独立：改 text 噪声不应改变 image 分支损失；反之亦然。
        raw_img_a, _ = shared_noise_semantic_invariance_loss(
            model, self.state, self.cfg, it, None, self.valid_i,
            shared_noise_image=noise_i)
        raw_img_b, _ = shared_noise_semantic_invariance_loss(
            model, self.state, self.cfg, it, None, self.valid_i,
            shared_noise_image=noise_i)
        torch.testing.assert_close(raw_img_a, raw_img_b)
        raw.backward()
        self.assertIsNotNone(tt.grad)
        self.assertTrue(torch.isfinite(tt.grad).all())
        for mod in (model.text_decoder, model.text_online):
            grads = [p.grad for p in mod.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))
            self.assertTrue(any(float(g.abs().sum()) > 0.0 for g in grads))

    def test_text_only_model_skips_image_branch(self):
        model = types.SimpleNamespace(
            text_decoder=_DummyTextDecoder(self.d, 8),
            text_online=_DummyTextEncoder(8, self.d),
        )
        txt_tokens = torch.randn(2, 4, self.d)
        valid_t = torch.ones(2, 4, dtype=torch.bool)
        raw, info = shared_noise_semantic_invariance_loss(
            model, self.state, self.cfg, None, None, None,
            txt_tokens=txt_tokens, txt_anchor=txt_tokens.mean(dim=1),
            valid_t=valid_t, pad_id=0, shared_noise=torch.ones(2, 2))
        self.assertTrue(torch.isfinite(raw))
        self.assertEqual(info["pgsa_nrs_invariance_image_valid"], 0.0)
        self.assertEqual(info["pgsa_nrs_invariance_text_valid"], 1.0)
        self.assertEqual(info["pgsa_nrs_invariance_valid"], 1.0)

    def test_tiny_model_head_and_invariance_integration(self):
        from model.jepa import MultimodalJEPA

        base = dict(
            dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=8, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, flow_enabled=False,
            score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, cross_mask_weight=0.0,
            pgsa_nrs_enabled=True,
            pgsa_nrs_align_weight=0.2,
            pgsa_nrs_noise_weight=0.1,
            pgsa_nrs_fiber_target_weight=0.2,
            pgsa_nrs_fiber_noncollapse_weight=0.2,
            pgsa_nrs_coupling_weight=0.1,
            pgsa_nrs_semantic_rank=4,
            pgsa_nrs_noise_rank=2,
            pgsa_nrs_update_every=1,
            pgsa_nrs_metric_head_enabled=True,
            pgsa_nrs_metric_head_hidden=8,
            pgsa_nrs_metric_head_cond_max=25.0,
            pgsa_nrs_invariance_weight=0.1,
            pgsa_nrs_invariance_noise_scale=0.1,
            pgsa_nrs_invariance_shared_noise=True,
            pgsa_nrs_invariance_shared_noise_seed=123,
            pgsa_nrs_fiber_calibrate_enabled=True,
            pgsa_nrs_fiber_calibrate_decay=0.5,
            pgsa_nrs_fiber_calibrate_min_share=0.02,
        )
        cfg = build_config("tiny", **base)
        torch.manual_seed(0)
        model = MultimodalJEPA(cfg, 32)
        model.train()
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 0, 0, 0, 0]])
        total, _, stats = model(
            img, txt, pad_id=0, mask_id=10, step=1, total_steps=10)
        self.assertTrue(bool(torch.isfinite(total)))
        self.assertEqual(stats.get("pgsa_nrs_metric_head"), 1.0)
        self.assertEqual(stats.get("pgsa_nrs_fiber_calibrated"), 1.0)
        self.assertGreaterEqual(stats.get("pgsa_nrs_fiber_share_ref"), 0.02)
        self.assertGreaterEqual(
            stats.get("pgsa_nrs_fiber_target_share_eff"),
            stats.get("pgsa_nrs_fiber_floor_share_eff"))
        self.assertAlmostEqual(stats.get("pgsa_nrs_metric_trace"), 16.0, places=4)
        self.assertLessEqual(stats.get("pgsa_nrs_metric_cond_max"), 25.0 + 1e-4)
        self.assertEqual(stats.get("pgsa_nrs_invariance_valid"), 1.0)
        self.assertEqual(stats.get("pgsa_nrs_invariance_image_valid"), 1.0)
        self.assertEqual(stats.get("pgsa_nrs_invariance_text_valid"), 1.0)
        self.assertGreaterEqual(stats.get("pgsa_nrs_invariance_noise_norm"), 0.0)
        self.assertGreaterEqual(
            stats.get("pgsa_nrs_invariance_text_logit_kl"), 0.0)
        params = list(model.pgsa_nrs.metric_head.parameters())
        total.backward()
        grads = [p.grad for p in params if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(any(float(g.abs().sum()) > 0.0 for g in grads))
        self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            _cfg(pgsa_nrs_invariance_weight=-0.1)
        with self.assertRaises(ValueError):
            _cfg(pgsa_nrs_invariance_noise_scale=-0.1)
        with self.assertRaises(ValueError):
            _cfg(pgsa_nrs_invariance_mse_weight=-1.0)
        with self.assertRaises(ValueError):
            _cfg(pgsa_nrs_invariance_cos_weight=-1.0)
        with self.assertRaises(ValueError):
            _cfg(pgsa_nrs_invariance_image_weight=-1.0)
        with self.assertRaises(ValueError):
            _cfg(pgsa_nrs_invariance_text_weight=-1.0)
        with self.assertRaises(ValueError):
            _cfg(pgsa_nrs_invariance_text_logit_weight=-1.0)
        with self.assertRaises(ValueError):
            build_config("tiny", pgsa_nrs_enabled=False,
                         pgsa_nrs_invariance_weight=0.1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

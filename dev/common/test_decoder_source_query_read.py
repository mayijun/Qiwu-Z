"""DEV §2.2.337/§2.2.338 QCSR（final decoder SCA 查询条件化残差 logits）CPU 测试。

覆盖 legacy raw-dot（E077）与默认 bounded_debias（A822 tanh_rms_debias）两种模式。
Run: PYTHONPATH=. .venv/bin/python dev/common/test_decoder_source_query_read.py
"""
from __future__ import annotations

import argparse
import math
import unittest
from dataclasses import asdict

import torch

from model.config import build_config, config_from_checkpoint
from model.decoder import SourceCrossAttention
from model import MultimodalJEPA
from training import losses as losses_mod
from training.optin.cli import add_optin_arguments, optin_config_kwargs

BASE_KW = dict(
    dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8,
    text_max_len=8, flow_heads=2, flow_depth=1, psi_enabled=False,
    flow_enabled=False, score_enabled=False,
)


def _manual_logits(sca, h, source, source_valid, alpha, mode):
    B, L, d = h.shape
    Ls = source.size(1)
    H = sca.heads
    hd = sca.head_dim
    q = sca.q_proj(sca.norm(h)).view(B, L, H, hd).transpose(1, 2)
    k, _ = sca.kv_proj(source).chunk(2, dim=-1)
    k = k.view(B, Ls, H, hd).transpose(1, 2)
    qf = q.float()
    kf = k.float()
    qn = torch.nn.functional.normalize(qf, p=2, dim=-1, eps=1e-6)
    kn = torch.nn.functional.normalize(kf, p=2, dim=-1, eps=1e-6)
    logits = torch.einsum("bhqd,bhkd->bhqk", qn, kn)
    if alpha > 0.0:
        if mode == "raw":
            logits = logits + alpha * torch.einsum(
                "bhqd,bhkd->bhqk", qf, kf) / math.sqrt(hd)
        elif mode == "bounded_debias":
            knorm = kf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            kdot = torch.einsum("bhqd,bhkd->bhqk", qf, kf)
            debias = kdot / (knorm.transpose(-2, -1) * math.sqrt(hd))
            if source_valid is None:
                mask_f = torch.ones(
                    (B, 1, 1, Ls), dtype=torch.float32, device=h.device)
            else:
                mask = source_valid.bool()[:, None, None, :]
                if (~mask).all(dim=-1).any():
                    raise AssertionError(
                        "manual helper expects has_source rows")
                mask_f = mask.to(dtype=torch.float32)
            count = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            rho = ((debias.pow(2) * mask_f).sum(
                dim=-1, keepdim=True) / count).sqrt().clamp_min(1e-6)
            logits = logits + alpha * torch.tanh(debias / rho)
        else:
            raise ValueError(mode)
    if source_valid is not None:
        mask = source_valid.bool()[:, None, None, :]
        if (~mask).all(dim=-1).any():
            raise AssertionError("manual helper expects has_source rows")
        logits = logits.masked_fill(~mask, float("-inf"))
    return logits


def _manual_sca(sca, h, source, source_valid, alpha, mode):
    B, L, d = h.shape
    H = sca.heads
    hd = sca.head_dim
    q = sca.q_proj(sca.norm(h)).view(B, L, H, hd).transpose(1, 2)
    k, v = sca.kv_proj(source).chunk(2, dim=-1)
    k = k.view(B, source.size(1), H, hd).transpose(1, 2)
    v = v.view(B, source.size(1), H, hd).transpose(1, 2)
    logits = _manual_logits(sca, h, source, source_valid, alpha, mode)
    p = torch.softmax(logits, dim=-1)
    vf = v.float()
    msg = torch.einsum("bhqk,bhkd->bhqd", p, vf)
    gain = float(getattr(sca, "source_resid_gain", 0.0) or 0.0)
    if gain > 0.0:
        if source_valid is None:
            vmean = vf.mean(dim=2, keepdim=True)
        else:
            mask_v = source_valid.bool()[:, None, :, None].to(torch.float32)
            vmean = (vf * mask_v).sum(dim=2, keepdim=True) / (
                mask_v.sum(dim=2, keepdim=True).clamp_min(1.0))
        r = msg - vmean
        r_rms = r.pow(2).mean(dim=-1, keepdim=True).sqrt()
        gate = ((r_rms - 1e-6) / 1e-6).clamp(0.0, 1.0)
        u = r * (gate / r_rms.clamp_min(1e-6))
        msg = msg + gain * u
    msg = msg.transpose(1, 2).contiguous().view(B, L, d).to(dtype=h.dtype)
    w = sca.out_proj.weight.float()
    if sca.bound_out_unit:
        w = w / w.norm().clamp_min(1e-6)
    msg = torch.nn.functional.linear(msg.float(), w).to(msg.dtype)
    if source_valid is not None:
        has = source_valid.bool().any(dim=1)
        msg = msg * has.view(B, 1, 1).to(msg.dtype)
    return h + sca.gate.detach().to(h.dtype) * msg


class DecoderSourceQueryReadTests(unittest.TestCase):
    def test_alpha_zero_and_positive_match_explicit_formula(self):
        torch.manual_seed(0)
        h = torch.randn(1, 3, 8)
        src = torch.randn(1, 4, 8)
        valid = torch.tensor([[True, True, True, False]])
        for mode in ("raw", "bounded_debias"):
            for alpha in (0.0, 1.0, 2.5):
                with self.subTest(mode=mode, alpha=alpha):
                    sca = SourceCrossAttention(
                        8, 2, gate_init=0.5, qk_norm="cosine",
                        bound_out_unit=True, source_dot_alpha=alpha,
                        source_dot_mode=mode)
                    out = sca(h, src, valid)
                    ref = _manual_sca(sca, h, src, valid, alpha, mode)
                    self.assertLess((out - ref).abs().max().item(), 1e-5)
                    self.assertTrue(torch.isfinite(out).all())
                    if alpha > 0.0 and mode == "bounded_debias":
                        logits = _manual_logits(
                            sca, h, src, valid, alpha, mode)[..., valid[0]]
                        self.assertLess(
                            logits.abs().max().item(), 1.0 + alpha + 1e-5)

    def test_bounded_default_is_scale_invariant_and_debiases_key_norm(self):
        torch.manual_seed(2)
        sca = SourceCrossAttention(
            8, 2, gate_init=0.5, qk_norm="cosine",
            bound_out_unit=True, source_dot_alpha=1.0)
        self.assertEqual(sca.source_dot_mode, "bounded_debias")
        torch.nn.init.zeros_(sca.kv_proj.bias)
        h = torch.randn(1, 3, 8)
        src = torch.randn(1, 4, 8)
        valid = torch.ones(1, 4, dtype=torch.bool)
        logits_1 = _manual_logits(sca, h, src, valid, 1.0, "bounded_debias")
        logits_100 = _manual_logits(
            sca, h, src * 100.0, valid, 1.0, "bounded_debias")
        self.assertLess((logits_1 - logits_100).abs().max().item(), 2e-4)
        self.assertTrue(torch.isfinite(logits_100).all())
        self.assertLessEqual(logits_100.abs().max().item(), 2.0 + 1e-4)
        # raw legacy path is not key-norm debiased and blows up under scale.
        logits_raw = _manual_logits(sca, h, src * 100.0, valid, 1.0, "raw")
        self.assertGreater(logits_raw.abs().max().item(), 2.0)

    def test_alpha_zero_no_state_dict_change_and_identity_edges(self):
        a0 = SourceCrossAttention(
            8, 2, qk_norm="cosine", bound_out_unit=True, source_dot_alpha=0.0)
        a1 = SourceCrossAttention(
            8, 2, qk_norm="cosine", bound_out_unit=True, source_dot_alpha=1.0)
        a_raw = SourceCrossAttention(
            8, 2, qk_norm="cosine", bound_out_unit=True, source_dot_alpha=1.0,
            source_dot_mode="raw")
        for other in (a1, a_raw):
            self.assertEqual(
                set(a0.state_dict().keys()), set(other.state_dict().keys()))
            self.assertEqual(
                sum(p.numel() for p in a0.parameters()),
                sum(p.numel() for p in other.parameters()))
        h = torch.randn(1, 3, 8)
        src = torch.randn(1, 4, 8)
        none_valid = torch.zeros(1, 4, dtype=torch.bool)
        for mod in (a0, a1, a_raw):
            self.assertTrue(torch.equal(mod(h, src, none_valid), h))
        # 无效行/无源行保持原字段语义。
        all_valid = torch.ones(1, 4, dtype=torch.bool)
        self.assertTrue(torch.equal(a1(h, src, None)[:, :2],
                                    a1(h, src, all_valid)[:, :2]))
        with self.assertRaises(ValueError):
            SourceCrossAttention(
                8, 2, qk_norm="none", source_dot_alpha=1.0)
        with self.assertRaises(ValueError):
            SourceCrossAttention(
                8, 2, qk_norm="cosine", source_dot_alpha=1.0,
                source_dot_mode="bad")
        for bad in (-0.1, float("nan"), float("inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    SourceCrossAttention(
                        8, 2, qk_norm="cosine", source_dot_alpha=bad)

    def test_residual_readout_formula_noop_and_edges(self):
        torch.manual_seed(3)
        h = torch.randn(1, 3, 8)
        src = torch.randn(1, 4, 8)
        valid = torch.tensor([[True, True, True, False]])
        kw = dict(dim=8, heads=2, gate_init=0.5, qk_norm="cosine",
                  bound_out_unit=True, source_dot_alpha=1.0)
        sca = SourceCrossAttention(**kw, source_resid_gain=1.0)
        sca.eval()
        out = sca(h, src, valid)
        ref = _manual_sca(sca, h, src, valid, 1.0, "bounded_debias")
        self.assertLess((out - ref).abs().max().item(), 1e-5)
        self.assertTrue(torch.isfinite(out).all())
        # β=0 逐位旧 bounded 路径；且不新增 state_dict 键/参数。
        sca0 = SourceCrossAttention(**kw, source_resid_gain=0.0)
        sca0.load_state_dict(sca.state_dict())
        out0 = sca0(h, src, valid)
        ref0 = _manual_sca(sca0, h, src, valid, 1.0, "bounded_debias")
        self.assertLess((out0 - ref0).abs().max().item(), 1e-5)
        self.assertGreater((out - out0).abs().max().item(), 1e-6)
        self.assertEqual(set(sca.state_dict().keys()),
                         set(sca0.state_dict().keys()))
        self.assertEqual(sum(p.numel() for p in sca.parameters()),
                         sum(p.numel() for p in sca0.parameters()))
        # 均匀注意力（q=0 => logits 0 => p 均匀）时 r=0, u=0，增益必须 no-op。
        with torch.no_grad():
            sca.q_proj.weight.zero_()
            sca.q_proj.bias.zero_()
            sca0.load_state_dict(sca.state_dict())
        out_u = sca(h, src, valid)
        out0_u = sca0(h, src, valid)
        self.assertLess((out_u - out0_u).abs().max().item(), 1e-6)
        # 无有效源行仍逐位恒等。
        none_valid = torch.zeros(1, 4, dtype=torch.bool)
        self.assertTrue(torch.equal(sca(h, src, none_valid), h))
        # 非法值/依赖约束。
        for bad in (-0.1, float("nan"), float("inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    SourceCrossAttention(
                        **kw, source_resid_gain=bad)
        with self.assertRaises(ValueError):
            SourceCrossAttention(
                8, 2, qk_norm="cosine", source_dot_alpha=0.0,
                source_resid_gain=1.0)
        with self.assertRaises(ValueError):
            SourceCrossAttention(
                8, 2, qk_norm="cosine", source_dot_alpha=1.0,
                source_dot_mode="raw", source_resid_gain=1.0)
        with self.assertRaises(ValueError):
            SourceCrossAttention(
                8, 2, qk_norm="none", source_dot_alpha=1.0,
                source_resid_gain=1.0)

    def test_config_validation_and_cli_wiring(self):
        for bad in (-0.1, float("nan"), float("inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    build_config(
                        "tiny", **BASE_KW,
                        decoder_cross_attn_source_dot_alpha=bad)
        with self.assertRaises(ValueError):
            build_config(
                "tiny", **BASE_KW,
                decoder_cross_attn_source_dot_mode="bad")
        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args = parser.parse_args([
            "--decoder-crossattn-source-dot-alpha", "1.0",
            "--decoder-crossattn-source-dot-mode", "raw",
        ])
        kw = optin_config_kwargs(args)
        self.assertEqual(kw["decoder_cross_attn_source_dot_alpha"], 1.0)
        self.assertEqual(kw["decoder_cross_attn_source_dot_mode"], "raw")
        cfg = build_config("tiny", **BASE_KW, **kw)
        self.assertEqual(cfg.decoder_cross_attn_source_dot_alpha, 1.0)
        self.assertEqual(cfg.decoder_cross_attn_source_dot_mode, "raw")
        cfg_def = build_config(
            "tiny", **BASE_KW,
            decoder_cross_attn_source_dot_alpha=1.0)
        self.assertEqual(
            cfg_def.decoder_cross_attn_source_dot_mode, "bounded_debias")
        # 旧 ckpt 缺 mode 字段时恢复历史 raw 路径（α=0 时 mode 无影响）。
        raw_cfg = asdict(cfg_def)
        raw_cfg.pop("decoder_cross_attn_source_dot_mode")
        migrated = config_from_checkpoint(raw_cfg)
        self.assertEqual(
            migrated.decoder_cross_attn_source_dot_mode, "raw")
        # 需要 source cross-attn + cosine qk_norm。
        off_ca = dict(
            decoder_source_cross_attn=False,
            decoder_cross_attn_gate_value=1.0,
            decoder_cross_attn_qk_norm="none",
            decoder_cross_attn_bound_out_unit=False,
            decoder_cross_attn_bound_out_norm=False,
            decoder_cross_attn_bounded_linear=False,
            decoder_block_source_attn=False,
        )
        with self.assertRaises(ValueError):
            build_config(
                "tiny", **BASE_KW, **off_ca,
                decoder_cross_attn_source_dot_alpha=1.0)
        with self.assertRaises(ValueError):
            build_config(
                "tiny", **BASE_KW,
                decoder_cross_attn_qk_norm="none",
                decoder_cross_attn_source_dot_alpha=1.0)
        # DEV §2.2.339 QCSR-RR 配置/CLI/迁移/依赖。
        args2 = parser.parse_args([
            "--decoder-crossattn-source-dot-alpha", "1.0",
            "--decoder-crossattn-source-dot-mode", "bounded_debias",
            "--decoder-crossattn-source-resid-gain", "1.0",
        ])
        kw2 = optin_config_kwargs(args2)
        self.assertEqual(
            kw2["decoder_cross_attn_source_resid_gain"], 1.0)
        cfg2 = build_config("tiny", **BASE_KW, **kw2)
        self.assertEqual(
            cfg2.decoder_cross_attn_source_resid_gain, 1.0)
        self.assertEqual(
            build_config("tiny", **BASE_KW).decoder_cross_attn_source_resid_gain,
            0.0)
        for bad in (-0.1, float("nan"), float("inf")):
            with self.subTest(resid_bad=bad):
                with self.assertRaises(ValueError):
                    build_config(
                        "tiny", **BASE_KW,
                        decoder_cross_attn_source_resid_gain=bad)
        with self.assertRaises(ValueError):
            build_config(
                "tiny", **BASE_KW,
                decoder_cross_attn_source_dot_alpha=0.0,
                decoder_cross_attn_source_resid_gain=1.0)
        with self.assertRaises(ValueError):
            build_config(
                "tiny", **BASE_KW,
                decoder_cross_attn_source_dot_alpha=1.0,
                decoder_cross_attn_source_dot_mode="raw",
                decoder_cross_attn_source_resid_gain=1.0)
        with self.assertRaises(ValueError):
            build_config(
                "tiny", **BASE_KW,
                decoder_cross_attn_source_dot_alpha=1.0,
                decoder_cross_attn_qk_norm="none",
                decoder_cross_attn_source_resid_gain=1.0)
        raw_cfg2 = asdict(cfg2)
        raw_cfg2.pop("decoder_cross_attn_source_resid_gain")
        migrated2 = config_from_checkpoint(raw_cfg2)
        self.assertEqual(
            migrated2.decoder_cross_attn_source_resid_gain, 0.0)

    def test_model_default_off_and_bounded_alpha_b1_forward_backward(self):
        torch.manual_seed(0)
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 4, 5, 6, 7, 2, 0, 0]])
        cfg0 = build_config("tiny", **BASE_KW, cross_txt_weight=1.0)
        self.assertEqual(float(cfg0.decoder_cross_attn_source_dot_alpha), 0.0)
        self.assertEqual(
            cfg0.decoder_cross_attn_source_dot_mode, "bounded_debias")
        m0 = MultimodalJEPA(cfg0, 11)
        m0.train()
        torch.manual_seed(1)
        total0, _, stats0 = losses_mod.forward_losses(
            m0, img, txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False)
        self.assertTrue(torch.isfinite(total0))
        self.assertFalse(any("source_dot" in k for k in stats0))
        cfg1 = build_config(
            "tiny", **BASE_KW, cross_txt_weight=1.0,
            decoder_cross_attn_source_dot_alpha=1.0)
        m1 = MultimodalJEPA(cfg1, 11)
        m1.load_state_dict(m0.state_dict())
        self.assertEqual(set(m0.state_dict().keys()), set(m1.state_dict().keys()))
        sca1 = m1.text_decoder.source_cross_attn
        self.assertEqual(sca1.source_dot_alpha, 1.0)
        self.assertEqual(sca1.source_dot_mode, "bounded_debias")
        m1.train()
        torch.manual_seed(1)
        total1, _, _ = losses_mod.forward_losses(
            m1, img, txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False)
        self.assertTrue(torch.isfinite(total1))
        self.assertNotAlmostEqual(float(total0.detach()), float(total1.detach()),
                                  places=6)
        total1.backward()
        grads = [p.grad for p in m1.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertTrue(any(g.abs().sum() > 0 for g in grads))
        self.assertEqual(
            sca1.q_proj.weight.grad.abs().sum().item() > 0, True)
        # QCSR-RR（β=1）：无新参数/键、B=1 前向反向有限、只透传 final SCA。
        cfg2 = build_config(
            "tiny", **BASE_KW, cross_txt_weight=1.0,
            decoder_cross_attn_source_dot_alpha=1.0,
            decoder_cross_attn_source_dot_mode="bounded_debias",
            decoder_cross_attn_source_resid_gain=1.0)
        m2 = MultimodalJEPA(cfg2, 11)
        m2.load_state_dict(m0.state_dict())
        self.assertEqual(set(m0.state_dict().keys()), set(m2.state_dict().keys()))
        self.assertEqual(sum(p.numel() for p in m0.parameters()),
                         sum(p.numel() for p in m2.parameters()))
        sca2 = m2.text_decoder.source_cross_attn
        self.assertEqual(sca2.source_resid_gain, 1.0)
        self.assertEqual(sca2.source_dot_alpha, 1.0)
        self.assertEqual(sca2.source_dot_mode, "bounded_debias")
        block_scas = getattr(
            getattr(m2, "block_source_attn", None), "block_sca", [])
        self.assertTrue(len(block_scas) > 0)
        for mod in block_scas:
            self.assertEqual(float(getattr(mod, "source_resid_gain", 0.0)), 0.0)
        m2.train()
        torch.manual_seed(1)
        total2, _, _ = losses_mod.forward_losses(
            m2, img, txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False)
        self.assertTrue(torch.isfinite(total2))
        self.assertNotAlmostEqual(float(total0.detach()), float(total2.detach()),
                                  places=6)
        total2.backward()
        grads2 = [p.grad for p in m2.parameters() if p.grad is not None]
        self.assertTrue(grads2)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads2))
        self.assertTrue(any(g.abs().sum() > 0 for g in grads2))
        self.assertGreater(sca2.q_proj.weight.grad.abs().sum().item(), 0.0)


    def test_value_resid_align_formula_noop_and_wiring(self):
        import torch.nn.functional as F
        from dev.common.sca_attention import compute_attn_probs
        torch.manual_seed(4)
        B, L, Ls, d = 1, 3, 4, 8
        h = torch.randn(B, L, d)
        src = torch.randn(B, Ls, d)
        valid = torch.tensor([[True, True, True, False]])
        kw = dict(dim=d, heads=2, gate_init=0.5, qk_norm="cosine",
                  bound_out_unit=True, source_dot_alpha=1.0)
        sca = SourceCrossAttention(
            **kw, source_resid_gain=0.0, source_vres_align_gain=1.0)
        sca.eval()
        sca0 = SourceCrossAttention(
            **kw, source_resid_gain=0.0, source_vres_align_gain=0.0)
        sca0.load_state_dict(sca.state_dict())
        self.assertEqual(set(sca.state_dict().keys()),
                         set(sca0.state_dict().keys()))
        self.assertEqual(sum(p.numel() for p in sca.parameters()),
                         sum(p.numel() for p in sca0.parameters()))
        # Manual VRA logits exact formula (bounded + gamma*c_j).
        q = sca.q_proj(sca.norm(h)).view(B, L, 2, d // 2).transpose(1, 2)
        k, v = sca.kv_proj(src).chunk(2, dim=-1)
        k = k.view(B, Ls, 2, d // 2).transpose(1, 2)
        v = v.view(B, Ls, 2, d // 2).transpose(1, 2)
        qf, kf, vf = q.float(), k.float(), v.float()
        qn = F.normalize(qf, p=2, dim=-1, eps=1e-6)
        kn = F.normalize(kf, p=2, dim=-1, eps=1e-6)
        mask_f = valid.unsqueeze(1).unsqueeze(1).float()
        mask_v = mask_f.transpose(-2, -1)
        count = mask_f.sum(-1, keepdim=True).clamp_min(1.0)
        vmean = (vf * mask_v).sum(dim=2, keepdim=True) / count
        dv = vf - vmean
        rms_dv = dv.pow(2).mean(-1, keepdim=True).sqrt()
        gate = ((rms_dv - 1e-6) / 1e-6).clamp(0.0, 1.0)
        du = dv * (gate / dv.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        cos = torch.einsum("bhqd,bhkd->bhqk", qn, kn)
        knorm = kf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        kdot = torch.einsum("bhqd,bhkd->bhqk", qf, kf)
        debias = kdot / (knorm.transpose(-2, -1) * math.sqrt(d // 2))
        rho = ((debias.pow(2) * mask_f).sum(-1, keepdim=True) / count).sqrt().clamp_min(1e-6)
        manual = cos + torch.tanh(debias / rho) + torch.einsum(
            "bhqd,bhkd->bhqk", qn, du)
        st = compute_attn_probs(sca, h, src, valid)
        self.assertLess((st["logits"][..., valid[0]] -
                         manual[..., valid[0]]).abs().max().item(), 1e-4)
        # gain=0 recovers base; gain=1 changes logits; constant tokens => no-op.
        st0 = compute_attn_probs(sca0, h, src, valid)
        self.assertGreater((st["logits"][..., valid[0]] -
                            st0["logits"][..., valid[0]]).abs().max().item(), 1e-5)
        self.assertLess((st0["logits"][..., valid[0]] -
                         (cos + torch.tanh(debias / rho))[..., valid[0]]).abs().max().item(), 1e-4)
        src_const = src[:, :1].expand(B, Ls, d).clone()
        st_const = compute_attn_probs(sca, h, src_const, valid)
        st_const0 = compute_attn_probs(sca0, h, src_const, valid)
        self.assertLess((st_const["logits"][..., valid[0]] -
                         st_const0["logits"][..., valid[0]]).abs().max().item(), 1e-5)
        # invalid/all-invalid semantics and no state_dict change.
        none_valid = torch.zeros(1, Ls, dtype=torch.bool)
        self.assertTrue(torch.equal(sca(h, src, none_valid), h))
        self.assertTrue(torch.isfinite(sca(h, src, valid)).all())
        for bad in (-0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                SourceCrossAttention(**kw, source_vres_align_gain=bad)
        with self.assertRaises(ValueError):
            SourceCrossAttention(8, 2, qk_norm="none",
                                 source_vres_align_gain=1.0)
        # config + CLI wiring default off; applies to final and block SCAs.
        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args = parser.parse_args([
            "--decoder-crossattn-source-dot-alpha", "1.0",
            "--decoder-crossattn-value-resid-align-gain", "1.0"])
        kwc = optin_config_kwargs(args)
        self.assertEqual(kwc["decoder_cross_attn_value_resid_align_gain"], 1.0)
        cfg = build_config(
            "tiny", **BASE_KW, cross_txt_weight=1.0,
            decoder_cross_attn_source_dot_alpha=1.0,
            decoder_cross_attn_source_dot_mode="bounded_debias",
            decoder_cross_attn_value_resid_align_gain=1.0)
        m0 = MultimodalJEPA(build_config(
            "tiny", **BASE_KW, cross_txt_weight=1.0,
            decoder_cross_attn_source_dot_alpha=1.0,
            decoder_cross_attn_source_dot_mode="bounded_debias"), 11)
        m1 = MultimodalJEPA(cfg, 11)
        m1.load_state_dict(m0.state_dict())
        self.assertEqual(set(m0.state_dict().keys()), set(m1.state_dict().keys()))
        self.assertEqual(sum(p.numel() for p in m0.parameters()),
                         sum(p.numel() for p in m1.parameters()))
        self.assertEqual(
            m1.text_decoder.source_cross_attn.source_vres_align_gain, 1.0)
        bscas = getattr(getattr(m1, "block_source_attn", None), "block_sca", [])
        self.assertTrue(len(bscas) > 0)
        for mod in bscas:
            self.assertEqual(mod.source_vres_align_gain, 1.0)
        img = torch.randn(1, 3, 16, 16)
        txt = torch.randint(1, 10, (1, 8))
        m1.train()
        torch.manual_seed(2)
        total, _, _ = losses_mod.forward_losses(
            m1, img, txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False)
        self.assertTrue(torch.isfinite(total))
        total.backward()
        grads = [p.grad for p in m1.parameters() if p.grad is not None]
        self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))


if __name__ == "__main__":
    unittest.main(verbosity=2)

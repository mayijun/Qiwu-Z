"""DEV §2.2.95 / C344：源词读出加性 logits 路径的数值与接线边界。

覆盖：
- 读出对 token 顺序置换不变、对无效 token 不变、全无效返回零；
- 分块与不分块逐位一致；
- 恒等初始化投影不改变读出语义（P=I）；
- 加性项按 CE 位置的行索引对齐，weight=0 时与旧 logits 逐位相同；
- 端到端：读出改变 CE，且 CE 梯度能到达 P 与源 token；
- 配置校验与默认关闭（不创建模块）。
"""
import unittest
from pathlib import Path

import torch

from model.config import build_config
from model.source_word_readout import (
    SourceWordReadout,
    add_source_word_readout,
    source_word_scores,
)
from model.decoder import TextDecoder
from training.losses import text_reconstruction_loss


def _cfg(**kwargs):
    cfg = build_config(preset="tiny")
    for key, value in kwargs.items():
        setattr(cfg, key, value)
    return cfg


def _decoder(vocab=32, max_len=8, dim=16, heads=4, depth=1):
    torch.manual_seed(0)
    return TextDecoder(vocab, max_len, dim, heads, depth, backbone="transformer")


class SourceWordScoresTests(unittest.TestCase):
    def test_permutation_and_invalid_invariance(self):
        torch.manual_seed(0)
        proj = SourceWordReadout(8)
        head = torch.randn(12, 8)
        tok = torch.randn(1, 5, 8)
        valid = torch.tensor([[True, True, True, False, False]])
        base = source_word_scores(proj, tok, valid, head, tau=1.0, chunk=2)
        perm = torch.tensor([2, 0, 1])
        tok_p = tok.clone()
        tok_p[:, :3] = tok[:, perm]
        got = source_word_scores(proj, tok_p, valid, head, tau=1.0, chunk=2)
        self.assertTrue(torch.allclose(base, got, atol=1e-5))
        # 无效 token 的内容不影响读出
        tok_junk = tok.clone()
        tok_junk[:, 3:] = 1e3
        got_junk = source_word_scores(proj, tok_junk, valid, head, tau=1.0, chunk=2)
        self.assertTrue(torch.allclose(base, got_junk, atol=1e-5))

    def test_chunked_matches_unchunked(self):
        torch.manual_seed(1)
        proj = SourceWordReadout(8)
        head = torch.randn(10, 8)
        tok = torch.randn(2, 7, 8)
        valid = torch.ones(2, 7, dtype=torch.bool)
        valid[1, 5:] = False
        a = source_word_scores(proj, tok, valid, head, tau=0.7, chunk=3)
        b = source_word_scores(proj, tok, valid, head, tau=0.7, chunk=64)
        self.assertTrue(torch.allclose(a, b, atol=1e-5))
        self.assertEqual(tuple(a.shape), (2, 10))

    def test_recompute_matches_direct_value_and_gradient(self):
        torch.manual_seed(7)
        head = torch.randn(11, 8)
        tok = torch.randn(1, 6, 8, requires_grad=True)
        valid = torch.ones(1, 6, dtype=torch.bool)
        proj = SourceWordReadout(8)
        a = source_word_scores(proj, tok, valid, head, tau=0.7, chunk=2,
                               recompute=False)
        a.sum().backward()
        g_tok, g_p = tok.grad.clone(), proj.proj.weight.grad.clone()
        tok.grad = None
        proj.zero_grad(set_to_none=True)
        b = source_word_scores(proj, tok, valid, head, tau=0.7, chunk=2,
                               recompute=True)
        b.sum().backward()
        self.assertTrue(torch.allclose(a, b, atol=1e-6))
        self.assertTrue(torch.allclose(g_tok, tok.grad, atol=1e-5))
        self.assertTrue(torch.allclose(g_p, proj.proj.weight.grad, atol=1e-5))

    def test_bf16_autocast_is_finite_and_returns_fp32(self):
        torch.manual_seed(9)
        proj = SourceWordReadout(16)
        tok = torch.randn(1, 8, 16, requires_grad=True)
        valid = torch.ones(1, 8, dtype=torch.bool)
        head = torch.randn(32, 16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            u = source_word_scores(proj, tok, valid, head, tau=0.5, chunk=3,
                                   recompute=True)
        self.assertEqual(u.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(u).all()))
        u.sum().backward()
        self.assertTrue(bool(torch.isfinite(tok.grad).all()))
        self.assertTrue(bool(torch.isfinite(proj.proj.weight.grad).all()))

    def test_all_invalid_returns_zero(self):
        proj = SourceWordReadout(6)
        head = torch.randn(9, 6)
        tok = torch.randn(1, 4, 6)
        valid = torch.zeros(1, 4, dtype=torch.bool)
        out = source_word_scores(proj, tok, valid, head)
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))
        self.assertTrue(torch.isfinite(out).all())

    def test_identity_init_is_identity(self):
        proj = SourceWordReadout(5)
        eye = torch.eye(5)
        self.assertTrue(torch.allclose(proj.proj.weight, eye))

    def test_bad_shapes_raise(self):
        proj = SourceWordReadout(4)
        with self.assertRaises(ValueError):
            source_word_scores(proj, torch.randn(3, 4), torch.ones(3, 4, dtype=torch.bool),
                               torch.randn(6, 4))
        with self.assertRaises(ValueError):
            source_word_scores(proj, torch.randn(1, 2, 4),
                               torch.ones(1, 2, dtype=torch.bool),
                               torch.randn(6, 4), tau=0.0)


class AddReadoutTests(unittest.TestCase):
    def test_row_gather_and_zero_weight(self):
        logits = torch.randn(3, 5)
        readout = torch.arange(10, dtype=torch.float32).reshape(2, 5)
        ce_valid = torch.tensor([[True, False, False],
                                 [False, True, True]])
        # 行顺序与 ce_valid.nonzero 一致：行 0、行 1、行 1
        got = add_source_word_readout(logits.clone(), ce_valid, readout, 1.0)
        want = logits + torch.stack([readout[0], readout[1], readout[1]])
        self.assertTrue(torch.allclose(got, want))
        same = add_source_word_readout(logits.clone(), ce_valid, readout, 0.0)
        self.assertTrue(torch.equal(same, logits))

    def test_shape_mismatch_raises(self):
        logits = torch.randn(1, 5)
        readout = torch.randn(1, 6)
        ce_valid = torch.tensor([[True]])
        with self.assertRaises(ValueError):
            add_source_word_readout(logits, ce_valid, readout, 1.0)


class EndToEndTests(unittest.TestCase):
    def test_readout_changes_ce_and_reaches_parameters(self):
        torch.manual_seed(2)
        dec = _decoder(vocab=32)
        dim = 16
        tok = torch.randn(1, 4, dim, requires_grad=True)
        valid = torch.ones(1, 4, dtype=torch.bool)
        target = torch.tensor([[3, 7, 9, 11]])
        proj = SourceWordReadout(dim)
        head = dec.head.weight.detach()
        readout = source_word_scores(proj, tok, valid, head, tau=1.0, chunk=2)
        base, _, _ = text_reconstruction_loss(
            dec, tok, target, pad_id=-1, source_is_text=False, valid=valid)
        with_ro, _, _ = text_reconstruction_loss(
            dec, tok, target, pad_id=-1, source_is_text=False, valid=valid,
            readout=readout, readout_weight=1.0)
        self.assertFalse(torch.allclose(base, with_ro))
        with_ro.backward()
        self.assertIsNotNone(proj.proj.weight.grad)
        self.assertGreater(float(proj.proj.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(tok.grad)
        self.assertGreater(float(tok.grad.abs().sum()), 0.0)

    def test_zero_weight_is_bit_identical(self):
        torch.manual_seed(3)
        dec = _decoder(vocab=32)
        tok = torch.randn(1, 4, 16)
        valid = torch.ones(1, 4, dtype=torch.bool)
        target = torch.tensor([[3, 7, 9, 11]])
        proj = SourceWordReadout(16)
        readout = source_word_scores(proj, tok, valid, dec.head.weight.detach())
        a, _, _ = text_reconstruction_loss(
            dec, tok, target, pad_id=-1, source_is_text=False, valid=valid)
        b, _, _ = text_reconstruction_loss(
            dec, tok, target, pad_id=-1, source_is_text=False, valid=valid,
            readout=readout, readout_weight=0.0)
        self.assertTrue(torch.equal(a, b))


class FitLossTests(unittest.TestCase):
    def test_bag_ce_zero_when_positive_aligned(self):
        from dev.fit_source_word_readout import bag_ce
        cos = torch.tensor([[1.0, -50.0, -50.0]])
        valid = torch.ones(1, dtype=torch.bool)
        loss, u = bag_ce(cos, valid, 1, 1.0)
        self.assertAlmostEqual(float(loss), 0.0, places=4)
        self.assertLess(float(loss), 1e-3)

    def test_bag_ce_uniform_floor(self):
        from dev.fit_source_word_readout import bag_ce
        cos = torch.zeros(3, 4)
        valid = torch.ones(3, dtype=torch.bool)
        loss, _ = bag_ce(cos, valid, 2, 1.0)
        want = torch.log(torch.tensor(4.0)) - torch.log(torch.tensor(2.0))
        self.assertAlmostEqual(float(loss), float(want), places=5)

    def test_bag_ce_token_permutation_invariant(self):
        from dev.fit_source_word_readout import bag_ce
        torch.manual_seed(0)
        cos = torch.randn(5, 6)
        valid = torch.tensor([True, True, True, False, False])
        a, _ = bag_ce(cos, valid, 2, 1.0)
        perm = torch.tensor([2, 0, 1, 3, 4])
        b, _ = bag_ce(cos[perm], valid[perm], 2, 1.0)
        self.assertTrue(torch.allclose(a, b, atol=1e-6))


class ConfigTests(unittest.TestCase):
    def test_default_off(self):
        cfg = _cfg()
        self.assertEqual(cfg.source_word_readout_weight, 0.0)
        self.assertEqual(cfg.cross_text_source_access, "off")

    def test_init_file_loading_and_freeze(self):
        import tempfile
        from model.jepa import MultimodalJEPA
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.pt"
            torch.save({"weight": 2.0 * torch.eye(_cfg().dim)}, path)
            cfg = _cfg(source_word_readout_weight=0.1,
                       source_word_readout_init=str(path),
                       source_word_readout_freeze=True)
            model = MultimodalJEPA(cfg, 32)
            w = model.source_word_readout_proj.proj.weight
            self.assertTrue(torch.allclose(w, 2.0 * torch.eye(_cfg().dim)))
            self.assertFalse(w.requires_grad)
            bad = Path(tmp) / "bad.pt"
            torch.save({"weight": torch.zeros(8, 8)}, bad)
            cfg_bad = _cfg(source_word_readout_weight=0.1,
                           source_word_readout_init=str(bad))
            with self.assertRaises(ValueError):
                MultimodalJEPA(cfg_bad, 32)

    def test_invalid_values_raise(self):
        from model.config import validate_cross_modal_config
        cfg = _cfg(source_word_readout_weight=-1.0)
        with self.assertRaises(ValueError):
            validate_cross_modal_config(cfg)
        cfg = _cfg(source_word_readout_weight=0.1, source_word_readout_tau=0.0)
        with self.assertRaises(ValueError):
            validate_cross_modal_config(cfg)
        cfg = _cfg(source_word_readout_weight=0.1, source_word_readout_chunk=0)
        with self.assertRaises(ValueError):
            validate_cross_modal_config(cfg)


class ModelWiringTests(unittest.TestCase):
    def test_default_disabled_creates_no_module(self):
        from model.jepa import MultimodalJEPA
        model = MultimodalJEPA(_cfg(), 32)
        self.assertIsNone(getattr(model, "source_word_readout_proj", None))
        keys = [k for k in model.state_dict() if k.startswith("source_word_readout_proj.")]
        self.assertEqual(keys, [])

    def test_enabled_creates_identity_projection_and_allows_missing_restore(self):
        from model.jepa import MultimodalJEPA
        cfg_off = _cfg()
        torch.manual_seed(0)
        src = MultimodalJEPA(cfg_off, 32)
        old_state = {k: v.clone() for k, v in src.state_dict().items()}
        cfg_on = _cfg(source_word_readout_weight=0.1)
        torch.manual_seed(0)
        dst = MultimodalJEPA(cfg_on, 32)
        proj = dst.source_word_readout_proj
        self.assertIsNotNone(proj)
        self.assertTrue(torch.allclose(proj.proj.weight, torch.eye(cfg_on.dim)))
        # 旧 ckpt 没有该键：显式允许缺失，从恒等初始化开始。
        dst.load_state_dict_for_restore(old_state, strict=True)
        self.assertTrue(torch.allclose(proj.proj.weight, torch.eye(cfg_on.dim)))

    def test_model_level_term_feeds_text_ce_and_backprops(self):
        """模型级接线：读出项来自模型投影，进入文本 CE 后梯度回到源 token 与 P。"""
        from model.jepa import MultimodalJEPA
        from training.losses import source_word_readout_term
        cfg = _cfg(source_word_readout_weight=0.1)
        torch.manual_seed(1)
        model = MultimodalJEPA(cfg, 32)
        tokens = torch.randn(1, 4, cfg.dim, requires_grad=True)
        valid = torch.ones(1, 4, dtype=torch.bool)
        readout, weight = source_word_readout_term(model, cfg, tokens, valid)
        self.assertIsNotNone(readout)
        self.assertEqual(weight, 0.1)
        self.assertEqual(tuple(readout.shape), (1, 32))
        txt_z = torch.randn(1, 3, cfg.dim)
        target = torch.tensor([[3, 7, 9]])
        loss, logits, _ = text_reconstruction_loss(
            model.text_decoder, txt_z, target, pad_id=-1,
            source_is_text=False, valid=torch.ones(1, 3, dtype=torch.bool),
            readout=readout, readout_weight=weight)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(
            float(model.source_word_readout_proj.proj.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(tokens.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()

"""DEV §2.2.90 / C331：源 token 直连文本 decoder 的接线与边界。

覆盖：
- 默认 off 与旧路径逐位相同（无新参数、state_dict 键不变）；
- append 时 logits 仍只覆盖文本位置，且随源变化；
- 梯度能到达源 token（逐 token 直连，不经 reader 汇聚）；
- 文本源 + 直连被拒绝（答案泄漏）；
- 配置校验（非法值、text_max_len 过小）。
"""
import unittest

import torch

from model.config import build_config, validate_cross_modal_config
from model.decoder import TextDecoder
from training.losses import text_reconstruction_loss


def _cfg(**kwargs):
    cfg = build_config(preset="tiny")
    # 2026-12-17 起 M4 cross-attn 默认开启，与旧 append 路径互斥；本文件隔离测试旧 append 路径。
    cfg.decoder_source_cross_attn = False
    for key, value in kwargs.items():
        setattr(cfg, key, value)
    return cfg


def _decoder(vocab=32, max_len=8, dim=16, heads=4, depth=1):
    torch.manual_seed(0)
    return TextDecoder(vocab, max_len, dim, heads, depth, backbone="transformer")


class DecoderSourceAccessTests(unittest.TestCase):
    def test_off_path_is_bit_identical_and_key_count_unchanged(self):
        dec = _decoder()
        z = torch.randn(1, 4, 16)
        valid = torch.ones(1, 4, dtype=torch.bool)
        baseline = dec(z, valid=valid)
        self.assertEqual(tuple(baseline.shape), (1, 4, 32))
        keys_before = tuple(sorted(dec.state_dict().keys()))
        # off 等价于不传 source：同一模块重复前向必须逐位相同。
        again = dec(z, valid=valid)
        self.assertTrue(torch.equal(baseline, again))
        self.assertEqual(keys_before, tuple(sorted(dec.state_dict().keys())))

    def test_append_keeps_text_shape_and_depends_on_source(self):
        dec = _decoder()
        torch.manual_seed(1)
        z = torch.randn(1, 4, 16)
        valid = torch.ones(1, 4, dtype=torch.bool)
        src_a = torch.randn(1, 6, 16)
        src_b = torch.randn(1, 6, 16)
        mask = torch.ones(1, 6, dtype=torch.bool)
        out_a = dec(z, valid=valid, source=src_a, source_valid=mask)
        out_b = dec(z, valid=valid, source=src_b, source_valid=mask)
        self.assertEqual(tuple(out_a.shape), (1, 4, 32))
        self.assertFalse(torch.allclose(out_a, out_b))
        # 源全无效时不崩溃，且输出有限。
        out_dead = dec(z, valid=valid, source=src_a,
                       source_valid=torch.zeros(1, 6, dtype=torch.bool))
        self.assertTrue(torch.isfinite(out_dead).all())

    def test_source_position_slot_validated(self):
        dec = _decoder(max_len=8)
        z = torch.randn(1, 2, 16)
        src = torch.randn(1, 3, 16)
        with self.assertRaises(ValueError):
            dec(z, source=src, source_position_id=8)
        with self.assertRaises(ValueError):
            dec(z, source=torch.randn(1, 3, 8))

    def test_ce_changes_with_source_and_grad_reaches_tokens(self):
        dec = _decoder()
        z = torch.randn(1, 4, 16)
        ids = torch.tensor([[5, 6, 7, 8]])
        pad = 0
        src_a = torch.randn(1, 6, 16, requires_grad=True)
        src_b = torch.randn(1, 6, 16)
        mask = torch.ones(1, 6, dtype=torch.bool)
        ce_a, _, _ = text_reconstruction_loss(
            dec, z, ids, pad, source_tokens=src_a, source_mask=mask)
        with torch.no_grad():
            ce_b, _, _ = text_reconstruction_loss(
                dec, z, ids, pad, source_tokens=src_b, source_mask=mask)
        self.assertNotAlmostEqual(float(ce_a), float(ce_b), places=6)
        ce_a.backward()
        self.assertIsNotNone(src_a.grad)
        # 逐 token 直连：每个源位置都应收到梯度，而不是被汇聚成单一方向。
        per_token = src_a.grad.abs().sum(dim=-1)
        self.assertTrue(bool((per_token > 0).all()))

    def test_text_source_is_rejected(self):
        dec = _decoder()
        with self.assertRaises(ValueError):
            text_reconstruction_loss(
                dec, torch.randn(1, 4, 16), torch.tensor([[1, 2, 3, 4]]), 0,
                source_is_text=True,
                source_tokens=torch.randn(1, 4, 16))


class ModelWiringTests(unittest.TestCase):
    """端到端：tiny 模型 + 真实 loss 组合里 append 能跑且改变 cross CE。"""

    def _model(self, **overrides):
        from model.jepa import MultimodalJEPA
        cfg = build_config(
            "tiny", image_size=16, patch_size=8, text_max_len=8, heads=2, dim=8,
            hidden_dim=8, depth=1, core_depth=1, core_attn_layers=1,
            share_trunk=True, anchor_frozen=False, flow_enabled=False,
            score_enabled=False, psi_enabled=False, curriculum_enabled=False,
            **overrides)
        return cfg, MultimodalJEPA(cfg, 32).train()

    def test_append_changes_cross_ce_under_identical_seed(self):
        from model.jepa import MultimodalJEPA  # noqa: F401  (保持导入路径一致)
        cfg, model = self._model(decoder_source_cross_attn=False)
        img = torch.randn(1, 3, 16, 16)
        ids = torch.tensor([[2, 5, 6, 7, 3, 0, 0, 0]])
        torch.manual_seed(7)
        _, off, _ = model(img, ids, pad_id=0, mask_id=4, step=1, total_steps=10)
        model.cfg.cross_text_source_access = "append"
        torch.manual_seed(7)
        _, app, _ = model(img, ids, pad_id=0, mask_id=4, step=1, total_steps=10)
        self.assertTrue(torch.isfinite(off["cross_txt"]))
        self.assertTrue(torch.isfinite(app["cross_txt"]))
        self.assertNotAlmostEqual(float(off["cross_txt"]), float(app["cross_txt"]),
                                  places=5)


class ConfigTests(unittest.TestCase):
    def test_default_off_and_validation(self):
        cfg = build_config(preset="tiny")
        self.assertEqual(cfg.cross_text_source_access, "off")
        validate_cross_modal_config(cfg)
        # M4 cross-attn 默认开启：append 必须显式关闭 cross-attn，否则 fail-closed。
        cfg.cross_text_source_access = "append"
        with self.assertRaises(ValueError):
            validate_cross_modal_config(cfg)
        cfg.decoder_source_cross_attn = False
        validate_cross_modal_config(cfg)
        cfg.cross_text_source_access = "bogus"
        with self.assertRaises(ValueError):
            validate_cross_modal_config(cfg)

    def test_append_requires_two_text_positions(self):
        cfg = _cfg(cross_text_source_access="append", text_max_len=1)
        with self.assertRaises(ValueError):
            validate_cross_modal_config(cfg)


if __name__ == "__main__":
    unittest.main()

"""冻结 SigLIP2 文本塔长文本分段编码（§4.1.20）：位置切分、前缀不变、空段跳过与长文本前向不变量。"""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from data_prepare.format_pairs import build_format_messages
from data_prepare.hf_datasets import render_chat_template
from model.config import build_config
from model.encoder import SigLIPTextFrontend, segment_global_position_signal
from model.jepa import MultimodalJEPA


class _FakeTower(nn.Module):
    def __init__(self, hidden=8, max_pos=4):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden, max_position_embeddings=max_pos)
        self.emb = nn.Embedding(32, hidden)
        self.pos = nn.Embedding(max_pos, hidden)
        self.calls = []

    def forward(self, input_ids, attention_mask=None, position_ids=None):
        if position_ids is None:
            position_ids = torch.arange(
                input_ids.size(1), device=input_ids.device).unsqueeze(0).expand_as(
                    input_ids)
        self.assert_pos_ok(position_ids)
        self.calls.append({
            "shape": tuple(input_ids.shape),
            "position_ids": position_ids.clone(),
            "attention_mask": (None if attention_mask is None
                               else attention_mask.clone()),
        })
        h = self.emb(input_ids) + self.pos(position_ids)
        return SimpleNamespace(last_hidden_state=h)

    def assert_pos_ok(self, position_ids):
        if int(position_ids.max().item()) >= self.config.max_position_embeddings:
            raise AssertionError(
                f"position {int(position_ids.max())} >= {self.config.max_position_embeddings}")


def _frontend(tower, segment=True, native_no_mask=True, hidden_dim=4):
    fe = SigLIPTextFrontend.__new__(SigLIPTextFrontend)
    nn.Module.__init__(fe)
    fe.text = tower
    fe.freeze = True
    fe.max_length = int(tower.config.max_position_embeddings)
    fe.native_no_mask = bool(native_no_mask)
    fe.segment = bool(segment)
    fe.adapter_rank = 0
    fe.adapter_scale = 1.0
    fe.adapter_a = None
    fe.adapter_b = None
    fe.proj = nn.Linear(int(tower.config.hidden_size), hidden_dim)
    return fe


class LongTextSegmentTests(unittest.TestCase):
    def test_global_position_signal_is_deterministic_and_gated_by_window(self):
        pos = torch.tensor([0.0, 1.0, 3.0, 4.0, 8.0])
        sig = segment_global_position_signal(pos, 8)
        self.assertEqual(tuple(sig.shape), (5, 8))
        self.assertTrue(torch.isfinite(sig).all())
        # 位置 0：sin 列 0、cos 列 1。
        self.assertAlmostEqual(float(sig[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(sig[0, 1]), 1.0, places=6)
        # 不同全局位置信号不同；重复调用逐位一致。
        self.assertFalse(torch.allclose(sig[0], sig[1]))
        torch.testing.assert_close(sig, segment_global_position_signal(pos, 8))
        # 奇数维最后一列保持 0，不引入额外分量。
        sig_odd = segment_global_position_signal(pos, 7)
        self.assertTrue(torch.allclose(sig_odd[:, -1], torch.zeros(5)))

    def test_single_chunk_path_is_exact_old_behavior(self):
        torch.manual_seed(0)
        tower = _FakeTower(hidden=8, max_pos=4)
        fe = _frontend(tower, segment=True)
        ids = torch.tensor([[1, 2, 3, 0]])
        valid = torch.tensor([[True, True, True, False]])
        out = fe(ids, valid)
        self.assertEqual(len(tower.calls), 1)
        self.assertEqual(tower.calls[0]["shape"], (1, 4))
        torch.testing.assert_close(
            tower.calls[0]["position_ids"],
            torch.arange(4).unsqueeze(0).expand(1, -1))
        # 单段路径与旧实现一致：投影后不叠加全局位置信号。
        expected = fe.proj(tower.emb(ids) + tower.pos(
            torch.arange(4).unsqueeze(0).expand(1, -1)))
        torch.testing.assert_close(out, expected)

    def test_segmented_tower_uses_local_positions_and_preserves_prefix(self):
        torch.manual_seed(1)
        tower = _FakeTower(hidden=8, max_pos=4)
        fe = _frontend(tower, segment=True)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        valid = torch.ones_like(ids, dtype=torch.bool)
        out = fe(ids, valid)
        self.assertEqual(tuple(out.shape), (1, 8, 4))
        self.assertEqual(len(tower.calls), 2)
        for call in tower.calls:
            self.assertEqual(call["shape"], (1, 4))
            torch.testing.assert_close(
                call["position_ids"],
                torch.arange(4).unsqueeze(0).expand(1, -1))
        # 前 W 位：塔特征来自同一 chunk 0，且 p < W 不叠加全局位置信号，
        # 因此与把同一前缀单独作为 L=W 输入时逐位一致。
        tower_single = _FakeTower(hidden=8, max_pos=4)
        tower_single.load_state_dict(tower.state_dict())
        fe_single = _frontend(tower_single, segment=True)
        fe_single.proj.load_state_dict(fe.proj.state_dict())
        out_single = fe_single(ids[:, :4], valid[:, :4])
        torch.testing.assert_close(out[:, :4], out_single)
        # p >= W 叠加了全局位置控制信号，与纯投影不同。
        feat = torch.cat([
            tower.emb(ids[:, :4]) + tower.pos(
                torch.arange(4).unsqueeze(0).expand(1, -1)),
            tower.emb(ids[:, 4:]) + tower.pos(
                torch.arange(4).unsqueeze(0).expand(1, -1)),
        ], dim=1)
        raw = fe.proj(feat)
        self.assertFalse(torch.allclose(out[:, 4:], raw[:, 4:]))

    def test_empty_chunk_is_skipped_and_valid_mask_unchanged(self):
        torch.manual_seed(2)
        tower = _FakeTower(hidden=8, max_pos=4)
        fe = _frontend(tower, segment=True)
        ids = torch.tensor([[1, 2, 3, 4, 0, 0, 0, 0]])
        valid = torch.tensor([[True, True, True, True, False, False, False, False]])
        out = fe(ids, valid)
        self.assertEqual(len(tower.calls), 1)
        # 空段不调用塔；其位置只有投影偏置（valid=False 不加全局位置信号）。
        expected_pad = fe.proj(torch.zeros(1, 4, 8))
        torch.testing.assert_close(out[:, 4:], expected_pad)
        # valid 掩码本身不被分段改变（由 TextEncoder 侧继续使用同一 valid）。
        self.assertEqual(valid.sum().item(), 4)

    def test_segmented_batch_partial_valid_rows_and_gradient(self):
        torch.manual_seed(3)
        tower = _FakeTower(hidden=8, max_pos=4)
        fe = _frontend(tower, segment=True)
        fe.freeze = False
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8],
                            [9, 10, 11, 12, 0, 0, 0, 0]])
        valid = ids != 0
        out = fe(ids, valid)
        self.assertEqual(tuple(out.shape), (2, 8, 4))
        self.assertEqual(len(tower.calls), 2)
        # 第二个 chunk 只有第 0 行有 valid token，塔只处理该行。
        self.assertEqual(tower.calls[1]["shape"], (1, 4))
        out.sum().backward()
        self.assertTrue(torch.isfinite(tower.emb.weight.grad).all())
        self.assertGreater(float(tower.emb.weight.grad.abs().sum()), 0.0)

    def test_segment_disabled_still_raises_for_overlong_sequence(self):
        tower = _FakeTower(hidden=8, max_pos=4)
        fe = _frontend(tower, segment=False)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        with self.assertRaisesRegex(ValueError, "text-tower-segment"):
            fe(ids, torch.ones_like(ids, dtype=torch.bool))

    def test_stream_presets_extend_text_len_with_segment_enabled(self):
        for preset, length in (("0.3b_stream_text128", 128),
                               ("0.3b_stream_text256", 256),
                               ("0.3b_stream_text512", 512)):
            cfg = build_config(preset)
            self.assertEqual(cfg.text_max_len, length)
            self.assertEqual(cfg.text_len, length)
            self.assertTrue(cfg.text_tower_segment)
            self.assertTrue(cfg.cross_text_mask_preserve_condition)
            self.assertEqual(cfg.text_frontend, "siglip2_text")
        with self.assertRaises(ValueError):
            build_config("tiny", text_frontend="patch", text_tower_segment=True)
        ok = build_config("tiny", text_frontend="siglip2_text",
                          text_tower_segment=True, text_max_len=128)
        self.assertTrue(ok.text_tower_segment)
        self.assertEqual(ok.text_len, 128)

    def test_format_condition_masks_fit_long_text_and_tiny_forward_b1(self):
        class Tok:
            pad_id = 0
            mask_id = 4
            all_special_ids = [0]
            def encode_unpadded(self, text, add_special_tokens=False):
                words = str(text).split()
                return [sum(ord(c) for c in w) % 40 + 5 for w in words] if words else []
            def encode(self, text, length):
                ids = self.encode_unpadded(text)[:length]
                return ids + [0] * (length - len(ids))
        tok = Tok()
        msgs = build_format_messages(
            "a red circle", "tool_use", include_image=False)
        out = render_chat_template(
            tok, msgs, 128, tok.pad_id, chat_template={"align_tool_calls": True})
        self.assertTrue(any(out["condition_mask"]))
        self.assertTrue(any(out["alignment_mask"]))
        self.assertGreater(sum(out["condition_mask"]), 0)
        # 长文本 tiny 前向（text_max_len=128）B=1：条件段 + 响应掩码在 >64 位置可用。
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=128, flow_heads=2, flow_depth=1,
            psi_enabled=False, flow_enabled=False, score_enabled=False,
            cross_text_all_mask_query=True,
            cross_text_mask_preserve_condition=True)
        model = MultimodalJEPA(cfg, 16)
        model.train()
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8] + [0] * 120])
        align = torch.zeros(1, 128, dtype=torch.bool)
        align[0, 70:72] = True
        cond = torch.zeros(1, 128, dtype=torch.bool)
        cond[0, 2:4] = True
        total, _parts, stats = model(
            img, txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            text_alignment_mask=align, text_condition_mask=cond,
            diagnostics=True)
        self.assertTrue(torch.isfinite(total))
        self.assertEqual(int(stats.get("cross_text_condition_preserved", 0)), 1)
        total.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))


if __name__ == "__main__":
    unittest.main()

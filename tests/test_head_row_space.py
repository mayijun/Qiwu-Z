"""C304 controls for the dense-residual text head (Scheme A).

These tests cover the zero-init identity, legacy-key migration and the config
switch.  They do not claim identity recovery, training benefit or GPU speed.
"""
import unittest

import torch

from model.config import build_config
from model.head_geometry import DenseResidualHead, LowRankJLHead
from model.jepa import MultimodalJEPA


def _cfg(**overrides):
    values = dict(dim=8, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8,
                  text_max_len=8, flow_heads=2, flow_depth=1, psi_enabled=False,
                  anchor_frozen=True, cross_mask=False, flow_enabled=False,
                  score_enabled=False, token_spectral_weight=0.0,
                  escape_loss_weight=0.0, higher_order_weight=0.0,
                  gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
                  token_center_anchor_weight=0.0, freeze_frontend_txt=False,
                  freeze_frontend_img=False, block_mask=False,
                  text_head_lowrank_rank=16, share_trunk=False)
    values.update(overrides)
    return build_config("tiny", **values)


class DenseResidualHeadTests(unittest.TestCase):
    def test_zero_delta_matches_lowrank_head_at_v_zero(self):
        low = LowRankJLHead(8, 32, 20261211, 4)
        dense = DenseResidualHead(8, 32, 20261211)
        with torch.no_grad():
            dense.bias.copy_(low.bias)
        h = torch.randn(2, 5, 32)
        self.assertTrue(torch.allclose(dense(h), low(h), atol=1e-6))
        self.assertTrue(torch.count_nonzero(dense.delta) == 0)
        self.assertNotIn("base", dense.state_dict())
        self.assertIn("delta", dense.state_dict())

    def test_migrates_lowrank_uv_to_delta_without_changing_the_map(self):
        low = LowRankJLHead(8, 32, 20261211, 4)
        with torch.no_grad():
            low.u.normal_(std=0.02)
            low.v.normal_(std=0.05)
            low.bias.normal_()
        dense = DenseResidualHead(8, 32, 20261211)
        dense.load_state_dict(low.state_dict(), strict=True)
        torch.testing.assert_close(dense.delta, low.u @ low.v.t())
        h = torch.randn(3, 4, 32)
        self.assertTrue(torch.allclose(dense(h), low(h), atol=1e-6))

    def test_migrates_dense_weight_to_delta(self):
        linear = torch.nn.Linear(32, 8, bias=True)
        with torch.no_grad():
            linear.bias.normal_()
        dense = DenseResidualHead(8, 32, 20261211)
        dense.load_state_dict(linear.state_dict(), strict=True)
        torch.testing.assert_close(dense.delta, linear.weight - dense.base)
        h = torch.randn(2, 32)
        self.assertTrue(torch.allclose(dense(h), linear(h), atol=1e-6))

    def test_parameter_count_and_state_roundtrip(self):
        dense = DenseResidualHead(8, 32, 20261211)
        self.assertEqual(sum(p.numel() for p in dense.parameters()), 8 * 32 + 8)
        blob = dense.state_dict()
        clone = DenseResidualHead(8, 32, 20261211)
        with torch.no_grad():
            clone.delta.normal_()
        clone.load_state_dict(blob, strict=True)
        self.assertTrue(torch.count_nonzero(clone.delta) == 0)


class TextHeadSwitchTests(unittest.TestCase):
    def test_config_default_is_off(self):
        self.assertFalse(build_config("tiny").text_head_dense_residual)

    def test_model_uses_dense_head_and_ignores_lowrank_rank(self):
        model = MultimodalJEPA(_cfg(text_head_dense_residual=True), vocab_size=32)
        self.assertIsInstance(model.text_online.head, DenseResidualHead)
        self.assertIsInstance(model.text_target.head, DenseResidualHead)

    def test_dense_flag_wins_only_when_enabled(self):
        model = MultimodalJEPA(_cfg(), vocab_size=32)
        self.assertIsInstance(model.text_online.head, LowRankJLHead)

    def test_mutual_exclusion_with_residual_scale(self):
        with self.assertRaises(ValueError):
            MultimodalJEPA(
                _cfg(text_head_dense_residual=True, text_head_residual_scale=0.5),
                vocab_size=32)

    def test_polar_retract_is_rejected(self):
        with self.assertRaises(ValueError):
            MultimodalJEPA(
                _cfg(text_head_dense_residual=True, text_head_polar_retract=True),
                vocab_size=32)

    def test_save_restore_keeps_dense_head_map(self):
        model = MultimodalJEPA(_cfg(text_head_dense_residual=True), vocab_size=32)
        with torch.no_grad():
            model.text_online.head.delta.normal_(std=0.01)
        ids = torch.randint(1, 30, (2, 6))
        before, _ = model.text_online(ids, pad_id=0)
        state = model.state_dict()
        restored = MultimodalJEPA(_cfg(text_head_dense_residual=True), vocab_size=32)
        restored.load_state_dict_for_restore(state)
        with torch.no_grad():
            after, _ = restored.text_online(ids, pad_id=0)
        torch.testing.assert_close(after, before)

    def test_b1_g4_update_save_restore_keeps_dense_delta(self):
        torch.manual_seed(304)
        model = MultimodalJEPA(_cfg(text_head_dense_residual=True), vocab_size=32)
        model.train()
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-4)
        img = torch.rand(1, 3, 16, 16)
        ids = torch.tensor([[1, 4, 5, 2]])
        for _ in range(4):
            total, _parts, _stats = model(
                img, ids, pad_id=0, mask_id=10, step=1, total_steps=1,
                diagnostics=False)
            self.assertTrue(torch.isfinite(total))
            (total / 4).backward()
        grad = model.text_online.head.delta.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().sum()), 0.0)
        before = model.text_online.head.delta.detach().clone()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        self.assertFalse(torch.equal(before, model.text_online.head.delta.detach()))
        state = model.state_dict_for_save()
        self.assertTrue(any("text_online.head.delta" in key for key in state))
        restored = MultimodalJEPA(_cfg(text_head_dense_residual=True), vocab_size=32)
        loaded = restored.load_state_dict_for_restore(state, strict=True)
        self.assertEqual(loaded.unexpected_keys, [])
        torch.testing.assert_close(
            restored.text_online.head.delta, model.text_online.head.delta)


if __name__ == "__main__":
    unittest.main()

import unittest

import torch

from model.config import build_config
from model.jepa import MultimodalJEPA


class GoodViewForwardTests(unittest.TestCase):
    def _model(self, **overrides):
        options = dict(
            image_size=16, patch_size=8, text_max_len=8, heads=2,
            dim=8, hidden_dim=8, depth=1, core_depth=1, core_attn_layers=1,
            share_trunk=True, anchor_frozen=False, flow_enabled=False,
            score_enabled=False, psi_enabled=False, curriculum_enabled=False,
            cross_mask=True)
        options.update(overrides)
        options.setdefault('good_view_enabled', True)
        cfg = build_config('tiny', **options)
        model = MultimodalJEPA(cfg, 32)
        model.train()
        return cfg, model

    def test_b1_good_view_forward_backward_finite(self):
        torch.manual_seed(0)
        _, model = self._model()
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[2, 5, 6, 7, 3, 0, 0, 0]])
        good_img = torch.rand(1, 3, 16, 16)
        good_txt = torch.tensor([[2, 9, 6, 4, 3, 0, 0, 0]])
        total, parts, _ = model(
            img, txt, pad_id=0, mask_id=4, step=1, total_steps=10,
            diagnostics=True, good_view_img=good_img, good_view_txt=good_txt)
        self.assertTrue(bool(torch.isfinite(total)))
        self.assertIn('cross_pred', parts)
        self.assertTrue(bool(torch.isfinite(parts['cross_pred'])))
        total.backward()
        grads = [p.grad for p in model.parameters()
                 if p.requires_grad and p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))

    def test_b1_g4_accumulation_forward_backward_finite(self):
        torch.manual_seed(3)
        _, model = self._model()
        for micro in range(4):
            torch.manual_seed(100 + micro)
            img = torch.randn(1, 3, 16, 16)
            txt = torch.tensor([[2, 5, 6, 7, 3, 0, 0, 0]])
            good_img = torch.rand(1, 3, 16, 16)
            good_txt = torch.tensor([[2, 9, 6, 4, 3, 0, 0, 0]])
            total, _, _ = model(
                img, txt, pad_id=0, mask_id=4, step=micro + 1, total_steps=4,
                diagnostics=(micro == 0), good_view_img=good_img,
                good_view_txt=good_txt)
            self.assertTrue(bool(torch.isfinite(total)))
            (total / 4).backward()
        grads = [p.grad for p in model.parameters()
                 if p.requires_grad and p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))

    def test_default_good_view_off_is_unchanged(self):
        torch.manual_seed(1)
        _, model_a = self._model(good_view_enabled=False)
        torch.manual_seed(1)
        _, model_b = self._model(good_view_enabled=False)
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[2, 5, 6, 7, 3, 0, 0, 0]])
        torch.manual_seed(7)
        total_a, parts_a, _ = model_a(
            img, txt, pad_id=0, mask_id=4, step=1, total_steps=10,
            diagnostics=True)
        torch.manual_seed(7)
        total_b, parts_b, _ = model_b(
            img, txt, pad_id=0, mask_id=4, step=1, total_steps=10,
            diagnostics=True, good_view_img=None, good_view_txt=None)
        torch.testing.assert_close(total_a, total_b)
        torch.testing.assert_close(parts_a['cross_pred'], parts_b['cross_pred'])


if __name__ == '__main__':
    unittest.main()

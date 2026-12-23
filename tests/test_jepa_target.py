import unittest; import torch; import torch.nn.functional as F
from training.losses import (cosine_loss, jepa_target_loss,
                             jepa_confidence_weight, jepa_feedback_weight)
from model.representation import LatentPredictor
from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA


class JepaTargetTests(unittest.TestCase):
    def test_cosine_matches_legacy(self):
        x = torch.randn(1, 4, 8); y = torch.randn(1, 4, 8); valid = torch.tensor([[True, True, False, True]])
        torch.testing.assert_close(jepa_target_loss(x, y, valid=valid, kind='cosine'), cosine_loss(x, y, valid=valid))
    def test_ln_l1_l2_zero_on_equal_and_positive_otherwise(self):
        x = torch.randn(1, 4, 8)
        for kind in ('ln_l1', 'ln_l2'):
            zero = jepa_target_loss(x, x.clone(), kind=kind); self.assertAlmostEqual(float(zero), 0.0, places=6)
            pos = jepa_target_loss(x, torch.randn_like(x), kind=kind); self.assertGreater(float(pos), 0.0); self.assertTrue(torch.isfinite(pos))
    def test_b1_valid_mask_and_bad_kind(self):
        x = torch.randn(1, 3, 8); y = torch.randn(1, 3, 8); valid = torch.tensor([[True, False, True]])
        loss = jepa_target_loss(x, y, valid=valid, kind='ln_l1'); self.assertTrue(torch.isfinite(loss))
        with self.assertRaises(ValueError):
            jepa_target_loss(x, y, kind='nope')

    def test_uncertainty_requires_logvar_and_validates(self):
        x = torch.randn(1, 3, 8); y = torch.randn(1, 3, 8)
        with self.assertRaises(ValueError):
            jepa_target_loss(x, y, kind='uncertainty')
        with self.assertRaises(ValueError):
            jepa_target_loss(x, y, kind='uncertainty', logvar=torch.zeros(1, 3, 1),
                             uncertainty_prior=0.0)
        with self.assertRaises(ValueError):
            jepa_target_loss(x, y, kind='uncertainty', logvar=torch.zeros(1, 3, 1),
                             uncertainty_s_max=0.0)
        with self.assertRaises(ValueError):
            jepa_target_loss(x, y, kind='uncertainty', logvar=torch.zeros(1, 3, 2))

    def test_uncertainty_matches_cosine_at_high_confidence(self):
        torch.manual_seed(0)
        x = torch.randn(1, 4, 8); y = torch.randn(1, 4, 8)
        valid = torch.tensor([[True, True, False, True]])
        lv = torch.full((1, 4, 1), 60.0)
        unc = jepa_target_loss(x, y, valid=valid, kind='uncertainty', logvar=lv,
                               uncertainty_prior=0.25, uncertainty_s_max=4.0)
        base = cosine_loss(x, y, valid=valid)
        torch.testing.assert_close(unc, base, atol=1e-5, rtol=1e-5)

    def test_uncertainty_b1_grad_and_weight_bounds(self):
        torch.manual_seed(1)
        x = torch.randn(1, 3, 8, requires_grad=True)
        y = torch.randn(1, 3, 8)
        lv = torch.full((1, 3, 1), -8.0, requires_grad=True)
        valid = torch.tensor([[True, False, True]])
        loss = jepa_target_loss(x, y, valid=valid, kind='uncertainty', logvar=lv,
                                uncertainty_prior=0.25, uncertainty_s_max=4.0)
        self.assertTrue(torch.isfinite(loss)); self.assertGreaterEqual(float(loss.detach()), 0.0)
        loss.backward()
        self.assertIsNotNone(x.grad); self.assertTrue(torch.isfinite(x.grad).all())
        self.assertIsNotNone(lv.grad); self.assertTrue(torch.isfinite(lv.grad).all())
        w = jepa_confidence_weight(torch.tensor([[-100.0, 0.0, 100.0]]), 4.0)
        self.assertTrue((w > 0.0).all() and (w <= 1.0).all())
        self.assertLess(float(w[0, 0]), float(w[0, 2]))

    def test_latent_predictor_uncertainty_head_opt_in(self):
        p_old = LatentPredictor(16, 2.0)
        self.assertIsNone(p_old.uncertainty_head)
        self.assertFalse(any('uncertainty_head' in k for k in p_old.state_dict()))
        with self.assertRaises(RuntimeError):
            p_old.forward_with_uncertainty(torch.randn(1, 3, 16))
        p = LatentPredictor(16, 2.0, uncertainty_head=True, uncertainty_init_bias=8.0)
        self.assertTrue(any(k.startswith('uncertainty_head.') for k in p.state_dict()))
        ctx = torch.randn(1, 3, 16)
        pred, raw = p.forward_with_uncertainty(ctx)
        self.assertEqual(tuple(pred.shape), (1, 3, 16))
        self.assertEqual(tuple(raw.shape), (1, 3, 1))
        self.assertTrue(torch.isfinite(pred).all() and torch.isfinite(raw).all())
        self.assertGreater(float(torch.sigmoid(raw).mean().detach()), 0.99)

    def test_uncertainty_config_defaults_and_migration(self):
        cfg = build_config('tiny', jepa_loss_kind='uncertainty',
                           jepa_uncertainty_prior=0.3, jepa_uncertainty_s_max=3.0)
        self.assertEqual(cfg.jepa_loss_kind, 'uncertainty')
        self.assertEqual(cfg.jepa_uncertainty_prior, 0.3)
        self.assertEqual(cfg.jepa_uncertainty_s_max, 3.0)
        old = config_from_checkpoint({'jepa_loss_kind': 'cosine'})
        self.assertEqual(old.jepa_loss_kind, 'cosine')
        self.assertEqual(old.jepa_uncertainty_prior, 0.25)
        self.assertEqual(old.jepa_uncertainty_s_max, 4.0)

    def test_uncertainty_tiny_forward_b1_and_head_grad(self):
        torch.manual_seed(2)
        cfg = build_config(
            'tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=6, flow_heads=2, flow_depth=1,
            psi_enabled=False, flow_enabled=False, score_enabled=False,
            pac_enabled=False, curriculum_enabled=False,
            jepa_loss_kind='uncertainty')
        model = MultimodalJEPA(cfg, 11); model.train()
        img = torch.randn(1, 3, 16, 16); txt = torch.tensor([[1, 4, 5, 2, 0, 0]])
        loss, parts, stats = model(img, txt, pad_id=0, mask_id=10,
                                   step=1, total_steps=10, diagnostics=False)
        self.assertTrue(torch.isfinite(loss)); self.assertTrue(torch.isfinite(parts['jepa']))
        self.assertIn('jepa_unc_weight_img', stats)
        self.assertIn('jepa_unc_weight_txt', stats)
        loss.backward()
        g = model.predictor.uncertainty_head.bias.grad
        self.assertIsNotNone(g); self.assertTrue(torch.isfinite(g).all())

    def test_closed_loop_feedback_weight_and_loss(self):
        torch.manual_seed(3)
        # unit vectors with controlled cos error e = 1 - cos
        base = torch.zeros(1, 1, 8); base[..., 0] = 1.0
        pred = base.clone(); pred[..., 0] = 0.0; pred[..., 1] = 1.0  # e = 1
        w, e = jepa_feedback_weight(pred, base, uncertainty_prior=0.25,
                                    uncertainty_s_max=4.0)
        self.assertAlmostEqual(float(e), 1.0, places=5)
        self.assertAlmostEqual(float(w), 0.25, places=5)  # prior/e = 0.25
        # low error -> weight capped at 1; zero error -> weight 1
        pred_low = base.clone(); pred_low[..., 1] = 0.1
        w_low, e_low = jepa_feedback_weight(pred_low, base, uncertainty_prior=0.25)
        self.assertTrue(float(e_low) < 0.25)
        self.assertAlmostEqual(float(w_low), 1.0, places=5)
        # identical direction -> e=0, w=1, no NaN
        w0, e0 = jepa_feedback_weight(base, base, uncertainty_prior=0.25)
        self.assertAlmostEqual(float(e0), 0.0, places=6)
        self.assertAlmostEqual(float(w0), 1.0, places=6)
        # loss finite/nonneg/B=1 grad; bounded by cosine; rejects logvar
        x = torch.randn(1, 3, 8, requires_grad=True); y = torch.randn(1, 3, 8)
        valid = torch.tensor([[True, False, True]])
        fb = jepa_target_loss(x, y, valid=valid, kind='uncertainty_feedback')
        cos = cosine_loss(x, y, valid=valid)
        self.assertTrue(torch.isfinite(fb)); self.assertGreaterEqual(float(fb.detach()), 0.0)
        self.assertLessEqual(float(fb.detach()), float(cos.detach()) + 1e-6)
        fb.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        with self.assertRaises(ValueError):
            jepa_target_loss(x, y, kind='uncertainty_feedback',
                             logvar=torch.zeros(1, 3, 1))

    def test_closed_loop_feedback_tiny_model_no_head(self):
        torch.manual_seed(4)
        cfg = build_config(
            'tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=6, flow_heads=2, flow_depth=1,
            psi_enabled=False, flow_enabled=False, score_enabled=False,
            pac_enabled=False, curriculum_enabled=False,
            jepa_loss_kind='uncertainty_feedback')
        model = MultimodalJEPA(cfg, 11); model.train()
        self.assertIsNone(model.predictor.uncertainty_head)
        img = torch.randn(1, 3, 16, 16); txt = torch.tensor([[1, 4, 5, 2, 0, 0]])
        loss, parts, stats = model(img, txt, pad_id=0, mask_id=10,
                                   step=1, total_steps=10, diagnostics=False)
        self.assertTrue(torch.isfinite(loss)); self.assertTrue(torch.isfinite(parts['jepa']))
        self.assertIn('jepa_unc_weight_img', stats)
        self.assertIn('jepa_unc_weight_txt', stats)
        loss.backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.predictor.parameters()))


if __name__ == '__main__':
    unittest.main()

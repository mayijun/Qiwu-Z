"""池化均值参与率项（`training.losses.pooled_mean_pr_term`）的口径与反塌缩边界测试。"""
import dataclasses; import os; import tempfile; import unittest; import torch; from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA; from training.optin.losses import pooled_mean_pr_term
class PooledMeanPRFunctionTests(unittest.TestCase):
    def test_prefix_gate_zero_trace_rank_one_and_scale_invariance(self):
        d = 4; first = [torch.randn(1, d)]; zero, info = pooled_mean_pr_term([], torch.randn(1, d)); self.assertEqual(float(zero), 0.0)
        self.assertEqual(info['r'], 0); second, info2 = pooled_mean_pr_term(first, torch.randn(1, d)); self.assertEqual(float(second), 0.0)
        self.assertEqual(info2['r'], 1); self.assertFalse(info2['valid']); constant = torch.ones(2, d)
        zero_trace, info3 = pooled_mean_pr_term([constant[:1]], constant[1:].requires_grad_(True)); self.assertEqual(float(zero_trace), 0.0)
        self.assertFalse(info3['valid']); self.assertIsNone(info3['pr']); rank_one = torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
        loss, info4 = pooled_mean_pr_term([], rank_one); self.assertAlmostEqual(float(loss), 0.25, places=5); self.assertTrue(info4['valid'])
        self.assertAlmostEqual(info4['pr'], 1.0, places=5); scaled, _ = pooled_mean_pr_term([], rank_one * 7.0)
        self.assertAlmostEqual(float(scaled), float(loss), places=5)
    def test_history_is_detached_but_current_receives_gradient(self):
        old = torch.randn(2, 4, requires_grad=True); current = torch.randn(2, 4, requires_grad=True); loss, info = pooled_mean_pr_term([old], current)
        self.assertTrue(info['valid']); loss.backward(); self.assertIsNone(old.grad); self.assertIsNotNone(current.grad)
        self.assertTrue(torch.isfinite(current.grad).all())
    def test_old_cfg_defaults_and_new_values_roundtrip(self):
        cfg = build_config('tiny'); self.assertEqual(cfg.pooled_mean_pr_weight, 0.0); old = dataclasses.asdict(cfg); old.pop('pooled_mean_pr_weight')
        old.pop('pooled_mean_pr_eps'); restored = config_from_checkpoint(old); self.assertEqual(restored.pooled_mean_pr_weight, 0.0)
        self.assertEqual(restored.pooled_mean_pr_eps, 1e-12); changed = dataclasses.asdict(cfg); changed['pooled_mean_pr_weight'] = 0.25
        changed['pooled_mean_pr_eps'] = 1e-09; restored2 = config_from_checkpoint(changed); self.assertEqual(restored2.pooled_mean_pr_weight, 0.25)
        self.assertEqual(restored2.pooled_mean_pr_eps, 1e-09)


class PooledMeanPRTrainingTests(unittest.TestCase):
    def _model(self, **overrides):
        cfg = build_config('tiny', image_size=16, patch_size=8, text_max_len=8, heads=2, dim=8, hidden_dim=8, depth=1, core_depth=1, core_attn_layers=1, share_trunk=True, anchor_frozen=False, flow_enabled=False, score_enabled=False, psi_enabled=False, curriculum_enabled=False, **overrides)
        model = MultimodalJEPA(cfg, 32); model.train(); return (cfg, model)
    def _batch(self):
        img = torch.randn(1, 3, 16, 16); ids = torch.tensor([[2, 5, 6, 7, 3, 0, 0, 0]]); return (img, ids)
    def test_b1_g4_prefix_activation_and_reset(self):
        cfg, model = self._model(pooled_mean_pr_weight=0.2); opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01); values = []
        for micro in range(4):
            img, ids = self._batch()
            total, parts, stats, contrib = model(img, ids, pad_id=0, mask_id=4, step=1, total_steps=10, diagnostics=True, return_contrib=True)
            values.append(float(parts['pooled_mean_pr'])); self.assertEqual(stats['pooled_mean_pr_g_image'], micro + 1)
            self.assertEqual(stats['pooled_mean_pr_r_image'], micro)
            if micro < 2:
                self.assertEqual(float(total), float(total)); self.assertEqual(float(parts['pooled_mean_pr']), 0.0)
            (total / 4).backward()
        self.assertGreater(values[2], 0.0); self.assertGreater(values[3], 0.0); self.assertTrue(any((p.grad is not None for p in model.parameters())))
        opt.step(); opt.zero_grad(set_to_none=True); model._reset_ac_buffer(); img, ids = self._batch()
        _, parts, stats = model(img, ids, pad_id=0, mask_id=4, step=2, total_steps=10, diagnostics=True); self.assertEqual(float(parts['pooled_mean_pr']), 0.0)
        self.assertEqual(stats['pooled_mean_pr_g_image'], 1)
    def test_none_step_keeps_legacy_c103_prefix_behavior_when_fifo_disabled(self):
        _, model = self._model(pooled_mean_pr_weight=0.2); img, ids = self._batch()
        for expected_g in (1, 2):
            _, _, stats = model(img, ids, pad_id=0, mask_id=4, step=None, total_steps=10, diagnostics=True)
            self.assertEqual(stats['pooled_mean_pr_g_image'], expected_g)
    def test_empty_current_block_is_connected_zero_without_stale_gradient(self):
        current = torch.empty(0, 8, requires_grad=True); loss, info = pooled_mean_pr_term([torch.randn(4, 8)], current); self.assertEqual(int(loss.numel()), 1)
        self.assertTrue(loss.requires_grad); self.assertEqual(float(loss), 0.0); self.assertFalse(info['valid']); loss.backward()
        self.assertIsNotNone(current.grad)
    def test_nonfinite_current_returns_finite_connected_zero(self):
        current = torch.tensor([[float('nan'), 0.0], [1.0, 2.0]], requires_grad=True); loss, info = pooled_mean_pr_term([], current)
        self.assertEqual(float(loss), 0.0); self.assertTrue(torch.isfinite(loss)); self.assertFalse(info['valid']); loss.backward()
        self.assertIsNotNone(current.grad)
    def test_b1_g1_always_bypasses_and_disabled_is_exact_zero(self):
        cfg, model = self._model(pooled_mean_pr_weight=1.0)
        for _ in range(3):
            img, ids = self._batch(); total, parts, stats = model(img, ids, pad_id=0, mask_id=4, step=1, total_steps=10, diagnostics=True)
            self.assertEqual(float(parts['pooled_mean_pr']), 0.0); self.assertEqual(stats['pooled_mean_pr_r_image'], 0); (total / 1).backward()
            model._reset_ac_buffer()
        cfg0, model0 = self._model(); img, ids = self._batch()
        _, parts, stats = model0(img, ids, pad_id=0, mask_id=4, step=1, total_steps=10, diagnostics=True); self.assertEqual(float(parts['pooled_mean_pr']), 0.0)
        self.assertNotIn('pooled_mean_pr_g_image', stats)
    def test_train_loop_contribution_save_restore_and_empty_resume_state(self):
        from training.train import save_checkpoint, train; from tests.test_memory_and_losses import RecordingWriter
        cfg = build_config('tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8, text_max_len=8, psi_enabled=False, anchor_frozen=False, flow_enabled=False, score_enabled=False, token_spectral_weight=0.0, escape_loss_weight=0.0, higher_order_weight=0.0, gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False, pooled_mean_pr_weight=0.1)
        model = MultimodalJEPA(cfg, 32); before = model.image_online.patch_embed.weight.detach().clone(); img = torch.randn(1, 3, 16, 16)
        ids = torch.tensor([[1, 2, 3, 4, 3, 3, 3, 3]]); samples = iter([(img, ids) for _ in range(4)]); writer = RecordingWriter()
        train(model, lambda: next(samples), pad_id=3, mask_id=10, device=torch.device('cpu'), steps=1, lr=0.0001, optim='adamw', max_grad_norm=1.0, grad_accum=4, diag_every=1, schedule_steps=1, writer=writer)
        self.assertFalse(torch.equal(before, model.image_online.patch_embed.weight)); raw = writer.scalars['train/pooled_mean_pr', 1]
        self.assertGreaterEqual(raw, 0.0); self.assertAlmostEqual(writer.scalars['train/loss_contrib_pooled_mean_pr', 1], 0.1 * raw, places=5)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'c103.pt'); save_checkpoint(path, model, cfg, 32, step=1); blob = torch.load(path, map_location='cpu', weights_only=False)
            restored_cfg = config_from_checkpoint(blob['cfg']); self.assertEqual(restored_cfg.pooled_mean_pr_weight, 0.1)
            restored = MultimodalJEPA(restored_cfg, 32); result = restored.load_state_dict_for_restore(blob['model'])
            self.assertEqual(result.unexpected_keys, []); self.assertEqual(restored._pooled_mean_pr_rows, {'image': [], 'text': []})


class CoTrainGuardTests(unittest.TestCase):
    def _cfg(self, **overrides):
        from types import SimpleNamespace
        values = dict(encoder_co_train_guard='auto', jepa_weight=1.0, recon_weight=1.0,
                      co_train_window_pr_weight=100.0, co_train_window_pr_r=2,
                      co_train_window_pr_samples=3, co_train_mean_pr_weight=100.0,
                      co_train_mean_pr_r=2, co_train_mean_pr_samples=3, pooled_mean_pr_eps=1e-12,
                      co_train_pr_backend='fifo', co_train_pr_ema_beta=0.0)
        values.update(overrides)
        return SimpleNamespace(**values)
    def test_mode_condition_and_legacy_defaults(self):
        from training.losses import co_train_guard_enabled
        self.assertFalse(co_train_guard_enabled(self._cfg(encoder_co_train_guard='auto')))
        self.assertTrue(co_train_guard_enabled(self._cfg(encoder_co_train_guard='auto', jepa_weight=0.0, recon_weight=0.0)))
        self.assertTrue(co_train_guard_enabled(self._cfg(encoder_co_train_guard='on')))
        self.assertFalse(co_train_guard_enabled(self._cfg(encoder_co_train_guard='off', jepa_weight=0.0, recon_weight=0.0)))
        with self.assertRaises(ValueError):
            co_train_guard_enabled(self._cfg(encoder_co_train_guard='invalid'))
    def test_terms_fifo_detached_gradient_and_active_path(self):
        from types import SimpleNamespace
        from training.losses import co_train_guard_terms
        cfg = self._cfg(encoder_co_train_guard='on')
        model = SimpleNamespace(training=True)
        # 沿同一子空间构造秩 1 token（PR=1 < r，铰链>0），验证窗口/均值两项都在动。
        direction = torch.randn(1, 4)
        scales = torch.arange(1, 9, dtype=torch.float32)
        tokens = (scales.view(1, 8, 1) * direction).clone().requires_grad_(True)
        valid = torch.ones(1, 8, dtype=torch.bool)
        win0, info_w0, mean0, info_m0, active = co_train_guard_terms(
            model, tokens, valid, cfg, tokens.device)
        self.assertTrue(active)
        self.assertTrue(torch.isfinite(win0)); self.assertTrue(torch.isfinite(mean0))
        self.assertEqual(int(info_w0['n']), 8)
        self.assertEqual(len(model._co_train_window_history), 1)
        self.assertFalse(model._co_train_window_history[0][0].requires_grad)
        (win0 + mean0).backward()
        self.assertIsNotNone(tokens.grad)
        self.assertTrue(torch.isfinite(tokens.grad).all())
        # 第二次调用：历史 + 当前组成 K=2 窗口，均值 FIFO 也达到 g=2。
        model3 = SimpleNamespace(training=True)
        first = torch.randn(1, 8, 4) * scales.view(1, 8, 1)
        co_train_guard_terms(model3, first, valid, cfg, tokens.device)
        second = (scales.view(1, 8, 1) * direction).clone().requires_grad_(True)
        win_b, info_b, mean_b, info_mb, _ = co_train_guard_terms(
            model3, second, valid, cfg, second.device)
        self.assertEqual(int(info_b['n']), 16)
        self.assertFalse(model3._co_train_window_history[0][0].requires_grad)
        self.assertTrue(torch.isfinite(win_b)); self.assertTrue(torch.isfinite(mean_b))
    def test_disabled_returns_zero_and_does_not_touch_history(self):
        from types import SimpleNamespace
        from training.losses import co_train_guard_terms
        model = SimpleNamespace(training=True)
        tokens = torch.randn(1, 8, 4, requires_grad=True)
        valid = torch.ones(1, 8, dtype=torch.bool)
        win, _, mean, _, active = co_train_guard_terms(model, tokens, valid, self._cfg(), tokens.device)
        self.assertFalse(active); self.assertEqual(float(win), 0.0); self.assertEqual(float(mean), 0.0)
        self.assertFalse(hasattr(model, '_co_train_window_history'))
    def test_forward_losses_auto_gate_adds_terms_only_for_ce_only(self):
        cfg = build_config('tiny', dim=8, hidden_dim=8, depth=1, heads=2, image_size=16, patch_size=8, text_max_len=8,
                           flow_enabled=False, score_enabled=False, psi_enabled=False, curriculum_enabled=False,
                           pac_enabled=False, anchor_frozen=False, token_spectral_weight=0.0, escape_loss_weight=0.0,
                           higher_order_weight=0.0, gram_anchor_weight=0.0, cross_mask_weight=0.0,
                           jepa_weight=0.0, recon_weight=0.0, cross_weight=1.0,
                           native_pool_distill_weight=0.0, native_pool_residual_weight=0.0,
                           adaptive_frame_k=8)
        torch.manual_seed(3)
        model = MultimodalJEPA(cfg, 32); model.train()
        img = torch.randn(1, 3, 16, 16); txt = torch.tensor([[1, 2, 3, 4, 5, 0, 0, 0]])
        total, parts, stats = model(img, txt, pad_id=0, mask_id=10, step=1, total_steps=1, diagnostics=True)
        self.assertIn('co_train_window_pr', parts); self.assertIn('co_train_mean_pr', parts)
        self.assertEqual(stats['co_train_guard_active'], 1.0)
        self.assertTrue(torch.isfinite(total))
        base_cfg = build_config('tiny', dim=8, hidden_dim=8, depth=1, heads=2, image_size=16, patch_size=8, text_max_len=8,
                                flow_enabled=False, score_enabled=False, psi_enabled=False, curriculum_enabled=False,
                                pac_enabled=False, anchor_frozen=False, token_spectral_weight=0.0, escape_loss_weight=0.0,
                                higher_order_weight=0.0, gram_anchor_weight=0.0, cross_mask_weight=0.0,
                                jepa_weight=0.0, recon_weight=0.0, cross_weight=1.0,
                                native_pool_distill_weight=0.0, native_pool_residual_weight=0.0,
                                encoder_co_train_guard='off', adaptive_frame_k=8)
        model_off = MultimodalJEPA(base_cfg, 32); model_off.train()
        _, parts_off, stats_off = model_off(img, txt, pad_id=0, mask_id=10, step=1, total_steps=1, diagnostics=True)
        self.assertNotIn('co_train_window_pr', parts_off)
        self.assertNotIn('co_train_guard_active', stats_off)

if __name__ == '__main__':
    unittest.main()

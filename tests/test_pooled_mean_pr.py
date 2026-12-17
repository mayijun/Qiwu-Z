"""池化均值参与率项（`training.losses.pooled_mean_pr_term`）的口径与反塌缩边界测试。"""
import dataclasses; import os; import tempfile; import unittest; import torch; from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA; from training.losses import pooled_mean_pr_term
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
    def test_sufficient_matches_fifo_equal_length_values_and_gradients(self):
        from training.losses import co_train_guard_terms
        cfg = self._cfg(encoder_co_train_guard='on', co_train_pr_backend='fifo',
                        co_train_window_pr_samples=3, co_train_mean_pr_samples=3,
                        co_train_window_pr_r=4, co_train_mean_pr_r=4)
        from types import SimpleNamespace
        other = SimpleNamespace(**{**vars(cfg), 'co_train_pr_backend': 'sufficient'})
        old_model = SimpleNamespace(training=True)
        new_model = SimpleNamespace(training=True)
        generator = torch.Generator().manual_seed(630)
        activated = 0
        for step in range(5):
            raw = torch.randn(2, 5, 4, generator=generator)
            old_x = raw.clone().requires_grad_(True)
            new_x = raw.clone().requires_grad_(True)
            valid = torch.ones(2, 5, dtype=torch.bool)
            wl, wi, ml, mi, active = co_train_guard_terms(
                old_model, old_x, valid, cfg, raw.device)
            wl2, wi2, ml2, mi2, active2 = co_train_guard_terms(
                new_model, new_x, valid, other, raw.device)
            self.assertTrue(active and active2)
            self.assertEqual((wi['r'], wi['n'], wi['g']),
                             (wi2['r'], wi2['n'], wi2['g']))
            self.assertEqual((mi['r'], mi['g']), (mi2['r'], mi2['g']))
            self.assertAlmostEqual(float(wi['pr'] or 0.0), float(wi2['pr'] or 0.0), places=4)
            self.assertAlmostEqual(float(mi['pr'] or 0.0), float(mi2['pr'] or 0.0), places=4)
            self.assertAlmostEqual(float(wl), float(wl2), places=5)
            self.assertAlmostEqual(float(ml), float(ml2), places=5)
            activated += int(float(wl) + float(ml) > 0.0)
            ((wl + ml) / 2).backward()
            ((wl2 + ml2) / 2).backward()
            self.assertTrue(torch.allclose(old_x.grad, new_x.grad, atol=2e-4, rtol=2e-4),
                            msg=f"step={step} max_grad_diff="
                                f"{(old_x.grad-new_x.grad).abs().max().item()}")
        self.assertFalse(new_model._co_train_sufficient_history[0][1].requires_grad)
        self.assertFalse(new_model._co_train_sufficient_history[0][2].requires_grad)
        self.assertLessEqual(len(new_model._co_train_sufficient_history), 2)
        self.assertGreater(activated, 0, "等价测试必须至少有一个非零 hinge/梯度")

    def test_sufficient_variable_length_matches_image_weighted_reference(self):
        from types import SimpleNamespace
        from training.losses import co_train_guard_terms, _co_train_image_stats
        cfg = self._cfg(encoder_co_train_guard='on', co_train_pr_backend='sufficient',
                        co_train_window_pr_samples=4, co_train_mean_pr_samples=4,
                        co_train_window_pr_r=2, co_train_mean_pr_r=2)
        model = SimpleNamespace(training=True)
        tokens = torch.randn(3, 7, 4)
        valid = torch.tensor([[1, 1, 1, 0, 0, 0, 0],
                              [1, 1, 1, 1, 1, 0, 0],
                              [1, 1, 0, 0, 0, 0, 0]], dtype=torch.bool)
        counts, means, scatter = _co_train_image_stats(tokens, valid)
        # 独立参考：图像等权 within + 图像均值间 Gram/G；n 仍为 token 总数。
        within = (scatter / counts.float().view(-1, 1, 1)).sum(0) / 3.0
        centered = means - means.mean(0, keepdim=True)
        between = centered.t() @ centered / 3.0
        n_total = int(counts.sum())
        from model.cumulative_memory import minimum_pr_spectral_from_moments
        ref_win, ref_wi = minimum_pr_spectral_from_moments(
            torch.tensor(float(n_total)), n_total * (within + between), r_cap=2)
        ref_mean, ref_mi = minimum_pr_spectral_from_moments(
            torch.tensor(3.0), centered.t() @ centered, r_cap=2)
        wl, wi, ml, mi, _ = co_train_guard_terms(model, tokens, valid, cfg, tokens.device)
        self.assertAlmostEqual(float(wl), float(ref_win), places=5)
        self.assertAlmostEqual(float(ml), float(ref_mean), places=5)
        self.assertAlmostEqual(float(wi['pr'] or 0), float(ref_wi['pr'] or 0), places=4)
        self.assertAlmostEqual(float(mi['pr'] or 0), float(ref_mi['pr'] or 0), places=4)
        self.assertEqual(wi['n'], n_total)

    def test_ema_warmup_effective_rows_and_beta_one_current_block(self):
        from types import SimpleNamespace
        from training.losses import co_train_guard_terms
        cfg = self._cfg(encoder_co_train_guard='on', co_train_pr_backend='ema',
                        co_train_pr_ema_beta=0.5, co_train_window_pr_samples=3,
                        co_train_mean_pr_samples=3,
                        co_train_window_pr_r=2, co_train_mean_pr_r=2)
        model = SimpleNamespace(training=True)
        tokens = torch.randn(2, 5, 4, requires_grad=True)
        valid = torch.ones(2, 5, dtype=torch.bool)
        wl, wi, ml, mi, _ = co_train_guard_terms(model, tokens, valid, cfg, tokens.device)
        self.assertEqual(wi['ema_updates'], 1)
        self.assertAlmostEqual(wi['n_eff'], 10.0, places=4)
        self.assertAlmostEqual(mi['n_eff'], 2.0, places=4)
        self.assertEqual(wi['r'], 2)  # token 行数不是图像数，首步 within 仍可施力。
        self.assertEqual(mi['r'], 1)  # n_eff=2 -> n_eff-1=1；r<2 时精确旁路。
        self.assertFalse(mi['valid'])
        self.assertEqual(float(ml), 0.0)
        (wl + ml).backward()
        self.assertIsNotNone(tokens.grad)
        self.assertFalse(model._co_train_ema_state['mean']['m'].requires_grad)
        # β=1：有限时间权重和=1，n_eff 必须等于当前块行数。
        cfg1 = SimpleNamespace(**{**vars(cfg), 'co_train_pr_ema_beta': 1.0})
        model1 = SimpleNamespace(training=True)
        x1 = torch.randn(4, 5, 4, requires_grad=True)
        v1 = torch.ones(4, 5, dtype=torch.bool)
        _, wi1, _, mi1, _ = co_train_guard_terms(model1, x1, v1, cfg1, x1.device)
        self.assertAlmostEqual(wi1['n_eff'], 20.0, places=4)
        self.assertAlmostEqual(mi1['n_eff'], 4.0, places=4)
        self.assertLessEqual(wi1['r'], int(wi1['n_eff']) - 1)
        self.assertLessEqual(mi1['r'], int(mi1['n_eff']) - 1)

    def test_new_backends_nonfinite_bypass_and_old_cfg_migration(self):
        from types import SimpleNamespace
        from training.losses import co_train_guard_terms
        for backend in ("sufficient", "ema"):
            cfg = self._cfg(encoder_co_train_guard='on', co_train_pr_backend=backend)
            model = SimpleNamespace(training=True)
            x = torch.full((1, 5, 4), float('nan'), requires_grad=True)
            valid = torch.ones(1, 5, dtype=torch.bool)
            wl, wi, ml, mi, _ = co_train_guard_terms(model, x, valid, cfg, x.device)
            self.assertTrue(torch.isfinite(wl) and torch.isfinite(ml))
            self.assertTrue(wl.requires_grad and ml.requires_grad)
            self.assertEqual(wi.get('reason'), 'INVALID_NONFINITE')
            if backend == 'ema':
                self.assertNotIn('window', getattr(model, '_co_train_ema_state', {}))
        cfg = build_config('tiny', dim=8, hidden_dim=8, heads=2, image_size=16,
                           patch_size=8, text_max_len=8, flow_enabled=False,
                           score_enabled=False, psi_enabled=False,
                           adaptive_frame_k=8)
        raw = dataclasses.asdict(cfg)
        raw.pop('co_train_pr_backend', None)
        raw.pop('co_train_pr_ema_beta', None)
        restored = config_from_checkpoint(raw)
        self.assertEqual(restored.co_train_pr_backend, 'fifo')
        self.assertEqual(restored.co_train_pr_ema_beta, 0.0)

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

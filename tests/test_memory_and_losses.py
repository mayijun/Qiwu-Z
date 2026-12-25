import copy; import tempfile; import unittest; from unittest import mock; import torch; import torch.nn.functional as F; from model.config import build_config
from model.encoder import SSMBlock, SelectiveSSMBlock, TextEncoder, center_ssm_norm_input, content_position_ids; from model.decoder import TextDecoder
from model.jepa import MultimodalJEPA; from training import losses as losses_mod; from training.losses import text_reconstruction_loss
from model.cumulative_memory import CumulativeMemoryBank, aggregate, moment_matmul, chan_merge, chan_merge_higher, higher_order_from_moments, higher_order_target, minimum_pr_spectral_from_moments, correlation_spectral_from_moments, rank_adaptive_spectral_from_moments, spectral_from_moments, trace_normalized_spectral_from_moments, IncompleteHigherMomentsError, MEMORY_FORMAT_VERSION
from training.losses import cosine_loss, cross_prediction_observations, frozen_token_anchor_loss, centered_anchor_normalized_loss, covariance_rank_diagnostics, covariance_rank_evidence, token_ipr_evidence, valid_token_rows, token_within_between, position_centered_diagnostics, gram_anchor_loss; from training.optin.losses import centered_prediction_loss, centered_cosine_anchor_loss, whitened_anchor_projection_loss, sequence_energy_gated_pr_loss, anchor_spectral_interpolation_loss, weak_direction_floor_loss, pooled_mean_pr_term, paired_hsic_loss, paired_contrastive_loss
from evaluation.health import check_health, collect_health_stats, assert_health, DEFAULT_REQUIRED_KEYS; from evaluation.evidence import Evidence
class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.cfg = build_config('tiny', mbar_ema_fast_alpha=0.1, mbar_ema_slow_alpha=0.01)
    def test_spectral_eps_config_default_legacy_checkpoint_and_validation(self):
        from model.config import config_from_checkpoint; self.assertEqual(build_config('tiny').spectral_eps, 1e-06)
        legacy = config_from_checkpoint({'dim': 16, 'spectral_reg': 'logsq'}); self.assertEqual(legacy.spectral_eps, 1e-06)
        for bad in (0.0, -1.0, float('nan'), float('inf')):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    build_config('tiny', spectral_eps=bad)
        with self.assertRaises(ValueError):
            build_config('tiny', spectral_reg='not-a-kind')
    def test_forward_losses_passes_configured_spectral_eps(self):
        cfg = build_config('tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8, text_max_len=6, flow_heads=2, flow_depth=1, psi_enabled=False, flow_enabled=False, score_enabled=False, pac_enabled=False, curriculum_enabled=False, spectral_reg='logsq', spectral_eps=0.0001, token_spectral_weight=0.3, escape_loss_weight=0.0, higher_order_weight=0.0, gram_anchor_weight=0.0)
        model = MultimodalJEPA(cfg, 11); model.train(); calls = []; original = losses_mod.spectral_from_moments
        def recording(*args, **kwargs):
            if kwargs.get('kind') == 'logsq' or (len(args) >= 3 and args[2] == 'logsq'):
                calls.append(kwargs.get('eps', original.__defaults__[-1]))
            return original(*args, **kwargs)
        img = torch.randn(1, 3, 16, 16); txt = torch.tensor([[1, 4, 5, 2, 0, 0]])
        with mock.patch.object(losses_mod, 'spectral_from_moments', side_effect=recording):
            total, _parts, _stats = model(img, txt, pad_id=0, mask_id=10, step=1, total_steps=10, diagnostics=False)
        self.assertTrue(torch.isfinite(total)); self.assertEqual(calls, [0.0001, 0.0001])
    def test_empty_aggregate_and_observe_are_zero_without_nan_or_fake_sample(self):
        bank = CumulativeMemoryBank(self.cfg); empty = torch.empty(0, 3, requires_grad=True); moments = aggregate(empty)
        self.assertEqual(float(moments[0]), 0.0)
        for value in moments[1:]:
            self.assertTrue(torch.isfinite(value).all()); self.assertEqual(value.abs().sum().item(), 0.0)
        result = bank.observe('image', 'token', empty, return_higher_valid=True); self.assertEqual(float(result[0]), 0.0)
        self.assertEqual(float(result[5]), 1.0); ent = bank._entries['image', 'token']; self.assertEqual(float(ent['window_n']), 0.0); bank.commit_step_ema()
        self.assertEqual(float(ent['ema_fast_n']), 0.0); result[2].sum().backward(); self.assertIsNotNone(empty.grad)
        self.assertTrue(torch.isfinite(empty.grad).all())
    def test_empty_current_step_decays_existing_ema_without_fake_samples(self):
        bank = CumulativeMemoryBank(self.cfg); x = torch.tensor([[1.0, 0.0], [-1.0, 0.0]]); bank.observe('text', 'token', x); bank.commit_step_ema()
        ent = bank._entries['text', 'token']; old_mu = ent['ema_fast_mu'].clone(); old_C = ent['ema_fast_C'].clone(); bank.reset_window()
        empty = torch.empty(0, 2); n, mu, C = bank.observe('text', 'token', empty)[:3]; self.assertEqual(float(n), 0.0); bank.commit_step_ema()
        self.assertAlmostEqual(float(ent['window_n']), 0.0); self.assertAlmostEqual(float(ent['ema_fast_n']), 2.0 * 0.9, places=5)
        self.assertAlmostEqual(float(ent['ema_slow_n']), 2.0 * 0.99, places=5); torch.testing.assert_close(ent['ema_fast_mu'], old_mu)
        torch.testing.assert_close(ent['ema_fast_C'], old_C * 0.9)
    def test_ema_alpha_one_is_instant_and_saved_ema_resume_matches(self):
        cfg = build_config('tiny', mbar_ema_alpha=1.0, mbar_ema_fast_alpha=1.0, mbar_ema_slow_alpha=1.0); bank = CumulativeMemoryBank(cfg)
        first = torch.tensor([[1.0, 0.0], [-1.0, 0.0]]); second = torch.tensor([[3.0, 2.0], [1.0, 0.0]]); bank.observe('text', 'token', first)
        bank.commit_step_ema(); bank.reset_window(); bank.observe('text', 'token', second); bank.commit_step_ema(); ent = bank.state_dict()
        for scale in ('ema_fast', 'ema_slow'):
            self.assertAlmostEqual(float(ent[f'text::token::{scale}_n']), 2.0); torch.testing.assert_close(ent[f'text::token::{scale}_mu'], second.mean(0))
            centered = second - second.mean(0); torch.testing.assert_close(ent[f'text::token::{scale}_C'], centered.t() @ centered)
        restored = CumulativeMemoryBank(cfg); restored.load_state_dict(bank.state_dict())
        for scale in ('ema_fast', 'ema_slow'):
            for field in ('n', 'mu', 'C', 'W', 'G'):
                key = f'text::token::{scale}_{field}'; torch.testing.assert_close(restored.state_dict()[key], ent[key])
    def test_synthetic_drift_ema_lag_forgetting_and_psd(self):
        bank = CumulativeMemoryBank(self.cfg); d = 2; stable = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]], [[0.0, 1.0], [0.0, -1.0]]])
        shifted = stable * 0.25 + torch.tensor([8.0, -3.0])
        for _ in range(30):
            decomp = token_within_between(stable); bank.observe('image', 'token', stable.reshape(-1, d), within=(decomp['Cw'], decomp['g']))
            bank.commit_step_ema(); bank.reset_window()
        fast_before = bank.query_sequence_decomposition('image', 'token', 'ema_fast')
        slow_before = bank.query_sequence_decomposition('image', 'token', 'ema_slow'); fast_errors, slow_errors = ([], [])
        for _ in range(12):
            decomp = token_within_between(shifted); bank.observe('image', 'token', shifted.reshape(-1, d), within=(decomp['Cw'], decomp['g']))
            bank.commit_step_ema(); bank.reset_window(); fast = bank.query_sequence_decomposition('image', 'token', 'ema_fast')
            slow = bank.query_sequence_decomposition('image', 'token', 'ema_slow'); fast_errors.append(float((fast['mu'] - shifted.mean(0)).norm()))
            slow_errors.append(float((slow['mu'] - shifted.mean(0)).norm()))
            for item in (fast, slow):
                self.assertTrue(torch.isfinite(item['C']).all()); eigenvalues = torch.linalg.eigvalsh(0.5 * (item['C'] + item['C'].t()))
                self.assertGreaterEqual(float(eigenvalues.min()), -1e-05)
                self.assertAlmostEqual(float((item['W'] + item['B'] - item['C']).abs().max()), 0.0, places=5)
        self.assertLess(fast_errors[-1], slow_errors[-1]); self.assertLess(fast_errors[-1], fast_errors[0])
        self.assertGreater(slow_errors[-1], fast_errors[-1]); self.assertGreater(float(slow_before['n']), 0.0)
        before = {k: v.clone() for k, v in bank.state_dict().items() if 'ema_' in k}; bank.commit_step_ema(); after = bank.state_dict()
        for key, value in before.items():
            torch.testing.assert_close(after[key], value)
        old_fast = bank.query_sequence_decomposition('image', 'token', 'ema_fast'); old_n = float(old_fast['n']); old_mu = old_fast['mu'].clone()
        old_C = old_fast['C'].clone(); bank.observe('image', 'token', torch.empty(0, d), within=(torch.zeros(d, d), 0)); bank.commit_step_ema()
        forgotten = bank.query_sequence_decomposition('image', 'token', 'ema_fast'); self.assertAlmostEqual(float(forgotten['n']), 0.9 * old_n, places=4)
        torch.testing.assert_close(forgotten['mu'], old_mu); torch.testing.assert_close(forgotten['C'], 0.9 * old_C)
    def test_chan_merge_includes_between_group_covariance(self):
        a = aggregate(torch.tensor([[-1.0], [-1.0]])); b = aggregate(torch.tensor([[1.0], [1.0]])); merged = chan_merge_higher(*a, *b)
        n, mu, C, M3, M4 = merged; self.assertEqual(n.item(), 4.0); self.assertEqual(mu.item(), 0.0); self.assertAlmostEqual(C.item(), 4.0, places=5)
        self.assertAlmostEqual(M4.item(), 4.0, places=5)
    def test_random_merge_matches_direct_concatenation(self):
        torch.manual_seed(7); x = torch.randn(5, 4); y = torch.randn(7, 4); merged = chan_merge_higher(*aggregate(x), *aggregate(y))
        direct = aggregate(torch.cat([x, y], dim=0))
        for got, expected in zip(merged, direct):
            torch.testing.assert_close(got, expected, atol=0.0001, rtol=0.0001)
    def test_bf16_aggregate_is_fp32_and_differentiable(self):
        x = torch.tensor([[100.0, 1.0], [101.0, 2.0]], dtype=torch.bfloat16, requires_grad=True); moments = aggregate(x)
        self.assertTrue(all((t.dtype == torch.float32 for t in moments))); moments[2].sum().backward(); self.assertIsNotNone(x.grad)
        self.assertEqual(x.grad.dtype, torch.bfloat16)
    def test_moment_matmul_keeps_fp32_inputs_and_gradient(self):
        a = torch.randn(5, 4, dtype=torch.bfloat16, requires_grad=True); b = torch.randn(4, 3, dtype=torch.bfloat16, requires_grad=True)
        out = moment_matmul(a, b); self.assertEqual(out.dtype, torch.float32); expected = a.float() @ b.float(); torch.testing.assert_close(out, expected)
        out.sum().backward(); self.assertEqual(a.grad.dtype, torch.bfloat16); self.assertEqual(b.grad.dtype, torch.bfloat16)
    def test_chan_merge_cross_term_matches_fp64_on_large_mean_shift(self):
        torch.manual_seed(119); a = torch.randn(32, 8); b = torch.randn(24, 8) + torch.tensor([12.0, -7.0, 3.0, 0.5, 9.0, -4.0, 2.0, 1.0]); left = aggregate(a)
        right = aggregate(b); merged = chan_merge(*left[:3], *right[:3]); direct = aggregate(torch.cat([a, b], 0))
        self.assertEqual(merged[2].dtype, torch.float32); torch.testing.assert_close(merged[0], direct[0])
        torch.testing.assert_close(merged[1], direct[1], atol=2e-05, rtol=2e-05); torch.testing.assert_close(merged[2], direct[2], atol=0.002, rtol=2e-05)
        n64, mu64, C64 = chan_merge(*[t.double() for t in left[:3]], *[t.double() for t in right[:3]]); self.assertEqual(n64.dtype, torch.float64)
        self.assertEqual(mu64.dtype, torch.float64); self.assertEqual(C64.dtype, torch.float64)
    def test_within_between_fp32_under_bf16_input(self):
        torch.manual_seed(119); z = torch.randn(2, 12, 16, dtype=torch.bfloat16) * 3.0 + 5.0; valid = torch.ones(2, 12, dtype=torch.bool)
        out = token_within_between(z, valid); self.assertEqual(out['Cw'].dtype, torch.float32); self.assertEqual(out['Cb'].dtype, torch.float32)
        total = aggregate(z.reshape(-1, 16))[2]; torch.testing.assert_close(out['Cw'] + out['Cb'], total, atol=0.05, rtol=0.0001)
    def test_moments_keep_fp32_inside_cpu_autocast(self):
        torch.manual_seed(121); a = torch.randn(24, 8) * 4.0 + 9.0; b = torch.randn(16, 8) * 3.0 - 7.0
        with torch.autocast('cpu', dtype=torch.bfloat16):
            left, right = (aggregate(a), aggregate(b)); merged = chan_merge(*left[:3], *right[:3])
        self.assertEqual(left[2].dtype, torch.float32); self.assertEqual(merged[2].dtype, torch.float32); direct = aggregate(torch.cat([a, b]))[2]
        self.assertLess(float((merged[2] - direct).abs().max()), 0.002)
    def test_legacy_ema_state_is_rejected_without_higher_evidence(self):
        bank = CumulativeMemoryBank(self.cfg)
        old = {'image::align::ema_n': torch.tensor(2.0), 'image::align::ema_mu': torch.zeros(3), 'image::align::ema_C': torch.eye(3)}
        with self.assertRaisesRegex(IncompleteHigherMomentsError, 'format_version|缺少'):
            bank.load_state_dict(old)
    def test_new_format_and_complete_calibration_roundtrip(self):
        bank = CumulativeMemoryBank(self.cfg); a = aggregate(torch.tensor([[-1.0, 0.0], [1.0, 0.0]])); bank.set_calibration('image', 'token', *a)
        ent = bank._entries['image', 'token']; self.assertTrue(ent['calib_higher_valid'].item()); sd = bank.state_dict()
        restored = CumulativeMemoryBank(self.cfg); restored.load_state_dict(sd); rent = restored._entries['image', 'token']
        self.assertEqual(int(rent['format_version'].item()), MEMORY_FORMAT_VERSION); self.assertTrue(rent['calib_higher_valid'].item())
        for field in ('n', 'mu', 'C', 'M3', 'M4'):
            torch.testing.assert_close(rent[f'calib_{field}'], ent[f'calib_{field}'])
        with self.assertRaisesRegex(IncompleteHigherMomentsError, '缺少 M3, M4'):
            bank.set_calibration('text', 'token', a[0], a[1], a[2])
    def test_resume_checkpoint_without_memory_bank_is_rejected(self):
        import inspect; import training.train as train_mod; source = inspect.getsource(train_mod.main)
        self.assertIn('memory_state = resume_blob.get("memory_bank")', source); self.assertIn('if not memory_state:', source)
        self.assertIn('resume checkpoint 缺少/为空 memory_bank', source)
    def test_disabled_empty_bank_roundtrips_as_legal_state(self):
        cfg = build_config('tiny', mbar_enabled=False); bank = CumulativeMemoryBank(cfg); sd = bank.state_dict()
        self.assertFalse(bool(sd['__bank__::enabled'])); restored = CumulativeMemoryBank(self.cfg); restored.load_state_dict(sd)
        self.assertFalse(restored.enabled)
    def test_minimum_pr_hinge_scale_invariant_zero_set_and_bypass(self):
        n = torch.tensor(8.0); C = torch.diag(torch.tensor([4.0, 1.0, 0.0])); loss, info = minimum_pr_spectral_from_moments(n, C, r_cap=2)
        expected = torch.tensor((0.68 - 0.5) ** 2); self.assertAlmostEqual(loss.item(), expected.item(), places=6); self.assertTrue(info['valid'])
        scaled, _ = minimum_pr_spectral_from_moments(n, 3.0 * C, r_cap=2); self.assertAlmostEqual(scaled.item(), loss.item(), places=6)
        good, good_info = minimum_pr_spectral_from_moments(n, torch.diag(torch.tensor([2.0, 2.0, 0.0])), r_cap=2); self.assertEqual(good.item(), 0.0)
        self.assertGreaterEqual(good_info['pr'], 1.99); zero, zero_info = minimum_pr_spectral_from_moments(n, torch.zeros(3, 3))
        self.assertEqual(zero.item(), 0.0); self.assertFalse(zero_info['valid'])
        small, small_info = minimum_pr_spectral_from_moments(torch.tensor(2.0), torch.eye(3), r_cap=2); self.assertEqual(small.item(), 0.0)
        self.assertFalse(small_info['valid'])
    def test_higher_order_bypasses_untestable_small_samples(self):
        for n_value in (0.0, 1.0):
            M4 = torch.zeros(3, requires_grad=True); n = torch.tensor(n_value); loss = higher_order_from_moments(n, M4); self.assertEqual(loss.item(), 0.0)
            loss.backward(); self.assertIsNotNone(M4.grad); self.assertTrue(torch.equal(M4.grad, torch.zeros_like(M4)))
    def test_higher_order_formula_unchanged_for_n_at_least_two(self):
        M4 = torch.tensor([4.0, 8.0, 12.0], requires_grad=True); n = torch.tensor(4.0); loss = higher_order_from_moments(n, M4)
        expected = ((M4 / 4.0 - 3.0) ** 2).mean(); torch.testing.assert_close(loss, expected)
    def test_sequence_window_supports_B1_g4_and_empty_microbatch(self):
        bank = CumulativeMemoryBank(self.cfg)
        for value in (-2.0, -0.5, 0.5, 2.0):
            tokens = torch.tensor([[[value, 0.0], [value + 1.0, 1.0]]]); decomp = token_within_between(tokens)
            bank.observe('text', 'token', tokens[0], within=(decomp['Cw'], decomp['g']))
        empty = torch.empty(0, 2); bank.observe('text', 'token', empty, within=(torch.zeros(2, 2), 0))
        got = bank.query_sequence_decomposition('text', 'token', 'window'); self.assertEqual(float(got['g']), 4.0); self.assertEqual(float(got['n']), 8.0)
        self.assertGreater(float(got['B'].abs().sum()), 0.0)
    def test_sequence_ema_uses_step_level_alpha_and_fractional_G(self):
        bank = CumulativeMemoryBank(self.cfg); ds = []
        for value in (-1.0, 3.0):
            tokens = torch.tensor([[[value, 0.0], [value + 1.0, 1.0]]]); decomp = token_within_between(tokens); ds.append(decomp)
            bank.observe('image', 'token', tokens[0], within=(decomp['Cw'], decomp['g'])); bank.commit_step_ema(); bank.reset_window()
        slow = bank.query_sequence_decomposition('image', 'token', 'ema_slow'); fast = bank.query_sequence_decomposition('image', 'token', 'ema_fast')
        torch.testing.assert_close(slow['W'], 0.99 * ds[0]['Cw'] + 0.01 * ds[1]['Cw'])
        torch.testing.assert_close(fast['W'], 0.9 * ds[0]['Cw'] + 0.1 * ds[1]['Cw']); self.assertAlmostEqual(float(slow['g']), 1.0)
        self.assertAlmostEqual(float(fast['g']), 1.0); self.assertTrue(torch.allclose(slow['B'], slow['C'] - slow['W']))
    def test_window_reset_clears_stale_W_G_and_preserves_ema(self):
        bank = CumulativeMemoryBank(self.cfg); tokens = torch.tensor([[[-2.0, 0.0], [2.0, 0.0]]]); decomp = token_within_between(tokens)
        bank.observe('image', 'token', tokens[0], within=(decomp['Cw'], decomp['g'])); bank.commit_step_ema()
        old_ema = bank.query_sequence_decomposition('image', 'token', 'ema_slow'); bank.reset_window('image', 'token')
        self.assertIsNone(bank.query_sequence_decomposition('image', 'token', 'window'))
        new_tokens = torch.tensor([[[1.0, 1.0], [3.0, 1.0]], [[-1.0, 0.0], [1.0, 0.0]]]); new_decomp = token_within_between(new_tokens)
        bank.observe('image', 'token', new_tokens.reshape(-1, 2), within=(new_decomp['Cw'], new_decomp['g']))
        window = bank.query_sequence_decomposition('image', 'token', 'window'); self.assertEqual(float(window['g']), 2.0)
        torch.testing.assert_close(window['W'], new_decomp['Cw']); torch.testing.assert_close(window['B'], new_decomp['Cb'])
        ema = bank.query_sequence_decomposition('image', 'token', 'ema_slow'); torch.testing.assert_close(ema['W'], old_ema['W'])
    def test_calibration_accepts_explicit_W_G_and_unknown_default(self):
        bank = CumulativeMemoryBank(self.cfg); tokens = torch.tensor([[[-1.0, 0.0], [1.0, 0.0]], [[0.0, -2.0], [0.0, 2.0]]])
        decomp = token_within_between(tokens); moments = aggregate(tokens.reshape(-1, 2))
        bank.set_calibration('image', 'token', *moments, within=(decomp['Cw'], decomp['g'])); got = bank.query_sequence_decomposition('image', 'token', 'calib')
        self.assertTrue(got['within_valid']); torch.testing.assert_close(got['W'], decomp['Cw']); torch.testing.assert_close(got['B'], decomp['Cb'])
        bank.set_calibration('text', 'token', *moments); unknown = bank.query_sequence_decomposition('text', 'token', 'calib')
        self.assertFalse(unknown['within_valid']); self.assertIsNone(unknown['W']); self.assertIsNone(unknown['B'])

class AutocastSecondOrderLossTests(unittest.TestCase):
    def test_gram_anchor_fp32_and_gradient_inside_autocast(self):
        torch.manual_seed(121); z = torch.randn(1, 12, 8) * 3.0 + 4.0; anchor = torch.randn(1, 12, 8); valid = torch.ones(1, 12, dtype=torch.bool)
        z_auto = z.clone().requires_grad_(True); z_ref = z.clone().requires_grad_(True)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            loss = gram_anchor_loss(z_auto, anchor, valid=valid)
        ref = gram_anchor_loss(z_ref, anchor, valid=valid); self.assertEqual(loss.dtype, torch.float32)
        torch.testing.assert_close(loss, ref, atol=1e-06, rtol=1e-06); loss.backward(); ref.backward(); self.assertIsNotNone(z_auto.grad)
        torch.testing.assert_close(z_auto.grad, z_ref.grad, atol=1e-06, rtol=1e-05)
    def test_position_chan_cross_term_fp32_inside_autocast(self):
        torch.manual_seed(121); first = torch.randn(1, 4, 8) * 5.0 + 8.0; second = torch.randn(1, 4, 8) * 3.0 - 6.0; valid = torch.ones(1, 4, dtype=torch.bool)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            pos1 = position_centered_diagnostics(first, valid, None); pos2 = position_centered_diagnostics(second, valid, pos1['state'])
        ref1 = position_centered_diagnostics(first, valid, None); ref2 = position_centered_diagnostics(second, valid, ref1['state'])
        self.assertEqual(pos2['W'].dtype, torch.float32); torch.testing.assert_close(pos2['W'], ref2['W'], atol=0.001, rtol=1e-05)
        self.assertTrue(torch.isfinite(pos2['total_trace']))
    def test_pooled_mean_pr_gram_fp32_inside_autocast(self):
        torch.manual_seed(121); history = [torch.randn(2, 8) * 4.0 + 3.0]; current = torch.randn(2, 8, requires_grad=True)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            loss, info = pooled_mean_pr_term(history, current)
        self.assertEqual(loss.dtype, torch.float32); self.assertTrue(torch.isfinite(loss)); loss.backward(); self.assertIsNotNone(current.grad)
        self.assertTrue(torch.isfinite(current.grad).all())


class ContentPositionAndPaddingTests(unittest.TestCase):
    def test_content_position_ids_right_left_and_mask_token(self):
        right = torch.tensor([[4, 7, 9, 0, 0], [0, 0, 4, 7, 9]]); q = content_position_ids(right != 0)
        self.assertEqual(q.tolist(), [[0, 1, 2, 0, 0], [0, 0, 0, 1, 2]]); masked = torch.tensor([[4, 8, 9, 0]])
        self.assertEqual(content_position_ids(masked != 0).tolist(), [[0, 1, 2, 0]])
    def test_left_right_padding_encoder_z_match_for_all_backbones(self):
        torch.manual_seed(7); right = torch.tensor([[1, 2, 3, 0, 0, 0]]); left = torch.tensor([[0, 0, 0, 1, 2, 3]])
        for backbone in ('transformer', 'mamba', 'hybrid'):
            with self.subTest(backbone=backbone):
                enc = TextEncoder(11, 8, 16, 4, depth=1, hidden_dim=16, backbone=backbone, attn_layers=1, frontend_depth=1, core_depth=1).eval()
                with torch.no_grad():
                    zr, vr = enc(right, pad_id=0); zl, vl = enc(left, pad_id=0)
                torch.testing.assert_close(zr[0, :3], zl[0, 3:], atol=0, rtol=0); self.assertTrue(vr.sum() == vl.sum() == 3)
    def test_all_pad_encoder_is_finite_and_valid_false(self):
        enc = TextEncoder(11, 6, 16, 4, depth=1, hidden_dim=16, backbone='transformer', attn_layers=1, frontend_depth=1, core_depth=1)
        ids = torch.zeros(2, 6, dtype=torch.long); z, valid = enc(ids, pad_id=0); self.assertTrue(torch.isfinite(z).all()); self.assertFalse(valid.any())
    def test_validated_shape_and_position_bounds(self):
        enc = TextEncoder(11, 3, 8, 2, depth=1, hidden_dim=8)
        with self.assertRaises(ValueError):
            enc(torch.tensor([[1, 2, 0]]), valid=torch.ones(1, 2, dtype=torch.bool))
        with self.assertRaises(IndexError):
            enc(torch.tensor([[1, 2, 3]]), position_ids=torch.tensor([[0, 1, 3]]))
    def test_cross_modal_reader_supports_unequal_lengths_and_empty_source(self):
        from model.representation import CrossModalReader; reader = CrossModalReader(16, 4); q = torch.randn(2, 3, 16); source = torch.randn(2, 7, 16)
        source_valid = torch.tensor([[1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]], dtype=torch.bool); out = reader(q, source, source_valid=source_valid)
        self.assertEqual(tuple(out.shape), (2, 3, 16)); self.assertTrue(torch.isfinite(out).all()); self.assertEqual(torch.count_nonzero(out[1]).item(), 0)
        source2 = source.clone(); source2[0, 3:] += 100.0; out2 = reader(q, source2, source_valid=source_valid)
        torch.testing.assert_close(out[0], out2[0], atol=1e-06, rtol=1e-06)
    def test_full_b1_forward_backward_with_image4_and_text7_tokens(self):
        torch.manual_seed(148)
        cfg = build_config('tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8, text_max_len=7, flow_heads=2, flow_depth=1, psi_enabled=False, flow_enabled=False, score_enabled=False, pac_enabled=False, curriculum_enabled=False, token_spectral_weight=0.0, escape_loss_weight=0.0, higher_order_weight=0.0, gram_anchor_weight=0.0)
        model = MultimodalJEPA(cfg, 11); model.train(); seen = {'img_from_txt': [], 'txt_from_img': []}
        def capture(name):
            def hook(_module, args, _output):
                seen[name].append((args[0].size(1), args[1].size(1)))
            return hook
        handles = [model.img_from_txt.register_forward_hook(capture('img_from_txt')), model.txt_from_img.register_forward_hook(capture('txt_from_img'))]
        img = torch.randn(1, 3, 16, 16); txt = torch.tensor([[1, 4, 5, 6, 2, 0, 0]])
        total, _parts, _stats = model(img, txt, pad_id=0, mask_id=10, step=1, total_steps=10, diagnostics=False)
        for handle in handles:
            handle.remove()
        self.assertIn((4, 7), seen['img_from_txt']); self.assertIn((7, 4), seen['txt_from_img']); self.assertTrue(torch.isfinite(total)); total.backward()
        for name in ('img_from_txt', 'txt_from_img', 'text_decoder'):
            module = getattr(model, name); grads = [p.grad for p in module.parameters() if p.grad is not None]; self.assertTrue(grads, f'{name} 未收到梯度')
            self.assertTrue(all((torch.isfinite(g).all() for g in grads)))
    def test_text_decoder_left_right_padding_and_all_pad_finite(self):
        dec = TextDecoder(11, 6, 16, 4, depth=1, backbone='transformer', attn_layers=1); z = torch.randn(1, 6, 16); valid_r = torch.tensor([[1, 1, 1, 0, 0, 0]])
        valid_l = torch.tensor([[0, 0, 0, 1, 1, 1]]); out_r = dec(z, valid=valid_r); out_l = dec(z, valid=valid_l)
        self.assertTrue(torch.isfinite(out_r).all() and torch.isfinite(out_l).all()); all_pad = dec(z, valid=torch.zeros_like(valid_r))
        self.assertTrue(torch.isfinite(all_pad).all())


class SparseTextLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0); self.decoder = TextDecoder(11, 4, 16, 4, depth=1); self.reference = copy.deepcopy(self.decoder)
        self.tokens = torch.randn(3, 4, 16, requires_grad=True); self.ids = torch.tensor([[2, 3, 0, 0], [4, 5, 6, 0], [7, 8, 9, 10]])
    def test_sparse_ce_matches_full_loss_and_gradients(self):
        full_logits = self.reference(self.tokens); full = F.cross_entropy(full_logits.reshape(-1, 11), self.ids.reshape(-1), ignore_index=0)
        sparse, logits, valid = text_reconstruction_loss(self.decoder, self.tokens, self.ids, 0); self.assertEqual(logits.shape[0], int((self.ids != 0).sum()))
        self.assertTrue(torch.equal(valid, self.ids != 0)); self.assertAlmostEqual(full.item(), sparse.item(), places=6)
        full_grads = torch.autograd.grad(full, [self.tokens, *self.reference.parameters()], retain_graph=True)
        sparse_grads = torch.autograd.grad(sparse, [self.tokens, *self.decoder.parameters()], retain_graph=True)
        for a, b in zip(full_grads, sparse_grads):
            if a is None or b is None:
                self.assertIsNone(a); self.assertIsNone(b)
            else:
                self.assertTrue(torch.allclose(a, b, atol=1e-06, rtol=1e-05))
    def test_all_pad_has_zero_loss_and_empty_logits(self):
        ids = torch.zeros_like(self.ids); loss, logits, valid = text_reconstruction_loss(self.decoder, self.tokens, ids, 0); self.assertEqual(loss.item(), 0.0)
        self.assertEqual(logits.shape, (0, 11)); self.assertFalse(valid.any()); loss.backward()
        self.assertTrue(all((p.grad is None or torch.isfinite(p.grad).all() for p in self.decoder.parameters())))


class CrossPredictionObservationTests(unittest.TestCase):
    def test_pooled_and_token_metrics_use_explicit_validity(self):
        pred = torch.tensor([[[3.0, 4.0], [1.0, 2.0]], [[9.0, 9.0], [9.0, 9.0]]], requires_grad=True)
        target = torch.tensor([[[1.0, 0.0], [1.0, 2.0]], [[0.0, 0.0], [0.0, 0.0]]]); source = torch.zeros_like(pred)
        pred_valid = torch.tensor([[True, True], [False, False]]); target_valid = torch.tensor([[True, True], [False, False]])
        source_valid = torch.tensor([[True, False], [False, False]])
        out = cross_prediction_observations(pred, target, source, pred_valid, target_valid, source_valid, 'x'); self.assertEqual(out['x_valid_sequences'], 1.0)
        self.assertAlmostEqual(out['x_pooled_mse'].item(), 2.5, places=6); self.assertEqual(out['x_valid_tokens'], 2.0)
        self.assertAlmostEqual(out['x_token_mse'].item(), 5.0, places=6); self.assertFalse(out['x_pooled_mse'].requires_grad); self.assertIsNone(pred.grad)
        empty = cross_prediction_observations(pred, target, source, torch.zeros_like(pred_valid), target_valid, source_valid, 'e')
        self.assertEqual(empty['e_valid_sequences'], 0.0); self.assertEqual(empty['e_valid_tokens'], 0.0); self.assertEqual(empty['e_pooled_mse'].item(), 0.0)


class SmallBatchDiagnosticsTests(unittest.TestCase):
    def test_rank_diagnostics_distinguish_isotropic_and_rank_one(self):
        n = torch.tensor(4.0); eye = torch.eye(4); top1, pr = covariance_rank_diagnostics(n, 4.0 * eye); self.assertAlmostEqual(top1.item(), 0.25, places=6)
        self.assertAlmostEqual(pr.item(), 1.0, places=6); rank_one = torch.outer(torch.tensor([1.0, 0.0, 0.0, 0.0]), torch.tensor([1.0, 0.0, 0.0, 0.0]))
        top1, pr = covariance_rank_diagnostics(n, 4.0 * rank_one); self.assertAlmostEqual(top1.item(), 1.0, places=6)
        self.assertAlmostEqual(pr.item(), 0.25, places=6)
    def test_within_rank_cap_uses_n_minus_g_not_global_n_minus_one(self):
        n = torch.tensor(6.0); C = torch.eye(4); default = covariance_rank_evidence(n, C); within = covariance_rank_evidence(n, C, rank_cap=3)
        self.assertEqual(default['r'], 4); self.assertEqual(within['r'], 3); self.assertEqual(default['rank99'], 4)
        self.assertAlmostEqual(default['pr_over_d'].value, within['pr_over_d'].value, places=6); self.assertEqual(default['rank99'], within['rank99'])
        fractional = covariance_rank_evidence(torch.tensor(0.5), C, rank_cap=4, exact_count=False); self.assertEqual(fractional['pr_over_d'].value, 1.0)
        self.assertIsNone(fractional['pr_over_d'].n); insufficient = covariance_rank_evidence(n, C, rank_cap=0); self.assertEqual(insufficient['r'], 0)
class RecordingWriter:
    def __init__(self):
        self.scalars = {}
    def add_scalar(self, tag, value, step):
        self.scalars[tag, int(step)] = float(value)


class TrainLoopDiagnosticsTests(unittest.TestCase):
    def test_logging_scalar_batch_conversion_preserves_order_and_values(self):
        from training.train import train
        cfg = build_config('tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8, flow_heads=2, flow_depth=1, psi_enabled=False, anchor_frozen=False, cross_mask=False, flow_enabled=False, score_enabled=False, token_spectral_weight=0.0, escape_loss_weight=0.0, higher_order_weight=0.0, gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False)
        model = MultimodalJEPA(cfg, 11); samples = iter([(torch.randn(1, 3, 16, 16), torch.tensor([[1, 4, 0, 0]])) for _ in range(4)])
        writer = RecordingWriter()
        train(model, lambda: next(samples), pad_id=0, mask_id=10, device=torch.device('cpu'), steps=1, lr=0.0001, optim='adamw', writer=writer, max_grad_norm=1.0, grad_accum=1, diag_every=1, schedule_steps=1)
        self.assertIn(('train/loss', 1), writer.scalars); self.assertIn(('train/grad_norm', 1), writer.scalars)
        self.assertIn(('train/loss_contrib_sum', 1), writer.scalars)
    def test_window_contributions_group_norms_and_text_stats(self):
        from training.train import train
        cfg = build_config('tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8, flow_heads=2, flow_depth=1, psi_enabled=False, anchor_frozen=False, cross_mask=False, flow_enabled=False, score_enabled=False, token_spectral_weight=0.0, escape_loss_weight=0.0, higher_order_weight=0.0, curriculum_enabled=True, pac_enabled=True)
        model = MultimodalJEPA(cfg, 11)
        samples = iter([(torch.randn(1, 3, 16, 16), torch.tensor([[1, 4, 0, 0]])), (torch.randn(1, 3, 16, 16), torch.tensor([[1, 4, 5, 2]]))])
        def batch_fn():
            return next(samples)
        batch_fn.last_sources = ('coco',); writer = RecordingWriter()
        train(model, batch_fn, pad_id=0, mask_id=10, device=torch.device('cpu'), steps=1, lr=0.0001, optim='adamw', writer=writer, max_grad_norm=1e-06, grad_accum=2, diag_every=1, schedule_steps=300)
        value = lambda tag: writer.scalars[tag, 1]; self.assertAlmostEqual(value('train/txt_nonpad_tokens'), 6.0)
        self.assertAlmostEqual(value('train/txt_nonpad_frac'), 6.0 / 8.0); self.assertAlmostEqual(value('train/txt_len_min'), 2.0)
        self.assertAlmostEqual(value('train/txt_len_max'), 4.0); self.assertAlmostEqual(value('data/source_frac/coco'), 1.0)
        self.assertEqual(value('train/grad_clipped'), 1.0); self.assertIn(('train/grad_norm_anchor', 1), writer.scalars)
        self.assertIn(('train/grad_norm_shared', 1), writer.scalars); self.assertIn(('train/mbar_seq_window_image_g', 1), writer.scalars)
        self.assertIn(('train/mbar_seq_window_text_g', 1), writer.scalars); self.assertAlmostEqual(value('train/mbar_seq_window_image_g'), 2.0)
        self.assertAlmostEqual(value('train/mbar_seq_window_text_g'), 2.0); self.assertAlmostEqual(value('train/mbar_final_window_image_n'), 8.0)
        self.assertAlmostEqual(value('train/mbar_final_window_image_g'), 2.0); self.assertAlmostEqual(value('train/mbar_final_window_image_nu'), 6.0)
        self.assertAlmostEqual(value('train/mbar_final_window_image_within_rank_cap'), 6.0)
        self.assertAlmostEqual(value('train/mbar_final_window_text_n'), 6.0); self.assertAlmostEqual(value('train/mbar_final_window_text_g'), 2.0)
        self.assertAlmostEqual(value('train/mbar_final_window_text_nu'), 4.0)
        self.assertAlmostEqual(value('train/mbar_final_window_text_within_rank_cap'), 4.0)
        self.assertIn(('train/mbar_final_window_text_total_rank99', 1), writer.scalars)
        self.assertIn(('train/mbar_final_window_text_within_rank99', 1), writer.scalars)
        self.assertIn(('train/mbar_final_window_text_between_rank99', 1), writer.scalars)
        self.assertIn(('train/mbar_final_window_text_std_mean', 1), writer.scalars); self.assertIn(('train/mbar_final_window_text_mu_l2', 1), writer.scalars)
        self.assertAlmostEqual(value('train/token_pos_img_n'), 8.0); self.assertAlmostEqual(value('train/token_pos_img_l2'), 4.0)
        self.assertAlmostEqual(value('train/token_pos_txt_n'), 6.0); self.assertAlmostEqual(value('train/token_pos_txt_l2'), 2.0)
        self.assertGreater(value('train/grad_norm'), 1.0); self.assertLess(abs(value('train/loss_recon_residual')), 2e-05)
        self.assertIn(('train/loss_contrib_recon', 1), writer.scalars); self.assertIn(('train/lr_anchor', 1), writer.scalars)
        self.assertIn(('train/lr_shared', 1), writer.scalars); self.assertGreater(value('train/p_anchor'), 0.9); self.assertEqual(value('train/stage'), 1.0)
        self.assertGreaterEqual(value('train/batch_fn_time_ms'), 0.0)
        self.assertLessEqual(value('train/batch_fn_time_ms'), value('train/step_time_ms') + 1000.0)
        with self.assertRaises(ValueError):
            train(model, batch_fn, pad_id=0, mask_id=10, device=torch.device('cpu'), steps=1, lr=0.0001, writer=None, schedule_steps=0)
    def test_pac_new_lr_scale_and_shared_schedule_are_independent(self):
        from training.train import apply_pac_schedule, build_param_groups
        cfg = build_config('tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1, psi_enabled=False, anchor_frozen=False, cross_mask=False, flow_enabled=False, score_enabled=False, token_spectral_weight=0.0, escape_loss_weight=0.0, higher_order_weight=0.0, curriculum_enabled=True, pac_enabled=True, pac_new_lr_scale=1.0)
        model = MultimodalJEPA(cfg, 11); groups = {g['name']: g for g in build_param_groups(model, 0.0001)}
        self.assertAlmostEqual(groups['anchor']['base_lr'], 0.0001); self.assertAlmostEqual(groups['new']['base_lr'], 0.0001)
        self.assertAlmostEqual(groups['new_decoder']['base_lr'], 0.0001); self.assertAlmostEqual(groups['shared']['base_lr'], 0.0001)
        class _Optimizer:
            param_groups = list(groups.values())
        apply_pac_schedule(_Optimizer(), 50, 100, cfg); self.assertAlmostEqual(groups['new']['lr'], 0.0001)
        self.assertAlmostEqual(groups['new_decoder']['lr'], 0.0001); self.assertAlmostEqual(groups['shared']['lr'], 1e-05)


class TargetGradientCutTests(unittest.TestCase):
    def setUp(self):
        self.cfg = build_config('tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=8, patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1, psi_enabled=False, anchor_frozen=False, cross_mask=False, flow_enabled=False, score_enabled=False, token_spectral_weight=0.0, escape_loss_weight=0.0, higher_order_weight=0.0, gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False, share_trunk=True)
        self.model = MultimodalJEPA(self.cfg, 32); self.model.eval()
    def test_target_parameters_are_disjoint_from_trainable_online_parameters(self):
        online_ids = {id(p) for p in self.model.parameters() if p.requires_grad}
        target_modules = [self.model.image_target, self.model.text_target, self.model.shared_target]
        target_ids = {id(p) for module in target_modules for p in module.parameters()}; self.assertFalse(online_ids & target_ids)
        self.assertIsNot(self.model.shared_target, self.model.shared_online)
        for module in target_modules:
            self.assertTrue(all((not p.requires_grad for p in module.parameters())))
    def test_target_output_has_no_graph_and_shared_core_leak_test_can_fail(self):
        img = torch.randn(1, 3, 8, 8); online_core = [p for p in self.model.shared_online.parameters() if p.requires_grad]
        with torch.no_grad():
            actual, _ = self.model.image_target(img)
        self.assertFalse(actual.requires_grad); self.assertIsNone(actual.grad_fn)
        with mock.patch.object(self.model.image_target, 'core', self.model.shared_online):
            with torch.enable_grad():
                leaked, _ = self.model.image_target(img); self.assertTrue(leaked.requires_grad); probe = torch.randn_like(leaked)
                grads = torch.autograd.grad((leaked.float() * probe.float()).sum(), online_core, allow_unused=True)
        self.assertTrue(any((g is not None and torch.count_nonzero(g) > 0 for g in grads)))
        with torch.enable_grad():
            restored, _ = self.model.image_target(img)
        self.assertFalse(restored.requires_grad); self.assertIsNone(restored.grad_fn)


class CrossModalLeakageTests(unittest.TestCase):
    def test_replaced_target_labels_do_not_change_cross_modal_logits(self):
        cfg = build_config('tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=8, patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1, psi_enabled=False, anchor_frozen=False, cross_mask=False, flow_enabled=False, score_enabled=False, token_spectral_weight=0.0, escape_loss_weight=0.0, higher_order_weight=0.0, gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False)
        model = MultimodalJEPA(cfg, 32); model.eval(); img = torch.randn(1, 3, 8, 8); ids = torch.tensor([[1, 2, 3, 4]])
        masked = torch.tensor([[1, 10, 3, 10]]); changed = ids.clone(); changed[0, 1] = 5; changed[0, 3] = 6; from training import losses as losses_mod
        call_count = {'n': 0}; real_text_loss = losses_mod.text_reconstruction_loss
        def capture(decoder, z, target_ids, pad_id, **kwargs):
            result = real_text_loss(decoder, z, target_ids, pad_id, **kwargs)
            if kwargs.get('source_is_text') is False:
                call_count['n'] += 1
                if not hasattr(capture, 'cross_z'):
                    capture.cross_z = z.detach().clone()
                else:
                    torch.testing.assert_close(z, capture.cross_z)
            return result
        with mock.patch.object(losses_mod, 'mask_text', return_value=masked), mock.patch.object(losses_mod, 'text_reconstruction_loss', side_effect=capture):
            with torch.no_grad():
                losses_mod.forward_losses(model, img, ids, pad_id=0, mask_id=10, step=1, total_steps=10, diagnostics=False)
                losses_mod.forward_losses(model, img, changed, pad_id=0, mask_id=10, step=1, total_steps=10, diagnostics=False)
        self.assertEqual(call_count['n'], 2)
    def test_all_mask_query_masks_only_valid_positions(self):
        cfg = build_config('tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=8, patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1, psi_enabled=False, anchor_frozen=False, cross_mask=False, flow_enabled=False, score_enabled=False, token_spectral_weight=0.0, escape_loss_weight=0.0, higher_order_weight=0.0, gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False, cross_text_all_mask_query=True)
        model = MultimodalJEPA(cfg, 32); model.eval(); img = torch.randn(1, 3, 8, 8); ids = torch.tensor([[1, 2, 7, 7]])
        from training import losses as losses_mod; captured = []; text_cls = type(model.text_online); real_forward = text_cls.forward
        def capture_forward(encoder, ids_input, *args, **kwargs):
            if encoder is model.text_online:
                captured.append(ids_input.detach().clone())
            return real_forward(encoder, ids_input, *args, **kwargs)
        with mock.patch.object(text_cls, 'forward', new=capture_forward):
            with torch.no_grad():
                losses_mod.forward_losses(model, img, ids, pad_id=7, mask_id=10, step=1, total_steps=10, diagnostics=False)
        self.assertEqual(len(captured), 3); self.assertEqual(captured[-1].tolist(), [[10, 10, 7, 7]])
    def test_semantic_alignment_excludes_structural_special_targets(self):
        from model.config import config_from_checkpoint
        from training.losses import semantic_text_mask
        ids = torch.tensor([[2, 5, 6, 1, 0]])
        self.assertEqual(
            semantic_text_mask(ids, ids != 0, [1, 2]).tolist(),
            [[False, True, True, False, False]])
        old = config_from_checkpoint({'dim': 16, 'text_special_token_ids': [1, 2]})
        self.assertFalse(old.semantic_alignment_exclude_special_tokens)
        with self.assertRaises(ValueError):
            build_config('tiny', text_special_token_ids=(True,))
        cfg = build_config(
            'tiny', dim=16, hidden_dim=16, depth=1, heads=4,
            image_size=8, patch_size=8, text_max_len=4, flow_heads=2,
            flow_depth=1, psi_enabled=False, anchor_frozen=False,
            cross_mask=False, flow_enabled=False, score_enabled=False,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, gram_anchor_weight=0.0,
            curriculum_enabled=False, pac_enabled=False,
            cross_text_all_mask_query=True, cross_text_dense_ce=True,
            text_special_token_ids=(1, 2),
            semantic_alignment_exclude_special_tokens=True)
        model = MultimodalJEPA(cfg, 32); model.eval()
        img = torch.randn(1, 3, 8, 8); txt = torch.tensor([[2, 5, 6, 1]])
        captured = []
        real_loss = losses_mod.text_reconstruction_loss
        def capture(decoder, z, target_ids, pad_id, **kwargs):
            result = real_loss(decoder, z, target_ids, pad_id, **kwargs)
            if (kwargs.get('source_is_text') is False
                    and kwargs.get('loss_valid') is not None):
                captured.append(kwargs['loss_valid'].detach().clone())
            return result
        with mock.patch.object(losses_mod, 'text_reconstruction_loss',
                               side_effect=capture):
            with torch.no_grad():
                _, _, stats = losses_mod.forward_losses(
                    model, img, txt, pad_id=0, mask_id=10,
                    step=1, total_steps=10, diagnostics=True)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0].tolist(), [[False, True, True, False]])
        self.assertEqual(stats['semantic_text_tokens_last_microbatch'], 2)
        self.assertEqual(stats['semantic_text_excluded_tokens_last_microbatch'], 2)
        # dense=False（all-mask query）同样排除结构 token。
        cfg2 = build_config(
            'tiny', dim=16, hidden_dim=16, depth=1, heads=4,
            image_size=8, patch_size=8, text_max_len=4, flow_heads=2,
            flow_depth=1, psi_enabled=False, anchor_frozen=False,
            cross_mask=False, flow_enabled=False, score_enabled=False,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, gram_anchor_weight=0.0,
            curriculum_enabled=False, pac_enabled=False,
            cross_text_all_mask_query=True, cross_text_dense_ce=False,
            text_special_token_ids=(1, 2),
            semantic_alignment_exclude_special_tokens=True)
        model2 = MultimodalJEPA(cfg2, 32); model2.eval()
        captured2 = []
        def capture2(decoder, z, target_ids, pad_id, **kwargs):
            result = real_loss(decoder, z, target_ids, pad_id, **kwargs)
            if (kwargs.get('source_is_text') is False
                    and kwargs.get('loss_valid') is not None):
                captured2.append(kwargs['loss_valid'].detach().clone())
            return result
        all_masked = torch.full_like(txt, 10)
        with mock.patch.object(losses_mod, 'mask_text', return_value=all_masked), \
                mock.patch.object(losses_mod, 'text_reconstruction_loss',
                                  side_effect=capture2):
            with torch.no_grad():
                losses_mod.forward_losses(
                    model2, img, txt, pad_id=0, mask_id=10,
                    step=1, total_steps=10, diagnostics=False)
        self.assertEqual(len(captured2), 1)
        self.assertEqual(captured2[0].tolist(), [[False, True, True, False]])

    def test_cross_pred_all_mask_query_keeps_masked_source(self):
        cfg = build_config('tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=8, patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1, psi_enabled=False, anchor_frozen=False, flow_enabled=False, score_enabled=False, token_spectral_weight=0.0, escape_loss_weight=0.0, higher_order_weight=0.0, gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False, cross_text_all_mask_query=True, cross_mask=True)
        model = MultimodalJEPA(cfg, 32); model.eval(); img = torch.randn(1, 3, 8, 8); ids = torch.tensor([[1, 2, 3, 7]])
        from training import losses as losses_mod; calls = []; real_text_online = model.text_online; text_cls = type(model.text_online)
        real_forward = text_cls.forward
        def capture_forward(encoder, ids_input, *args, **kwargs):
            if encoder is model.text_online:
                calls.append(ids_input.detach().clone())
            return real_forward(encoder, ids_input, *args, **kwargs)
        source_masked = torch.tensor([[1, 10, 3, 7]])
        with mock.patch.object(text_cls, 'forward', new=capture_forward), mock.patch.object(losses_mod, 'mask_text', return_value=source_masked), mock.patch.object(losses_mod, 'mask_patches', return_value=torch.zeros(1, 1, dtype=torch.bool)):
            with torch.no_grad():
                losses_mod.forward_losses(model, img, ids, pad_id=7, mask_id=10, step=100, total_steps=100, diagnostics=False)
        self.assertEqual(len(calls), 4); self.assertEqual(calls[-2].tolist(), [[10, 10, 10, 7]]); torch.testing.assert_close(calls[-1], source_masked)
    def test_cross_pred_uses_target_modality_query_and_other_modality_source(self):
        cfg = build_config('tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=32, patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1, psi_enabled=False, anchor_frozen=False, flow_enabled=False, score_enabled=False, token_spectral_weight=0.0, escape_loss_weight=0.0, higher_order_weight=0.0, gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False, cross_text_all_mask_query=False, cross_mask=True)
        model = MultimodalJEPA(cfg, 32).eval(); img = torch.randn(1, 3, 32, 32); ids = torch.tensor([[1, 2, 3, 7]]); calls = []
        class RecordingReader(torch.nn.Module):
            def __init__(self, name):
                super().__init__(); self.name = name
            def forward(self, q, source, **kwargs):
                calls.append((self.name, tuple(q.shape[:2]), tuple(source.shape[:2]))); return q
        with mock.patch.object(model, 'img_from_txt', new=RecordingReader('img_from_txt')), mock.patch.object(model, 'txt_from_img', new=RecordingReader('txt_from_img')), torch.no_grad():
            from training import losses as losses_mod
            losses_mod.forward_losses(model, img, ids, pad_id=7, mask_id=10, step=100, total_steps=100, diagnostics=False)
        cross_calls = calls[-2:]; self.assertEqual(cross_calls, [('img_from_txt', (1, 16), (1, 4)), ('txt_from_img', (1, 4), (1, 16))])
    def test_text_cross_ce_reaches_image_encoder_and_reader_at_init(self):
        cfg = build_config('tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=8, patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1, psi_enabled=False, anchor_frozen=False, cross_mask=False, flow_enabled=False, score_enabled=False, token_spectral_weight=0.0, escape_loss_weight=0.0, higher_order_weight=0.0, gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False, cross_text_all_mask_query=True)
        model = MultimodalJEPA(cfg, 32); model.train(); img = torch.randn(1, 3, 8, 8); ids = torch.tensor([[1, 2, 3, 4]])
        from training import losses as losses_mod; masked = torch.tensor([[1, 10, 3, 10]])
        with mock.patch.object(losses_mod, 'mask_text', return_value=masked):
            loss, parts, _ = losses_mod.forward_losses(model, img, ids, pad_id=0, mask_id=10, step=1, total_steps=10, diagnostics=False)
        parts['cross_txt'].backward(); image_grad = [p.grad for p in model.image_online.parameters() if p.grad is not None]
        reader_grad = [p.grad for p in model.txt_from_img.parameters() if p.grad is not None]; self.assertTrue(image_grad); self.assertTrue(reader_grad)
        self.assertTrue(all((torch.isfinite(g).all() for g in image_grad + reader_grad)))
        self.assertGreater(sum((g.abs().sum().item() for g in image_grad)), 0.0); self.assertGreater(sum((g.abs().sum().item() for g in reader_grad)), 0.0)


class LossContributionTests(unittest.TestCase):
    def test_detached_weighted_contributions_reconcile_with_total(self):
        from training.losses import pac_anchor_prob
        for anchor_modality in ('image', 'text'):
            with self.subTest(anchor_modality=anchor_modality):
                cfg = build_config('tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8, text_max_len=7, flow_heads=2, flow_depth=1, psi_enabled=True, anchor_frozen=True, cross_mask=True, flow_enabled=False, score_enabled=False, token_spectral_weight=0.3, escape_loss_weight=0.5, higher_order_weight=0.1, paired_hsic_weight=0.05, paired_hsic_min_pairs=1, paired_contrast_weight=0.05, paired_contrast_warmup_steps=0, token_pos_spectral_weight=0.05, token_trace_norm_weight=0.05, token_mpr_weight=0.05, token_mpr_r_cap=8, token_anchor_weight=0.05, token_center_anchor_weight=0.1, token_center_pr_weight=0.1, token_center_pr_r_cap=4, token_corr_weight=0.05, cross_pred_center_weight=0.05, cross_zero_util_weight=0.05, cross_cf_weight=0.05, cross_text_all_mask_query=True, cross_text_dense_ce=True, anchor_modality=anchor_modality, curriculum_enabled=True, curriculum_s1_end=0.0, curriculum_s3_start=0.0)
                model = MultimodalJEPA(cfg, 11); model.train(); img = torch.randn(1, 3, 16, 16); txt = torch.tensor([[1, 4, 5, 2, 0, 0, 0]])
                model(img, txt, pad_id=0, mask_id=10, step=1, total_steps=10, diagnostics=True, return_contrib=True)
                total, _parts, _stats, contrib = model(img, txt, pad_id=0, mask_id=10, step=1, total_steps=10, diagnostics=True, return_contrib=True)
                self.assertEqual(int(_stats['cross_cf_valid']), 1); self.assertEqual(int(_stats['cross_zero_util_valid']), 1)
                self.assertGreater(float(_parts['cross_cf'].detach()), 0.0); self.assertGreater(float(_parts['cross_zero_util'].detach()), 0.0)
                self.assertTrue(contrib); self.assertTrue(all((not v.requires_grad for v in contrib.values())))
                torch.testing.assert_close(sum(contrib.values()), total.detach(), atol=2e-05, rtol=2e-05); self.assertIn('loss_contrib_psi_gen', contrib)
                self.assertIn('loss_contrib_token_spectral', contrib); self.assertIn('loss_contrib_token_trace_norm', contrib)
                self.assertIn('loss_contrib_token_mpr', contrib); self.assertIn('loss_contrib_token_anchor', contrib)
                self.assertIn('loss_contrib_token_center_anchor', contrib); self.assertIn('loss_contrib_token_center_pr', contrib)
                self.assertIn('loss_contrib_token_corr', contrib); self.assertIn('loss_contrib_cross_center', contrib)
                self.assertIn('loss_contrib_cross_zero_util', contrib); self.assertIn('loss_contrib_cross_cf', contrib)
                p_anchor = float(pac_anchor_prob(1, 10, cfg)); image_gate = p_anchor if anchor_modality == 'image' else 1.0 - p_anchor
                text_gate = 1.0 - p_anchor if anchor_modality == 'image' else p_anchor
                expected_jepa = cfg.jepa_weight * (image_gate * _parts['jepa_img'].detach() + text_gate * _parts['jepa_txt'].detach())
                torch.testing.assert_close(contrib['loss_contrib_jepa'], expected_jepa, atol=1e-06, rtol=1e-06)
                expected_cf = 0.05 * text_gate * _parts['cross_cf'].detach()
                torch.testing.assert_close(contrib['loss_contrib_cross_cf'], expected_cf, atol=1e-06, rtol=1e-06)
                expected_zu = 0.05 * text_gate * _parts['cross_zero_util'].detach()
                torch.testing.assert_close(contrib['loss_contrib_cross_zero_util'], expected_zu, atol=1e-06, rtol=1e-06); total.backward()
                self.assertTrue(all((p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())))


class FrontendNormalizedAnchorTests(unittest.TestCase):
    def _cfg(self, **overrides):
        values = dict(dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8, text_max_len=6, flow_heads=2, flow_depth=1, psi_enabled=False, anchor_frozen=True, cross_mask=False, flow_enabled=False, score_enabled=False, token_spectral_weight=0.0, escape_loss_weight=0.0, higher_order_weight=0.0, gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False, token_corr_weight=0.0, token_anchor_weight=0.0, token_center_anchor_weight=0.0, token_center_pr_weight=0.0, token_c9_weight=0.0, token_c10_weight=0.0, token_mid_cos_weight=0.0, token_direct_ctx_weight=0.0, token_ctx_recon_weight=0.0, token_center_cos_weight=0.0, token_center_cos_img_weight=0.0, token_frontend_center_cos_weight=0.0, token_frontend_center_cos_img_weight=0.0, token_frontend_center_anchor_weight=0.1, token_frontend_center_anchor_img_weight=0.0, block_mask=False)
        values.update(overrides); return build_config('tiny', **values)
    def test_text_only_contribution_and_no_final_z_c8_call(self):
        torch.manual_seed(78); cfg = self._cfg(); model = MultimodalJEPA(cfg, 32)
        with torch.no_grad():
            model.text_online.frontend.norm.weight.add_(0.01)
        img = torch.randn(1, 3, 16, 16); txt = torch.tensor([[1, 2, 3, 4, 0, 0]])
        with mock.patch('training.losses.centered_anchor_normalized_loss', wraps=losses_mod.centered_anchor_normalized_loss) as normalized:
            loss, parts, _stats, contrib = model(img, txt, pad_id=0, mask_id=10, diagnostics=True, return_contrib=True)
        self.assertEqual(normalized.call_count, 1); self.assertEqual(int(parts['token_frontend_center_anchor_valid_txt']), 1)
        self.assertEqual(int(parts['token_frontend_center_anchor_tokens_txt']), 4); self.assertGreater(parts['token_frontend_center_anchor'].item(), 0.0)
        self.assertTrue(torch.isfinite(parts['token_frontend_center_anchor'])); self.assertEqual(parts['token_frontend_center_anchor_img_raw'].item(), 0.0)
        expected = 0.1 * parts['token_frontend_center_anchor'].item()
        self.assertAlmostEqual(contrib['loss_contrib_token_frontend_center_anchor'], expected, places=5)
        self.assertEqual(contrib['loss_contrib_token_frontend_center_anchor_img'], 0.0); self.assertTrue(torch.isfinite(loss)); loss.backward()
        grad = model.text_online.frontend.norm.weight.grad; self.assertIsNotNone(grad); self.assertTrue(torch.isfinite(grad).all())
    def test_b1_g1_g4_update_and_checkpoint(self):
        import tempfile; from training.train import save_checkpoint, train; from model.config import config_from_checkpoint; cfg = self._cfg()
        torch.manual_seed(781); model = MultimodalJEPA(cfg, 32)
        with torch.no_grad():
            model.text_online.frontend.norm.weight.add_(0.01)
        sample = (torch.randn(1, 3, 16, 16), torch.tensor([[1, 2, 3, 4, 0, 0]])); param = model.text_online.frontend.norm.weight
        before = param.detach().clone(); writer = RecordingWriter()
        for accum in (1, 4):
            train(model, lambda: sample, pad_id=0, mask_id=10, device=torch.device('cpu'), steps=1, lr=0.0001, optim='adamw', writer=writer, max_grad_norm=1.0, grad_accum=accum, diag_every=1, schedule_steps=1)
            self.assertIn(('train/loss_contrib_token_frontend_center_anchor', 1), writer.scalars)
            self.assertGreater(writer.scalars['train/loss_contrib_token_frontend_center_anchor', 1], 0.0); self.assertTrue(torch.isfinite(param.detach()).all())
        self.assertFalse(torch.equal(before, param.detach()))
        with tempfile.TemporaryDirectory() as td:
            path = f'{td}/c78.pt'; save_checkpoint(path, model, cfg, 32, step=1, tokenizer_meta={'type': 'char'}, save_dtype='fp32')
            blob = torch.load(path, map_location='cpu', weights_only=False); restored = config_from_checkpoint(blob['cfg'])
            self.assertEqual(restored.token_frontend_center_anchor_weight, 0.1); self.assertEqual(restored.token_frontend_center_anchor_img_weight, 0.0)

class CenteredAnchorEnergyGateTests(unittest.TestCase):
    def test_normalized_anchor_constant_witness_translation_and_empty(self):
        anchor = torch.tensor([[[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]]]); z = torch.full_like(anchor, 0.25, requires_grad=True)
        loss, info = centered_anchor_normalized_loss(z, anchor); self.assertAlmostEqual(loss.item(), 1.0, places=6); self.assertTrue(info['valid'])
        self.assertEqual(info['sequences'], 1); loss.backward(); self.assertGreater(float(z.grad.abs().sum()), 0.0)
        z2 = z.detach().clone().requires_grad_(True); shifted, _ = centered_anchor_normalized_loss(z2 + 17.0, anchor - 9.0)
        self.assertAlmostEqual(shifted.item(), 1.0, places=6)
        empty, empty_info = centered_anchor_normalized_loss(z, anchor, valid=torch.zeros(1, 3, dtype=torch.bool)); self.assertEqual(empty.item(), 0.0)
        self.assertFalse(empty_info['valid']); self.assertIsNone(empty_info['online_energy']); self.assertIsNone(empty_info['anchor_energy'])
        self.assertTrue(empty.requires_grad)
    def test_normalized_anchor_excludes_singleton_and_low_energy_sequences(self):
        z = torch.zeros(2, 3, 2, requires_grad=True); anchor = torch.zeros(2, 3, 2); anchor[0, 0, 0] = 2.0; anchor[0, 1, 0] = -2.0; anchor[1, :, :] = 3.0
        valid = torch.tensor([[True, True, False], [True, True, True]]); loss, info = centered_anchor_normalized_loss(z, anchor, valid, min_energy=0.01)
        self.assertEqual(info['sequences'], 1); self.assertEqual(info['tokens'], 2); self.assertAlmostEqual(loss.item(), 1.0, places=6)
        only_singleton, sinfo = centered_anchor_normalized_loss(z[:1, :1], anchor[:1, :1], valid[:1, :1]); self.assertEqual(only_singleton.item(), 0.0)
        self.assertFalse(sinfo['valid'])
    def test_normalized_anchor_uses_raw_energy_below_one_and_filters_online_energy(self):
        anchor = torch.tensor([[[0.2, 0.0], [-0.2, 0.0]]]); z = torch.zeros(1, 2, 2, requires_grad=True)
        loss, info = centered_anchor_normalized_loss(z, anchor, min_energy=0.01); self.assertLess(info['raw_anchor_energy'], 1.0)
        self.assertAlmostEqual(loss.item(), 1.0, places=6); self.assertAlmostEqual(info['online_energy'], 0.0, places=6)
        anchor2 = torch.cat([anchor, torch.full((1, 2, 2), 5.0)], dim=0); z2 = torch.cat([z.detach(), torch.full((1, 2, 2), 9.0)], dim=0).requires_grad_(True)
        loss2, info2 = centered_anchor_normalized_loss(z2, anchor2, min_energy=0.01); self.assertEqual(info2['sequences'], 1)
        self.assertAlmostEqual(loss2.item(), 1.0, places=6); self.assertAlmostEqual(info2['online_energy'], 0.0, places=6)

class MaskAndHealthTests(unittest.TestCase):
    def test_masked_cosine_excludes_pad(self):
        a = torch.randn(2, 5, 4); b = torch.randn(2, 5, 4); valid = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 0, 0]], dtype=torch.bool); full = cosine_loss(a, b)
        masked = cosine_loss(a, b, valid=valid); self.assertTrue(torch.isfinite(masked)); self.assertNotAlmostEqual(full.item(), masked.item(), places=5)
        b2 = b.clone(); b2[~valid] += 100.0; torch.testing.assert_close(masked, cosine_loss(a, b2, valid=valid))
    def test_centered_prediction_ignores_common_mean_and_pad(self):
        target = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [9.0, 9.0]]]); common = torch.tensor([[[5.0, -3.0], [5.0, -3.0], [5.0, -3.0]]])
        pred = target.clone() + common; valid = torch.tensor([[True, True, False]]); loss, info = centered_prediction_loss(pred, target, valid=valid)
        self.assertAlmostEqual(loss.item(), 0.0, places=6); self.assertEqual(info['count'], 2); self.assertTrue(info['valid'])
        loss2, _ = centered_prediction_loss(target + 100.0, target, valid=valid); self.assertAlmostEqual(loss2.item(), 0.0, places=6)
    def test_centered_prediction_constant_target_bypasses(self):
        target = torch.ones(1, 4, 8); pred = torch.randn(1, 4, 8, requires_grad=True); loss, info = centered_prediction_loss(pred, target)
        self.assertEqual(loss.item(), 0.0); self.assertEqual(info['count'], 0); self.assertFalse(info['valid']); loss.backward()
        self.assertTrue(torch.equal(pred.grad, torch.zeros_like(pred)))
    def test_all_invalid_returns_zero_with_gradient(self):
        a = torch.randn(2, 5, 4, requires_grad=True); b = torch.randn(2, 5, 4); loss = cosine_loss(a, b, valid=torch.zeros(2, 5, dtype=torch.bool))
        self.assertEqual(loss.item(), 0.0); loss.backward(); self.assertIsNotNone(a.grad)
    def test_nan_health_never_passes_even_expect_collapse(self):
        for expect in (False, True):
            passed, lines = check_health({'z_std_img': float('nan'), 'z_std_txt': 0.5}, expect_collapse=expect); self.assertFalse(passed)
            self.assertTrue(any(('NON_FINITE' in line for line in lines)))
    def test_health_collection_empty_and_nonfinite_cannot_pass(self):
        with self.assertRaises(SystemExit):
            assert_health({'batches': []}, required_keys=set(), stream=open('/dev/null', 'w'))
        for expect in (False, True):
            passed, lines = check_health({'z_std_img': Evidence.valid(float('inf')), 'z_std_txt': 0.5}, expect_collapse=expect); self.assertFalse(passed)
            self.assertTrue(any(('NON_FINITE' in line for line in lines))); skipped = {k: Evidence(0.5, 'SKIP', 'disabled') for k in DEFAULT_REQUIRED_KEYS}
            self.assertFalse(check_health(skipped)[0])
        self.assertFalse(check_health({}, required_keys=set())[0]); string_stats = {k: 'not-a-number' for k in DEFAULT_REQUIRED_KEYS}
        self.assertFalse(check_health(string_stats)[0]); self.assertFalse(check_health(string_stats, expect_collapse=True)[0])
        with self.assertRaises(SystemExit):
            assert_health({'batches': [{}]}, required_keys=set(), stream=open('/dev/null', 'w'))
    def test_health_rejects_single_modality_collapse_and_missing_evidence(self):
        healthy = {'z_std_img': 0.5, 'z_std_txt': 0.5}; self.assertTrue(check_health(healthy)[0]); collapsed = dict(healthy, z_std_img=0.001)
        passed, lines = check_health(collapsed); self.assertFalse(passed); self.assertTrue(any(('FAIL' in line and 'z_std_img' in line for line in lines)))
        self.assertFalse(check_health({'z_std_img': 0.5})[0]); invalid = dict(healthy, token_ipr_img=Evidence.invalid('ZERO_CENTERED_TRACE', n=4))
        self.assertFalse(check_health(invalid)[0]); self.assertFalse(check_health(invalid, expect_collapse=True)[0])
    def test_token_within_between_decomposition_and_identical_sequences(self):
        torch.manual_seed(3); x = torch.randn(4, 6, 5); mask = torch.ones(4, 6, dtype=torch.bool); mask[0, -2:] = False; decomp = token_within_between(x, mask)
        xc = x - x.mean(dim=(0, 1), keepdim=True); flat = x[mask]; total = (flat - flat.mean(0)).t() @ (flat - flat.mean(0))
        torch.testing.assert_close(decomp['Cw'] + decomp['Cb'], total, atol=1e-05, rtol=1e-05); repeated = torch.randn(1, 6, 5).repeat(4, 1, 1)
        same = token_within_between(repeated); self.assertLess(same['Cb'].abs().max().item(), 1e-06); self.assertGreater(same['Cw'].abs().sum().item(), 0.0)
    def test_position_diagnostics_B1_g4_content_q_and_identity_witness(self):
        batches = [(torch.tensor([[[-1.0, 0.0], [1.0, 0.0]]]), torch.tensor([[True, True]])), (torch.tensor([[[99.0, 99.0], [-2.0, 1.0], [2.0, 1.0]]]), torch.tensor([[False, True, True]])), (torch.tensor([[[-1.5, 2.0], [1.5, 2.0]]]), torch.tensor([[True, True]])), (torch.tensor([[[-0.5, -1.0], [0.5, -1.0]]]), torch.tensor([[True, True]]))]
        state = None
        for tokens, valid in batches:
            pos = position_centered_diagnostics(tokens, valid, state); state = pos['state']
        self.assertEqual(pos['n'], 8.0); self.assertEqual(pos['q'], 2); self.assertEqual(pos['nu'], 6); self.assertEqual(pos['r_pooled'], 2)
        self.assertEqual(pos['l2'], 2); self.assertEqual(pos['r'], 2); groups = {0: [], 1: []}
        for tokens, valid in batches:
            for b, length in [(0, tokens.size(1))]:
                content = tokens[b][valid[b]]
                for q in range(content.size(0)):
                    groups[q].append(content[q])
        expected = torch.zeros(2, 2)
        for rows in groups.values():
            x = torch.stack(rows).float(); xc = x - x.mean(0); expected += xc.t() @ xc
        torch.testing.assert_close(pos['W'], expected, atol=1e-05, rtol=1e-05); flat = torch.cat([t[m] for t, m in batches]).float()
        total = (flat - flat.mean(0)).t() @ (flat - flat.mean(0)); torch.testing.assert_close(pos['total_trace'], total.trace(), atol=0.0001, rtol=1e-05)
        template = torch.tensor([[[-1.0, 1.0], [1.0, -1.0]]]).repeat(4, 1, 1); same = position_centered_diagnostics(template, None)
        self.assertEqual(same['l2'], 2); self.assertLess(same['W'].abs().max().item(), 1e-06); singleton = position_centered_diagnostics(template[:1], None)
        self.assertEqual(singleton['n'], 2.0); self.assertEqual(singleton['q'], 2); self.assertEqual(singleton['nu'], 0)
        self.assertEqual(singleton['r_pooled'], 0); self.assertEqual(singleton['l2'], 0); self.assertEqual(float(singleton['W'].abs().sum()), 0.0)

if __name__ == '__main__':
    unittest.main()


class PGCTOperatorTests(unittest.TestCase):
    def _toy(self, n=48, d=8, seed=0):
        g = torch.Generator().manual_seed(seed)
        z = torch.randn(n, d, generator=g)
        gt = z * 0.5 + torch.randn(n, d, generator=g) * 0.1
        gi = z[:, torch.randperm(d, generator=g)] * 0.4 + torch.randn(n, d, generator=g) * 0.1
        ct = gt * 0.7 + torch.randn(n, d, generator=g) * 0.3
        ci = gi * 0.7 + torch.randn(n, d, generator=g) * 0.3
        return gi, gt, ci, ct

    def test_fixed_fit_roundtrip_psd_and_stopgrad_loss(self):
        import os
        from types import SimpleNamespace
        from model.optin.pgct import (fit_pgct_operator, save_pgct_operator_file,
                                load_pgct_operator_file, PGCTOperator,
                                pgct_loss_from_operator)
        gi, gt, ci, ct = self._toy(48, 8)
        op_dict = fit_pgct_operator(gi, ci, gt, ct, ridge=1e-2, cov_ridge=1e-4, n_folds=2)
        self.assertEqual(op_dict['schema'], 'jepa-pgct-operator/v1')
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'op.pt')
            save_pgct_operator_file(path, op_dict)
            loaded = load_pgct_operator_file(path, 8)
            cfg = SimpleNamespace(
                dim=8, raw_teacher_pgct_mode='fixed', raw_teacher_pgct_basis=path,
                raw_teacher_pgct_private_weight=1.0, raw_teacher_pgct_ridge=1e-2,
                raw_teacher_pgct_cov_ridge=1e-4, raw_teacher_pgct_online_capacity=16,
                raw_teacher_pgct_online_min_fit=8, raw_teacher_pgct_online_refit_every=4)
            op = PGCTOperator(cfg)
        self.assertTrue(op.ready)
        self.assertTrue(all(not b.requires_grad for b in op.buffers()))
        for mod in ('image', 'text'):
            for key in ('W_lin', 'W_nl', 'W_pr'):
                W = getattr(op, f'{mod}_{key}')
                self.assertTrue(torch.allclose(W, W.t(), atol=1e-5))
                self.assertGreaterEqual(float(torch.linalg.eigvalsh(W).min()), -1e-4)
        zi = torch.randn(48, 8, requires_grad=True)
        zt = torch.randn(48, 8, requires_grad=True)
        loss, info = pgct_loss_from_operator(
            op, gi, gt, ci, ct, zi, zt, training=False, stopgrad=True)
        self.assertTrue(info['active'])
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(float(zi.grad.norm()), 0.0)
        self.assertGreater(float(zt.grad.norm()), 0.0)
        with torch.no_grad():
            for mod in ('image', 'text'):
                _, _, _, mu, W = op.predict(mod, gt if mod == 'image' else gi,
                                            ci if mod == 'image' else ct)
                self.assertEqual(tuple(mu.shape), (48, 8))
                self.assertEqual(tuple(W.shape), (8, 8))
        self.assertAlmostEqual(loaded['dim'], 8)

    def test_metric_trace_norm_invariants_and_isotropic_mse(self):
        from types import SimpleNamespace
        from model.optin.pgct import PGCTOperator, pgct_loss_from_operator
        cfg = SimpleNamespace(
            dim=8, raw_teacher_pgct_mode='online', raw_teacher_pgct_basis='',
            raw_teacher_pgct_private_weight=1.0, raw_teacher_pgct_ridge=1e-2,
            raw_teacher_pgct_cov_ridge=1e-4, raw_teacher_pgct_online_capacity=16,
            raw_teacher_pgct_online_min_fit=8, raw_teacher_pgct_online_refit_every=4,
            raw_teacher_pgct_metric_norm='trace')
        op = PGCTOperator(cfg)
        # 空在线算子：手动写入各向同性 W_pred=cI，验证 cI -> I（与 c 无关）。
        with torch.no_grad():
            op.image_W_lin.copy_(2.0 * torch.eye(8))
            op.text_W_lin.copy_(0.5 * torch.eye(8))
            op._ready = True
        gi, gt, ci, ct = self._toy(16, 8, seed=5)
        zi = torch.randn(16, 8)
        zt = torch.randn(16, 8)
        loss, info = pgct_loss_from_operator(
            op, gi, gt, ci, ct, zi, zt, training=False, stopgrad=True)
        self.assertTrue(info['active'])
        self.assertAlmostEqual(info['image_W_trace'], 8.0, places=5)
        self.assertAlmostEqual(info['text_W_trace'], 8.0, places=5)
        ws = op.weight_summary()
        self.assertEqual(ws['metric_norm'], 'trace')
        self.assertAlmostEqual(ws['image_trace_raw'], 16.0, places=4)
        self.assertAlmostEqual(ws['text_trace_raw'], 4.0, places=4)
        self.assertAlmostEqual(ws['image_trace'], 8.0, places=5)
        self.assertAlmostEqual(ws['text_trace'], 8.0, places=5)
        with torch.no_grad():
            mi = op.predict('image', gt, ci)
            mt = op.predict('text', gi, ct)
            mu_i = mi[0] + mi[1] + mi[2]
            mu_t = mt[0] + mt[1] + mt[2]
            expected = 0.5 * (
                (zi - mu_i).pow(2).sum(-1).mean() / 8.0
                + (zt - mu_t).pow(2).sum(-1).mean() / 8.0)
        self.assertTrue(torch.allclose(loss.detach(), expected, atol=1e-5))
        # 零特征方向：W=diag(4,4,0,...) 经 trace 归一化后 trace=d 且零坐标保持零。
        with torch.no_grad():
            W = torch.zeros(8, 8)
            W[0, 0] = 4.0
            W[1, 1] = 4.0
            op.image_W_lin.copy_(W)
            _, _, _, _, W_norm = op.predict('image', gt, ci)
            self.assertAlmostEqual(float(torch.trace(W_norm)), 8.0, places=5)
            self.assertEqual(float(W_norm[2, 2]), 0.0)
            self.assertTrue(torch.allclose(W_norm, W_norm.t(), atol=1e-6))
        # trace 归一下 zero-weight 坐标不贡献损失/梯度。
        with torch.no_grad():
            op.image_W_lin.copy_(torch.zeros(8, 8))
        # 恢复正迹算子并确认 (1/alpha) 缩放关系可手算核对
        with torch.no_grad():
            op.image_W_lin.copy_(torch.diag(torch.tensor(
                [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0])))
        loss_raw, info_raw = pgct_loss_from_operator(
            op, gi, gt, ci, ct, zi, zt, training=False, stopgrad=True)
        self.assertTrue(torch.isfinite(loss_raw))
        self.assertGreater(info_raw['image_W_trace'], 0.0)
        self.assertAlmostEqual(info_raw['image_W_trace'], 8.0, places=5)

    def test_stopgrad_switch_blocks_operator_parameter_gradient(self):
        from model.optin.pgct import pgct_loss_from_operator
        class DummyOp:
            def __init__(self, d):
                self.ready = True
                self.mode = 'fixed'
                self.mu = torch.nn.Parameter(torch.randn(2, d))
                self.I = torch.eye(d)
            def predict(self, modality, O, C):
                mu = self.mu.to(O.device)
                return mu, torch.zeros_like(mu), torch.zeros_like(mu), mu, self.I.to(O.device)
            def observe(self, *args, **kwargs):
                raise AssertionError('fixed dummy must not observe')
        d = 4
        gi = torch.randn(2, d); gt = torch.randn(2, d)
        ci = torch.randn(2, d); ct = torch.randn(2, d)
        for stopgrad in (True, False):
            op = DummyOp(d)
            zi = torch.randn(2, d, requires_grad=True)
            zt = torch.randn(2, d, requires_grad=True)
            loss, _ = pgct_loss_from_operator(
                op, gi, gt, ci, ct, zi, zt, training=False, stopgrad=stopgrad)
            loss.backward()
            if stopgrad:
                self.assertIsNone(op.mu.grad)
            else:
                self.assertIsNotNone(op.mu.grad)
                self.assertGreater(float(op.mu.grad.norm()), 0.0)
            self.assertIsNotNone(zi.grad)
            self.assertIsNotNone(zt.grad)

    def test_online_warmup_refit_and_state_roundtrip(self):
        from types import SimpleNamespace
        from model.optin.pgct import PGCTOperator, pgct_loss_from_operator
        gi, gt, ci, ct = self._toy(16, 8, seed=3)
        cfg = SimpleNamespace(
            dim=8, raw_teacher_pgct_mode='online', raw_teacher_pgct_basis='',
            raw_teacher_pgct_private_weight=1.0, raw_teacher_pgct_ridge=1e-2,
            raw_teacher_pgct_cov_ridge=1e-4, raw_teacher_pgct_online_capacity=12,
            raw_teacher_pgct_online_min_fit=8, raw_teacher_pgct_online_refit_every=4)
        op = PGCTOperator(cfg); op.train()
        self.assertFalse(op.ready)
        zi = torch.randn(16, 8); zt = torch.randn(16, 8)
        for i in range(8):
            loss, info = pgct_loss_from_operator(
                op, gi[i:i + 1], gt[i:i + 1], ci[i:i + 1], ct[i:i + 1],
                zi[i:i + 1], zt[i:i + 1], training=True, stopgrad=True)
            self.assertEqual(float(loss), 0.0)
            self.assertFalse(info['active'])
        self.assertTrue(op.ready)
        loss, info = pgct_loss_from_operator(
            op, gi[8:9], gt[8:9], ci[8:9], ct[8:9], zi[8:9], zt[8:9],
            training=True, stopgrad=True)
        self.assertTrue(info['active'])
        self.assertTrue(torch.isfinite(loss))
        for i in range(9, 16):
            pgct_loss_from_operator(
                op, gi[i:i + 1], gt[i:i + 1], ci[i:i + 1], ct[i:i + 1],
                zi[i:i + 1], zt[i:i + 1], training=True, stopgrad=True)
        self.assertLessEqual(int(op.q_count.item()), 12)
        self.assertTrue(all(torch.isfinite(x).all() for x in op.buffers()))
        restored = PGCTOperator(cfg)
        result = restored.load_state_dict(op.state_dict(), strict=False)
        self.assertTrue(restored.ready)
        self.assertEqual(result.unexpected_keys, [])
        self.assertAlmostEqual(float(restored.q_count.item()), float(op.q_count.item()))
        with torch.no_grad():
            pred_a = op.predict('text', gi[:1], ct[:1])
            pred_b = restored.predict('text', gi[:1], ct[:1])
        for a, b in zip(pred_a, pred_b):
            torch.testing.assert_close(a.cpu(), b.cpu(), atol=1e-6, rtol=1e-6)

    def test_masked_view_helpers_deterministic_and_keep_content(self):
        from model.optin.pgct import masked_text_for_pgct, masked_image_for_pgct
        txt = torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0], [7, 8, 0, 0, 0, 0, 0, 0]])
        a = masked_text_for_pgct(txt, 0, 0.5, 123)
        b = masked_text_for_pgct(txt, 0, 0.5, 123)
        self.assertTrue(torch.equal(a, b))
        self.assertGreaterEqual(int((a != 0).sum(dim=1).min()), 1)
        self.assertTrue(torch.equal(txt, torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0], [7, 8, 0, 0, 0, 0, 0, 0]])))
        img = torch.rand(2, 3, 32, 32)
        ma = masked_image_for_pgct(img, 16, 0.5, 777)
        mb = masked_image_for_pgct(img, 16, 0.5, 777)
        self.assertTrue(torch.equal(ma, mb))
        self.assertEqual(tuple(ma.shape), tuple(img.shape))
        self.assertTrue((ma <= img + 1e-6).all())
        self.assertGreater(float((ma < img - 1e-6).float().mean()), 0.0)

    def test_fixed_pgct_model_forward_parts_contrib_and_backward(self):
        import os
        from types import SimpleNamespace
        from unittest.mock import patch
        from model.config import build_config
        from model.jepa import MultimodalJEPA
        from model.optin.pgct import fit_pgct_operator, save_pgct_operator_file

        class DummyVision(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=16, patch_size=16)
                self.embeddings = SimpleNamespace(
                    patch_embedding=torch.nn.Linear(3 * 16 * 16, 16))
                self.scale = torch.nn.Parameter(torch.tensor(0.1))

            def forward(self, pixel_values, **kwargs):
                if pixel_values.ndim == 4:
                    b, c, h, w = pixel_values.shape
                    x = pixel_values.reshape(b, c, h // 16, 16, w // 16, 16)
                    x = x.permute(0, 2, 4, 1, 3, 5).reshape(b, -1, 3 * 16 * 16)
                else:
                    x = pixel_values
                out = self.embeddings.patch_embedding(x) * self.scale
                return SimpleNamespace(last_hidden_state=out, pooler_output=out.mean(1))

        class DummyText(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=16, max_position_embeddings=8)
                self.embed = torch.nn.Embedding(32, 16)
                self.scale = torch.nn.Parameter(torch.tensor(0.1))

            def forward(self, input_ids, attention_mask=None):
                h = self.embed(input_ids) * self.scale + 0.01
                return SimpleNamespace(last_hidden_state=h, pooler_output=h[:, -1])

        gi, gt, ci, ct = self._toy(48, 16)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'op.pt')
            save_pgct_operator_file(path, fit_pgct_operator(gi, ci, gt, ct))
            cfg = build_config(
                'tiny', image_size=32, patch_size=16, dim=16, hidden_dim=16,
                depth=1, heads=4, flow_heads=2, flow_depth=1, text_max_len=4,
                psi_enabled=False, anchor_frozen=True, cross_mask=False,
                flow_enabled=False, score_enabled=False, gram_anchor_weight=0.0,
                token_spectral_weight=0.0, escape_loss_weight=0.0,
                higher_order_weight=0.0, curriculum_enabled=False,
                pac_enabled=False, image_frontend='siglip2', freeze_vision=True,
                text_frontend='siglip2_text', freeze_text_tower=True,
                teacher_global_token=True, raw_teacher_mean_weight=0.0,
                raw_teacher_pgct_weight=1.0, raw_teacher_pgct_mode='fixed',
                raw_teacher_pgct_basis=path)
            with patch('transformers.AutoConfig.from_pretrained',
                       return_value=SimpleNamespace(model_type='siglip')), \
                 patch('transformers.SiglipVisionModel.from_pretrained',
                       return_value=DummyVision()), \
                 patch('transformers.AutoModel.from_pretrained',
                       return_value=SimpleNamespace(text_model=DummyText())):
                model = MultimodalJEPA(cfg, 32)
            model.train()
            img = torch.rand(1, 3, 32, 32)
            txt = torch.tensor([[2, 7, 8, 3]])
            loss, parts, stats, contrib = model(
                img, txt, pad_id=0, mask_id=4, step=1, return_contrib=True)
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(parts['raw_teacher_pgct']))
            self.assertEqual(parts['raw_teacher_pgct_active'], 1.0)
            self.assertIn('loss_contrib_raw_teacher_pgct', contrib)
            self.assertAlmostEqual(
                float(contrib['loss_contrib_raw_teacher_pgct']),
                float(parts['raw_teacher_pgct'].detach()), places=5)
            loss.backward()
            self.assertTrue(all(not b.requires_grad for b in model.pgct.buffers()))


class BLTCATests(unittest.TestCase):
    def _toy(self, n=48, d=16, seed=0):
        g = torch.Generator().manual_seed(seed)
        z = torch.randn(n, d, generator=g)
        gt = z * 0.5 + torch.randn(n, d, generator=g) * 0.1
        gi = z[:, torch.randperm(d, generator=g)] * 0.4 + torch.randn(n, d, generator=g) * 0.1
        ct = gt * 0.7 + torch.randn(n, d, generator=g) * 0.3
        ci = gi * 0.7 + torch.randn(n, d, generator=g) * 0.3
        return gi, gt, ci, ct

    def _write_assets(self, td, d=16, k=4):
        import os
        from model.optin.pgct import fit_pgct_operator, save_pgct_operator_file
        gi, gt, ci, ct = self._toy(48, d)
        op_path = os.path.join(td, 'op.pt')
        save_pgct_operator_file(op_path, fit_pgct_operator(gi, ci, gt, ct))
        gen = torch.Generator().manual_seed(99)
        Q, _ = torch.linalg.qr(torch.randn(d, d, generator=gen))
        basis_path = os.path.join(td, 'basis.pt')
        torch.save({'schema': 'jepa-bltca-basis/v1', 'dim': d,
                    'k_star': k, 'Q': Q}, basis_path)
        return basis_path, op_path, (gi, gt, ci, ct), Q

    def _head(self, basis_path, op_path, k=4, d=16):
        from types import SimpleNamespace
        from model.optin.bltca import BLTCAHead
        cfg = SimpleNamespace(
            dim=d, raw_teacher_bltca_basis=basis_path,
            raw_teacher_bltca_operator=op_path,
            raw_teacher_bltca_private_weight=1.0,
            raw_teacher_bltca_alpha_sh_image=0.25,
            raw_teacher_bltca_alpha_sh_text=0.25,
            raw_teacher_bltca_alpha_pr_image=0.25,
            raw_teacher_bltca_alpha_pr_text=0.25)
        return BLTCAHead(cfg)

    def test_bltca_basis_readout_init_linearity_stopgrad_and_scale(self):
        from model.optin.bltca import normalized_channel_mse, bltca_loss_from_head
        with tempfile.TemporaryDirectory() as td:
            bp, op_path, (gi, gt, ci, ct), Q = self._write_assets(td, 16, 4)
            head = self._head(bp, op_path, 4, 16)
            self.assertEqual(head.k_star, 4)
            self.assertTrue(torch.allclose(head.basis_Q, Q[:, :4]))
            # 共享读出头 Q_k^T 初始化：y = z @ Qk（公共坐标读出）；私有零初始化。
            self.assertTrue(torch.allclose(
                head.shared_readout.weight, Q[:, :4].t(), atol=1e-6))
            with torch.no_grad():
                self.assertEqual(
                    float(head.private_readout_image.weight.abs().max()), 0.0)
                self.assertEqual(
                    float(head.private_readout_text.weight.abs().max()), 0.0)
            # 固定基/算子/缓冲区无梯度；可学习参数只有独立读出头。
            self.assertFalse(head.basis_Q.requires_grad)
            self.assertTrue(all(not b.requires_grad for b in head.operator.buffers()))
            self.assertFalse(any(p.requires_grad for p in head.operator.parameters()))
            # 连续线性读出：无量化、线性叠加、微小扰动连续。
            z1, z2 = torch.randn(5, 16), torch.randn(5, 16)
            y1, y2 = head.readout_shared(z1), head.readout_shared(z2)
            ya = head.readout_shared(0.3 * z1 + 0.7 * z2)
            self.assertTrue(torch.allclose(ya, 0.3 * y1 + 0.7 * y2, atol=1e-5))
            yp = head.readout_private('image', z1 + 1e-4 * torch.randn_like(z1))
            self.assertTrue(torch.allclose(
                yp, head.readout_private('image', z1), atol=1e-3))
            # 单位迹校准：残差平方和按 D*alpha 归一，尺度不变。
            e = torch.tensor([[1.0, -2.0, 0.5], [0.25, 0.0, -1.5]])
            base = normalized_channel_mse(torch.zeros_like(e), e, 0.2)
            scaled = normalized_channel_mse(
                torch.zeros_like(e), 3.0 * e, 0.2 * 9.0)
            self.assertAlmostEqual(float(base), float(scaled), places=6)
            # 目标 stop-grad：对教师原始输入与 masked 特征无梯度；对 z 和读出头有梯度。
            g_raw = gi[:6].clone().requires_grad_(True)
            c_in = ci[:6].clone().requires_grad_(True)
            cent_i = gi[:6] - gi.mean(0, keepdim=True)
            cent_t = gt[:6] - gt.mean(0, keepdim=True)
            z_i = torch.randn(6, 16, requires_grad=True)
            z_t = torch.randn(6, 16, requires_grad=True)
            loss, info = bltca_loss_from_head(
                head, z_i, z_t, g_raw, gt[:6], cent_i, cent_t,
                c_in, ct[:6], training=False)
            self.assertTrue(info['active'])
            self.assertEqual(info['valid_rows'], 6)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertIsNone(g_raw.grad)
            self.assertIsNone(c_in.grad)
            self.assertIsNotNone(z_i.grad)
            self.assertIsNotNone(z_t.grad)
            self.assertTrue(torch.isfinite(z_i.grad).all())
            self.assertGreater(float(z_i.grad.abs().sum()), 0.0)
            self.assertIsNotNone(head.shared_readout.weight.grad)
            self.assertGreater(float(head.shared_readout.weight.grad.abs().sum()), 0.0)
            self.assertIsNotNone(head.private_readout_image.weight.grad)
            self.assertGreater(
                float(head.private_readout_image.weight.grad.abs().sum()), 0.0)
            self.assertEqual(int(head.private_mean_count.item()), 0)

    def test_bltca_targets_orthogonal_projection_and_causal_private_mean(self):
        from model.optin.bltca import bltca_loss_from_head
        with tempfile.TemporaryDirectory() as td:
            bp, op_path, (gi, gt, ci, ct), Q = self._write_assets(td, 16, 4)
            head = self._head(bp, op_path, 4, 16)
            Qk = Q[:, :4]
            P = Qk @ Qk.t()
            m = gi.mean(0, keepdim=True)
            cent_i = gi - m
            cent_t = gt - gt.mean(0, keepdim=True)
            s_i, s_t, p_i, p_t, mu_i, mu_t = head.compute_targets(
                gi, gt, ci, ct, cent_i, cent_t)
            # s = Qk^T(g-centered)：等价于投影到公共子空间坐标，零填充补保持。
            self.assertTrue(torch.allclose(s_i, cent_i @ Qk, atol=1e-6))
            self.assertTrue(torch.allclose(s_t, cent_t @ Qk, atol=1e-6))
            self.assertTrue(torch.allclose(
                s_i.square().sum(1), (cent_i @ P).square().sum(1), atol=1e-4))
            delta = torch.randn(48, 16)
            delta = delta - (delta @ Qk) @ Qk.t()
            s_pert = (cent_i + delta) @ Qk
            self.assertTrue(torch.allclose(s_i, s_pert, atol=1e-5))
            # 私有目标初始用零均值 buffer；训练推进因果一步后使用前一步均值。
            self.assertTrue(torch.allclose(p_i, mu_i, atol=1e-6))
            self.assertEqual(int(head.private_mean_count.item()), 0)
            z_i, z_t = torch.randn(48, 16), torch.randn(48, 16, requires_grad=True)
            loss, info = bltca_loss_from_head(
                head, z_i, z_t, gi, gt, cent_i, cent_t, ci, ct,
                training=True, center_window=200)
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(int(head.private_mean_count.item()), 1)
            self.assertTrue(torch.allclose(
                head.private_mean_image, mu_i.mean(0), atol=1e-5))
            self.assertTrue(torch.allclose(
                head.private_mean_text, mu_t.mean(0), atol=1e-5))
            _, _, p_i2, p_t2, mu_i2, mu_t2 = head.compute_targets(
                gi, gt, ci, ct, cent_i, cent_t)
            self.assertTrue(torch.allclose(
                p_i2, mu_i2 - mu_i.mean(0, keepdim=True), atol=1e-5))
            self.assertTrue(torch.allclose(
                p_t2, mu_t2 - mu_t.mean(0, keepdim=True), atol=1e-5))
            # 默认 off 不建模块且不改变旧路径。
            self.assertEqual(build_config('tiny', dim=16).raw_teacher_bltca_weight, 0.0)

    def test_bltca_state_dict_resume_and_b1_microbatch(self):
        with tempfile.TemporaryDirectory() as td:
            bp, op_path, (gi, gt, ci, ct), Q = self._write_assets(td, 16, 4)
            head = self._head(bp, op_path, 4, 16)
            from model.optin.bltca import bltca_loss_from_head
            cent_i = gi[:1] - gi.mean(0, keepdim=True)
            cent_t = gt[:1] - gt.mean(0, keepdim=True)
            loss, info = bltca_loss_from_head(
                head, torch.randn(1, 16), torch.randn(1, 16),
                gi[:1], gt[:1], cent_i, cent_t, ci[:1], ct[:1],
                training=True)
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(info['valid_rows'], 1)
            self.assertEqual(int(head.private_mean_count.item()), 1)
            # state_dict 只含持久参数/私有均值；固定基与算子非持久。
            sd = head.state_dict()
            self.assertEqual(
                set(sd), {'shared_readout.weight',
                          'private_readout_image.weight',
                          'private_readout_text.weight',
                          'private_mean_image', 'private_mean_text',
                          'private_mean_count'})
            with torch.no_grad():
                head.shared_readout.weight.mul_(0.5)
                head.private_readout_image.weight.add_(0.01)
            restored = self._head(bp, op_path, 4, 16)
            res = restored.load_state_dict(sd, strict=True)
            self.assertEqual(list(res.missing_keys), [])
            self.assertTrue(torch.allclose(
                restored.shared_readout.weight, head.shared_readout.weight))
            self.assertEqual(int(restored.private_mean_count.item()), 1)
            self.assertTrue(torch.allclose(
                restored.private_mean_image, head.private_mean_image))
            self.assertTrue(torch.allclose(
                restored.private_mean_text, head.private_mean_text))

    def test_bltca_fixed_model_forward_parts_contrib_and_backward(self):
        import os
        from types import SimpleNamespace
        from unittest.mock import patch
        from model.jepa import MultimodalJEPA

        class DummyVision(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=16, patch_size=16)
                self.embeddings = SimpleNamespace(
                    patch_embedding=torch.nn.Linear(3 * 16 * 16, 16))
                self.scale = torch.nn.Parameter(torch.tensor(0.1))

            def forward(self, pixel_values, **kwargs):
                if pixel_values.ndim == 4:
                    b, c, h, w = pixel_values.shape
                    x = pixel_values.reshape(b, c, h // 16, 16, w // 16, 16)
                    x = x.permute(0, 2, 4, 1, 3, 5).reshape(b, -1, 3 * 16 * 16)
                else:
                    x = pixel_values
                out = self.embeddings.patch_embedding(x) * self.scale
                return SimpleNamespace(last_hidden_state=out, pooler_output=out.mean(1))

        class DummyText(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=16, max_position_embeddings=8)
                self.embed = torch.nn.Embedding(32, 16)
                self.scale = torch.nn.Parameter(torch.tensor(0.1))

            def forward(self, input_ids, attention_mask=None):
                h = self.embed(input_ids) * self.scale + 0.01
                return SimpleNamespace(last_hidden_state=h, pooler_output=h[:, -1])

        with tempfile.TemporaryDirectory() as td:
            bp, op_path, _, _ = self._write_assets(td, 16, 4)
            cfg = build_config(
                'tiny', image_size=32, patch_size=16, dim=16, hidden_dim=16,
                depth=1, heads=4, flow_heads=2, flow_depth=1, text_max_len=4,
                psi_enabled=False, anchor_frozen=True, cross_mask=False,
                flow_enabled=False, score_enabled=False, gram_anchor_weight=0.0,
                token_spectral_weight=0.0, escape_loss_weight=0.0,
                higher_order_weight=0.0, curriculum_enabled=False,
                pac_enabled=False, image_frontend='siglip2', freeze_vision=True,
                text_frontend='siglip2_text', freeze_text_tower=True,
                teacher_global_token=True, raw_teacher_mean_weight=0.0,
                raw_teacher_pgct_weight=0.0,
                raw_teacher_bltca_weight=1.0,
                raw_teacher_bltca_basis=bp,
                raw_teacher_bltca_operator=op_path)
            with patch('transformers.AutoConfig.from_pretrained',
                       return_value=SimpleNamespace(model_type='siglip')), \
                 patch('transformers.SiglipVisionModel.from_pretrained',
                       return_value=DummyVision()), \
                 patch('transformers.AutoModel.from_pretrained',
                       return_value=SimpleNamespace(text_model=DummyText())):
                model = MultimodalJEPA(cfg, 32)
            self.assertIsNotNone(model.bltca)
            model.train()
            img = torch.rand(1, 3, 32, 32)
            txt = torch.tensor([[2, 7, 8, 3]])
            loss, parts, stats, contrib = model(
                img, txt, pad_id=0, mask_id=4, step=1, return_contrib=True)
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(parts['raw_teacher_bltca']))
            self.assertEqual(parts['raw_teacher_bltca_active'], 1.0)
            self.assertEqual(parts['raw_teacher_bltca_valid_rows'], 1.0)
            self.assertEqual(parts['raw_teacher_bltca_private_mean_count'], 1.0)
            self.assertIn('loss_contrib_raw_teacher_bltca', contrib)
            self.assertAlmostEqual(
                float(contrib['loss_contrib_raw_teacher_bltca']),
                float(parts['raw_teacher_bltca'].detach()), places=5)
            loss.backward()
            self.assertTrue(all(not b.requires_grad for b in model.bltca.buffers()))
            self.assertIsNotNone(model.bltca.shared_readout.weight.grad)
            self.assertIsNotNone(model.bltca.private_readout_image.weight.grad)
            self.assertIsNotNone(model.bltca.private_readout_text.weight.grad)
            self.assertTrue(torch.isfinite(
                model.bltca.shared_readout.weight.grad).all())
            self.assertEqual(int(model.bltca.private_mean_count.item()), 1)
            self.assertEqual(int(model.rta_target_mean_count.item()), 1)



class BLTCAConfigCheckpointTests(unittest.TestCase):
    def _assets(self, td, d=16, k=4):
        import os
        from model.optin.pgct import fit_pgct_operator, save_pgct_operator_file
        g = torch.Generator().manual_seed(11)
        z = torch.randn(48, d, generator=g)
        gi = z[:, torch.randperm(d, generator=g)] * 0.4 + torch.randn(48, d, generator=g) * 0.1
        gt = z * 0.5 + torch.randn(48, d, generator=g) * 0.1
        ci = gi * 0.7 + torch.randn(48, d, generator=g) * 0.3
        ct = gt * 0.7 + torch.randn(48, d, generator=g) * 0.3
        op_path = os.path.join(td, 'op.pt')
        save_pgct_operator_file(op_path, fit_pgct_operator(gi, ci, gt, ct))
        Q, _ = torch.linalg.qr(torch.randn(
            d, d, generator=torch.Generator().manual_seed(12)))
        bp = os.path.join(td, 'basis.pt')
        torch.save({'schema': 'jepa-bltca-basis/v1', 'dim': d,
                    'k_star': k, 'Q': Q}, bp)
        return bp, op_path, Q

    def test_bltca_config_defaults_validation_and_old_ckpt_migration(self):
        import dataclasses
        from model.config import config_from_checkpoint
        cfg = build_config('tiny')
        self.assertEqual(cfg.raw_teacher_bltca_weight, 0.0)
        self.assertEqual(cfg.raw_teacher_bltca_basis, '')
        self.assertEqual(cfg.raw_teacher_bltca_operator, '')
        self.assertEqual(cfg.raw_teacher_bltca_private_weight, 1.0)
        self.assertAlmostEqual(cfg.raw_teacher_bltca_alpha_sh_image, 0.45070987939834595)
        self.assertAlmostEqual(cfg.raw_teacher_bltca_alpha_sh_text, 0.4481216073036194)
        self.assertAlmostEqual(cfg.raw_teacher_bltca_alpha_pr_image, 0.029894649982452393)
        self.assertAlmostEqual(cfg.raw_teacher_bltca_alpha_pr_text, 0.014131796546280384)
        old = dataclasses.asdict(cfg)
        for key in list(old):
            if key.startswith('raw_teacher_bltca_'):
                del old[key]
        migrated = config_from_checkpoint(old)
        self.assertEqual(migrated.raw_teacher_bltca_weight, 0.0)
        self.assertEqual(migrated.raw_teacher_bltca_basis, '')
        with self.assertRaises(ValueError):
            build_config('tiny', raw_teacher_bltca_weight=1.0)
        with self.assertRaises(ValueError):
            build_config('tiny', raw_teacher_bltca_weight=-0.1)
        with self.assertRaises(ValueError):
            build_config('tiny', raw_teacher_bltca_basis='b.pt',
                         raw_teacher_bltca_operator='o.pt',
                         raw_teacher_bltca_weight=0.0)
        with self.assertRaises(ValueError):
            build_config('tiny', raw_teacher_bltca_operator='o.pt',
                         raw_teacher_bltca_weight=1.0,
                         raw_teacher_bltca_basis='b.pt')
        with self.assertRaises(ValueError):
            build_config(
                'tiny', raw_teacher_bltca_weight=1.0,
                raw_teacher_bltca_basis='b.pt', raw_teacher_bltca_operator='o.pt',
                teacher_global_token=True, raw_teacher_mean_target_center=False)
        with self.assertRaises(ValueError):
            build_config('tiny', raw_teacher_bltca_private_weight=0.0)
        with self.assertRaises(ValueError):
            build_config('tiny', raw_teacher_bltca_alpha_pr_text=0.0)
        with self.assertRaises(ValueError):
            build_config('tiny', raw_teacher_bltca_alpha_sh_image=float('nan'))
        ok = build_config(
            'tiny', raw_teacher_bltca_weight=1.0,
            raw_teacher_bltca_basis='b.pt', raw_teacher_bltca_operator='o.pt',
            teacher_global_token=True, raw_teacher_mean_target_center=True)
        self.assertEqual(ok.raw_teacher_bltca_weight, 1.0)

    def test_bltca_model_checkpoint_missing_allowed_and_drop_when_off(self):
        from types import SimpleNamespace
        from model.optin.bltca import BLTCAHead
        with tempfile.TemporaryDirectory() as td:
            bp, op_path, Q = self._assets(td, 16, 4)
            cfg = build_config('tiny', dim=16)
            model = MultimodalJEPA(cfg, 11)
            self.assertIsNone(model.bltca)
            head_cfg = SimpleNamespace(
                dim=16, raw_teacher_bltca_basis=bp,
                raw_teacher_bltca_operator=op_path,
                raw_teacher_bltca_private_weight=1.0,
                raw_teacher_bltca_alpha_sh_image=0.25,
                raw_teacher_bltca_alpha_sh_text=0.25,
                raw_teacher_bltca_alpha_pr_image=0.25,
                raw_teacher_bltca_alpha_pr_text=0.25)
            model.bltca = BLTCAHead(head_cfg)
            model.cfg.raw_teacher_bltca_weight = 1.0
            self.assertTrue(torch.allclose(model.bltca.shared_readout.weight, Q[:, :4].t()))
            with torch.no_grad():
                model.bltca.shared_readout.weight.mul_(0.25)
                model.bltca.private_mean_image.fill_(0.3)
                model.bltca.private_mean_text.fill_(-0.2)
                model.bltca.private_mean_count.fill_(7)
            saved = model.state_dict_for_save()
            self.assertTrue(any(k.startswith('bltca.') for k in saved))
            # 旧 ckpt 缺 bltca 键：允许缺失，新读出头保持初始化、均值从 0 开始。
            old = {k: v for k, v in saved.items() if not k.startswith('bltca.')}
            fresh = MultimodalJEPA(build_config('tiny', dim=16), 11)
            fresh.bltca = BLTCAHead(head_cfg)
            fresh.cfg.raw_teacher_bltca_weight = 1.0
            result = fresh.load_state_dict_for_restore(old)
            self.assertEqual(result.unexpected_keys, [])
            self.assertTrue(torch.allclose(fresh.bltca.shared_readout.weight, Q[:, :4].t()))
            self.assertEqual(int(fresh.bltca.private_mean_count.item()), 0)
            # bltca ckpt 载入关闭 bltca 的模型：bltca.* 键被丢弃，不报 unexpected。
            off = MultimodalJEPA(build_config('tiny', dim=16), 11)
            self.assertIsNone(off.bltca)
            result2 = off.load_state_dict_for_restore(saved)
            self.assertEqual(result2.unexpected_keys, [])
            # 形状/版本匹配时恢复私有均值与读出头。
            same = MultimodalJEPA(build_config('tiny', dim=16), 11)
            same.bltca = BLTCAHead(head_cfg)
            same.cfg.raw_teacher_bltca_weight = 1.0
            same.load_state_dict_for_restore(saved)
            self.assertEqual(int(same.bltca.private_mean_count.item()), 7)
            self.assertTrue(torch.allclose(same.bltca.shared_readout.weight,
                                           model.bltca.shared_readout.weight))
            self.assertTrue(torch.allclose(same.bltca.private_mean_image,
                                           model.bltca.private_mean_image))


class OBDCTests(unittest.TestCase):
    def _toy(self, n=48, d=16, seed=0):
        g = torch.Generator().manual_seed(seed)
        z = torch.randn(n, d, generator=g)
        gt = z * 0.5 + torch.randn(n, d, generator=g) * 0.1
        gi = z[:, torch.randperm(d, generator=g)] * 0.4 + torch.randn(n, d, generator=g) * 0.1
        ct = gt * 0.7 + torch.randn(n, d, generator=g) * 0.3
        ci = gi * 0.7 + torch.randn(n, d, generator=g) * 0.3
        return gi, gt, ci, ct

    def _write_assets(self, td, d=16, k=4):
        import os
        from model.optin.pgct import fit_pgct_operator, save_pgct_operator_file
        gi, gt, ci, ct = self._toy(48, d)
        op_path = os.path.join(td, 'op.pt')
        save_pgct_operator_file(op_path, fit_pgct_operator(gi, ci, gt, ct))
        gen = torch.Generator().manual_seed(99)
        Q, _ = torch.linalg.qr(torch.randn(d, d, generator=gen))
        basis_path = os.path.join(td, 'basis.pt')
        torch.save({'schema': 'jepa-bltca-basis/v1', 'dim': d,
                    'k_star': k, 'Q': Q}, basis_path)
        return basis_path, op_path, (gi, gt, ci, ct), Q

    def _head(self, basis_path, op_path, k=4, d=16, loss_mode='trace',
              alpha=0.25):
        from types import SimpleNamespace
        from model.optin.obdc import OBDCHead
        cfg = SimpleNamespace(
            dim=d, raw_teacher_obdc_basis=basis_path,
            raw_teacher_obdc_operator=op_path,
            raw_teacher_obdc_loss_mode=loss_mode,
            raw_teacher_obdc_private_weight=1.0,
            raw_teacher_obdc_alpha_sh_image=alpha,
            raw_teacher_obdc_alpha_sh_text=alpha,
            raw_teacher_obdc_alpha_pr_image=alpha,
            raw_teacher_obdc_alpha_pr_text=alpha)
        return OBDCHead(cfg)

    def test_obdc_fixed_readout_projection_stopgrad_and_z_grad_orthogonal(self):
        from model.optin.obdc import obdc_loss_from_head
        from model.optin.bltca import normalized_channel_mse
        with tempfile.TemporaryDirectory() as td:
            bp, op_path, (gi, gt, ci, ct), Q = self._write_assets(td, 16, 4)
            head = self._head(bp, op_path, 4, 16)
            Qs, Qp = Q[:, :4], Q[:, 4:]
            self.assertEqual(head.k_star, 4)
            self.assertEqual(head.private_dim, 12)
            self.assertTrue(torch.allclose(head.basis_Qs, Qs))
            self.assertTrue(torch.allclose(head.basis_Qp, Qp))
            self.assertFalse(any(p.requires_grad for p in head.parameters()))
            self.assertTrue(all(not b.requires_grad for b in head.buffers()))
            # 固定块互补正交：P_s P_p=0, P_s+P_p=I。
            Ps, Pp = Qs @ Qs.t(), Qp @ Qp.t()
            self.assertLess(float((Ps @ Pp).abs().max()), 1e-6)
            self.assertLess(float((Ps + Pp - torch.eye(16)).abs().max()), 1e-6)
            z1, z2 = torch.randn(5, 16), torch.randn(5, 16)
            y1, y2 = head.readout_shared_coords(z1), head.readout_shared_coords(z2)
            ya = head.readout_shared_coords(0.3 * z1 + 0.7 * z2)
            self.assertTrue(torch.allclose(ya, 0.3 * y1 + 0.7 * y2, atol=1e-5))
            self.assertTrue(torch.allclose(y1, z1 @ Qs, atol=1e-6))
            self.assertTrue(torch.allclose(
                head.readout_private_coords(z1), z1 @ Qp, atol=1e-6))
            cent_i = gi - gi.mean(0, keepdim=True)
            cent_t = gt - gt.mean(0, keepdim=True)
            g_raw = gi[:6].clone().requires_grad_(True)
            c_in = ci[:6].clone().requires_grad_(True)
            z_i = torch.randn(6, 16, requires_grad=True)
            z_t = torch.randn(6, 16, requires_grad=True)
            loss, info = obdc_loss_from_head(
                head, z_i, z_t, g_raw, gt[:6], cent_i[:6], cent_t[:6],
                c_in, ct[:6], training=False)
            self.assertTrue(info['active'])
            self.assertEqual(info['valid_rows'], 6)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertIsNone(g_raw.grad)
            self.assertIsNone(c_in.grad)
            self.assertIsNotNone(z_i.grad)
            self.assertIsNotNone(z_t.grad)
            self.assertTrue(torch.isfinite(z_i.grad).all())
            self.assertEqual(int(head.private_mean_count.item()), 0)
            # Z 空间双通道梯度正交，且分别落在固定 Q_s/Q_p 子空间。
            _, _, p_i, p_t, mu_i, mu_t = head.compute_targets(
                gi[:6], gt[:6], ci[:6], ct[:6], cent_i[:6], cent_t[:6])
            s_i, s_t, _, _, _, _ = head.compute_targets(
                gi[:6], gt[:6], ci[:6], ct[:6], cent_i[:6], cent_t[:6])
            z_i2 = torch.randn(6, 16, requires_grad=True)
            z_t2 = torch.randn(6, 16, requires_grad=True)
            sh_i = normalized_channel_mse(
                head.readout_shared_coords(z_i2), s_i, head.alpha_sh_image)
            pr_i = normalized_channel_mse(
                head.readout_private_coords(z_i2), p_i, head.alpha_pr_image)
            sh_t = normalized_channel_mse(
                head.readout_shared_coords(z_t2), s_t, head.alpha_sh_text)
            pr_t = normalized_channel_mse(
                head.readout_private_coords(z_t2), p_t, head.alpha_pr_text)
            gsh_i = torch.autograd.grad(sh_i, z_i2, retain_graph=True)[0]
            gpr_i = torch.autograd.grad(pr_i, z_i2, retain_graph=True)[0]
            gsh_t = torch.autograd.grad(sh_t, z_t2, retain_graph=True)[0]
            gpr_t = torch.autograd.grad(pr_t, z_t2, retain_graph=True)[0]
            self.assertLess(float(gsh_i.flatten() @ gpr_i.flatten()), 1e-6)
            self.assertLess(float(gsh_t.flatten() @ gpr_t.flatten()), 1e-6)
            self.assertLess(float((gsh_i - gsh_i @ Qs @ Qs.t()).abs().max()), 1e-5)
            self.assertLess(float((gpr_i - gpr_i @ Qp @ Qp.t()).abs().max()), 1e-5)
            # 私有坐标目标对共享块正交；全目标能量可分解。
            self.assertLess(float(((p_i @ Qp.t()) @ Qs).abs().max()), 1e-5)
            full_i = s_i @ Qs.t() + p_i @ Qp.t()
            self.assertTrue(torch.allclose(
                full_i.square().sum(1),
                (s_i @ Qs.t()).square().sum(1) + (p_i @ Qp.t()).square().sum(1),
                atol=1e-4))

    def test_eobdc_euclidean_loss_equals_full_d_mse_and_alpha_invariant(self):
        from model.optin.obdc import obdc_loss_from_head
        with tempfile.TemporaryDirectory() as td:
            bp, op_path, (gi, gt, ci, ct), Q = self._write_assets(td, 16, 4)
            head = self._head(bp, op_path, 4, 16, loss_mode='euclidean', alpha=0.25)
            head2 = self._head(bp, op_path, 4, 16, loss_mode='euclidean', alpha=9.0)
            Qs, Qp = Q[:, :4], Q[:, 4:]
            cent_i = gi - gi.mean(0, keepdim=True)
            cent_t = gt - gt.mean(0, keepdim=True)
            s_i, s_t, p_i, p_t, _, _ = head.compute_targets(
                gi[:6], gt[:6], ci[:6], ct[:6], cent_i[:6], cent_t[:6])
            z_i = torch.randn(6, 16)
            z_t = torch.randn(6, 16)
            # E-OBDC 目标 z* 固定：共享块 P_s \tilde g + 私有补块 P_p \mu_pr。
            zstar_i = s_i @ Qs.t() + p_i @ Qp.t()
            zstar_t = s_t @ Qs.t() + p_t @ Qp.t()
            exp_i = (z_i - zstar_i).pow(2).sum(dim=-1).mean() / 16.0
            exp_t = (z_t - zstar_t).pow(2).sum(dim=-1).mean() / 16.0
            exp = 0.5 * (exp_i + exp_t)
            loss, info = obdc_loss_from_head(
                head, z_i, z_t, gi[:6], gt[:6], cent_i[:6], cent_t[:6],
                ci[:6], ct[:6], training=False)
            loss_alpha9, _ = obdc_loss_from_head(
                head2, z_i, z_t, gi[:6], gt[:6], cent_i[:6], cent_t[:6],
                ci[:6], ct[:6], training=False)
            self.assertEqual(info['loss_mode'], 'euclidean')
            self.assertTrue(torch.allclose(loss, exp, atol=1e-6))
            self.assertTrue(torch.allclose(loss, loss_alpha9, atol=1e-7))
            self.assertTrue(torch.isfinite(loss))
            # 欧氏全 d 目标的最优解处 loss=0；梯度 = (z-z*)/(B*d) 且块正交。
            zero, _ = obdc_loss_from_head(
                head, zstar_i, zstar_t, gi[:6], gt[:6], cent_i[:6], cent_t[:6],
                ci[:6], ct[:6], training=False)
            self.assertLess(float(zero.detach().abs()), 1e-9)
            zi = z_i.clone().requires_grad_(True)
            zt = z_t.clone().requires_grad_(True)
            loss_g, _ = obdc_loss_from_head(
                head, zi, zt, gi[:6], gt[:6], cent_i[:6], cent_t[:6],
                ci[:6], ct[:6], training=False)
            loss_g.backward()
            exp_gi = (z_i - zstar_i) / (6.0 * 16.0)
            exp_gt = (z_t - zstar_t) / (6.0 * 16.0)
            self.assertTrue(torch.allclose(zi.grad, exp_gi, atol=1e-6))
            self.assertTrue(torch.allclose(zt.grad, exp_gt, atol=1e-6))
            gs = zi.grad @ Qs @ Qs.t()
            gp = zi.grad @ Qp @ Qp.t()
            self.assertLess(float(gs.flatten() @ gp.flatten()), 1e-10)
            self.assertTrue(torch.allclose(gs + gp, zi.grad, atol=1e-6))
            # B=1 前向良定义且停止梯度。
            g_raw = gi[:1].clone().requires_grad_(True)
            c_in = ci[:1].clone().requires_grad_(True)
            loss_b1, info_b1 = obdc_loss_from_head(
                head, torch.randn(1, 16, requires_grad=True),
                torch.randn(1, 16, requires_grad=True),
                g_raw, gt[:1], cent_i[:1], cent_t[:1], c_in, ct[:1])
            self.assertTrue(torch.isfinite(loss_b1))
            self.assertEqual(info_b1['valid_rows'], 1)
            self.assertTrue(loss_b1.requires_grad)
            loss_b1.backward()
            self.assertIsNone(g_raw.grad)
            self.assertIsNone(c_in.grad)

    def test_obdc_targets_causal_private_mean_state_and_b1(self):
        from model.optin.obdc import obdc_loss_from_head
        with tempfile.TemporaryDirectory() as td:
            bp, op_path, (gi, gt, ci, ct), Q = self._write_assets(td, 16, 4)
            head = self._head(bp, op_path, 4, 16)
            Qs, Qp = Q[:, :4], Q[:, 4:]
            cent_i = gi - gi.mean(0, keepdim=True)
            cent_t = gt - gt.mean(0, keepdim=True)
            s_i, s_t, p_i, p_t, mu_i, mu_t = head.compute_targets(
                gi, gt, ci, ct, cent_i, cent_t)
            self.assertTrue(torch.allclose(s_i, cent_i @ Qs, atol=1e-6))
            self.assertTrue(torch.allclose(s_t, cent_t @ Qs, atol=1e-6))
            self.assertTrue(torch.allclose(p_i, mu_i @ Qp, atol=1e-6))
            self.assertTrue(torch.allclose(p_t, mu_t @ Qp, atol=1e-6))
            loss, info = obdc_loss_from_head(
                head, torch.randn(48, 16), torch.randn(48, 16),
                gi, gt, cent_i, cent_t, ci, ct, training=True, center_window=200)
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(int(head.private_mean_count.item()), 1)
            self.assertTrue(torch.allclose(
                head.private_mean_image, mu_i.mean(0), atol=1e-5))
            self.assertTrue(torch.allclose(
                head.private_mean_text, mu_t.mean(0), atol=1e-5))
            _, _, p_i2, p_t2, mu_i2, mu_t2 = head.compute_targets(
                gi, gt, ci, ct, cent_i, cent_t)
            self.assertTrue(torch.allclose(
                p_i2, (mu_i2 - mu_i.mean(0, keepdim=True)) @ Qp, atol=1e-5))
            self.assertTrue(torch.allclose(
                p_t2, (mu_t2 - mu_t.mean(0, keepdim=True)) @ Qp, atol=1e-5))
            # B=1 microbatch 前向/反向与 state_dict 仅含私有均值运行状态。
            loss1, info1 = obdc_loss_from_head(
                head, torch.randn(1, 16), torch.randn(1, 16),
                gi[:1], gt[:1], cent_i[:1], cent_t[:1], ci[:1], ct[:1],
                training=True)
            self.assertTrue(torch.isfinite(loss1))
            self.assertEqual(info1['valid_rows'], 1)
            self.assertEqual(int(head.private_mean_count.item()), 2)
            sd = head.state_dict()
            self.assertEqual(
                set(sd), {'private_mean_image', 'private_mean_text',
                          'private_mean_count'})
            restored = self._head(bp, op_path, 4, 16)
            res = restored.load_state_dict(sd, strict=True)
            self.assertEqual(list(res.missing_keys), [])
            self.assertEqual(int(restored.private_mean_count.item()), 2)
            self.assertTrue(torch.allclose(
                restored.private_mean_image, head.private_mean_image))
            self.assertTrue(torch.allclose(
                restored.private_mean_text, head.private_mean_text))

    def test_obdc_fixed_model_forward_parts_contrib_and_backward(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        class DummyVision(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=16, patch_size=16)
                self.embeddings = SimpleNamespace(
                    patch_embedding=torch.nn.Linear(3 * 16 * 16, 16))
                self.scale = torch.nn.Parameter(torch.tensor(0.1))
            def forward(self, pixel_values, **kwargs):
                if pixel_values.ndim == 4:
                    b, c, h, w = pixel_values.shape
                    x = pixel_values.reshape(b, c, h // 16, 16, w // 16, 16)
                    x = x.permute(0, 2, 4, 1, 3, 5).reshape(b, -1, 3 * 16 * 16)
                else:
                    x = pixel_values
                out = self.embeddings.patch_embedding(x) * self.scale
                return SimpleNamespace(last_hidden_state=out, pooler_output=out.mean(1))
        class DummyText(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=16, max_position_embeddings=8)
                self.embed = torch.nn.Embedding(32, 16)
                self.scale = torch.nn.Parameter(torch.tensor(0.1))
            def forward(self, input_ids, attention_mask=None):
                h = self.embed(input_ids) * self.scale + 0.01
                return SimpleNamespace(last_hidden_state=h, pooler_output=h[:, -1])
        with tempfile.TemporaryDirectory() as td:
            bp, op_path, _, _ = self._write_assets(td, 16, 4)
            cfg = build_config(
                'tiny', image_size=32, patch_size=16, dim=16, hidden_dim=16,
                depth=1, heads=4, flow_heads=2, flow_depth=1, text_max_len=4,
                psi_enabled=False, anchor_frozen=True, cross_mask=False,
                flow_enabled=False, score_enabled=False, gram_anchor_weight=0.0,
                token_spectral_weight=0.0, escape_loss_weight=0.0,
                higher_order_weight=0.0, curriculum_enabled=False,
                pac_enabled=False, image_frontend='siglip2', freeze_vision=True,
                text_frontend='siglip2_text', freeze_text_tower=True,
                teacher_global_token=True, raw_teacher_mean_weight=0.0,
                raw_teacher_mean_target_center=True,
                raw_teacher_pgct_weight=0.0,
                raw_teacher_obdc_weight=1.0,
                raw_teacher_obdc_basis=bp,
                raw_teacher_obdc_operator=op_path)
            with patch('transformers.AutoConfig.from_pretrained',
                       return_value=SimpleNamespace(model_type='siglip')), \
                 patch('transformers.SiglipVisionModel.from_pretrained',
                       return_value=DummyVision()), \
                 patch('transformers.AutoModel.from_pretrained',
                       return_value=SimpleNamespace(text_model=DummyText())):
                model = MultimodalJEPA(cfg, 32)
            self.assertIsNotNone(model.obdc)
            self.assertEqual(list(model.obdc.parameters()), [])
            model.train()
            img = torch.rand(1, 3, 32, 32)
            txt = torch.tensor([[2, 7, 8, 3]])
            loss, parts, stats, contrib = model(
                img, txt, pad_id=0, mask_id=4, step=1, return_contrib=True)
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(parts['raw_teacher_obdc']))
            self.assertEqual(parts['raw_teacher_obdc_active'], 1.0)
            self.assertEqual(parts['raw_teacher_obdc_valid_rows'], 1.0)
            self.assertEqual(parts['raw_teacher_obdc_k_star'], 4.0)
            self.assertEqual(parts['raw_teacher_obdc_private_dim'], 12.0)
            self.assertEqual(parts['raw_teacher_obdc_private_mean_count'], 1.0)
            self.assertIn('loss_contrib_raw_teacher_obdc', contrib)
            self.assertAlmostEqual(
                float(contrib['loss_contrib_raw_teacher_obdc']),
                float(parts['raw_teacher_obdc'].detach()), places=5)
            loss.backward()
            self.assertTrue(all(not b.requires_grad for b in model.obdc.buffers()))
            self.assertEqual(int(model.obdc.private_mean_count.item()), 1)
            self.assertEqual(int(model.rta_target_mean_count.item()), 1)



    def test_cas_bsp_obdc_loss_updates_private_shrink_pools(self):
        """§2.2.283 集成：OBDC euclidean 损失训练时可更新两池 scale/统计。"""
        from model.encoder import SemanticAttentionPool
        from model.optin.obdc import obdc_loss_from_head
        with tempfile.TemporaryDirectory() as td:
            bp, op_path, (gi, gt, ci, ct), Q = self._write_assets(td, 16, 4)
            head = self._head(bp, op_path, 4, 16, loss_mode='euclidean')
            D = 12
            pool_i = SemanticAttentionPool(
                D, 16, block_split=True, block_split_basis=bp,
                block_split_private_shrink=True,
                block_split_shrink_warmup=1)
            pool_t = SemanticAttentionPool(
                D, 16, block_split=True, block_split_basis=bp,
                block_split_private_shrink=True,
                block_split_shrink_warmup=1)
            feat_i = torch.randn(6, 5, D, generator=torch.Generator().manual_seed(3))
            feat_t = torch.randn(6, 5, D, generator=torch.Generator().manual_seed(4))
            z_i, z_t = pool_i(feat_i), pool_t(feat_t)
            cent_i = gi - gi.mean(0, keepdim=True)
            cent_t = gt - gt.mean(0, keepdim=True)
            _, _, p_i, p_t, _, _ = head.compute_targets(
                gi[:6], gt[:6], ci[:6], ct[:6], cent_i[:6], cent_t[:6])
            raw_i = z_i.detach() @ Q[:, 4:]
            raw_t = z_t.detach() @ Q[:, 4:]
            exp_pi = float(raw_i.pow(2).sum(-1).mean() / 16)
            exp_ci = float((raw_i * p_i).sum(-1).mean() / 16)
            exp_pt = float(raw_t.pow(2).sum(-1).mean() / 16)
            exp_ct = float((raw_t * p_t).sum(-1).mean() / 16)
            loss, info = obdc_loss_from_head(
                head, z_i, z_t, gi[:6], gt[:6], cent_i[:6], cent_t[:6],
                ci[:6], ct[:6], training=True, center_window=200,
                shrink_pools=(pool_i, pool_t))
            self.assertTrue(bool(torch.isfinite(loss)))
            self.assertTrue(info['active'])
            self.assertEqual(int(pool_i.private_shrink_count), 1)
            self.assertEqual(int(pool_t.private_shrink_count), 1)
            # 第 1 次在 warmup=1 内，scale 保持 1。
            self.assertAlmostEqual(float(pool_i.private_scale), 1.0)
            self.assertAlmostEqual(float(pool_t.private_scale), 1.0)
            self.assertAlmostEqual(
                float(pool_i.private_shrink_P), exp_pi, places=6)
            self.assertAlmostEqual(
                float(pool_i.private_shrink_C), exp_ci, places=6)
            self.assertAlmostEqual(
                float(pool_t.private_shrink_P), exp_pt, places=6)
            self.assertAlmostEqual(
                float(pool_t.private_shrink_C), exp_ct, places=6)
            # 第 2 次：私有均值已被第 1 步推进，用当前目标算第 2 批统计，
            # 窗口 n=2 的 EMA 为两批均值平均；scale 应为 clip(C/P,1e-3,1)。
            _, _, p_i2, p_t2, _, _ = head.compute_targets(
                gi[:6], gt[:6], ci[:6], ct[:6], cent_i[:6], cent_t[:6])
            raw_i2 = z_i.detach() @ Q[:, 4:]
            raw_t2 = z_t.detach() @ Q[:, 4:]
            exp_pi2 = float(raw_i2.pow(2).sum(-1).mean() / 16)
            exp_ci2 = float((raw_i2 * p_i2).sum(-1).mean() / 16)
            exp_pt2 = float(raw_t2.pow(2).sum(-1).mean() / 16)
            exp_ct2 = float((raw_t2 * p_t2).sum(-1).mean() / 16)
            z_i2, z_t2 = pool_i(feat_i), pool_t(feat_t)
            loss2, _ = obdc_loss_from_head(
                head, z_i2, z_t2, gi[:6], gt[:6], cent_i[:6], cent_t[:6],
                ci[:6], ct[:6], training=True, center_window=200,
                shrink_pools=(pool_i, pool_t))
            self.assertTrue(bool(torch.isfinite(loss2)))
            self.assertEqual(int(pool_i.private_shrink_count), 2)
            self.assertEqual(int(pool_t.private_shrink_count), 2)
            exp_p_ema_i = 0.5 * (exp_pi + exp_pi2)
            exp_c_ema_i = 0.5 * (exp_ci + exp_ci2)
            exp_p_ema_t = 0.5 * (exp_pt + exp_pt2)
            exp_c_ema_t = 0.5 * (exp_ct + exp_ct2)
            exp_si = min(1.0, max(1e-3, exp_c_ema_i / (
                exp_p_ema_i + 1e-12)))
            exp_st = min(1.0, max(1e-3, exp_c_ema_t / (
                exp_p_ema_t + 1e-12)))
            self.assertAlmostEqual(
                float(pool_i.private_scale), exp_si, places=6)
            self.assertAlmostEqual(
                float(pool_t.private_scale), exp_st, places=6)
            # 后续前向私有块精确按新 scale 缩放，共享块不变。
            z_i3 = pool_i(feat_i)
            torch.testing.assert_close(
                z_i3 @ Q[:, :4],
                z_i2.detach() @ Q[:, :4], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(
                z_i3 @ Q[:, 4:],
                exp_si * (z_i2.detach() @ Q[:, 4:]), atol=1e-4, rtol=1e-4)

    def test_dc_bsp_raw_private_loss_gradient_independent_of_scale(self):
        """§2.2.284 DC-BSP：raw 私有损失与输出缩放 s 的梯度解耦。"""
        import copy
        from model.encoder import SemanticAttentionPool
        from model.optin.obdc import obdc_loss_from_head
        with tempfile.TemporaryDirectory() as td:
            bp, op_path, (gi, gt, ci, ct), _ = self._write_assets(td, 16, 4)
            head = self._head(bp, op_path, 4, 16, loss_mode='euclidean')
            D = 12
            base_i = SemanticAttentionPool(
                D, 16, block_split=True, block_split_basis=bp,
                block_split_private_shrink=True,
                block_split_shrink_warmup=0)
            base_t = SemanticAttentionPool(
                D, 16, block_split=True, block_split_basis=bp,
                block_split_private_shrink=True,
                block_split_shrink_warmup=0)
            small_i = copy.deepcopy(base_i)
            small_t = copy.deepcopy(base_t)
            small_i.private_scale.fill_(0.1)
            small_t.private_scale.fill_(0.05)
            feat_i = torch.randn(
                6, 5, D, generator=torch.Generator().manual_seed(5))
            feat_t = torch.randn(
                6, 5, D, generator=torch.Generator().manual_seed(6))
            cent_i = gi - gi.mean(0, keepdim=True)
            cent_t = gt - gt.mean(0, keepdim=True)
            z_base_i, z_base_t = base_i(feat_i), base_t(feat_t)
            z_small_i, z_small_t = small_i(feat_i), small_t(feat_t)
            loss_b, info_b = obdc_loss_from_head(
                head, z_base_i, z_base_t, gi[:6], gt[:6], cent_i[:6],
                cent_t[:6], ci[:6], ct[:6], training=False, center_window=200,
                shrink_pools=(base_i, base_t), shrink_raw_loss=True)
            loss_b.backward()
            grads_b = {
                n: p.grad.detach().clone()
                for n, p in base_i.named_parameters() if p.grad is not None}
            for p in base_i.parameters():
                p.grad = None
            for p in base_t.parameters():
                p.grad = None
            # 重新计算 small 前向，避免 base 的 backward 释放/共享图影响。
            z_small_i2, z_small_t2 = small_i(feat_i), small_t(feat_t)
            loss_s, info_s = obdc_loss_from_head(
                head, z_small_i2, z_small_t2, gi[:6], gt[:6], cent_i[:6],
                cent_t[:6], ci[:6], ct[:6], training=False, center_window=200,
                shrink_pools=(small_i, small_t), shrink_raw_loss=True)
            loss_s.backward()
            # s=0.1 下 raw 坐标还原后损失值与 unit-scale 一致；
            # 私有/共享参数梯度与输出缩放 s 无关（链式 s/s_det=1）。
            self.assertAlmostEqual(float(loss_b.detach()), float(loss_s.detach()), places=5)
            self.assertTrue(info_b['private_raw_loss_active'])
            self.assertAlmostEqual(
                float(info_b['private_raw_image']),
                float(info_b['private_calibrated_image']), places=6)
            self.assertNotAlmostEqual(
                float(info_s['private_raw_image']),
                float(info_s['private_calibrated_image']), places=4)
            self.assertAlmostEqual(
                info_s['cos_private_image'], info_b['cos_private_image'],
                places=5)
            for n, p in small_i.named_parameters():
                if p.grad is not None:
                    self.assertIn(n, grads_b)
                    torch.testing.assert_close(
                        p.grad, grads_b[n], atol=2e-4, rtol=2e-3)
            # 缺失 shrink_pools / 非 euclidean 时拒绝 raw-loss 开关。
            with self.assertRaises(ValueError):
                obdc_loss_from_head(
                    head, z_base_i, z_base_t, gi[:6], gt[:6], cent_i[:6],
                    cent_t[:6], ci[:6], ct[:6], training=False,
                    center_window=200, shrink_pools=None,
                    shrink_raw_loss=True)
            head_trace = self._head(bp, op_path, 4, 16, loss_mode='trace')
            with self.assertRaises(ValueError):
                obdc_loss_from_head(
                    head_trace, z_base_i, z_base_t, gi[:6], gt[:6],
                    cent_i[:6], cent_t[:6], ci[:6], ct[:6], training=False,
                    center_window=200, shrink_pools=(base_i, base_t),
                    shrink_raw_loss=True)


class OBDCConfigCheckpointTests(unittest.TestCase):
    def _assets(self, td, d=16, k=4):
        import os
        from model.optin.pgct import fit_pgct_operator, save_pgct_operator_file
        gi, gt, ci, ct = OBDCTests._toy(None, 48, d)
        op_path = os.path.join(td, 'op.pt')
        save_pgct_operator_file(op_path, fit_pgct_operator(gi, ci, gt, ct))
        gen = torch.Generator().manual_seed(99)
        Q, _ = torch.linalg.qr(torch.randn(d, d, generator=gen))
        bp = os.path.join(td, 'basis.pt')
        torch.save({'schema': 'jepa-bltca-basis/v1', 'dim': d,
                    'k_star': k, 'Q': Q}, bp)
        return bp, op_path, Q

    def test_obdc_config_defaults_migration_validation(self):
        import dataclasses
        from model.config import config_from_checkpoint
        cfg = build_config('tiny', dim=16)
        self.assertEqual(cfg.raw_teacher_obdc_weight, 0.0)
        self.assertEqual(cfg.raw_teacher_obdc_loss_mode, 'trace')
        self.assertEqual(cfg.raw_teacher_obdc_basis, '')
        self.assertEqual(cfg.raw_teacher_obdc_operator, '')
        self.assertEqual(cfg.raw_teacher_obdc_private_weight, 1.0)
        self.assertAlmostEqual(cfg.raw_teacher_obdc_alpha_sh_image, 0.45053377747535706)
        self.assertAlmostEqual(cfg.raw_teacher_obdc_alpha_sh_text, 0.44794657826423645)
        self.assertAlmostEqual(cfg.raw_teacher_obdc_alpha_pr_image, 0.02336377277970314)
        self.assertAlmostEqual(cfg.raw_teacher_obdc_alpha_pr_text, 0.01773877441883087)
        old = dataclasses.asdict(cfg)
        for key in list(old):
            if key.startswith('raw_teacher_obdc_'):
                del old[key]
        migrated = config_from_checkpoint(old)
        self.assertEqual(migrated.raw_teacher_obdc_weight, 0.0)
        self.assertEqual(migrated.raw_teacher_obdc_loss_mode, 'trace')
        self.assertEqual(migrated.raw_teacher_obdc_basis, '')
        with self.assertRaises(ValueError):
            build_config('tiny', raw_teacher_obdc_loss_mode='bogus')
        with self.assertRaises(ValueError):
            build_config(
                'tiny', raw_teacher_obdc_weight=1.0,
                raw_teacher_obdc_loss_mode='euclidean',
                raw_teacher_obdc_private_weight=0.5,
                raw_teacher_obdc_basis='b.pt', raw_teacher_obdc_operator='o.pt',
                teacher_global_token=True, raw_teacher_mean_target_center=True)
        eok = build_config(
            'tiny', raw_teacher_obdc_weight=1.0,
            raw_teacher_obdc_loss_mode='euclidean',
            raw_teacher_obdc_basis='b.pt', raw_teacher_obdc_operator='o.pt',
            teacher_global_token=True, raw_teacher_mean_target_center=True)
        self.assertEqual(eok.raw_teacher_obdc_loss_mode, 'euclidean')
        with self.assertRaises(ValueError):
            build_config('tiny', raw_teacher_obdc_weight=1.0)
        with self.assertRaises(ValueError):
            build_config('tiny', raw_teacher_obdc_weight=-0.1)
        with self.assertRaises(ValueError):
            build_config('tiny', raw_teacher_obdc_basis='b.pt',
                         raw_teacher_obdc_operator='o.pt',
                         raw_teacher_obdc_weight=0.0)
        with self.assertRaises(ValueError):
            build_config('tiny', raw_teacher_obdc_operator='o.pt',
                         raw_teacher_obdc_weight=1.0,
                         raw_teacher_obdc_basis='b.pt')
        with self.assertRaises(ValueError):
            build_config(
                'tiny', raw_teacher_obdc_weight=1.0,
                raw_teacher_obdc_basis='b.pt', raw_teacher_obdc_operator='o.pt',
                teacher_global_token=True, raw_teacher_mean_target_center=False)
        with self.assertRaises(ValueError):
            build_config('tiny', raw_teacher_obdc_private_weight=0.0)
        with self.assertRaises(ValueError):
            build_config('tiny', raw_teacher_obdc_alpha_pr_text=0.0)
        with self.assertRaises(ValueError):
            build_config('tiny', raw_teacher_obdc_alpha_sh_image=float('nan'))
        with self.assertRaises(ValueError):
            build_config(
                'tiny', raw_teacher_obdc_weight=1.0,
                raw_teacher_obdc_basis='b.pt', raw_teacher_obdc_operator='o.pt',
                raw_teacher_bltca_weight=1.0,
                raw_teacher_bltca_basis='b2.pt', raw_teacher_bltca_operator='o2.pt',
                teacher_global_token=True, raw_teacher_mean_target_center=True)
        ok = build_config(
            'tiny', raw_teacher_obdc_weight=1.0,
            raw_teacher_obdc_basis='b.pt', raw_teacher_obdc_operator='o.pt',
            teacher_global_token=True, raw_teacher_mean_target_center=True)
        self.assertEqual(ok.raw_teacher_obdc_weight, 1.0)

    def test_obdc_model_checkpoint_missing_allowed_and_drop_when_off(self):
        from types import SimpleNamespace
        from model.optin.obdc import OBDCHead
        with tempfile.TemporaryDirectory() as td:
            bp, op_path, Q = self._assets(td, 16, 4)
            head_cfg = SimpleNamespace(
                dim=16, raw_teacher_obdc_basis=bp,
                raw_teacher_obdc_operator=op_path,
                raw_teacher_obdc_private_weight=1.0,
                raw_teacher_obdc_alpha_sh_image=0.25,
                raw_teacher_obdc_alpha_sh_text=0.25,
                raw_teacher_obdc_alpha_pr_image=0.25,
                raw_teacher_obdc_alpha_pr_text=0.25)
            model = MultimodalJEPA(build_config('tiny', dim=16), 11)
            self.assertIsNone(model.obdc)
            model.obdc = OBDCHead(head_cfg)
            model.cfg.raw_teacher_obdc_weight = 1.0
            self.assertTrue(torch.allclose(model.obdc.basis_Qs, Q[:, :4]))
            with torch.no_grad():
                model.obdc.private_mean_image.fill_(0.3)
                model.obdc.private_mean_text.fill_(-0.2)
                model.obdc.private_mean_count.fill_(7)
            saved = model.state_dict_for_save()
            self.assertTrue(any(k.startswith('obdc.') for k in saved))
            old = {k: v for k, v in saved.items() if not k.startswith('obdc.')}
            fresh = MultimodalJEPA(build_config('tiny', dim=16), 11)
            fresh.obdc = OBDCHead(head_cfg)
            fresh.cfg.raw_teacher_obdc_weight = 1.0
            result = fresh.load_state_dict_for_restore(old)
            self.assertEqual(result.unexpected_keys, [])
            self.assertEqual(int(fresh.obdc.private_mean_count.item()), 0)
            off = MultimodalJEPA(build_config('tiny', dim=16), 11)
            self.assertIsNone(off.obdc)
            result2 = off.load_state_dict_for_restore(saved)
            self.assertEqual(result2.unexpected_keys, [])
            same = MultimodalJEPA(build_config('tiny', dim=16), 11)
            same.obdc = OBDCHead(head_cfg)
            same.cfg.raw_teacher_obdc_weight = 1.0
            same.load_state_dict_for_restore(saved)
            self.assertEqual(int(same.obdc.private_mean_count.item()), 7)
            self.assertTrue(torch.allclose(same.obdc.private_mean_image,
                                           model.obdc.private_mean_image))

    def test_bsp_sap_block_split_readout_grad_decoupling_and_param_count(self):
        """§2.2.282 BSP-SAP：块读出精确、跨块梯度近零、双 query/head 参数数恒等。"""
        import os
        from model.encoder import SemanticAttentionPool
        with tempfile.TemporaryDirectory() as td:
            d, D, k = 16, 12, 4
            gen = torch.Generator().manual_seed(7)
            Q, _ = torch.linalg.qr(torch.randn(d, d, generator=gen))
            bp = os.path.join(td, 'basis.pt')
            torch.save({'schema': 'jepa-bltca-basis/v1', 'dim': d,
                        'k_star': k, 'Q': Q}, bp)
            base = SemanticAttentionPool(D, d)
            pool = SemanticAttentionPool(D, d, block_split=True, block_split_basis=bp)
            self.assertEqual(pool.block_k_star, k)
            self.assertEqual(pool.block_private_dim, d - k)
            # 参数数：两线性头总输出维数=k+(d-k)=d（头权重相同），仅多 1 个 query 向量 D。
            n_base = sum(p.numel() for p in base.parameters())
            n_bsp = sum(p.numel() for p in pool.parameters())
            self.assertEqual(n_bsp, n_base + D)
            self.assertEqual(pool.head_shared.out_features, k)
            self.assertEqual(pool.head_private.out_features, d - k)
            self.assertEqual(set(pool.state_dict().keys()),
                             {'query_shared', 'query_private',
                              'head_shared.weight', 'head_shared.bias',
                              'head_private.weight', 'head_private.bias'})
            # 固定基 buffer 非持久：不进入 state_dict，也不参与优化。
            self.assertTrue(all(not b.requires_grad for b in pool.buffers()))
            self.assertTrue(all(torch.isfinite(b).all() for b in pool.buffers()))
            self.assertTrue(torch.allclose(pool.block_basis_Qs, Q[:, :k]))
            self.assertTrue(torch.allclose(pool.block_basis_Qp, Q[:, k:]))
            feat = torch.randn(2, 5, D, generator=gen)
            z = pool(feat)
            self.assertEqual(tuple(z.shape), (2, d))
            self.assertTrue(torch.isfinite(z).all())
            # 精确块读出：Q_s^T z = y_s、Q_p^T z = y_p。
            y_s_ref = pool.head_shared(
                pool._pool(feat, pool.query_shared))
            y_p_ref = pool.head_private(
                pool._pool(feat, pool.query_private))
            z_ref = y_s_ref @ pool.block_basis_Qs.t() + y_p_ref @ pool.block_basis_Qp.t()
            torch.testing.assert_close(z, z_ref, atol=1e-6, rtol=1e-6)
            # 共享/私有损失分别只对手分支参数产生主梯度；跨分支梯度残差仅来自
            # 有限精度正交基（<1e-5），本分支梯度非零。
            s = torch.randn(2, k, generator=gen)
            p = torch.randn(2, d - k, generator=gen)
            y_s = z @ pool.block_basis_Qs
            y_p = z @ pool.block_basis_Qp
            loss_s = 0.5 * ((y_s - s) ** 2).sum(dim=-1).mean() / d
            loss_p = 0.5 * ((y_p - p) ** 2).sum(dim=-1).mean() / d
            params = list(pool.named_parameters())
            grads_s = torch.autograd.grad(
                loss_s, [v for _, v in params], allow_unused=True, retain_graph=True)
            grads_p = torch.autograd.grad(
                loss_p, [v for _, v in params], allow_unused=True)
            for (name, _), gs, gp in zip(params, grads_s, grads_p):
                gs = torch.zeros(1) if gs is None else gs
                gp = torch.zeros(1) if gp is None else gp
                if 'shared' in name:
                    self.assertGreater(float(gs.norm()), 1e-4, name)
                    self.assertLess(float(gp.norm()), 1e-5, name)
                else:
                    self.assertGreater(float(gp.norm()), 1e-4, name)
                    self.assertLess(float(gs.norm()), 1e-5, name)
            # B=1 与组合损失反向有限、梯度落在对应分支。
            feat1 = torch.randn(1, 3, D, generator=gen)
            z1 = pool(feat1)
            loss1 = (z1 @ pool.block_basis_Qs - s[:1]).pow(2).mean() \
                + (z1 @ pool.block_basis_Qp - p[:1]).pow(2).mean()
            loss1.backward()
            for name, prm in pool.named_parameters():
                self.assertIsNotNone(prm.grad, name)
                self.assertTrue(torch.isfinite(prm.grad).all(), name)
            with self.assertRaises(ValueError):
                SemanticAttentionPool(D, d, block_split=True, block_split_basis='')

    def test_bsp_sap_config_defaults_migration_validation(self):
        import dataclasses
        from model.config import config_from_checkpoint
        cfg = build_config('tiny', dim=16)
        self.assertEqual(cfg.raw_teacher_obdc_block_split_pool, 0)
        self.assertEqual(cfg.raw_teacher_obdc_private_shrink, 0)
        self.assertEqual(cfg.raw_teacher_obdc_private_shrink_warmup, 40)
        self.assertEqual(cfg.raw_teacher_obdc_private_shrink_raw_loss, 0)
        old = dataclasses.asdict(cfg)
        for key in list(old):
            if key in ('raw_teacher_obdc_block_split_pool',
                       'raw_teacher_obdc_private_shrink',
                       'raw_teacher_obdc_private_shrink_warmup',
                       'raw_teacher_obdc_private_shrink_raw_loss'):
                del old[key]
        migrated = config_from_checkpoint(old)
        self.assertEqual(migrated.raw_teacher_obdc_block_split_pool, 0)
        self.assertEqual(migrated.raw_teacher_obdc_private_shrink, 0)
        self.assertEqual(migrated.raw_teacher_obdc_private_shrink_warmup, 40)
        self.assertEqual(migrated.raw_teacher_obdc_private_shrink_raw_loss, 0)
        common = dict(
            teacher_global_token=True, raw_teacher_mean_target_center=True,
            semantic_pool_token=True, semantic_pool_stopgrad_non_rta=True,
            native_text_no_mask=True, image_frontend='siglip2',
            text_frontend='siglip2_text',
            raw_teacher_obdc_weight=1.0, raw_teacher_obdc_loss_mode='euclidean',
            raw_teacher_obdc_basis='b.pt', raw_teacher_obdc_operator='o.pt',
            raw_teacher_obdc_block_split_pool=1)
        ok = build_config('tiny', dim=16, **common)
        self.assertEqual(ok.raw_teacher_obdc_block_split_pool, 1)
        ok_cas = build_config(
            'tiny', dim=16, **common, raw_teacher_obdc_private_shrink=1)
        self.assertEqual(ok_cas.raw_teacher_obdc_private_shrink, 1)
        ok_dc = build_config(
            'tiny', dim=16, **common, raw_teacher_obdc_private_shrink=1,
            raw_teacher_obdc_private_shrink_raw_loss=1)
        self.assertEqual(ok_dc.raw_teacher_obdc_private_shrink_raw_loss, 1)
        bad_patches = [
            {'raw_teacher_obdc_block_split_pool': 2},
            {'raw_teacher_obdc_weight': 0.0, 'raw_teacher_obdc_basis': '',
             'raw_teacher_obdc_operator': ''},
            {'raw_teacher_obdc_loss_mode': 'trace'},
            {'semantic_pool_stopgrad_non_rta': False},
            {'z_output_center': True},
            {'raw_teacher_obdc_private_shrink': 2},
            {'raw_teacher_obdc_private_shrink': 1,
             'raw_teacher_obdc_block_split_pool': 0},
            {'raw_teacher_obdc_private_shrink': 1,
             'raw_teacher_obdc_loss_mode': 'trace'},
            {'raw_teacher_obdc_private_shrink_warmup': -1},
            {'raw_teacher_obdc_private_shrink_raw_loss': 2},
            {'raw_teacher_obdc_private_shrink_raw_loss': 1},
            {'raw_teacher_obdc_private_shrink_raw_loss': 1,
             'raw_teacher_obdc_private_shrink': 1,
             'raw_teacher_obdc_loss_mode': 'trace'},
        ]
        for patch in bad_patches:
            kw = dict(common)
            kw.update(patch)
            with self.assertRaises(ValueError, msg=str(patch)):
                build_config('tiny', dim=16, **kw)
        # 关闭开关时旧路径不要求 euclidean/stopgrad。
        off = build_config(
            'tiny', dim=16, raw_teacher_obdc_weight=1.0,
            raw_teacher_obdc_loss_mode='trace',
            raw_teacher_obdc_basis='b.pt', raw_teacher_obdc_operator='o.pt',
            teacher_global_token=True, raw_teacher_mean_target_center=True)
        self.assertEqual(off.raw_teacher_obdc_block_split_pool, 0)

    def test_bsp_cli_kwargs_forward_dc_raw_loss_flag(self):
        """C862 回归：CLI 开关必须经 optin_config_kwargs 进入 cfg。

        C861/C862 曾因该字段未列入 optin_config_kwargs 而被 build_config
        静默丢弃（None 覆盖不生效），导致 DC-BSP 训练实际按 raw_loss=0 运行。
        """
        import argparse
        from training.optin.cli import add_optin_arguments, optin_config_kwargs
        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args, _ = parser.parse_known_args([
            '--raw-teacher-obdc-block-split-pool', '1',
            '--raw-teacher-obdc-private-shrink', '1',
            '--raw-teacher-obdc-private-shrink-warmup', '40',
            '--raw-teacher-obdc-private-shrink-raw-loss', '1',
            '--raw-teacher-obdc-output-center', '1'])

        class _DefaultNone:
            def __init__(self, ns):
                self._ns = ns

            def __getattr__(self, name):
                return getattr(self._ns, name, None)

        kw = optin_config_kwargs(_DefaultNone(args))
        self.assertEqual(kw.get('raw_teacher_obdc_block_split_pool'), 1)
        self.assertEqual(kw.get('raw_teacher_obdc_private_shrink'), 1)
        self.assertEqual(kw.get('raw_teacher_obdc_private_shrink_warmup'), 40)
        self.assertEqual(kw.get('raw_teacher_obdc_private_shrink_raw_loss'), 1)
        self.assertIn('raw_teacher_obdc_private_shrink_raw_loss', kw)
        self.assertEqual(kw.get('raw_teacher_obdc_output_center'), 1)
        self.assertIn('raw_teacher_obdc_output_center', kw)


    def test_ogc_dc_bsp_output_center_optin_config_migration(self):
        """§2.2.285 OGC：DC-BSP 输出规范固定显式 opt-in 默认/迁移/正负校验。"""
        import dataclasses
        from model.config import config_from_checkpoint
        cfg = build_config('tiny', dim=16)
        self.assertEqual(cfg.raw_teacher_obdc_output_center, 0)
        old = dataclasses.asdict(cfg)
        old.pop('raw_teacher_obdc_output_center', None)
        self.assertEqual(
            config_from_checkpoint(old).raw_teacher_obdc_output_center, 0)
        common = dict(
            teacher_global_token=True, raw_teacher_mean_target_center=True,
            semantic_pool_token=True, semantic_pool_stopgrad_non_rta=True,
            native_text_no_mask=True, image_frontend='siglip2',
            text_frontend='siglip2_text',
            raw_teacher_obdc_weight=1.0, raw_teacher_obdc_loss_mode='euclidean',
            raw_teacher_obdc_basis='b.pt', raw_teacher_obdc_operator='o.pt',
            raw_teacher_obdc_block_split_pool=1,
            raw_teacher_obdc_private_shrink=1,
            raw_teacher_obdc_private_shrink_raw_loss=1)
        ok = build_config(
            'tiny', dim=16, **common, z_output_center=True,
            raw_teacher_obdc_output_center=1)
        self.assertEqual(ok.raw_teacher_obdc_output_center, 1)
        self.assertTrue(ok.z_output_center)
        self.assertTrue(ok.raw_teacher_mean_target_center)
        bads = [
            {'z_output_center': True},
            {'raw_teacher_obdc_output_center': 1},
            {'raw_teacher_obdc_output_center': 2},
            {'raw_teacher_obdc_output_center': 1, 'z_output_center': True,
             'raw_teacher_obdc_block_split_pool': 0},
            {'raw_teacher_obdc_output_center': 1, 'z_output_center': True,
             'raw_teacher_obdc_weight': 0.0},
            {'raw_teacher_obdc_output_center': 1, 'z_output_center': True,
             'raw_teacher_mean_weight': 1.0},
            {'raw_teacher_obdc_output_center': 1, 'z_output_center': True,
             'semantic_pool_stopgrad_non_rta': False},
        ]
        for patch in bads:
            kw = dict(common)
            kw.update(patch)
            with self.assertRaises(ValueError, msg=str(patch)):
                build_config('tiny', dim=16, **kw)


    def test_cas_bsp_scalar_calibration_block_invariance_and_checkpoint(self):
        """§2.2.283 CAS-BSP：热身/clamp/OLS 更新、块读出不变、梯度解耦与恢复。"""
        import os
        from model.encoder import SemanticAttentionPool
        with tempfile.TemporaryDirectory() as td:
            d, D, k = 16, 12, 4
            gen = torch.Generator().manual_seed(11)
            Q, _ = torch.linalg.qr(torch.randn(d, d, generator=gen))
            bp = os.path.join(td, 'basis.pt')
            torch.save({'schema': 'jepa-bltca-basis/v1', 'dim': d,
                        'k_star': k, 'Q': Q}, bp)
            pool = SemanticAttentionPool(
                D, d, block_split=True, block_split_basis=bp,
                block_split_private_shrink=True,
                block_split_shrink_warmup=2)
            self.assertTrue(pool.private_shrink)
            self.assertIn('private_scale', pool.state_dict())
            for name in ('private_shrink_P', 'private_shrink_C',
                         'private_shrink_T', 'private_shrink_count'):
                self.assertIn(name, pool.state_dict())
            base = SemanticAttentionPool(D, d, block_split=True,
                                         block_split_basis=bp)
            self.assertEqual(
                sum(p.numel() for p in pool.parameters()),
                sum(p.numel() for p in base.parameters()))
            # 参数数不变、无额外可训练参数；尺度/统计均为 buffer。
            raw = torch.randn(3, d - k, generator=gen)
            target = 0.5 * raw + 0.5 * torch.randn(
                3, d - k, generator=gen)
            expected_p = float(raw.pow(2).sum(-1).mean() / d)
            expected_c = float((raw * target).sum(-1).mean() / d)
            expected_t = float(target.pow(2).sum(-1).mean() / d)
            # 热身两次（warmup=2）：scale 保持 1，统计累计相同 batch。
            for _ in range(2):
                pool.update_private_shrink(raw, target, window=200)
                self.assertAlmostEqual(float(pool.private_scale), 1.0)
            self.assertEqual(int(pool.private_shrink_count), 2)
            self.assertAlmostEqual(
                float(pool.private_shrink_P), expected_p, places=6)
            self.assertAlmostEqual(
                float(pool.private_shrink_C), expected_c, places=6)
            self.assertAlmostEqual(
                float(pool.private_shrink_T), expected_t, places=6)
            # 第 3 次调用离开热身：s=clip(C/P,1e-3,1)（同 batch 窗口均值不变）。
            pool.update_private_shrink(raw, target, window=200)
            expected_s = min(1.0, max(1e-3, expected_c / (
                expected_p + 1e-12)))
            self.assertAlmostEqual(
                float(pool.private_scale), expected_s, places=6)
            self.assertGreater(expected_s, 1e-3)
            self.assertLessEqual(expected_s, 1.0)
            # 负相关/零相关被 floor 限制在 1e-3（仍可保持私有梯度流）。
            p2 = SemanticAttentionPool(
                D, d, block_split=True, block_split_basis=bp,
                block_split_private_shrink=True,
                block_split_shrink_warmup=0)
            p2.update_private_shrink(
                torch.ones(2, d - k), -torch.ones(2, d - k))
            self.assertAlmostEqual(float(p2.private_scale), 1e-3)
            # 正但 >1 的 C/P 被上界截为 1。
            p3 = SemanticAttentionPool(
                D, d, block_split=True, block_split_basis=bp,
                block_split_private_shrink=True,
                block_split_shrink_warmup=0)
            p3.update_private_shrink(
                torch.ones(2, d - k), 2.0 * torch.ones(2, d - k))
            self.assertAlmostEqual(float(p3.private_scale), 1.0)
            # 块读出：共享块不受私有 scale 影响，私有块精确按 scale 缩放。
            Qs = pool.block_basis_Qs
            Qp = pool.block_basis_Qp
            feat = torch.randn(2, 5, D, generator=gen)
            pool.private_scale.fill_(0.37)
            z_scaled = pool(feat)
            y_s_ref = pool.head_shared(pool._pool(feat, pool.query_shared))
            y_p_ref = pool.head_private(pool._pool(feat, pool.query_private))
            torch.testing.assert_close(
                z_scaled @ Qs, y_s_ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(
                z_scaled @ Qp, 0.37 * y_p_ref, atol=1e-5, rtol=1e-5)
            pool.private_scale.fill_(1.0)
            z_one = pool(feat)
            torch.testing.assert_close(
                z_scaled @ Qs, z_one @ Qs, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(
                z_scaled @ Qp, 0.37 * (z_one @ Qp), atol=1e-5, rtol=1e-5)
            # 梯度解耦在标量乘法下仍成立（s=0.5，私有梯度被 s² 缩放但分流）。
            pool.private_scale.fill_(0.5)
            z = pool(feat)
            s_tgt = torch.randn(2, k, generator=gen)
            p_tgt = torch.randn(2, d - k, generator=gen)
            loss_s = 0.5 * ((z @ Qs - s_tgt).pow(2).sum(-1).mean()) / d
            loss_p = 0.5 * ((z @ Qp - p_tgt).pow(2).sum(-1).mean()) / d
            params = list(pool.named_parameters())
            grads_s = torch.autograd.grad(
                loss_s, [v for _, v in params], allow_unused=True,
                retain_graph=True)
            grads_p = torch.autograd.grad(
                loss_p, [v for _, v in params], allow_unused=True)
            for (name, _), gs, gp in zip(params, grads_s, grads_p):
                gs = torch.zeros(1) if gs is None else gs
                gp = torch.zeros(1) if gp is None else gp
                if 'shared' in name:
                    self.assertGreater(float(gs.norm()), 1e-5, name)
                    self.assertLess(float(gp.norm()), 1e-5, name)
                else:
                    self.assertGreater(float(gp.norm()), 1e-5, name)
                    self.assertLess(float(gs.norm()), 1e-5, name)
            # 同一训练步：前向保存 scale 快照后在线更新 buffer，反向不得报
            # inplace/version 错误，且私有头仍获得梯度。
            pool.zero_grad(set_to_none=True)
            pool.private_scale.fill_(0.7)
            z_buf = pool(feat)
            loss_buf = z_buf.pow(2).mean()
            pool.update_private_shrink(raw, target, window=200)
            loss_buf.backward()
            self.assertIsNotNone(pool.head_private.weight.grad)
            self.assertTrue(torch.isfinite(
                pool.head_private.weight.grad).all())
            # 持久状态保存/恢复后前向与 scale 一致。
            sd = pool.state_dict()
            pool2 = SemanticAttentionPool(
                D, d, block_split=True, block_split_basis=bp,
                block_split_private_shrink=True,
                block_split_shrink_warmup=2)
            pool2.load_state_dict(sd)
            self.assertAlmostEqual(
                float(pool2.private_scale), float(pool.private_scale))
            self.assertEqual(int(pool2.private_shrink_count),
                             int(pool.private_shrink_count))
            torch.testing.assert_close(pool2(feat), pool(feat))
            with self.assertRaises(ValueError):
                SemanticAttentionPool(
                    D, d, block_split=False,
                    block_split_private_shrink=True)
            with self.assertRaises(ValueError):
                SemanticAttentionPool(
                    D, d, block_split=True, block_split_basis=bp,
                    block_split_private_shrink=True,
                    block_split_shrink_warmup=-1)

    def test_core_ms_config_migration_validation_and_cli(self):
        """§2.2.287 CORE-MS：默认关、旧 ckpt 迁移、互斥校验与 CLI 透传。"""
        import argparse
        import dataclasses
        from model.config import config_from_checkpoint
        from training.optin.cli import add_optin_arguments, optin_config_kwargs
        cfg = build_config('tiny', dim=16)
        self.assertFalse(cfg.semantic_core_residual)
        old = dataclasses.asdict(cfg)
        old.pop('semantic_core_residual', None)
        self.assertFalse(config_from_checkpoint(old).semantic_core_residual)
        common = dict(
            teacher_global_token=True, raw_teacher_mean_target_center=True,
            semantic_pool_token=True, semantic_pool_stopgrad_non_rta=True,
            native_text_no_mask=True, image_frontend='siglip2',
            text_frontend='siglip2_text', raw_teacher_mean_weight=1.0)
        ok = build_config('tiny', dim=16, **common, semantic_core_residual=True)
        self.assertTrue(ok.semantic_core_residual)
        for patch in ({'semantic_pool_token': False},
                      {'semantic_pool_stopgrad_non_rta': False}):
            kw = dict(common)
            kw.update(patch)
            with self.assertRaises(ValueError, msg=str(patch)):
                build_config('tiny', dim=16, **kw, semantic_core_residual=True)
        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args, _ = parser.parse_known_args(['--semantic-core-residual', '1'])

        class _DefaultNone:
            def __init__(self, ns):
                self._ns = ns

            def __getattr__(self, name):
                return getattr(self._ns, name, None)

        kw = optin_config_kwargs(_DefaultNone(args))
        self.assertIn('semantic_core_residual', kw)
        self.assertTrue(kw.get('semantic_core_residual'))

    def test_qlr_sap_config_migration_validation_cli_and_lr_groups(self):
        """§2.2.288 QLR-SAP：默认关、迁移/校验/CLI 与 query 独立 lr 组。"""
        import argparse
        import dataclasses
        from types import SimpleNamespace
        from model.config import config_from_checkpoint
        from training.optin.cli import add_optin_arguments, optin_config_kwargs
        from training.train import make_optimizer
        cfg = build_config('tiny', dim=16)
        self.assertEqual(cfg.semantic_pool_query_lr_scale, 0.0)
        old = dataclasses.asdict(cfg)
        old.pop('semantic_pool_query_lr_scale', None)
        self.assertEqual(
            config_from_checkpoint(old).semantic_pool_query_lr_scale, 0.0)
        common = dict(
            teacher_global_token=True, raw_teacher_mean_target_center=True,
            semantic_pool_token=True, semantic_pool_stopgrad_non_rta=True,
            native_text_no_mask=True, image_frontend='siglip2',
            text_frontend='siglip2_text', raw_teacher_mean_weight=1.0)
        ok = build_config('tiny', dim=16, **common,
                          semantic_pool_query_lr_scale=50.0)
        self.assertEqual(ok.semantic_pool_query_lr_scale, 50.0)
        with self.assertRaises(ValueError):
            build_config('tiny', dim=16, **common,
                         semantic_pool_query_lr_scale=-1.0)
        kw_no_pool = dict(common)
        kw_no_pool['semantic_pool_token'] = False
        with self.assertRaises(ValueError):
            build_config('tiny', dim=16, **kw_no_pool,
                         semantic_pool_query_lr_scale=50.0)
        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args, _ = parser.parse_known_args(
            ['--semantic-pool-query-lr-scale', '50'])

        class _DefaultNone:
            def __init__(self, ns):
                self._ns = ns

            def __getattr__(self, name):
                return getattr(self._ns, name, None)

        kw = optin_config_kwargs(_DefaultNone(args))
        self.assertIn('semantic_pool_query_lr_scale', kw)
        self.assertEqual(kw.get('semantic_pool_query_lr_scale'), 50.0)

        class _FakePool(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.query = torch.nn.Parameter(torch.ones(4))
                self.head = torch.nn.Linear(4, 2)

        class _FakeModel:
            def __init__(self, q_scale):
                self.cfg = SimpleNamespace(
                    pac_enabled=False, semantic_pool_lr_scale=10.0,
                    semantic_pool_query_lr_scale=q_scale,
                    decoder_cross_attn_lr_scale=1.0)
                self._pool_i = _FakePool()
                self._pool_t = _FakePool()
                self.image_online = SimpleNamespace(
                    semantic_pool=self._pool_i,
                    semantic_core_residual=None)
                self.text_online = SimpleNamespace(
                    semantic_pool=self._pool_t,
                    semantic_core_residual=None)
                self.text_decoder = None

            def parameters(self):
                return iter(list(self._pool_i.parameters()) +
                            list(self._pool_t.parameters()))

        m = _FakeModel(50.0)
        opt = make_optimizer(m, lr=2e-4, optim='adamw', weight_decay=0.0)
        groups = {g.get('name'): g for g in opt.param_groups}
        self.assertIn('semantic_pool_query', groups)
        self.assertEqual(groups['semantic_pool_query']['lr'], 2e-4 * 50.0)
        self.assertEqual(groups['semantic_pool']['lr'], 2e-4 * 10.0)
        q_ids = {id(m._pool_i.query), id(m._pool_t.query)}
        q_group_ids = {id(p) for p in groups['semantic_pool_query']['params']}
        self.assertEqual(q_group_ids, q_ids)
        sp_group_ids = {id(p) for p in groups['semantic_pool']['params']}
        self.assertFalse(q_ids & sp_group_ids)
        self.assertIn(id(m._pool_i.head.weight), sp_group_ids)
        m0 = _FakeModel(0.0)
        opt0 = make_optimizer(m0, lr=2e-4, optim='adamw', weight_decay=0.0)
        names0 = {g.get('name') for g in opt0.param_groups}
        self.assertNotIn('semantic_pool_query', names0)
        g0 = {g.get('name'): g for g in opt0.param_groups}
        self.assertEqual(g0['semantic_pool']['lr'], 2e-4 * 10.0)

    def test_rsra_reader_source_residual_config_migration_cli_and_invariance(self):
        """§2.2.289 RSRA：默认关、迁移/校验/CLI、零新参数与源平移不变。"""
        import argparse
        import dataclasses
        from model.config import config_from_checkpoint
        from model.representation import CrossModalReader
        from training.optin.cli import add_optin_arguments, optin_config_kwargs
        cfg = build_config('tiny', dim=16)
        self.assertFalse(cfg.reader_source_residual)
        old = dataclasses.asdict(cfg)
        old.pop('reader_source_residual', None)
        self.assertFalse(
            config_from_checkpoint(old).reader_source_residual)
        ok = build_config('tiny', dim=16, reader_source_residual=True)
        self.assertTrue(ok.reader_source_residual)
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, reader_source_residual=True,
                cross_txt_reader='relation_field')
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, reader_source_residual=True,
                cross_text_source_view='centered')
        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args, _ = parser.parse_known_args(['--reader-source-residual', '1'])

        class _DefaultNone:
            def __init__(self, ns):
                self._ns = ns

            def __getattr__(self, name):
                return getattr(self._ns, name, None)

        kw = optin_config_kwargs(_DefaultNone(args))
        self.assertIn('reader_source_residual', kw)
        self.assertTrue(kw.get('reader_source_residual'))

        torch.manual_seed(11)
        off = CrossModalReader(16, 4, mlp_ratio=2).eval()
        torch.manual_seed(11)
        on = CrossModalReader(
            16, 4, mlp_ratio=2, source_residual=True).eval()
        self.assertEqual(set(off.state_dict()), set(on.state_dict()))
        self.assertEqual(
            sum(p.numel() for p in off.parameters()),
            sum(p.numel() for p in on.parameters()))
        on.load_state_dict(off.state_dict())
        torch.manual_seed(12)
        q = torch.randn(2, 3, 16)
        src = torch.randn(2, 5, 16)
        sv = torch.tensor(
            [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
        qv = torch.ones(2, 3, dtype=torch.bool)
        c = torch.randn(1, 1, 16)
        w = sv.float().unsqueeze(-1)
        mean = (src * w).sum(1, keepdim=True) / w.sum(
            dim=1, keepdim=True).clamp_min(1.0)
        with torch.no_grad():
            y_off = off(q, src, q_valid=qv, source_valid=sv)
            y_on = on(q, src, q_valid=qv, source_valid=sv)
            y_on_shift = on(q, src + c, q_valid=qv, source_valid=sv)
            y_ref = off(q, src - mean, q_valid=qv, source_valid=sv)
            y_off_shift = off(q, src + c, q_valid=qv, source_valid=sv)
            self.assertTrue(torch.allclose(y_on, y_on_shift, atol=2e-5, rtol=2e-5))
            self.assertTrue(torch.allclose(y_on, y_ref, atol=2e-5, rtol=2e-5))
            self.assertFalse(torch.allclose(y_off, y_off_shift, atol=1e-6))
            y_none = on(q, src, q_valid=qv, source_valid=None)
            y_ref_none = off(
                q, src - src.mean(1, keepdim=True),
                q_valid=qv, source_valid=None)
            self.assertTrue(
                torch.allclose(y_none, y_ref_none, atol=2e-5, rtol=2e-5))
            y0 = on(q, src, q_valid=qv, source_valid=torch.zeros_like(sv))
            self.assertTrue(torch.isfinite(y0).all())
            self.assertEqual(float(y0.abs().max()), 0.0)
        on.train()
        y = on(q, src, q_valid=qv, source_valid=sv)
        y.pow(2).mean().backward()
        for p in on.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_dskr_decoder_source_key_residual_config_migration_cli_and_invariance(self):
        """§2.2.291 DSKR：默认关、迁移/校验/CLI、零新参数、K 残差平移与 none no-op。"""
        import argparse
        import dataclasses
        from model.config import config_from_checkpoint
        from model.decoder import SourceCrossAttention, TextDecoder
        from training.optin.cli import add_optin_arguments, optin_config_kwargs
        cfg = build_config('tiny', dim=16)
        self.assertFalse(cfg.decoder_source_key_residual)
        old = dataclasses.asdict(cfg)
        old.pop('decoder_source_key_residual', None)
        self.assertFalse(
            config_from_checkpoint(old).decoder_source_key_residual)
        ok = build_config(
            'tiny', dim=16, decoder_source_key_residual=True,
            decoder_source_cross_attn=True, decoder_cross_attn_qk_norm='cosine')
        self.assertTrue(ok.decoder_source_key_residual)
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, decoder_source_key_residual=True,
                decoder_source_cross_attn=False, decoder_cross_attn_qk_norm='cosine')
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, decoder_source_key_residual=True,
                decoder_source_cross_attn=True, decoder_cross_attn_qk_norm='none')
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, decoder_source_key_residual=True,
                decoder_source_cross_attn=True, decoder_cross_attn_qk_norm='cosine',
                decoder_source_value_residual=True)
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, decoder_source_key_residual=True,
                decoder_source_cross_attn=True, decoder_cross_attn_qk_norm='cosine',
                decoder_source_content_line=True)
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, decoder_source_key_residual=True,
                decoder_source_cross_attn=True, decoder_cross_attn_qk_norm='cosine',
                decoder_cross_attn_msg_ratio_cap=0.1)
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, decoder_source_key_residual=True,
                decoder_source_cross_attn=True, decoder_cross_attn_qk_norm='cosine',
                decoder_cross_attn_bounded_linear=True)
        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args, _ = parser.parse_known_args([
            '--decoder-source-key-residual', '1'])

        class _DefaultNone:
            def __init__(self, ns):
                self._ns = ns

            def __getattr__(self, name):
                return getattr(self._ns, name, None)

        kw = optin_config_kwargs(_DefaultNone(args))
        self.assertIn('decoder_source_key_residual', kw)
        self.assertTrue(kw.get('decoder_source_key_residual'))

        torch.manual_seed(31)
        off = SourceCrossAttention(
            16, 4, gate_init=0.5, out_std=0.02, qk_norm='cosine',
            bound_out_unit=True).eval()
        torch.manual_seed(31)
        on = SourceCrossAttention(
            16, 4, gate_init=0.5, out_std=0.02, qk_norm='cosine',
            bound_out_unit=True, key_residual=True).eval()
        self.assertEqual(set(off.state_dict()), set(on.state_dict()))
        self.assertEqual(
            sum(p.numel() for p in off.parameters()),
            sum(p.numel() for p in on.parameters()))
        self.assertFalse(off.key_residual)
        self.assertTrue(on.key_residual)
        on.load_state_dict(off.state_dict())
        torch.manual_seed(32)
        h = torch.randn(2, 3, 16)
        src = torch.randn(2, 5, 16)
        sv = torch.tensor(
            [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
        c = torch.randn(1, 1, 16)
        with torch.no_grad():
            y_off = off(h, src, sv)
            y_on = on(h, src, sv)
            y_on_shift = on(h, src + c, sv)
            y_off_shift = off(h, src + c, sv)
            self.assertFalse(torch.allclose(
                y_on, y_off, atol=1e-6))
            self.assertFalse(torch.allclose(
                y_off, y_off_shift, atol=1e-6))
            # DSKR 下余弦 K 残差平移不变→权重不变，V 完整→输出平移为常量
            # gate*O(W_v c)；按构造计算 W_v c 并对全部 query 行/batch 比较。
            _, v0 = on.kv_proj(src).chunk(2, dim=-1)
            _, v1 = on.kv_proj(src + c).chunk(2, dim=-1)
            wv_c = (v1 - v0)[0, 0]
            wo = on.out_proj.weight.float()
            wo = wo / wo.norm().clamp_min(1e-6)
            expected_shift = on.gate.float() * torch.nn.functional.linear(
                wv_c.float().unsqueeze(0), wo).squeeze(0)
            got_shift = y_on_shift.float() - y_on.float()
            self.assertTrue(torch.allclose(
                got_shift,
                expected_shift.view(1, 1, -1).expand_as(got_shift),
                atol=2e-5, rtol=2e-5))
            # source_valid=None（全有效）同样满足 K 残差平移不变/常量等变
            y_none = on(h, src, None)
            y_none_shift = on(h, src + c, None)
            got_none_shift = y_none_shift.float() - y_none.float()
            self.assertTrue(torch.allclose(
                got_none_shift,
                expected_shift.view(1, 1, -1).expand_as(got_none_shift),
                atol=2e-5, rtol=2e-5))
            y0 = on(h, src, torch.zeros_like(sv))
            self.assertTrue(torch.isfinite(y0).all())
            self.assertTrue(torch.allclose(y0, h, atol=1e-6, rtol=1e-6))
        # qk_norm='none' 下 K 去均值只平移 logits，attention 权重/输出与默认相同
        off_none = SourceCrossAttention(
            16, 4, gate_init=0.5, out_std=0.02, qk_norm='none').eval()
        on_none = SourceCrossAttention(
            16, 4, gate_init=0.5, out_std=0.02, qk_norm='none',
            key_residual=True).eval()
        on_none.load_state_dict(off_none.state_dict())
        with torch.no_grad():
            y_off_none = off_none(h, src, sv)
            y_on_none = on_none(h, src, sv)
            self.assertTrue(torch.allclose(
                y_off_none, y_on_none, atol=1e-6, rtol=1e-6))
        # TextDecoder 接线与 state_dict/参数量不变
        torch.manual_seed(33)
        dec_off = TextDecoder(
            11, 4, 16, 4, depth=1, backbone='transformer', attn_layers=1,
            source_cross_attn=True, source_qk_norm='cosine',
            source_bound_out_unit=True)
        torch.manual_seed(33)
        dec_on = TextDecoder(
            11, 4, 16, 4, depth=1, backbone='transformer', attn_layers=1,
            source_cross_attn=True, source_qk_norm='cosine',
            source_bound_out_unit=True, source_key_residual=True)
        self.assertFalse(dec_off.source_cross_attn.key_residual)
        self.assertTrue(dec_on.source_cross_attn.key_residual)
        self.assertEqual(set(dec_off.state_dict()), set(dec_on.state_dict()))
        self.assertEqual(
            sum(p.numel() for p in dec_off.parameters()),
            sum(p.numel() for p in dec_on.parameters()))
        on.train()
        y = on(h, src, sv)
        y.pow(2).mean().backward()
        for p in on.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_dskr_decoder_source_key_residual_config_migration_cli_and_invariance(self):
        """§2.2.291 DSKR：默认关、迁移/校验/CLI、零新参数、K 残差平移与 none no-op。"""
        import argparse
        import dataclasses
        from model.config import config_from_checkpoint
        from model.decoder import SourceCrossAttention, TextDecoder
        from training.optin.cli import add_optin_arguments, optin_config_kwargs
        cfg = build_config('tiny', dim=16)
        self.assertFalse(cfg.decoder_source_key_residual)
        old = dataclasses.asdict(cfg)
        old.pop('decoder_source_key_residual', None)
        self.assertFalse(
            config_from_checkpoint(old).decoder_source_key_residual)
        ok = build_config(
            'tiny', dim=16, decoder_source_key_residual=True,
            decoder_source_cross_attn=True, decoder_cross_attn_qk_norm='cosine')
        self.assertTrue(ok.decoder_source_key_residual)
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, decoder_source_key_residual=True,
                decoder_source_cross_attn=False, decoder_cross_attn_qk_norm='cosine')
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, decoder_source_key_residual=True,
                decoder_source_cross_attn=True, decoder_cross_attn_qk_norm='none')
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, decoder_source_key_residual=True,
                decoder_source_cross_attn=True, decoder_cross_attn_qk_norm='cosine',
                decoder_source_value_residual=True)
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, decoder_source_key_residual=True,
                decoder_source_cross_attn=True, decoder_cross_attn_qk_norm='cosine',
                decoder_source_content_line=True)
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, decoder_source_key_residual=True,
                decoder_source_cross_attn=True, decoder_cross_attn_qk_norm='cosine',
                decoder_cross_attn_msg_ratio_cap=0.1)
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, decoder_source_key_residual=True,
                decoder_source_cross_attn=True, decoder_cross_attn_qk_norm='cosine',
                decoder_cross_attn_bounded_linear=True)
        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args, _ = parser.parse_known_args([
            '--decoder-source-key-residual', '1'])

        class _DefaultNone:
            def __init__(self, ns):
                self._ns = ns

            def __getattr__(self, name):
                return getattr(self._ns, name, None)

        kw = optin_config_kwargs(_DefaultNone(args))
        self.assertIn('decoder_source_key_residual', kw)
        self.assertTrue(kw.get('decoder_source_key_residual'))

        torch.manual_seed(31)
        off = SourceCrossAttention(
            16, 4, gate_init=0.5, out_std=0.02, qk_norm='cosine',
            bound_out_unit=True).eval()
        torch.manual_seed(31)
        on = SourceCrossAttention(
            16, 4, gate_init=0.5, out_std=0.02, qk_norm='cosine',
            bound_out_unit=True, key_residual=True).eval()
        self.assertEqual(set(off.state_dict()), set(on.state_dict()))
        self.assertEqual(
            sum(p.numel() for p in off.parameters()),
            sum(p.numel() for p in on.parameters()))
        self.assertFalse(off.key_residual)
        self.assertTrue(on.key_residual)
        on.load_state_dict(off.state_dict())
        torch.manual_seed(32)
        h = torch.randn(2, 3, 16)
        src = torch.randn(2, 5, 16)
        sv = torch.tensor(
            [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
        c = torch.randn(1, 1, 16)
        with torch.no_grad():
            y_off = off(h, src, sv)
            y_on = on(h, src, sv)
            y_on_shift = on(h, src + c, sv)
            y_off_shift = off(h, src + c, sv)
            self.assertFalse(torch.allclose(
                y_on, y_off, atol=1e-6))
            self.assertFalse(torch.allclose(
                y_off, y_off_shift, atol=1e-6))
            # DSKR 下余弦 K 残差平移不变→权重不变，V 完整→输出平移为常量
            # gate*O(W_v c)；按构造计算 W_v c 并对全部 query 行/batch 比较。
            _, v0 = on.kv_proj(src).chunk(2, dim=-1)
            _, v1 = on.kv_proj(src + c).chunk(2, dim=-1)
            wv_c = (v1 - v0)[0, 0]
            wo = on.out_proj.weight.float()
            wo = wo / wo.norm().clamp_min(1e-6)
            expected_shift = on.gate.float() * torch.nn.functional.linear(
                wv_c.float().unsqueeze(0), wo).squeeze(0)
            got_shift = y_on_shift.float() - y_on.float()
            self.assertTrue(torch.allclose(
                got_shift,
                expected_shift.view(1, 1, -1).expand_as(got_shift),
                atol=2e-5, rtol=2e-5))
            # source_valid=None（全有效）同样满足 K 残差平移不变/常量等变
            y_none = on(h, src, None)
            y_none_shift = on(h, src + c, None)
            got_none_shift = y_none_shift.float() - y_none.float()
            self.assertTrue(torch.allclose(
                got_none_shift,
                expected_shift.view(1, 1, -1).expand_as(got_none_shift),
                atol=2e-5, rtol=2e-5))
            y0 = on(h, src, torch.zeros_like(sv))
            self.assertTrue(torch.isfinite(y0).all())
            self.assertTrue(torch.allclose(y0, h, atol=1e-6, rtol=1e-6))
        # qk_norm='none' 下 K 去均值只平移 logits，attention 权重/输出与默认相同
        off_none = SourceCrossAttention(
            16, 4, gate_init=0.5, out_std=0.02, qk_norm='none').eval()
        on_none = SourceCrossAttention(
            16, 4, gate_init=0.5, out_std=0.02, qk_norm='none',
            key_residual=True).eval()
        on_none.load_state_dict(off_none.state_dict())
        with torch.no_grad():
            y_off_none = off_none(h, src, sv)
            y_on_none = on_none(h, src, sv)
            self.assertTrue(torch.allclose(
                y_off_none, y_on_none, atol=1e-6, rtol=1e-6))
        # TextDecoder 接线与 state_dict/参数量不变
        torch.manual_seed(33)
        dec_off = TextDecoder(
            11, 4, 16, 4, depth=1, backbone='transformer', attn_layers=1,
            source_cross_attn=True, source_qk_norm='cosine',
            source_bound_out_unit=True)
        torch.manual_seed(33)
        dec_on = TextDecoder(
            11, 4, 16, 4, depth=1, backbone='transformer', attn_layers=1,
            source_cross_attn=True, source_qk_norm='cosine',
            source_bound_out_unit=True, source_key_residual=True)
        self.assertFalse(dec_off.source_cross_attn.key_residual)
        self.assertTrue(dec_on.source_cross_attn.key_residual)
        self.assertEqual(set(dec_off.state_dict()), set(dec_on.state_dict()))
        self.assertEqual(
            sum(p.numel() for p in dec_off.parameters()),
            sum(p.numel() for p in dec_on.parameters()))
        on.train()
        y = on(h, src, sv)
        y.pow(2).mean().backward()
        n_grad = 0
        for p in on.parameters():
            if not p.requires_grad or p.grad is None:
                continue
            n_grad += 1
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreaterEqual(n_grad, 4)

    def test_dsvr_decoder_source_value_residual_config_migration_cli_and_invariance(self):
        """§2.2.290 DSVR：默认关、迁移/校验/CLI、零新参数、V 残差与常量差。"""
        import argparse
        import dataclasses
        from model.config import config_from_checkpoint
        from model.decoder import SourceCrossAttention, TextDecoder
        from training.optin.cli import add_optin_arguments, optin_config_kwargs
        cfg = build_config('tiny', dim=16)
        self.assertFalse(cfg.decoder_source_value_residual)
        old = dataclasses.asdict(cfg)
        old.pop('decoder_source_value_residual', None)
        self.assertFalse(
            config_from_checkpoint(old).decoder_source_value_residual)
        ok = build_config(
            'tiny', dim=16, decoder_source_value_residual=True)
        self.assertTrue(ok.decoder_source_value_residual)
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, decoder_source_value_residual=True,
                decoder_source_cross_attn=False)
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, decoder_source_value_residual=True,
                decoder_source_content_line=True,
                decoder_cross_attn_bounded_linear=True,
                decoder_cross_attn_qk_norm='cosine')
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, decoder_source_value_residual=True,
                decoder_cross_attn_msg_ratio_cap=0.1)
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, decoder_source_value_residual=True,
                decoder_cross_attn_bounded_linear=True)
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, decoder_source_value_residual=True,
                reader_source_residual=True)
        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args, _ = parser.parse_known_args([
            '--decoder-source-value-residual', '1'])

        class _DefaultNone:
            def __init__(self, ns):
                self._ns = ns

            def __getattr__(self, name):
                return getattr(self._ns, name, None)

        kw = optin_config_kwargs(_DefaultNone(args))
        self.assertIn('decoder_source_value_residual', kw)
        self.assertTrue(kw.get('decoder_source_value_residual'))

        torch.manual_seed(21)
        off = SourceCrossAttention(
            16, 4, gate_init=0.5, out_std=0.02, qk_norm='none').eval()
        torch.manual_seed(21)
        on = SourceCrossAttention(
            16, 4, gate_init=0.5, out_std=0.02, qk_norm='none',
            value_residual=True).eval()
        self.assertEqual(set(off.state_dict()), set(on.state_dict()))
        self.assertEqual(
            sum(p.numel() for p in off.parameters()),
            sum(p.numel() for p in on.parameters()))
        on.load_state_dict(off.state_dict())
        torch.manual_seed(22)
        h = torch.randn(2, 3, 16)
        src = torch.randn(2, 5, 16)
        sv = torch.tensor(
            [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
        c = torch.randn(1, 1, 16)
        with torch.no_grad():
            y_off = off(h, src, sv)
            y_on = on(h, src, sv)
            y_on_shift = on(h, src + c, sv)
            y_off_shift = off(h, src + c, sv)
            self.assertTrue(torch.allclose(
                y_on, y_on_shift, atol=2e-5, rtol=2e-5))
            self.assertFalse(torch.allclose(
                y_off, y_off_shift, atol=1e-6))
            # DSVR 与默认路径对同一 K/attn 权重之差为每 batch 行常量 -gate*O(v_mean)
            _, v = off.kv_proj(src).chunk(2, dim=-1)
            vf = v.float()
            w = sv.float().unsqueeze(-1)
            v_mean = (vf * w).sum(1, keepdim=True) / w.sum(
                dim=1, keepdim=True).clamp_min(1.0)
            expected_delta = -off.gate.float() * off.out_proj(v_mean)
            got_delta = (y_on.float() - y_off.float())
            self.assertTrue(torch.allclose(
                got_delta,
                expected_delta.expand_as(got_delta),
                atol=2e-5, rtol=2e-5))
            y_none = on(h, src, None)
            y_none_shift = on(h, src + c, None)
            self.assertTrue(torch.allclose(
                y_none, y_none_shift, atol=2e-5, rtol=2e-5))
            y0 = on(h, src, torch.zeros_like(sv))
            self.assertTrue(torch.isfinite(y0).all())
            self.assertTrue(torch.allclose(y0, h, atol=1e-6, rtol=1e-6))
        # TextDecoder 接线与 state_dict/参数量不变
        torch.manual_seed(23)
        dec_off = TextDecoder(
            11, 4, 16, 4, depth=1, backbone='transformer', attn_layers=1,
            source_cross_attn=True, source_bound_out_unit=True)
        torch.manual_seed(23)
        dec_on = TextDecoder(
            11, 4, 16, 4, depth=1, backbone='transformer', attn_layers=1,
            source_cross_attn=True, source_bound_out_unit=True,
            source_value_residual=True)
        self.assertFalse(dec_off.source_cross_attn.value_residual)
        self.assertTrue(dec_on.source_cross_attn.value_residual)
        self.assertEqual(set(dec_off.state_dict()), set(dec_on.state_dict()))
        self.assertEqual(
            sum(p.numel() for p in dec_off.parameters()),
            sum(p.numel() for p in dec_on.parameters()))
        on.train()
        y = on(h, src, sv)
        y.pow(2).mean().backward()
        for p in on.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_core_ms_zero_init_equivalence_gradient_isolation_and_text_valid(self):
        """§2.2.287 CORE-MS：W=0 退化 ctrl、残差不变、梯度隔离与文本 valid 均值。"""
        from types import SimpleNamespace
        from unittest.mock import patch
        from model.encoder import ImageEncoder, TextEncoder, masked_token_mean

        class DummyVision(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=16)
                self.dummy = torch.nn.Parameter(torch.zeros(1))

            def forward(self, pixel_values, interpolate_pos_encoding=False):
                feat = torch.arange(64, dtype=pixel_values.dtype).view(1, 4, 16) / 16.0
                return SimpleNamespace(
                    last_hidden_state=feat.expand(pixel_values.size(0), -1, -1).clone())

        class DummyText(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(
                    hidden_size=16, max_position_embeddings=8)
                self.embed = torch.nn.Embedding(32, 16)
                self.scale = torch.nn.Parameter(torch.tensor(0.1))

            def forward(self, input_ids, attention_mask=None):
                h = self.embed(input_ids) * self.scale + 0.01
                return SimpleNamespace(last_hidden_state=h, pooler_output=h[:, -1])

        base_kw = dict(
            image_size=32, patch_size=16, channels=3, dim=16, heads=4,
            depth=1, mlp_ratio=4.0, hidden_dim=16, image_frontend='siglip2',
            semantic_pool_token=True, semantic_pool_stopgrad_non_rta=True)
        with patch('transformers.AutoConfig.from_pretrained',
                   return_value=SimpleNamespace(model_type='siglip2')), \
             patch('transformers.Siglip2VisionModel.from_pretrained',
                   return_value=DummyVision()), \
             patch('transformers.AutoModel.from_pretrained',
                   return_value=SimpleNamespace(text_model=DummyText())):
            torch.manual_seed(7)
            enc_cm = ImageEncoder(**base_kw, semantic_core_residual=True).train()
            torch.manual_seed(7)
            enc_base = ImageEncoder(**base_kw).eval()
            enc_base.load_state_dict({
                k: v for k, v in enc_cm.state_dict().items()
                if not k.startswith('semantic_core_residual.')})
            img = torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(3))
            z_cm, v_cm = enc_cm(img)
            z_base, v_base = enc_base(img)
            self.assertTrue(torch.allclose(z_cm, z_base, atol=1e-6))
            self.assertTrue(torch.allclose(
                enc_cm._last_semantic_pool, enc_base._last_semantic_pool, atol=1e-6))
            self.assertEqual(
                float(enc_cm.semantic_core_residual.weight.detach().abs().sum()), 0.0)
            target = torch.randn(2, 16, generator=torch.Generator().manual_seed(5))
            # W=0：RTA 对 W 一阶梯度非零，对 core 的一阶梯度为零（Lean exists_W_first_order_pos）。
            enc_cm.zero_grad(set_to_none=True)
            s0 = enc_cm._last_semantic_pool
            (s0 - target).pow(2).mean().backward()
            self.assertGreater(float(enc_cm.semantic_core_residual.weight.grad.norm()), 0.0)
            core_g0 = sum(float(p.grad.norm()) for p in enc_cm.core.parameters()
                          if p.grad is not None)
            self.assertAlmostEqual(core_g0, 0.0, places=7)
            # 非 RTA 损失只经 detached 语义通道：不得给 W 梯度。
            enc_cm.zero_grad(set_to_none=True)
            z, v = enc_cm(img)
            (z * torch.linspace(-1.0, 1.0, z.numel()).view_as(z)).sum().backward()
            self.assertTrue(enc_cm.semantic_core_residual.weight.grad is None)
            # W≠0：残差逐 token 不变、token 均值 = s⁺、RTA 可反传到 core 与 W。
            with torch.no_grad():
                enc_cm.semantic_core_residual.weight.copy_(torch.eye(16) * 0.05)
            enc_cm.zero_grad(set_to_none=True)
            z_cm, v_cm = enc_cm(img)
            s_cm = enc_cm._last_semantic_pool
            self.assertTrue(torch.allclose(
                masked_token_mean(z_cm, v_cm), s_cm, atol=1e-5))
            res_cm = z_cm - masked_token_mean(z_cm, v_cm).unsqueeze(1)
            res_base = z_base - masked_token_mean(z_base, v_base).unsqueeze(1)
            self.assertTrue(torch.allclose(res_cm, res_base, atol=1e-5))
            self.assertFalse(torch.allclose(s_cm, enc_cm._last_semantic_pool_base,
                                            atol=1e-6))
            (s_cm - target).pow(2).mean().backward()
            self.assertGreater(float(enc_cm.semantic_core_residual.weight.grad.norm()), 0.0)
            core_g = sum(float(p.grad.norm()) for p in enc_cm.core.parameters()
                         if p.grad is not None)
            self.assertGreater(core_g, 0.0)
            # 文本侧：valid mask 下的均值通道与语义替换一致。
            txt_kw = dict(
                vocab_size=32, max_len=8, dim=16, heads=4, depth=1,
                mlp_ratio=4.0, hidden_dim=16, backbone='transformer',
                attn_layers=1, frontend_depth=1, core_depth=1,
                text_frontend='siglip2_text', freeze_text_tower=True,
                native_text_no_mask=True, semantic_pool_token=True,
                semantic_pool_stopgrad_non_rta=True, semantic_core_residual=True)
            torch.manual_seed(11)
            tenc = TextEncoder(**txt_kw).train()
            ids = torch.tensor([[2, 7, 8, 3, 0, 0]])
            valid = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.bool)
            zt, vt = tenc(ids, valid=valid)
            st = tenc._last_semantic_pool
            self.assertEqual(tuple(st.shape), (1, 16))
            mu = (zt * vt.unsqueeze(-1)).sum(1) / vt.sum(1, keepdim=True).float()
            self.assertTrue(torch.allclose(mu, st.detach(), atol=1e-5))
            self.assertFalse(torch.allclose(st, torch.zeros_like(st), atol=1e-6))
            (st - target[:1]).pow(2).mean().backward()
            self.assertGreater(float(tenc.semantic_core_residual.weight.grad.norm()), 0.0)
            core_gt0 = sum(float(p.grad.norm()) for p in tenc.core.parameters()
                           if p.grad is not None)
            self.assertAlmostEqual(core_gt0, 0.0, places=7)
            with torch.no_grad():
                tenc.semantic_core_residual.weight.copy_(torch.eye(16) * 0.05)
            tenc.zero_grad(set_to_none=True)
            zt2, vt2 = tenc(ids, valid=valid)
            st2 = tenc._last_semantic_pool
            mu2 = (zt2 * vt2.unsqueeze(-1)).sum(1) / vt2.sum(1, keepdim=True).float()
            self.assertTrue(torch.allclose(mu2, st2.detach(), atol=1e-5))
            (st2 - target[:1]).pow(2).mean().backward()
            core_gt = sum(float(p.grad.norm()) for p in tenc.core.parameters()
                          if p.grad is not None)
            self.assertGreater(core_gt, 0.0)


class CDNRDTests(unittest.TestCase):
    def _head_cfg(self, **kw):
        from types import SimpleNamespace
        base = dict(
            dim=16,
            raw_teacher_cdnrd_p_empty=0.25,
            raw_teacher_cdnrd_p_m=0.25,
            raw_teacher_cdnrd_p_o=0.25,
            raw_teacher_cdnrd_p_j=0.25,
            raw_teacher_cdnrd_ema_beta=0.05,
            raw_teacher_cdnrd_swap_prob=0.25,
            raw_teacher_cdnrd_donor_capacity=64,
            raw_teacher_cdnrd_soft_weight=0,
            raw_teacher_cdnrd_w_min=0.5,
            raw_teacher_cdnrd_w_max=1.5,
            raw_teacher_cdnrd_soft_eps=0.25,
            raw_teacher_cdnrd_fast_ema_beta=0.20,
        )
        base.update(kw)
        return SimpleNamespace(**base)

    def test_cdnrd_config_defaults_migration_validation(self):
        import dataclasses
        from model.config import config_from_checkpoint
        cfg = build_config('tiny', dim=16)
        self.assertEqual(cfg.raw_teacher_cdnrd_weight, 0.0)
        self.assertEqual(cfg.raw_teacher_cdnrd_ema_beta, 0.05)
        self.assertEqual(cfg.raw_teacher_cdnrd_seed, 20261222)
        self.assertEqual(cfg.raw_teacher_cdnrd_p_empty, 0.25)
        self.assertEqual(cfg.raw_teacher_cdnrd_p_m, 0.25)
        self.assertEqual(cfg.raw_teacher_cdnrd_p_o, 0.25)
        self.assertEqual(cfg.raw_teacher_cdnrd_p_j, 0.25)
        self.assertEqual(cfg.raw_teacher_cdnrd_swap_prob, 0.25)
        self.assertEqual(cfg.raw_teacher_cdnrd_donor_capacity, 64)
        self.assertEqual(cfg.raw_teacher_cdnrd_soft_weight, 0)
        self.assertEqual(cfg.raw_teacher_cdnrd_w_min, 0.5)
        self.assertEqual(cfg.raw_teacher_cdnrd_w_max, 1.5)
        self.assertEqual(cfg.raw_teacher_cdnrd_soft_eps, 0.25)
        self.assertEqual(cfg.raw_teacher_cdnrd_fast_ema_beta, 0.20)
        old = dataclasses.asdict(cfg)
        for key in list(old):
            if key.startswith('raw_teacher_cdnrd_'):
                del old[key]
        migrated = config_from_checkpoint(old)
        self.assertEqual(migrated.raw_teacher_cdnrd_weight, 0.0)
        self.assertEqual(migrated.raw_teacher_cdnrd_ema_beta, 0.05)
        self.assertEqual(migrated.raw_teacher_cdnrd_soft_weight, 0)
        self.assertEqual(migrated.raw_teacher_cdnrd_w_min, 0.5)
        self.assertEqual(migrated.raw_teacher_cdnrd_w_max, 1.5)
        self.assertEqual(migrated.raw_teacher_cdnrd_soft_eps, 0.25)
        self.assertEqual(migrated.raw_teacher_cdnrd_fast_ema_beta, 0.20)
        ok = build_config(
            'tiny', dim=16, teacher_global_token=True,
            raw_teacher_mean_target_center=True,
            raw_teacher_cdnrd_weight=1.0)
        self.assertEqual(ok.raw_teacher_cdnrd_weight, 1.0)
        ok_soft = build_config(
            'tiny', dim=16, teacher_global_token=True,
            raw_teacher_mean_target_center=True,
            raw_teacher_cdnrd_weight=1.0,
            raw_teacher_cdnrd_soft_weight=1)
        self.assertEqual(ok_soft.raw_teacher_cdnrd_soft_weight, 1)
        bad = [
            dict(raw_teacher_cdnrd_weight=-0.1),
            dict(raw_teacher_cdnrd_weight=1.0, teacher_global_token=False),
            dict(raw_teacher_cdnrd_weight=1.0, teacher_global_token=True,
                 raw_teacher_mean_target_center=False),
            dict(raw_teacher_cdnrd_p_empty=0.5),
            dict(raw_teacher_cdnrd_p_empty=-0.1),
            dict(raw_teacher_cdnrd_swap_prob=1.5),
            dict(raw_teacher_cdnrd_ema_beta=0.0),
            dict(raw_teacher_cdnrd_ema_beta=1.5),
            dict(raw_teacher_cdnrd_donor_capacity=0),
            dict(raw_teacher_cdnrd_soft_weight=2),
            dict(raw_teacher_cdnrd_soft_weight=1),
            dict(raw_teacher_cdnrd_w_min=0.0),
            dict(raw_teacher_cdnrd_w_min=2.0,
                 raw_teacher_cdnrd_w_max=1.0),
            dict(raw_teacher_cdnrd_soft_eps=0.0),
            dict(raw_teacher_cdnrd_fast_ema_beta=0.0),
            dict(raw_teacher_cdnrd_fast_ema_beta=1.5),
        ]
        for patch in bad:
            kw = dict(teacher_global_token=True,
                      raw_teacher_mean_target_center=True)
            kw.update(patch)
            with self.assertRaises(ValueError, msg=str(patch)):
                build_config('tiny', dim=16, **kw)
        mutex = dict(
            teacher_global_token=True, raw_teacher_mean_target_center=True,
            raw_teacher_cdnrd_weight=1.0)
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, **mutex,
                raw_teacher_obdc_weight=1.0,
                raw_teacher_obdc_basis='b.pt',
                raw_teacher_obdc_operator='o.pt')
        with self.assertRaises(ValueError):
            build_config(
                'tiny', dim=16, **mutex,
                raw_teacher_bltca_weight=1.0,
                raw_teacher_bltca_basis='b.pt',
                raw_teacher_bltca_operator='o.pt')

    def test_cdnrd_soft_weight_bounds_state_and_checkpoint(self):
        from model.optin.cdnrd import CDNRDHead, cdnrd_loss_from_head
        cfg_soft = self._head_cfg(
            dim=16, raw_teacher_cdnrd_soft_weight=1,
            raw_teacher_cdnrd_w_min=0.5, raw_teacher_cdnrd_w_max=1.5,
            raw_teacher_cdnrd_soft_eps=0.25,
            raw_teacher_cdnrd_fast_ema_beta=0.20,
            raw_teacher_cdnrd_donor_capacity=4)
        cfg_off = self._head_cfg(
            dim=16, raw_teacher_cdnrd_donor_capacity=4)
        head = CDNRDHead(cfg_soft)
        off = CDNRDHead(cfg_off)
        self.assertTrue(head.soft_weight)
        self.assertFalse(off.soft_weight)
        self.assertIn('risk_fast_ema', head.state_dict())
        self.assertNotIn('risk_fast_ema', off.state_dict())
        self.assertFalse(any(b.requires_grad for b in head.buffers()))
        # 初始（prior 风险全 0）中性权重 = (wmin+wmax)/2 = 1.0。
        w0 = head.soft_weights()
        self.assertFalse(w0.requires_grad)
        self.assertTrue(torch.allclose(w0, torch.ones(4)))
        # 直接按 Lean B1 公式验证：m=1,f=0 -> 1.4；m=0,f=1 -> 0.6。
        with torch.no_grad():
            head.risk_ema.copy_(torch.tensor([1.0, 0.0, 1.0, 0.0]))
            head.risk_fast_ema.copy_(torch.tensor([0.0, 1.0, 0.0, 1.0]))
        w = head.soft_weights()
        expected = 1.0 + 0.5 * torch.tensor(
            [1.0, -1.0, 1.0, -1.0]) / 1.25
        self.assertTrue(torch.allclose(w, expected, atol=1e-6))
        self.assertTrue(bool((w >= 0.5).all() and (w <= 1.5).all()))
        # 相同参数/初始零风险下，soft=0 与 soft=1(权重=1) 的 loss 完全相同。
        with torch.no_grad():
            head.risk_ema.zero_()
            head.risk_fast_ema.zero_()
            off.self_proj.weight.copy_(head.self_proj.weight)
            off.cross_proj.weight.copy_(head.cross_proj.weight)
            off.bias.copy_(head.bias)
        torch.manual_seed(7)
        z_i = torch.randn(1, 16)
        z_t = torch.randn(1, 16)
        g_i = torch.randn(1, 16)
        g_t = torch.randn(1, 16)
        valid = torch.ones(1, dtype=torch.bool)
        loss_off, info_off = cdnrd_loss_from_head(
            off, z_i.clone(), z_t.clone(), g_i, g_t,
            valid=valid, training=True, seed=123)
        loss_on, info_on = cdnrd_loss_from_head(
            head, z_i.clone(), z_t.clone(), g_i, g_t,
            valid=valid, training=True, seed=123)
        self.assertTrue(torch.allclose(loss_off, loss_on, atol=1e-7))
        self.assertNotIn('soft_weight_enabled', info_off)
        self.assertTrue(info_on['soft_weight_enabled'])
        for key in ('soft_weight_empty', 'soft_weight_m',
                    'soft_weight_o', 'soft_weight_j'):
            self.assertAlmostEqual(info_on[key], 1.0, places=6)
        self.assertEqual(int(head.risk_count.item()), 1)
        self.assertTrue(torch.allclose(head.risk_ema,
                                       head.risk_fast_ema))
        loss_on.backward()
        self.assertIsNotNone(head.bias.grad)
        self.assertTrue(torch.isfinite(head.bias.grad).all())
        self.assertTrue(torch.isfinite(head.self_proj.weight.grad).all())
        self.assertTrue(torch.isfinite(head.cross_proj.weight.grad).all())
        # 第二次/第三次更新后慢/快 EMA 分离，权重偏离中性但仍在下界内。
        for _ in range(2):
            _l, _info = cdnrd_loss_from_head(
                head, torch.randn(1, 16), torch.randn(1, 16),
                torch.randn(1, 16), torch.randn(1, 16),
                valid=valid, training=True, seed=456)
        self.assertFalse(torch.allclose(head.risk_ema,
                                        head.risk_fast_ema))
        w2 = head.soft_weights()
        self.assertTrue(bool((w2 >= 0.5).all() and (w2 <= 1.5).all()))
        self.assertFalse(torch.allclose(w2, torch.ones(4)))
        # state_dict 保存/恢复 risk_fast_ema 与 risk_ema。
        saved = head.state_dict()
        fresh = CDNRDHead(cfg_soft)
        fresh.load_state_dict(saved)
        self.assertTrue(torch.allclose(fresh.risk_ema, head.risk_ema))
        self.assertTrue(torch.allclose(fresh.risk_fast_ema,
                                       head.risk_fast_ema))
        self.assertEqual(int(fresh.risk_count.item()),
                         int(head.risk_count.item()))

    def test_cdnrd_soft_weight_step_snapshot_and_ema_invariants(self):
        from model.optin.cdnrd import CDNRDHead, cdnrd_loss_from_head
        cfg_soft = self._head_cfg(
            dim=16, raw_teacher_cdnrd_soft_weight=1,
            raw_teacher_cdnrd_w_min=0.5, raw_teacher_cdnrd_w_max=1.5,
            raw_teacher_cdnrd_soft_eps=0.25,
            raw_teacher_cdnrd_ema_beta=0.05,
            raw_teacher_cdnrd_fast_ema_beta=0.20,
            raw_teacher_cdnrd_donor_capacity=4)
        head = CDNRDHead(cfg_soft)
        g = 4
        valid = torch.ones(1, dtype=torch.bool)
        weight_keys = ('soft_weight_empty', 'soft_weight_m',
                       'soft_weight_o', 'soft_weight_j')
        cur_keys = ('risk_empty_cur', 'risk_m_cur',
                    'risk_o_cur', 'risk_j_cur')
        self.assertTrue(torch.allclose(head.soft_weights(), torch.ones(4)))
        for step in range(3):
            ema_before = head.risk_ema.clone()
            fast_before = head.risk_fast_ema.clone()
            w_before = head.soft_weights().clone()
            self.assertEqual(int(head.risk_count.item()), step)
            if step == 2:
                # 经 step1/step2 各一次 EMA 更新后慢/快已分离，权重偏离中性。
                self.assertFalse(torch.allclose(w_before, torch.ones(4)))
                self.assertTrue(bool((w_before >= 0.5).all()
                                     and (w_before <= 1.5).all()))
            cur_rows = []
            for micro in range(g):
                gen = torch.Generator(device='cpu').manual_seed(
                    7000 + step * 100 + micro)
                scale = (1.0, 1.6, 0.7)[step]
                z_i = torch.randn(1, 16, generator=gen) * scale
                z_t = torch.randn(1, 16, generator=gen) * scale
                g_i = torch.randn(1, 16, generator=gen)
                g_t = torch.randn(1, 16, generator=gen)
                loss, info = cdnrd_loss_from_head(
                    head, z_i, z_t, g_i, g_t,
                    valid=valid, training=True,
                    seed=9000 + step * 100 + micro,
                    micro_index=micro, grad_accum=g)
                self.assertTrue(torch.isfinite(loss))
                self.assertEqual(info['risk_count'], step + 1)
                # 同一步内所有微批复用同一个 prior-step 权重快照。
                for key, expected in zip(weight_keys, w_before.tolist()):
                    self.assertAlmostEqual(info[key], expected, places=7)
                if micro < g - 1:
                    # 最后微批前 EMA/risk_count 保持不变。
                    self.assertTrue(torch.allclose(head.risk_ema, ema_before))
                    self.assertTrue(
                        torch.allclose(head.risk_fast_ema, fast_before))
                    self.assertEqual(int(head.risk_count.item()), step)
                else:
                    self.assertEqual(int(head.risk_count.item()), step + 1)
                cur_rows.append([info[k] for k in cur_keys])
            step_risk = torch.tensor(cur_rows, dtype=torch.float32).mean(dim=0)
            if step == 0:
                self.assertTrue(torch.allclose(
                    head.risk_ema, step_risk, atol=1e-6, rtol=1e-6))
                self.assertTrue(torch.allclose(
                    head.risk_fast_ema, step_risk, atol=1e-6, rtol=1e-6))
                # n=1 时 slow/fast 都 direct-copy，下一步 prior 状态仍中性。
                self.assertTrue(torch.allclose(
                    head.soft_weights(), torch.ones(4)))
            else:
                exp_slow = (1.0 - 0.05) * ema_before + 0.05 * step_risk
                exp_fast = (1.0 - 0.20) * fast_before + 0.20 * step_risk
                self.assertTrue(torch.allclose(
                    head.risk_ema, exp_slow, atol=1e-6, rtol=1e-6))
                self.assertTrue(torch.allclose(
                    head.risk_fast_ema, exp_fast, atol=1e-6, rtol=1e-6))
                self.assertFalse(torch.allclose(
                    head.risk_ema, head.risk_fast_ema))
        # 非持久化步内累积 buffer 不进入 state_dict；旧路径仍按 microbatch 更新。
        st = head.state_dict()
        self.assertNotIn('_risk_step_sum', st)
        self.assertNotIn('_risk_step_count', st)
        off = CDNRDHead(self._head_cfg(
            dim=16, raw_teacher_cdnrd_donor_capacity=4))
        for micro in range(2):
            cdnrd_loss_from_head(
                off, torch.randn(1, 16), torch.randn(1, 16),
                torch.randn(1, 16), torch.randn(1, 16),
                valid=valid, training=True, seed=123 + micro,
                micro_index=micro, grad_accum=g)
        self.assertEqual(int(off.risk_count.item()), 2)

    def test_cdnrd_soft_weight_cli_kwargs(self):
        import argparse
        from training.optin.cli import add_optin_arguments, optin_config_kwargs
        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args, _ = parser.parse_known_args([
            '--raw-teacher-cdnrd-soft-weight', '1',
            '--raw-teacher-cdnrd-w-min', '0.5',
            '--raw-teacher-cdnrd-w-max', '1.5',
            '--raw-teacher-cdnrd-soft-eps', '0.25',
            '--raw-teacher-cdnrd-fast-ema-beta', '0.20'])

        class _DefaultNone:
            def __init__(self, ns):
                self._ns = ns

            def __getattr__(self, name):
                return getattr(self._ns, name, None)

        kw = optin_config_kwargs(_DefaultNone(args))
        self.assertEqual(kw.get('raw_teacher_cdnrd_soft_weight'), 1)
        self.assertEqual(kw.get('raw_teacher_cdnrd_w_min'), 0.5)
        self.assertEqual(kw.get('raw_teacher_cdnrd_w_max'), 1.5)
        self.assertEqual(kw.get('raw_teacher_cdnrd_soft_eps'), 0.25)
        self.assertEqual(kw.get('raw_teacher_cdnrd_fast_ema_beta'), 0.20)
        self.assertIn('raw_teacher_cdnrd_soft_weight', kw)

    def test_cdnrd_model_forward_parts_contrib_and_checkpoint(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from model.optin.cdnrd import CDNRDHead
        class DummyVision(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=16, patch_size=16)
                self.embeddings = SimpleNamespace(
                    patch_embedding=torch.nn.Linear(3 * 16 * 16, 16))
                self.scale = torch.nn.Parameter(torch.tensor(0.1))
            def forward(self, pixel_values, **kwargs):
                if pixel_values.ndim == 4:
                    b, c, h, w = pixel_values.shape
                    x = pixel_values.reshape(b, c, h // 16, 16, w // 16, 16)
                    x = x.permute(0, 2, 4, 1, 3, 5).reshape(b, -1, 3 * 16 * 16)
                else:
                    x = pixel_values
                out = self.embeddings.patch_embedding(x) * self.scale
                return SimpleNamespace(last_hidden_state=out,
                                       pooler_output=out.mean(1))
        class DummyText(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=16,
                                              max_position_embeddings=8)
                self.embed = torch.nn.Embedding(32, 16)
                self.scale = torch.nn.Parameter(torch.tensor(0.1))
            def forward(self, input_ids, attention_mask=None):
                h = self.embed(input_ids) * self.scale + 0.01
                return SimpleNamespace(last_hidden_state=h,
                                       pooler_output=h[:, -1])
        cfg = build_config(
            'tiny', image_size=32, patch_size=16, dim=16, hidden_dim=16,
            depth=1, heads=4, flow_heads=2, flow_depth=1, text_max_len=4,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            flow_enabled=False, score_enabled=False, gram_anchor_weight=0.0,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, curriculum_enabled=False,
            pac_enabled=False, image_frontend='siglip2', freeze_vision=True,
            text_frontend='siglip2_text', freeze_text_tower=True,
            teacher_global_token=True, raw_teacher_mean_weight=0.0,
            raw_teacher_mean_target_center=True,
            raw_teacher_cdnrd_weight=1.0,
            raw_teacher_cdnrd_donor_capacity=4)
        with patch('transformers.AutoConfig.from_pretrained',
                   return_value=SimpleNamespace(model_type='siglip')), \
             patch('transformers.SiglipVisionModel.from_pretrained',
                   return_value=DummyVision()), \
             patch('transformers.AutoModel.from_pretrained',
                   return_value=SimpleNamespace(text_model=DummyText())):
            model = MultimodalJEPA(cfg, 32)
        self.assertIsNotNone(model.cdnrd)
        model.train()
        img = torch.rand(1, 3, 32, 32)
        txt = torch.tensor([[2, 7, 8, 3]])
        loss, parts, stats, contrib = model(
            img, txt, pad_id=0, mask_id=4, step=1, return_contrib=True)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(parts['raw_teacher_cdnrd']))
        self.assertEqual(parts['raw_teacher_cdnrd_active'], 1.0)
        self.assertEqual(parts['raw_teacher_cdnrd_valid_rows'], 1.0)
        self.assertEqual(parts['raw_teacher_cdnrd_risk_count'], 1.0)
        self.assertEqual(parts['raw_teacher_cdnrd_donor_count'], 1.0)
        self.assertIn('loss_contrib_raw_teacher_cdnrd', contrib)
        self.assertAlmostEqual(
            float(contrib['loss_contrib_raw_teacher_cdnrd']),
            float(parts['raw_teacher_cdnrd'].detach()), places=5)
        loss.backward()
        self.assertIsNotNone(model.cdnrd.bias.grad)
        self.assertTrue(torch.isfinite(model.cdnrd.bias.grad).all())
        self.assertTrue(all(not b.requires_grad for b in model.cdnrd.buffers()))
        self.assertEqual(int(model.cdnrd.risk_count.item()), 1)
        self.assertEqual(int(model.cdnrd.donor_count.item()), 1)
        self.assertEqual(int(model.rta_target_mean_count.item()), 1)
        # soft_weight=1：模型前向/日志/state_dict 集成，旧路径日志键不出现。
        cfg_soft = build_config(
            'tiny', image_size=32, patch_size=16, dim=16, hidden_dim=16,
            depth=1, heads=4, flow_heads=2, flow_depth=1, text_max_len=4,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            flow_enabled=False, score_enabled=False, gram_anchor_weight=0.0,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, curriculum_enabled=False,
            pac_enabled=False, image_frontend='siglip2', freeze_vision=True,
            text_frontend='siglip2_text', freeze_text_tower=True,
            teacher_global_token=True, raw_teacher_mean_weight=0.0,
            raw_teacher_mean_target_center=True,
            raw_teacher_cdnrd_weight=1.0,
            raw_teacher_cdnrd_soft_weight=1,
            raw_teacher_cdnrd_donor_capacity=4)
        with patch('transformers.AutoConfig.from_pretrained',
                   return_value=SimpleNamespace(model_type='siglip')), \
             patch('transformers.SiglipVisionModel.from_pretrained',
                   return_value=DummyVision()), \
             patch('transformers.AutoModel.from_pretrained',
                   return_value=SimpleNamespace(text_model=DummyText())):
            soft_model = MultimodalJEPA(cfg_soft, 32)
        soft_model.train()
        loss_s, parts_s, stats_s, contrib_s = soft_model(
            img, txt, pad_id=0, mask_id=4, step=1, return_contrib=True)
        self.assertTrue(torch.isfinite(loss_s))
        self.assertEqual(parts_s['raw_teacher_cdnrd_soft_weight_enabled'], 1.0)
        for key in ('raw_teacher_cdnrd_soft_weight_empty',
                    'raw_teacher_cdnrd_soft_weight_m',
                    'raw_teacher_cdnrd_soft_weight_o',
                    'raw_teacher_cdnrd_soft_weight_j',
                    'raw_teacher_cdnrd_weighted_loss_image',
                    'raw_teacher_cdnrd_weighted_loss_text',
                    'raw_teacher_cdnrd_cond_eff_empty_count'):
            self.assertIn(key, parts_s)
            self.assertTrue(torch.isfinite(
                torch.as_tensor(parts_s[key])).all())
        self.assertIn('risk_fast_ema', soft_model.cdnrd.state_dict())
        loss_s.backward()
        self.assertTrue(torch.isfinite(soft_model.cdnrd.bias.grad).all())
        self.assertTrue(torch.isfinite(
            soft_model.cdnrd.self_proj.weight.grad).all())
        # 默认关闭：无 cdnrd 模块、无 cdnrd state_dict 键。
        off = MultimodalJEPA(build_config('tiny', dim=16), 11)
        self.assertIsNone(off.cdnrd)
        self.assertFalse(any(k.startswith('cdnrd.')
                             for k in off.state_dict_for_save()))
        # 开启模型 checkpoint 保存/恢复；关闭模型加载时丢弃 cdnrd 键；
        # 开启但旧 ckpt 缺 cdnrd 键时允许缺失从初始化开始。
        off.cdnrd = CDNRDHead(self._head_cfg(
            dim=16, raw_teacher_cdnrd_donor_capacity=4))
        off.cfg.raw_teacher_cdnrd_weight = 1.0
        with torch.no_grad():
            off.cdnrd.risk_ema.fill_(0.4)
            off.cdnrd.risk_count.fill_(7)
            off.cdnrd.donor_count.fill_(3)
        saved = off.state_dict_for_save()
        self.assertTrue(any(k.startswith('cdnrd.') for k in saved))
        old = {k: v for k, v in saved.items() if not k.startswith('cdnrd.')}
        fresh = MultimodalJEPA(build_config('tiny', dim=16), 11)
        fresh.cdnrd = CDNRDHead(self._head_cfg(
            dim=16, raw_teacher_cdnrd_donor_capacity=4))
        fresh.cfg.raw_teacher_cdnrd_weight = 1.0
        res = fresh.load_state_dict_for_restore(old)
        self.assertEqual(res.unexpected_keys, [])
        self.assertEqual(int(fresh.cdnrd.risk_count.item()), 0)
        off_off = MultimodalJEPA(build_config('tiny', dim=16), 11)
        res2 = off_off.load_state_dict_for_restore(saved)
        self.assertEqual(res2.unexpected_keys, [])
        same = MultimodalJEPA(build_config('tiny', dim=16), 11)
        same.cdnrd = CDNRDHead(self._head_cfg(
            dim=16, raw_teacher_cdnrd_donor_capacity=4))
        same.cfg.raw_teacher_cdnrd_weight = 1.0
        same.load_state_dict_for_restore(saved)
        self.assertEqual(int(same.cdnrd.risk_count.item()), 7)
        self.assertEqual(int(same.cdnrd.donor_count.item()), 3)
        self.assertTrue(torch.allclose(same.cdnrd.risk_ema,
                                       off.cdnrd.risk_ema))

    def test_cdnrd_rta_sp_config_migration_validation_cli(self):
        import argparse
        import dataclasses
        from model.config import config_from_checkpoint
        from training.optin.cli import add_optin_arguments, optin_config_kwargs
        cfg = build_config('tiny', dim=16)
        self.assertEqual(cfg.raw_teacher_cdnrd_rta_sp, 0)
        self.assertEqual(cfg.raw_teacher_cdnrd_rta_sp_lambda, 0.0)
        old = dataclasses.asdict(cfg)
        for key in ('raw_teacher_cdnrd_rta_sp',
                    'raw_teacher_cdnrd_rta_sp_lambda'):
            old.pop(key, None)
        migrated = config_from_checkpoint(old)
        self.assertEqual(migrated.raw_teacher_cdnrd_rta_sp, 0)
        self.assertEqual(migrated.raw_teacher_cdnrd_rta_sp_lambda, 0.0)
        base_kw = dict(
            dim=16, teacher_global_token=True,
            raw_teacher_mean_target_center=True,
            raw_teacher_mean_weight=1.0,
            raw_teacher_cdnrd_rta_sp=1,
            raw_teacher_cdnrd_rta_sp_lambda=1.0)
        ok = build_config('tiny', **base_kw)
        self.assertEqual(ok.raw_teacher_cdnrd_rta_sp, 1)
        self.assertAlmostEqual(ok.raw_teacher_cdnrd_rta_sp_lambda, 1.0)
        ok0 = build_config(
            'tiny', **{**base_kw, 'raw_teacher_cdnrd_rta_sp_lambda': 0.0})
        self.assertEqual(ok0.raw_teacher_cdnrd_rta_sp_lambda, 0.0)
        bad = [
            dict(raw_teacher_cdnrd_rta_sp=2),
            dict(raw_teacher_cdnrd_rta_sp_lambda=-0.1),
            dict(raw_teacher_cdnrd_rta_sp_lambda=float('inf')),
            dict(raw_teacher_cdnrd_weight=1.0),
            dict(raw_teacher_cdnrd_soft_weight=1),
            dict(raw_teacher_mean_weight=0.0),
            dict(raw_teacher_mean_weight=0.5),
            dict(raw_teacher_mean_target_center=False),
            dict(teacher_global_token=False),
            dict(raw_teacher_obdc_weight=0.1),
        ]
        for patch in bad:
            kw = dict(base_kw)
            kw.update(patch)
            with self.assertRaises(ValueError, msg=str(patch)):
                build_config('tiny', **kw)
        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args, _ = parser.parse_known_args([
            '--raw-teacher-cdnrd-rta-sp', '1',
            '--raw-teacher-cdnrd-rta-sp-lambda', '1.0'])

        class _DefaultNone:
            def __init__(self, ns):
                self._ns = ns

            def __getattr__(self, name):
                return getattr(self._ns, name, None)

        kw = optin_config_kwargs(_DefaultNone(args))
        self.assertEqual(kw.get('raw_teacher_cdnrd_rta_sp'), 1)
        self.assertEqual(kw.get('raw_teacher_cdnrd_rta_sp_lambda'), 1.0)

    def test_cdnrd_rta_sp_schedule_stopgrad_and_risk_invariants(self):
        from model.optin.cdnrd import CDNRDHead, rta_sp_cdnrd_loss_from_head
        cfg = self._head_cfg(
            dim=16, raw_teacher_cdnrd_rta_sp=1,
            raw_teacher_cdnrd_rta_sp_lambda=1.0,
            raw_teacher_cdnrd_donor_capacity=4,
            raw_teacher_cdnrd_swap_prob=0.25,
            raw_teacher_cdnrd_ema_beta=0.05)
        head = CDNRDHead(cfg)
        self.assertTrue(head.rta_sp)
        self.assertFalse(head.soft_weight)
        st = head.state_dict()
        for key in ('risk_ema', 'risk_count', 'donor_image', 'donor_text',
                    'donor_count', 'donor_cursor'):
            self.assertIn(key, st)
        self.assertNotIn('risk_fast_ema', st)
        self.assertNotIn('_risk_step_sum', st)
        self.assertNotIn('_risk_step_count', st)
        # 确定性循环 C=(m,o,j,empty)：g=4 每步 [m,o,j,empty] 各一次。
        for t in (1, 2):
            self.assertEqual(
                [head.rta_sp_condition(t, r, 4)[0] for r in range(4)],
                [1, 2, 3, 0])
            self.assertEqual(
                [head.rta_sp_condition(t, r, 4)[1] for r in range(4)],
                [4 * t + r for r in range(4)])
        # g=1 任意连续 4 步恰有 2 个 self (cond in {m=1, j=3})。
        conds1 = [head.rta_sp_condition(t, 0, 1)[0] for t in range(1, 5)]
        self.assertEqual(sum(c in (1, 3) for c in conds1), 2)
        # g>=2 每步至少 1 个 self。
        for t in range(1, 5):
            cs = [head.rta_sp_condition(t, r, 2)[0] for r in range(2)]
            self.assertGreaterEqual(sum(c in (1, 3) for c in cs), 1)
        gen = torch.Generator().manual_seed(11)
        z_i = torch.randn(1, 16, generator=gen, requires_grad=True)
        z_t = torch.randn(1, 16, generator=gen, requires_grad=True)
        g_i = torch.randn(1, 16, generator=gen)
        g_t = torch.randn(1, 16, generator=gen)
        valid = torch.ones(1, dtype=torch.bool)
        losses = []
        infos = []
        cur_rows = []
        for r in range(4):
            loss, info = rta_sp_cdnrd_loss_from_head(
                head, z_i, z_t, g_i, g_t, valid=valid, training=True,
                seed=500 + r, step=1, micro_index=r, grad_accum=4)
            self.assertTrue(torch.isfinite(loss))
            losses.append(loss)
            infos.append(info)
            cur_rows.append([
                info[f'risk_{k}_cur'] for k in ('empty', 'm', 'o', 'j')])
        self.assertEqual(
            [x['rta_sp_schedule_cond_label'] for x in infos],
            ['m', 'o', 'j', 'empty'])
        self.assertEqual([x['rta_sp_schedule_q'] for x in infos],
                         [4, 5, 6, 7])
        for info in infos:
            self.assertTrue(info['rta_sp_enabled'])
            self.assertAlmostEqual(info['rta_sp_lambda'], 1.0)
            self.assertEqual(info['risk_count'], 1)
            # step1 所有 micro 记录 prior-step EMA 快照（全 0）。
            for k in ('empty', 'm', 'o', 'j'):
                self.assertEqual(info[f'risk_{k}_ema'], 0.0)
        # RTA-SP 干净风险按 step 聚合：step1 直接复制四条平均风险。
        step_risk = torch.tensor(cur_rows, dtype=torch.float32).mean(dim=0)
        self.assertTrue(torch.allclose(
            head.risk_ema, step_risk, atol=1e-6, rtol=1e-6))
        self.assertEqual(int(head.risk_count.item()), 1)
        # 变体 A：z_image/z_text stop-grad；预测器参数接收梯度。
        sum(losses).backward()
        self.assertIsNone(z_i.grad)
        self.assertIsNone(z_t.grad)
        for name, p in head.named_parameters():
            self.assertIsNotNone(p.grad, msg=name)
            self.assertTrue(torch.isfinite(p.grad).all(), msg=name)
        self.assertGreater(float(head.bias.grad.abs().sum()), 0.0)
        self.assertGreater(float(head.self_proj.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(head.cross_proj.weight.grad.abs().sum()), 0.0)
        # step2：慢 EMA 用本 step 四条平均风险与 beta=0.05 更新，risk_count=2。
        ema1 = head.risk_ema.clone()
        rows2 = []
        for r in range(4):
            _l, info = rta_sp_cdnrd_loss_from_head(
                head, z_i.detach(), z_t.detach(),
                torch.randn(1, 16, generator=gen),
                torch.randn(1, 16, generator=gen),
                valid=valid, training=True, seed=600 + r,
                step=2, micro_index=r, grad_accum=4)
            self.assertEqual(info['risk_count'], 2)
            # step2 所有 micro 记录 prior-step EMA (=step1 更新后的 ema1)。
            for j, k in enumerate(('empty', 'm', 'o', 'j')):
                self.assertAlmostEqual(
                    info[f'risk_{k}_ema'], float(ema1[j]), places=6)
            rows2.append([
                info[f'risk_{k}_cur'] for k in ('empty', 'm', 'o', 'j')])
        step_risk2 = torch.tensor(rows2, dtype=torch.float32).mean(dim=0)
        expected = 0.95 * ema1 + 0.05 * step_risk2
        self.assertTrue(torch.allclose(
            head.risk_ema, expected, atol=1e-6, rtol=1e-6))
        self.assertEqual(int(head.risk_count.item()), 2)
        # B=1 边界与必需 step。
        with self.assertRaises(ValueError):
            rta_sp_cdnrd_loss_from_head(
                head, torch.randn(2, 16), torch.randn(2, 16),
                torch.randn(2, 16), torch.randn(2, 16),
                valid=torch.ones(2, dtype=torch.bool), training=True,
                step=1, micro_index=0, grad_accum=4)
        with self.assertRaises(ValueError):
            rta_sp_cdnrd_loss_from_head(
                head, z_i.detach(), z_t.detach(), g_i, g_t,
                valid=valid, training=True, step=None,
                micro_index=0, grad_accum=4)

    def test_cdnrd_rta_sp_model_forward_parts_and_isolated_clip_params(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        class DummyVision(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=16, patch_size=16)
                self.embeddings = SimpleNamespace(
                    patch_embedding=torch.nn.Linear(3 * 16 * 16, 16))
                self.scale = torch.nn.Parameter(torch.tensor(0.1))
            def forward(self, pixel_values, **kwargs):
                if pixel_values.ndim == 4:
                    b, c, h, w = pixel_values.shape
                    x = pixel_values.reshape(b, c, h // 16, 16, w // 16, 16)
                    x = x.permute(0, 2, 4, 1, 3, 5).reshape(b, -1, 3 * 16 * 16)
                else:
                    x = pixel_values
                out = self.embeddings.patch_embedding(x) * self.scale
                return SimpleNamespace(last_hidden_state=out,
                                       pooler_output=out.mean(1))
        class DummyText(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=16,
                                              max_position_embeddings=8)
                self.embed = torch.nn.Embedding(32, 16)
                self.scale = torch.nn.Parameter(torch.tensor(0.1))
            def forward(self, input_ids, attention_mask=None):
                h = self.embed(input_ids) * self.scale + 0.01
                return SimpleNamespace(last_hidden_state=h,
                                       pooler_output=h[:, -1])
        cfg = build_config(
            'tiny', image_size=32, patch_size=16, dim=16, hidden_dim=16,
            depth=1, heads=4, flow_heads=2, flow_depth=1, text_max_len=4,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            flow_enabled=False, score_enabled=False, gram_anchor_weight=0.0,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, curriculum_enabled=False,
            pac_enabled=False, image_frontend='siglip2', freeze_vision=True,
            text_frontend='siglip2_text', freeze_text_tower=True,
            teacher_global_token=True, raw_teacher_mean_weight=1.0,
            raw_teacher_mean_target_center=True,
            raw_teacher_cdnrd_weight=0.0,
            raw_teacher_cdnrd_rta_sp=1,
            raw_teacher_cdnrd_rta_sp_lambda=1.0,
            raw_teacher_cdnrd_donor_capacity=4)
        with patch('transformers.AutoConfig.from_pretrained',
                   return_value=SimpleNamespace(model_type='siglip')), \
             patch('transformers.SiglipVisionModel.from_pretrained',
                   return_value=DummyVision()), \
             patch('transformers.AutoModel.from_pretrained',
                   return_value=SimpleNamespace(text_model=DummyText())):
            model = MultimodalJEPA(cfg, 32)
        self.assertIsNotNone(model.cdnrd)
        self.assertTrue(model.cdnrd.rta_sp)
        self.assertNotIn('risk_fast_ema', model.cdnrd.state_dict())
        model.train()
        img = torch.rand(1, 3, 32, 32)
        txt = torch.tensor([[2, 7, 8, 3]])
        loss, parts, stats, contrib = model(
            img, txt, pad_id=0, mask_id=4, step=1,
            micro_index=0, grad_accum=4, return_contrib=True)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(parts['raw_teacher_cdnrd_rta_sp'], 1.0)
        self.assertAlmostEqual(parts['raw_teacher_cdnrd_rta_sp_lambda'], 1.0)
        self.assertEqual(parts['raw_teacher_cdnrd_active'], 1.0)
        self.assertEqual(parts['raw_teacher_cdnrd_risk_count'], 1.0)
        self.assertEqual(parts['raw_teacher_cdnrd_donor_count'], 1.0)
        self.assertNotIn('raw_teacher_cdnrd_soft_weight_enabled', parts)
        self.assertIn('loss_contrib_raw_teacher_mean', contrib)
        self.assertIn('loss_contrib_raw_teacher_cdnrd', contrib)
        self.assertAlmostEqual(
            float(contrib['loss_contrib_raw_teacher_cdnrd'].detach()),
            float((parts['raw_teacher_cdnrd_rta_sp_lambda']
                   * parts['raw_teacher_cdnrd']).detach()), places=5)
        loss.backward()
        self.assertIsNotNone(model.cdnrd.bias.grad)
        self.assertTrue(torch.isfinite(model.cdnrd.bias.grad).all())
        self.assertTrue(all(not b.requires_grad
                            for b in model.cdnrd.buffers()))
        # P8：clip 参数集排除预测器参数，optimizer 仍能看到全部预测器参数。
        from training.train import rta_sp_clip_params
        trainable = [p for p in model.parameters() if p.requires_grad]
        clip_params, excluded = rta_sp_clip_params(cfg, model, trainable)
        cdnrd_ids = {id(p) for p in model.cdnrd.parameters()}
        self.assertEqual(excluded, len(cdnrd_ids))
        self.assertTrue(cdnrd_ids.isdisjoint({id(p) for p in clip_params}))
        self.assertTrue(cdnrd_ids.issubset({id(p) for p in trainable}))
        # 默认关闭时逐项原样返回，不改变旧路径 clip 参数集。
        off_model = MultimodalJEPA(build_config('tiny', dim=16), 11)
        same, off_excluded = rta_sp_clip_params(
            build_config('tiny', dim=16), off_model, trainable)
        self.assertEqual(off_excluded, 0)
        self.assertEqual(len(same), len(trainable))


class SourceKeyMixTests(unittest.TestCase):
    def test_larm_decoder_source_key_mix_config_migration_cli_and_invariance(self):
        """§2.2.292 LARM-SCA：默认关、迁移/冲突/CLI、逐头门参数、凸混合与梯度。"""
        import argparse
        import dataclasses
        from model.config import config_from_checkpoint
        from model.decoder import SourceCrossAttention, TextDecoder
        from training.optin.cli import add_optin_arguments, optin_config_kwargs

        cfg = build_config('tiny', dim=16)
        self.assertFalse(cfg.decoder_source_key_mix)
        old = dataclasses.asdict(cfg)
        old.pop('decoder_source_key_mix', None)
        self.assertFalse(config_from_checkpoint(old).decoder_source_key_mix)
        ok = build_config(
            'tiny', dim=16, decoder_source_key_mix=True,
            decoder_source_cross_attn=True, decoder_cross_attn_qk_norm='cosine')
        self.assertTrue(ok.decoder_source_key_mix)
        invalid = [
            dict(decoder_source_cross_attn=False,
                 decoder_cross_attn_qk_norm='cosine'),
            dict(decoder_source_cross_attn=True,
                 decoder_cross_attn_qk_norm='none'),
            dict(decoder_source_cross_attn=True,
                 decoder_cross_attn_qk_norm='cosine',
                 decoder_source_key_residual=True),
            dict(decoder_source_cross_attn=True,
                 decoder_cross_attn_qk_norm='cosine',
                 decoder_source_value_residual=True),
            dict(decoder_source_cross_attn=True,
                 decoder_cross_attn_qk_norm='cosine',
                 decoder_source_content_line=True),
            dict(decoder_source_cross_attn=True,
                 decoder_cross_attn_qk_norm='cosine',
                 decoder_cross_attn_msg_ratio_cap=0.1),
            dict(decoder_source_cross_attn=True,
                 decoder_cross_attn_qk_norm='cosine',
                 decoder_cross_attn_bounded_linear=True),
        ]
        for kw in invalid:
            with self.assertRaises(ValueError):
                build_config('tiny', dim=16, decoder_source_key_mix=True, **kw)

        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args, _ = parser.parse_known_args(['--decoder-source-key-mix', '1'])

        class _DefaultNone:
            def __init__(self, ns):
                self._ns = ns

            def __getattr__(self, name):
                return getattr(self._ns, name, None)

        kw = optin_config_kwargs(_DefaultNone(args))
        self.assertIn('decoder_source_key_mix', kw)
        self.assertTrue(kw.get('decoder_source_key_mix'))

        torch.manual_seed(51)
        off = SourceCrossAttention(
            16, 4, gate_init=0.2041241452319315, out_std=0.02,
            qk_norm='cosine', bound_out_unit=True).eval()
        torch.manual_seed(51)
        mix = SourceCrossAttention(
            16, 4, gate_init=0.2041241452319315, out_std=0.02,
            qk_norm='cosine', bound_out_unit=True, key_mix=True).eval()
        torch.manual_seed(51)
        res = SourceCrossAttention(
            16, 4, gate_init=0.2041241452319315, out_std=0.02,
            qk_norm='cosine', bound_out_unit=True, key_residual=True).eval()
        self.assertFalse(off.key_mix)
        self.assertTrue(mix.key_mix)
        self.assertIsNotNone(mix.key_mix_logits)
        self.assertEqual(mix.key_mix_logits.shape, (4,))
        self.assertTrue(torch.equal(mix.key_mix_logits, torch.zeros(4)))
        shared = {k: v for k, v in mix.state_dict().items()
                  if k != 'key_mix_logits'}
        off.load_state_dict(shared)
        res.load_state_dict(shared)
        self.assertEqual(
            sum(p.numel() for p in mix.parameters())
            - sum(p.numel() for p in off.parameters()), 4)
        self.assertEqual(
            set(mix.state_dict()) - set(off.state_dict()), {'key_mix_logits'})

        torch.manual_seed(52)
        h = torch.randn(2, 3, 16)
        src = torch.randn(2, 5, 16)
        sv = torch.tensor(
            [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
        with torch.no_grad():
            y_off = off(h, src, sv)
            y_res = res(h, src, sv)
            y_mix = mix(h, src, sv)
            self.assertTrue(torch.isfinite(y_mix).all())
            self.assertGreater(float((y_mix - y_off).abs().max()), 1e-6)
            # alpha=1/2 的凸线性恒等式：h+gate*O(0.5 M_F+0.5 M_R)
            # = 0.5(h+gate*O M_F)+0.5(h+gate*O M_R)。
            expected_half = 0.5 * (y_off + y_res)
            self.assertTrue(torch.allclose(
                y_mix, expected_half, atol=2e-5, rtol=2e-5))
            # 门趋近端点可恢复完整/残差 K 路由。
            mix.key_mix_logits.data.fill_(-100.0)
            y_low = mix(h, src, sv)
            self.assertTrue(torch.allclose(y_low, y_off, atol=2e-5, rtol=2e-5))
            mix.key_mix_logits.data.fill_(100.0)
            y_high = mix(h, src, sv)
            self.assertTrue(torch.allclose(y_high, y_res, atol=2e-5, rtol=2e-5))
            mix.key_mix_logits.data.zero_()
            y_none_mask = mix(h, src, None)
            self.assertTrue(torch.isfinite(y_none_mask).all())
            y0 = mix(h, src, torch.zeros_like(sv))
            self.assertTrue(torch.isfinite(y0).all())
            self.assertTrue(torch.allclose(y0, h, atol=1e-6, rtol=0.0))
        mix.train()
        out = mix(h, src, sv)
        out.pow(2).mean().backward()
        self.assertIsNotNone(mix.key_mix_logits.grad)
        self.assertTrue(torch.isfinite(mix.key_mix_logits.grad).all())
        self.assertGreater(float(mix.key_mix_logits.grad.abs().sum()), 0.0)
        for p in mix.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())

        dec_off = TextDecoder(
            32, 8, 16, 4, 1, backbone='hybrid', attn_layers=1,
            source_cross_attn=True, source_qk_norm='cosine',
            source_bound_out_unit=True)
        dec_on = TextDecoder(
            32, 8, 16, 4, 1, backbone='hybrid', attn_layers=1,
            source_cross_attn=True, source_qk_norm='cosine',
            source_bound_out_unit=True, source_key_mix=True)
        self.assertFalse(dec_off.source_cross_attn.key_mix)
        self.assertTrue(dec_on.source_cross_attn.key_mix)
        self.assertEqual(
            set(dec_on.state_dict()) - set(dec_off.state_dict()),
            {'source_cross_attn.key_mix_logits'})


class SourceCosGateTests(unittest.TestCase):
    def test_cag_sm_decoder_source_cos_gate_config_migration_cli_and_invariance(self):
        """§2.2.293 CAG-SM：默认关、迁移/冲突/CLI、恒等提升、门梯度与 all-invalid 边界。"""
        import argparse
        import dataclasses
        from model.config import config_from_checkpoint
        from model.decoder import SourceCrossAttention, TextDecoder
        from training.optin.cli import add_optin_arguments, optin_config_kwargs

        cfg = build_config('tiny', dim=16)
        self.assertFalse(cfg.decoder_source_cos_gate)
        old = dataclasses.asdict(cfg)
        old.pop('decoder_source_cos_gate', None)
        self.assertFalse(config_from_checkpoint(old).decoder_source_cos_gate)
        ok = build_config(
            'tiny', dim=16, decoder_source_cos_gate=True,
            decoder_source_cross_attn=True, decoder_cross_attn_qk_norm='cosine',
            decoder_cross_attn_bound_out_unit=True)
        self.assertTrue(ok.decoder_source_cos_gate)
        base = dict(
            decoder_source_cross_attn=True,
            decoder_cross_attn_qk_norm='cosine',
            decoder_cross_attn_bound_out_unit=True)
        invalid = [
            dict(decoder_source_cross_attn=False),
            dict(decoder_cross_attn_qk_norm='none'),
            dict(decoder_cross_attn_bound_out_unit=False),
            dict(decoder_cross_attn_gate_learnable=True),
            dict(decoder_source_value_residual=True),
            dict(decoder_source_key_residual=True),
            dict(decoder_source_key_mix=True,
                 decoder_cross_attn_qk_norm='cosine'),
            dict(decoder_source_content_line=True,
                 decoder_cross_attn_bounded_linear=True,
                 decoder_cross_attn_bound_out_unit=False),
            dict(decoder_cross_attn_msg_ratio_cap=0.1),
            dict(decoder_cross_attn_bounded_linear=True,
                 decoder_cross_attn_bound_out_unit=False),
            dict(decoder_cross_attn_bound_out_norm=True,
                 decoder_cross_attn_bound_out_unit=False),
        ]
        for kw in invalid:
            merged = dict(base)
            merged.update(kw)
            with self.assertRaises(ValueError):
                build_config('tiny', dim=16, decoder_source_cos_gate=True,
                             **merged)

        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args, _ = parser.parse_known_args(
            ['--decoder-source-cos-gate', '1'])

        class _DefaultNone:
            def __init__(self, ns):
                self._ns = ns

            def __getattr__(self, name):
                return getattr(self._ns, name, None)

        kw = optin_config_kwargs(_DefaultNone(args))
        self.assertIn('decoder_source_cos_gate', kw)
        self.assertTrue(kw.get('decoder_source_cos_gate'))

        torch.manual_seed(61)
        off = SourceCrossAttention(
            16, 4, gate_init=0.2041241452319315, out_std=0.02,
            qk_norm='cosine', bound_out_unit=True).eval()
        torch.manual_seed(61)
        cg = SourceCrossAttention(
            16, 4, gate_init=0.2041241452319315, out_std=0.02,
            qk_norm='cosine', bound_out_unit=True, cos_gate=True).eval()
        self.assertFalse(off.cos_gate)
        self.assertTrue(cg.cos_gate)
        self.assertIsNotNone(cg.cos_gate_logits)
        self.assertEqual(cg.cos_gate_logits.shape, (2,))
        self.assertTrue(torch.equal(cg.cos_gate_logits, torch.zeros(2)))
        shared = {k: v for k, v in cg.state_dict().items()
                  if k != 'cos_gate_logits'}
        off.load_state_dict(shared)
        self.assertEqual(
            sum(p.numel() for p in cg.parameters())
            - sum(p.numel() for p in off.parameters()), 2)
        self.assertEqual(
            set(cg.state_dict()) - set(off.state_dict()),
            {'cos_gate_logits'})

        torch.manual_seed(62)
        h = torch.randn(2, 3, 16)
        src = torch.randn(2, 5, 16)
        sv = torch.tensor(
            [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
        with torch.no_grad():
            y_off = off(h, src, sv)
            y_cg = cg(h, src, sv)
            self.assertTrue(torch.isfinite(y_cg).all())
            # a=b=0 恒等提升：2*sigmoid(0)=1，逐位退化基线。
            self.assertTrue(torch.allclose(y_cg, y_off, atol=1e-7, rtol=0.0))
            # 非零 a/b 改变门但保持有限。
            cg.cos_gate_logits.data.copy_(torch.tensor([2.0, 0.5]))
            y_mod = cg(h, src, sv)
            self.assertTrue(torch.isfinite(y_mod).all())
            self.assertGreater(float((y_mod - y_off).abs().max()), 1e-7)
            cg.cos_gate_logits.data.zero_()
            # 无 mask / 全零 mask 边界。
            self.assertTrue(torch.isfinite(cg(h, src, None)).all())
            y0 = cg(h, src, torch.zeros_like(sv))
            self.assertTrue(torch.isfinite(y0).all())
            self.assertTrue(torch.allclose(y0, h, atol=1e-6, rtol=0.0))
        cg.train()
        out = cg(h, src, sv)
        out.pow(2).mean().backward()
        self.assertIsNotNone(cg.cos_gate_logits.grad)
        self.assertTrue(torch.isfinite(cg.cos_gate_logits.grad).all())
        self.assertGreater(
            float(cg.cos_gate_logits.grad.abs().sum()), 0.0)
        for p in cg.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())

        dec_off = TextDecoder(
            32, 8, 16, 4, 1, backbone='hybrid', attn_layers=1,
            source_cross_attn=True, source_qk_norm='cosine',
            source_bound_out_unit=True)
        dec_on = TextDecoder(
            32, 8, 16, 4, 1, backbone='hybrid', attn_layers=1,
            source_cross_attn=True, source_qk_norm='cosine',
            source_bound_out_unit=True, source_cos_gate=True)
        self.assertFalse(dec_off.source_cross_attn.cos_gate)
        self.assertTrue(dec_on.source_cross_attn.cos_gate)
        self.assertEqual(
            set(dec_on.state_dict()) - set(dec_off.state_dict()),
            {'source_cross_attn.cos_gate_logits'})


class TrackingPolicyTests(unittest.TestCase):
    def test_trunk_whitelist_and_optin_groups(self):
        from training.tracking import build_tracking_policy
        cfg = build_config('tiny')
        policy = build_tracking_policy(cfg, '')
        self.assertTrue(policy.allow_stat('z_std_img'))
        self.assertTrue(policy.allow_stat('mbar_final_window_image_g'))
        self.assertTrue(policy.allow_part('jepa'))
        self.assertTrue(policy.allow_contrib('loss_contrib_recon'))
        self.assertTrue(policy.allow_part('token_window_n_img'))
        # 未列入 trunk/opt-in 的新键与旧实验键一律不记录（fail-closed）。
        self.assertFalse(policy.allow_part('asv_verifier'))
        self.assertFalse(policy.allow_contrib('loss_contrib_asv_verifier'))
        self.assertFalse(policy.allow_stat('brand_new_untracked_metric'))
        # 文本长度由 train.py 显式汇总写出，统计字典里的重复键不再二次记录。
        self.assertFalse(policy.allow_stat('txt_nonpad_tokens'))
        self.assertEqual(
            set(policy.filter_stats({'z_std_img': 1.0, 'txt_nonpad_tokens': 2.0})),
            {'z_std_img'})
        legacy = build_tracking_policy(cfg, 'legacy_features')
        self.assertTrue(legacy.allow_part('asv_verifier'))
        self.assertTrue(legacy.allow_contrib('loss_contrib_asv_verifier'))
        all_on = build_tracking_policy(cfg, 'all')
        self.assertTrue(all_on.allow_stat('mbar_seq_ema_fast_image_g'))
        self.assertTrue(all_on.allow_part('token_local_center_energy_img'))
        with self.assertRaises(ValueError):
            build_tracking_policy(cfg, 'no_such_group')

    def test_train_loop_default_drops_legacy_and_optin_restores(self):
        from training.train import train
        cfg = build_config(
            'tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=8, psi_enabled=False, anchor_frozen=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0, gram_anchor_weight=0.0,
            curriculum_enabled=False, pac_enabled=False)
        def run(tracking_optin):
            model = MultimodalJEPA(cfg, 11)
            samples = iter([(torch.randn(1, 3, 16, 16), torch.tensor([[1, 4, 0, 0]])) for _ in range(2)])
            writer = RecordingWriter()
            train(model, lambda: next(samples), pad_id=0, mask_id=10,
                  device=torch.device('cpu'), steps=1, lr=0.0001, optim='adamw',
                  writer=writer, max_grad_norm=1.0, grad_accum=1, diag_every=1,
                  schedule_steps=1, tracking_optin=tracking_optin)
            return writer
        default_writer = run('')
        self.assertIn(('train/loss', 1), default_writer.scalars)
        self.assertNotIn(('train/asv_verifier', 1), default_writer.scalars)
        self.assertNotIn(('train/loss_contrib_asv_verifier', 1), default_writer.scalars)
        self.assertNotIn(('train/cov', 1), default_writer.scalars)
        optin_writer = run('legacy_features')
        self.assertIn(('train/asv_verifier', 1), optin_writer.scalars)
        self.assertIn(('train/loss_contrib_asv_verifier', 1), optin_writer.scalars)

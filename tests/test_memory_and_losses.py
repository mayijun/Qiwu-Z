import copy; import tempfile; import unittest; from unittest import mock; import torch; import torch.nn.functional as F; from model.config import build_config
from model.encoder import SSMBlock, SelectiveSSMBlock, TextEncoder, center_ssm_norm_input, content_position_ids; from model.decoder import TextDecoder
from model.jepa import MultimodalJEPA; from training import losses as losses_mod; from training.losses import text_reconstruction_loss
from model.cumulative_memory import CumulativeMemoryBank, aggregate, moment_matmul, chan_merge, chan_merge_higher, higher_order_from_moments, higher_order_target, minimum_pr_spectral_from_moments, correlation_spectral_from_moments, rank_adaptive_spectral_from_moments, spectral_from_moments, trace_normalized_spectral_from_moments, IncompleteHigherMomentsError, MEMORY_FORMAT_VERSION
from training.losses import cosine_loss, centered_prediction_loss, cross_prediction_observations, frozen_token_anchor_loss, centered_anchor_normalized_loss, centered_cosine_anchor_loss, whitened_anchor_projection_loss, sequence_energy_gated_pr_loss, anchor_spectral_interpolation_loss, weak_direction_floor_loss, covariance_rank_diagnostics, covariance_rank_evidence, token_ipr_evidence, valid_token_rows, token_within_between, position_centered_diagnostics, gram_anchor_loss, pooled_mean_pr_term, paired_hsic_loss, paired_contrastive_loss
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

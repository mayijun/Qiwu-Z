import dataclasses; import unittest; import torch; from model.config import MJEPAConfig, build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA, normalize_state_dict_keys; from model.representation import update_target
from training.train import compile_for_training
def tiny_cfg(**overrides):
    return build_config('tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8, flow_heads=2, flow_depth=1, psi_enabled=False, anchor_frozen=False, cross_mask=False, **overrides)
class CheckpointTests(unittest.TestCase):
    def test_compiled_state_dict_roundtrip_shared_and_separate(self):
        for share in (False, True):
            with self.subTest(share=share):
                cfg = tiny_cfg(share_trunk=share); model = MultimodalJEPA(cfg, 11); compile_for_training(model, True, torch.device('cpu'))
                saved = model.state_dict_for_save(); self.assertFalse(any(('_orig_mod' in k or k.startswith('module.') for k in saved)))
                restored = MultimodalJEPA(cfg, 11); result = restored.load_state_dict_for_restore(saved); self.assertEqual(result.unexpected_keys, [])
                self.assertTrue(torch.equal(model.image_online._orig_mod.patch_embed.weight, restored.image_online.patch_embed.weight))
    def test_legacy_velocity_without_sigma_embed_copies_time_condition(self):
        cfg = tiny_cfg(score_enabled=True); model = MultimodalJEPA(cfg, 11); saved = model.state_dict_for_save()
        for key in list(saved):
            if key.startswith('velocity.sigma_embed.'):
                del saved[key]
        restored = MultimodalJEPA(cfg, 11); result = restored.load_state_dict_for_restore(saved); self.assertEqual(result.missing_keys, [])
        self.assertEqual(result.unexpected_keys, []); self.assertTrue(restored._sigma_embed_migrated_from_time)
        time_params = dict(model.velocity.time_embed.named_parameters())
        for name, param in restored.velocity.sigma_embed.named_parameters():
            self.assertTrue(torch.equal(param, time_params[name]))
    def test_new_sigma_embed_checkpoint_restores_independently(self):
        cfg = tiny_cfg(score_enabled=True); model = MultimodalJEPA(cfg, 11)
        with torch.no_grad():
            for p in model.velocity.sigma_embed.parameters():
                p.add_(0.125)
        saved = model.state_dict_for_save(); restored = MultimodalJEPA(cfg, 11); result = restored.load_state_dict_for_restore(saved)
        self.assertFalse(restored._sigma_embed_migrated_from_time); self.assertEqual(result.unexpected_keys, [])
        for (n, p), (n2, p2) in zip(model.velocity.sigma_embed.named_parameters(), restored.velocity.sigma_embed.named_parameters()):
            self.assertEqual(n, n2); self.assertTrue(torch.equal(p, p2))
    def test_unexpected_key_is_not_silently_ignored(self):
        cfg = tiny_cfg(); model = MultimodalJEPA(cfg, 11); saved = model.state_dict_for_save(); saved['not_a_real_parameter'] = torch.zeros(1)
        with self.assertRaisesRegex(RuntimeError, 'unexpected'):
            model.load_state_dict_for_restore(saved)
    def test_old_compiled_duplicate_aliases_normalize(self):
        cfg = tiny_cfg(share_trunk=True); model = MultimodalJEPA(cfg, 11); saved = model.state_dict_for_save()
        for key, value in model.state_dict().items():
            if key.startswith('image_online.core.'):
                alias = key.replace('image_online.', 'image_online._orig_mod.', 1); saved[alias] = value
        normalized = normalize_state_dict_keys(saved); self.assertIn('image_online.core.blocks.0.norm1.weight', normalized); restored = MultimodalJEPA(cfg, 11)
        restored.load_state_dict_for_restore(saved)
    def test_shared_trunk_ema_updates_once_after_compile(self):
        cfg = tiny_cfg(share_trunk=True); model = MultimodalJEPA(cfg, 11); compile_for_training(model, True, torch.device('cpu'))
        with torch.no_grad():
            for p in model.shared_online.parameters():
                p.fill_(1.0)
            for p in model.shared_target.parameters():
                p.fill_(0.0)
        update_target(model, 0.9); values = {round(p.flatten()[0].item(), 6) for p in model.shared_target.parameters()}; self.assertEqual(values, {0.1})
    def test_target_and_anchor_are_restored_not_reinitialized(self):
        cfg = tiny_cfg(share_trunk=True); cfg.anchor_frozen = True; model = MultimodalJEPA(cfg, 11)
        with torch.no_grad():
            for p in model.image_target.parameters():
                p.fill_(0.25)
            for p in model.shared_target.parameters():
                p.fill_(0.25)
            for p in model.anchor_image.parameters():
                p.fill_(0.75)
        saved = model.state_dict_for_save(); self.assertTrue(any((k.startswith('image_target.') for k in saved)))
        self.assertTrue(any((k.startswith('anchor_image.') for k in saved))); restored = MultimodalJEPA(cfg, 11); restored.load_state_dict_for_restore(saved)
        restored.restore_missing_targets_from_online(saved)
        target_value = next((p for n, p in restored.image_target.named_parameters() if n == 'patch_embed.weight'))
        anchor_value = next((p for n, p in restored.anchor_image.named_parameters() if n == 'patch_embed.weight'))
        self.assertTrue(torch.allclose(target_value, torch.full_like(target_value, 0.25)))
        self.assertTrue(torch.allclose(anchor_value, torch.full_like(anchor_value, 0.75)))
    def test_shared_checkpoint_init_separate_trunk_restores_target_and_anchor_core(self):
        cfg = dataclasses.replace(tiny_cfg(share_trunk=True), anchor_frozen=True); model = MultimodalJEPA(cfg, 11)
        with torch.no_grad():
            for p in model.shared_target.parameters():
                p.add_(0.5)
            for p in model.anchor_image.parameters():
                p.add_(0.25)
        saved = model.state_dict_for_save(); sep = MultimodalJEPA(dataclasses.replace(tiny_cfg(share_trunk=False), anchor_frozen=True), 11)
        result = sep.load_state_dict_for_restore(saved); self.assertEqual(result.unexpected_keys, [])
        for name, p in sep.image_target.core.named_parameters():
            self.assertTrue(torch.allclose(p, model.shared_target.get_parameter(name)), name)
        for name, p in sep.text_target.core.named_parameters():
            self.assertTrue(torch.allclose(p, model.shared_target.get_parameter(name)), name)
        for name, p in sep.anchor_text.core.named_parameters():
            self.assertTrue(torch.allclose(p, model.anchor_image.core.get_parameter(name)), name)
    def test_old_config_fields_migrated_everywhere(self):
        raw = dataclasses.asdict(build_config('tiny')); raw.update(align_var_weight=0.5, rho_removed=123); cfg = config_from_checkpoint(raw)
        self.assertEqual(cfg.escape_loss_weight, 0.5); self.assertFalse(hasattr(cfg, 'rho_removed'))
    def test_m4_and_co_train_guard_defaults_and_old_ckpt_migration(self):
        cfg = build_config('tiny')
        self.assertEqual(cfg.core_norm_kind, 'layernorm')
        for preset in ('0.3b', '1b', '3b', '7b'):
            self.assertEqual(build_config(preset).core_norm_kind, 'layernorm', preset)
        old_core = dataclasses.asdict(cfg)
        old_core.pop('core_norm_kind', None)
        self.assertEqual(config_from_checkpoint(old_core).core_norm_kind, 'layernorm')
        self.assertEqual(build_config('tiny', core_norm_kind='scalar_rms').core_norm_kind,
                         'scalar_rms')
        stream = build_config('0.3b_stream')
        self.assertEqual(stream.core_norm_kind, 'layernorm')
        self.assertEqual(stream.image_frontend, 'siglip2')
        self.assertEqual(stream.text_frontend, 'siglip2_text')
        self.assertTrue(stream.native_text_no_mask)
        self.assertEqual(stream.sample_pool_kind, 'mean')
        self.assertTrue(stream.teacher_global_token)
        self.assertEqual(stream.raw_teacher_mean_weight, 1.0)
        self.assertTrue(stream.raw_teacher_mean_target_center)
        self.assertTrue(stream.semantic_pool_token)
        self.assertEqual(stream.semantic_pool_lr_scale, 10.0)
        self.assertTrue(stream.semantic_pool_stopgrad_non_rta)
        self.assertEqual(stream.encoder_co_train_guard, 'on')
        self.assertTrue(cfg.decoder_source_cross_attn)
        self.assertTrue(cfg.decoder_block_source_attn)
        self.assertTrue(stream.decoder_block_source_attn)
        self.assertEqual(cfg.decoder_cross_attn_lr_scale, 25.0)
        self.assertFalse(cfg.decoder_cross_attn_gate_learnable)
        self.assertEqual(cfg.decoder_cross_attn_gate_value, 0.2041241452319315)
        self.assertEqual(cfg.decoder_cross_attn_qk_norm, 'cosine')
        self.assertTrue(cfg.decoder_cross_attn_bound_out_unit)
        self.assertEqual(cfg.decoder_source_skip, 0.0)
        self.assertEqual(cfg.encoder_co_train_guard, 'auto')
        self.assertEqual(cfg.co_train_window_pr_weight, 100.0)
        self.assertEqual(cfg.co_train_window_pr_r, 32)
        self.assertEqual(cfg.co_train_window_pr_samples, 32)

    def test_shared_trunk_default_transformer_and_historical_exceptions(self):
        # 2026-12-25：PSCO 不再必要，新配置/生产 preset 的共享主干默认 transformer。
        self.assertEqual(MJEPAConfig().trunk_backbone, "transformer")
        self.assertEqual(build_config("tiny").trunk_backbone, "transformer")
        for preset in ("0.3b", "1b", "3b", "7b"):
            cfg = build_config(preset)
            self.assertTrue(cfg.share_trunk, preset)
            self.assertEqual(cfg.trunk_backbone, "transformer", preset)
        stream = build_config("0.3b_stream")
        self.assertEqual(stream.trunk_backbone, "transformer")
        self.assertEqual(stream.core_norm_kind, "layernorm")
        # 历史 pin 与显式覆盖保留：0.3b_real 仍 hybrid，显式 --trunk-backbone 仍生效。
        real = build_config("0.3b_real", head_frame_init="frame.pt",
                            pooled_protect_basis="protect.npz")
        self.assertEqual(real.trunk_backbone, "hybrid")
        self.assertFalse(real.decoder_block_source_attn)
        self.assertEqual(build_config("0.3b", trunk_backbone="hybrid").trunk_backbone,
                         "hybrid")
        # 旧 ckpt 已保存的 hybrid 不被新默认覆盖；缺字段迁移保持历史行为。
        old = dataclasses.asdict(build_config("0.3b"))
        old["trunk_backbone"] = "hybrid"
        self.assertEqual(config_from_checkpoint(old).trunk_backbone, "hybrid")
        old_missing = dataclasses.asdict(build_config("tiny"))
        old_missing.pop("trunk_backbone", None)
        old_missing["backbone"] = "hybrid"
        self.assertEqual(config_from_checkpoint(old_missing).trunk_backbone, "")

    def test_per_dim_rms_norm_opt_in(self):
        import torch
        from model.encoder import PerDimRMSNorm, _make_norm
        cfg = build_config('tiny', core_norm_kind='rms')
        self.assertEqual(cfg.core_norm_kind, 'rms')
        with self.assertRaises(ValueError):
            build_config('tiny', core_norm_kind='bad')
        norm = _make_norm(8, 'rms')
        self.assertIsInstance(norm, PerDimRMSNorm)
        self.assertEqual(tuple(norm.weight.shape), (8,))
        self.assertIsNone(getattr(norm, 'bias', None))
        self.assertEqual(torch.unique(norm.weight).tolist(), [1.0])
        x = torch.tensor([[1.0, 2.0, 0.0, -1.0, 0.5, 0.5, -2.0, 1.0]])
        y = norm(x)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(torch.isfinite(y).all())
        self.assertAlmostEqual(float(y.float().pow(2).mean().detach()), 1.0, places=5)
        xb = x.clone().requires_grad_(True)
        norm(xb).pow(2).mean().backward()
        self.assertIsNotNone(xb.grad)
        self.assertGreater(float(xb.grad.abs().sum()), 0.0)
        self.assertIsNotNone(norm.weight.grad)
        self.assertGreater(float(norm.weight.grad.abs().sum()), 0.0)
        self.assertEqual(cfg.co_train_mean_pr_weight, 100.0)
        self.assertEqual(cfg.co_train_mean_pr_r, 16)
        self.assertEqual(cfg.co_train_mean_pr_samples, 32)
        old = dataclasses.asdict(cfg)
        for key in ('decoder_source_cross_attn', 'decoder_block_source_attn',
                    'decoder_cross_attn_lr_scale',
                    'decoder_cross_attn_gate_learnable', 'decoder_source_skip',
                    'decoder_cross_attn_gate_value', 'decoder_cross_attn_qk_norm',
                    'decoder_cross_attn_bound_out_unit',
                    'encoder_co_train_guard', 'require_head_frame_init'):
            old.pop(key, None)
        restored = config_from_checkpoint(old)
        self.assertFalse(restored.decoder_source_cross_attn)
        self.assertEqual(restored.decoder_cross_attn_lr_scale, 1.0)
        self.assertTrue(restored.decoder_cross_attn_gate_learnable)
        self.assertEqual(restored.decoder_cross_attn_gate_value, 1.0)
        self.assertEqual(restored.decoder_cross_attn_qk_norm, 'none')
        self.assertFalse(restored.decoder_cross_attn_bound_out_unit)
        self.assertEqual(restored.decoder_source_skip, 0.0)
        self.assertEqual(restored.encoder_co_train_guard, 'off')
        self.assertFalse(restored.require_head_frame_init)
        explicit = build_config('tiny', decoder_cross_attn_qk_norm='none',
                                decoder_cross_attn_gate_value=1.0,
                                decoder_cross_attn_bound_out_unit=False)
        self.assertEqual(explicit.decoder_cross_attn_qk_norm, 'none')
        self.assertEqual(explicit.decoder_cross_attn_gate_value, 1.0)
        self.assertFalse(explicit.decoder_cross_attn_bound_out_unit)
    def test_inference_cap_default_migration_override_and_cli(self):
        import os, tempfile
        from inference.run import load_checkpoint, _build_arg_parser, _cfg_overrides_from_args
        cfg = build_config('tiny')
        self.assertEqual(cfg.decoder_cross_attn_msg_ratio_cap, 0.0)
        self.assertEqual(cfg.decoder_cross_attn_msg_cap_mode, 'hard')
        old = dataclasses.asdict(cfg)
        old.pop('decoder_cross_attn_msg_ratio_cap', None)
        old.pop('decoder_cross_attn_msg_cap_mode', None)
        restored = config_from_checkpoint(old)
        self.assertEqual(restored.decoder_cross_attn_msg_ratio_cap, 0.0)
        self.assertEqual(restored.decoder_cross_attn_msg_cap_mode, 'hard')
        cfg3 = build_config('0.3b_real', head_frame_init='frame.pt', pooled_protect_basis='protect.npz')
        self.assertEqual(cfg3.decoder_cross_attn_msg_ratio_cap, 0.0)
        self.assertEqual(cfg3.decoder_cross_attn_msg_cap_mode, 'hard')
        parser = _build_arg_parser()
        self.assertIsNone(_cfg_overrides_from_args(parser.parse_args(['--ckpt', 'x.pt'])))
        a1 = parser.parse_args(['--ckpt', 'x.pt', '--decoder-cross-attn-msg-ratio-cap', '1.95',
                                '--decoder-cross-attn-msg-cap-mode', 'hard'])
        self.assertEqual(_cfg_overrides_from_args(a1),
                         {'decoder_cross_attn_msg_ratio_cap': 1.95,
                          'decoder_cross_attn_msg_cap_mode': 'hard'})
        model = MultimodalJEPA(tiny_cfg(), 11)
        blob = {'cfg': dataclasses.asdict(tiny_cfg()), 'model': model.state_dict_for_save(), 'vocab_size': 11}
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'ckpt.pt')
            torch.save(blob, path)
            m0, c0, _ = load_checkpoint(path, torch.device('cpu'))
            self.assertEqual(m0.text_decoder.source_cross_attn.msg_ratio_cap, 0.0)
            self.assertEqual(m0.text_decoder.source_cross_attn.msg_cap_mode, 'hard')
            m1, c1, _ = load_checkpoint(
                path, torch.device('cpu'),
                cfg_overrides={'decoder_cross_attn_msg_ratio_cap': 1.95,
                               'decoder_cross_attn_msg_cap_mode': 'hard'})
            self.assertEqual(m1.text_decoder.source_cross_attn.msg_ratio_cap, 1.95)
            self.assertEqual(m1.text_decoder.source_cross_attn.msg_cap_mode, 'hard')
            self.assertEqual(c1.decoder_cross_attn_msg_ratio_cap, 1.95)
            for bad in ({'decoder_cross_attn_msg_ratio_cap': -0.1},
                        {'decoder_cross_attn_msg_ratio_cap': float('nan')},
                        {'decoder_cross_attn_msg_cap_mode': 'bogus'},
                        {'not_a_field': 1}):
                with self.assertRaises(ValueError):
                    load_checkpoint(path, torch.device('cpu'), cfg_overrides=bad)
            with self.assertRaises(ValueError):
                load_checkpoint(path, torch.device('cpu'),
                                cfg_overrides={'decoder_source_cross_attn': False,
                                               'decoder_cross_attn_msg_ratio_cap': 1.95})
    def test_0_3b_real_preset_pins_de_facto_recipe_and_requires_artifacts(self):
        with self.assertRaises(ValueError):
            build_config('0.3b_real')
        with self.assertRaises(ValueError):
            build_config('0.3b_real', head_frame_init='frame.pt')
        with self.assertRaises(ValueError):
            build_config('0.3b_real', pooled_protect_basis='protect.npz')
        cfg = build_config('0.3b_real', head_frame_init='frame.pt', pooled_protect_basis='protect.npz')
        self.assertEqual(cfg.image_frontend, 'siglip2')
        self.assertEqual(cfg.text_frontend, 'siglip2_text')
        self.assertTrue(cfg.freeze_vision)
        self.assertTrue(cfg.freeze_text_tower)
        self.assertTrue(cfg.native_text_no_mask)
        self.assertEqual(cfg.text_mask_ratio, -1.0)
        self.assertEqual(cfg.sample_pool_kind, 'mean')
        self.assertEqual(cfg.native_pool_distill_weight, 0.5)
        self.assertEqual(cfg.native_pool_residual_weight, 0.05)
        self.assertTrue(cfg.native_pool_shared_adapter)
        self.assertEqual(cfg.text_head_lowrank_rank, 0)
        self.assertEqual(cfg.encoder, 'hybrid')
        self.assertEqual(cfg.trunk_backbone, 'hybrid')
        self.assertEqual(cfg.decoder, 'hybrid')
        self.assertEqual(cfg.core_norm_kind, 'scalar_rms')
        self.assertEqual(cfg.pooled_protect_rank, 96)
        self.assertEqual(cfg.pooled_protect_mode, 'head')
        self.assertTrue(cfg.decoder_source_cross_attn)
        self.assertEqual(cfg.decoder_cross_attn_lr_scale, 25.0)
        self.assertFalse(cfg.decoder_cross_attn_gate_learnable)
        self.assertEqual(cfg.decoder_cross_attn_gate_value, 1.0)
        self.assertEqual(cfg.decoder_cross_attn_qk_norm, 'none')
        self.assertFalse(cfg.decoder_cross_attn_bound_out_unit)
        self.assertEqual(cfg.decoder_source_skip, 0.0)
    def test_c56_teacher_protocol_config_roundtrip_and_old_default(self):
        raw = dataclasses.asdict(build_config('tiny', native_pool_distill_weight=0.05, native_pool_text_last_nomask=True)); cfg = config_from_checkpoint(raw)
        self.assertTrue(cfg.native_pool_text_last_nomask); old = dataclasses.asdict(build_config('tiny', native_pool_distill_weight=0.05))
        old.pop('native_pool_text_last_nomask', None); restored = config_from_checkpoint(old); self.assertFalse(restored.native_pool_text_last_nomask)
    def test_c57_text_mask_config_roundtrip_and_old_default(self):
        raw = dataclasses.asdict(build_config('tiny', native_text_no_mask=True)); self.assertTrue(config_from_checkpoint(raw).native_text_no_mask)
        old = dataclasses.asdict(build_config('tiny')); old.pop('native_text_no_mask', None); self.assertFalse(config_from_checkpoint(old).native_text_no_mask)
    def test_c8_config_roundtrip_and_old_defaults_off(self):
        raw = dataclasses.asdict(build_config('tiny', token_center_anchor_weight=0.1, token_center_anchor_min_energy=0.02, token_center_pr_weight=0.2, token_center_pr_r_cap=8, token_center_pr_energy_low=0.015, token_center_pr_energy_high=0.04))
        cfg = config_from_checkpoint(raw); self.assertEqual(cfg.token_center_anchor_weight, 0.1); self.assertEqual(cfg.token_center_anchor_min_energy, 0.02)
        self.assertEqual(cfg.token_center_pr_weight, 0.2); self.assertEqual(cfg.token_center_pr_r_cap, 8)
        self.assertEqual(cfg.token_center_pr_energy_low, 0.015); self.assertEqual(cfg.token_center_pr_energy_high, 0.04)
        old = dataclasses.asdict(build_config('tiny'))
        for key in list(old):
            if key.startswith('token_center_'):
                del old[key]
        restored = config_from_checkpoint(old); self.assertEqual(restored.token_center_anchor_weight, 0.0)
        self.assertEqual(restored.token_center_pr_weight, 0.0); self.assertEqual(restored.token_center_pr_r_cap, 4)
    def test_c18_freeze_frontend_config_roundtrip_and_old_defaults_off(self):
        raw = dataclasses.asdict(build_config('tiny', freeze_frontend_txt=True, freeze_frontend_img=False)); cfg = config_from_checkpoint(raw)
        self.assertTrue(cfg.freeze_frontend_txt); self.assertFalse(cfg.freeze_frontend_img); old = dataclasses.asdict(build_config('tiny'))
        del old['freeze_frontend_txt']; del old['freeze_frontend_img']; restored = config_from_checkpoint(old); self.assertFalse(restored.freeze_frontend_txt)
        self.assertFalse(restored.freeze_frontend_img)
    def test_c834_tgc_rta_default_active_validation_and_old_ckpt_migration(self):
        cfg = build_config('tiny')
        self.assertTrue(cfg.raw_teacher_mean_target_center)
        self.assertEqual(cfg.raw_teacher_mean_weight, 0.0)
        old = dataclasses.asdict(cfg); old.pop('raw_teacher_mean_target_center', None)
        self.assertFalse(config_from_checkpoint(old).raw_teacher_mean_target_center)
        active = build_config('tiny', teacher_global_token=True, raw_teacher_mean_weight=1.0)
        self.assertTrue(active.raw_teacher_mean_target_center)
        with self.assertRaises(ValueError):
            build_config('tiny', teacher_global_token=True, raw_teacher_mean_weight=1.0, z_output_center=True)
        self.assertTrue(build_config('tiny', z_output_center=True).raw_teacher_mean_target_center)
        self.assertFalse(build_config('tiny', teacher_global_token=True, raw_teacher_mean_weight=1.0,
                                     z_output_center=True, raw_teacher_mean_target_center=False).raw_teacher_mean_target_center)
    def test_ogc_zoc_semantic_pool_buffer_and_checkpoint(self):
        """§2.2.285：semantic_pool_token+ZOC 的 token 读取、因果 buffer、恢复。"""
        from types import SimpleNamespace
        from unittest.mock import patch
        from model.encoder import ImageEncoder, masked_token_mean
        class DummyVision(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.config = SimpleNamespace(hidden_size=16)
                self.dummy = torch.nn.Parameter(torch.zeros(1))
            def forward(self, pixel_values, interpolate_pos_encoding=False):
                feat = torch.arange(64, dtype=pixel_values.dtype).view(1, 4, 16) / 16.0
                return SimpleNamespace(last_hidden_state=feat.expand(pixel_values.size(0), -1, -1).clone())
        kw = dict(image_size=32, patch_size=16, channels=3, dim=16, heads=4,
                  depth=1, mlp_ratio=4.0, hidden_dim=16, image_frontend='siglip2',
                  semantic_pool_token=True, semantic_pool_stopgrad_non_rta=True,
                  z_output_center=True, z_output_center_window=200)
        with patch('transformers.AutoConfig.from_pretrained', return_value=SimpleNamespace(model_type='siglip2')), patch('transformers.Siglip2VisionModel.from_pretrained', return_value=DummyVision()):
            enc = ImageEncoder(**kw).eval()
            img = torch.randn(2, 3, 32, 32)
            z, v = enc(img); raw = enc._last_semantic_pool.detach().clone()
            self.assertTrue(torch.allclose(masked_token_mean(z, v), raw, atol=1e-5))
            enc.update_z_output_mean(z, v)
            self.assertEqual(int(enc.z_out_mean_count.item()), 1)
            self.assertTrue(torch.allclose(enc.z_out_mean, raw.mean(0), atol=1e-5))
            z2, v2 = enc(img); raw2 = enc._last_semantic_pool.detach().clone()
            self.assertTrue(torch.allclose(
                masked_token_mean(z2, v2), raw2 - enc.z_out_mean, atol=1e-5))
            self.assertGreater(float(enc.z_out_mean.detach().norm()), 1e-4)
            self.assertFalse(torch.allclose(masked_token_mean(z2, v2), raw2, atol=1e-4))
            enc.update_z_output_mean(z2, v2)
            self.assertEqual(int(enc.z_out_mean_count.item()), 2)
            sd = enc.state_dict()
            self.assertIn('z_out_mean', sd); self.assertIn('z_out_mean_count', sd)
            enc2 = ImageEncoder(**kw).eval()
            enc2.load_state_dict(sd, strict=True)
            self.assertTrue(torch.allclose(enc2.z_out_mean, enc.z_out_mean))
            self.assertEqual(int(enc2.z_out_mean_count.item()), 2)

class VisualGridTests(unittest.TestCase):
    def test_siglip_config_uses_16px_decoder_grid(self):
        from types import SimpleNamespace; from unittest.mock import patch
        class DummyVision(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.config = SimpleNamespace(hidden_size=16)
            def forward(self, pixel_values, interpolate_pos_encoding=False):
                return SimpleNamespace(last_hidden_state=pixel_values.new_zeros(pixel_values.size(0), 4, 16))
        cfg = build_config('tiny', image_frontend='siglip2', dim=16, hidden_dim=16, depth=1, heads=4, flow_heads=2, psi_enabled=False, cross_mask=False, anchor_frozen=False)
        self.assertEqual(cfg.n_patches, 4)
        with patch('transformers.AutoConfig.from_pretrained', return_value=SimpleNamespace(model_type='siglip')), patch('transformers.SiglipVisionModel.from_pretrained', return_value=DummyVision()):
            model = MultimodalJEPA(cfg, 11)
        self.assertEqual(model.image_decoder.n_patches, 4); image = model.image_decoder(torch.randn(2, 4, 16))
        self.assertEqual(tuple(image.shape), (2, 3, 32, 32))
    def test_siglip2_patch_inputs_and_mask_before_attention(self):
        from types import SimpleNamespace; from unittest.mock import patch
        class PatchVision(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.config = SimpleNamespace(hidden_size=16, patch_size=16)
                self.embeddings = SimpleNamespace(patch_embedding=torch.nn.Linear(3 * 16 * 16, 16)); self.dummy = torch.nn.Parameter(torch.zeros(1))
                self.last_inputs = None
            def forward(self, **kwargs):
                self.last_inputs = kwargs; patches = kwargs['pixel_values']
                return SimpleNamespace(last_hidden_state=patches.new_zeros(patches.size(0), patches.size(1), 16))
        cfg = build_config('tiny', image_size=32, image_frontend='siglip2', dim=16, hidden_dim=16, depth=1, heads=4, flow_heads=2, psi_enabled=False, cross_mask=False, anchor_frozen=True)
        with patch('transformers.AutoConfig.from_pretrained', return_value=SimpleNamespace(model_type='siglip2')), patch('transformers.Siglip2VisionModel.from_pretrained', return_value=PatchVision()):
            model = MultimodalJEPA(cfg, 11)
        mask = torch.tensor([[True, False, False, False], [False, True, False, False]]); model.image_online(torch.randn(2, 3, 32, 32), mask=mask)
        inputs = model.image_online.patch_embed.vision.last_inputs; self.assertEqual(tuple(inputs['pixel_values'].shape), (2, 4, 3 * 16 * 16))
        self.assertEqual(tuple(inputs['spatial_shapes'].shape), (2, 2)); self.assertTrue(torch.all(inputs['pixel_attention_mask'] == 1))
        self.assertTrue(torch.count_nonzero(inputs['pixel_values'][0, 0]) == 0); self.assertTrue(torch.count_nonzero(inputs['pixel_values'][1, 1]) == 0)
        self.assertTrue(torch.count_nonzero(inputs['pixel_values'][0, 1]) > 0)
        self.assertIs(model.image_target.patch_embed.vision, model.image_online.patch_embed.vision)
        self.assertIs(model.anchor_image.patch_embed.vision, model.image_online.patch_embed.vision)
        vision_param = next(model.image_online.patch_embed.vision.parameters()); before = vision_param.detach().clone(); update_target(model, decay=0.99)
        self.assertTrue(torch.equal(vision_param, before)); model.train(); self.assertFalse(model.image_online.patch_embed.vision.training)
        saved = model.state_dict_for_save(); self.assertFalse(any(('.patch_embed.vision.' in k for k in saved)))
        self.assertTrue(any((k.startswith('image_online.patch_embed.proj.') for k in saved)))
        with patch('transformers.AutoConfig.from_pretrained', return_value=SimpleNamespace(model_type='siglip2')), patch('transformers.Siglip2VisionModel.from_pretrained', return_value=PatchVision()):
            restored = MultimodalJEPA(cfg, 11)
        restored.load_state_dict_for_restore(saved); self.assertIs(restored.image_target.patch_embed.vision, restored.image_online.patch_embed.vision)
    def test_frozen_siglip_position_interpolation_cache_equivalence_and_version(self):
        from model.encoder import cache_frozen_siglip_pos_embeddings
        class PosEmbeddings(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.position_embedding = torch.nn.Embedding(4, 8); self.position_ids = torch.arange(4).unsqueeze(0); self.calls = 0
            def interpolate_pos_encoding(self, embeddings, height, width):
                self.calls += 1; grid = int(embeddings.shape[1] ** 0.5); table = self.position_embedding.weight.view(1, 2, 2, 8).permute(0, 3, 1, 2)
                out = torch.nn.functional.interpolate(table, size=(grid, grid), mode='bicubic', align_corners=False)
                return out.permute(0, 2, 3, 1).view(1, -1, 8)
        vision = torch.nn.Module(); emb = PosEmbeddings(); vision.embeddings = emb; before = emb.position_embedding.weight.detach().clone()
        x = torch.randn(1, 16, 8); expected = emb.interpolate_pos_encoding(x, 64, 64); self.assertEqual(emb.calls, 1)
        cache_frozen_siglip_pos_embeddings(vision); torch.testing.assert_close(emb.interpolate_pos_encoding(x, 64, 64), expected)
        self.assertEqual(emb.calls, 2); emb.position_embedding.weight.requires_grad_(False); cached_first = emb.interpolate_pos_encoding(x, 64, 64)
        cached_second = emb.interpolate_pos_encoding(x, 64, 64); torch.testing.assert_close(cached_first, expected); self.assertIs(cached_first, cached_second)
        self.assertEqual(emb.calls, 3)
        with torch.no_grad():
            emb.position_embedding.weight.add_(0.25)
        changed = emb.interpolate_pos_encoding(x, 64, 64); self.assertFalse(torch.allclose(changed, cached_first)); self.assertEqual(emb.calls, 4)
        with torch.no_grad():
            emb.position_embedding.weight.copy_(before)
        restored = emb.interpolate_pos_encoding(x, 64, 64); torch.testing.assert_close(restored, expected); self.assertEqual(emb.calls, 5)
        native = torch.randn(1, 4, 8); native_first = emb.interpolate_pos_encoding(native, 32, 32); native_second = emb.interpolate_pos_encoding(native, 32, 32)
        torch.testing.assert_close(native_first, native_second); self.assertEqual(emb.calls, 7)
    def test_fixed_resolution_siglip2_uses_siglip_class(self):
        from types import SimpleNamespace; from unittest.mock import patch; from model.encoder import SigLIP2Frontend
        class FixedVision(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.config = SimpleNamespace(hidden_size=16, patch_size=16); self.last_interpolate = None
            def forward(self, pixel_values, interpolate_pos_encoding=False):
                self.last_interpolate = interpolate_pos_encoding; return SimpleNamespace(last_hidden_state=pixel_values.new_zeros(pixel_values.size(0), 4, 16))
        vision = FixedVision()
        with patch('transformers.AutoConfig.from_pretrained', return_value=SimpleNamespace(model_type='siglip')), patch('transformers.SiglipVisionModel.from_pretrained', return_value=vision) as load:
            front = SigLIP2Frontend('fixed-siglip2', hidden_dim=32, image_size=32); front(torch.zeros(1, 3, 32, 32))
        load.assert_called_once_with('fixed-siglip2', use_kernels=False); self.assertIs(front.vision, vision); self.assertTrue(vision.last_interpolate)


class PGCTConfigCheckpointTests(unittest.TestCase):
    def test_pgct_config_defaults_validation_and_old_ckpt_migration(self):
        cfg = tiny_cfg()
        self.assertEqual(cfg.raw_teacher_pgct_weight, 0.0)
        self.assertEqual(cfg.raw_teacher_pgct_mode, 'fixed')
        self.assertTrue(cfg.raw_teacher_pgct_stopgrad)
        self.assertEqual(cfg.raw_teacher_pgct_private_weight, 1.0)
        self.assertEqual(cfg.raw_teacher_pgct_metric_norm, 'none')
        old = dataclasses.asdict(cfg)
        for key in list(old):
            if key.startswith('raw_teacher_pgct_'):
                del old[key]
        migrated = config_from_checkpoint(old)
        self.assertEqual(migrated.raw_teacher_pgct_weight, 0.0)
        self.assertTrue(migrated.raw_teacher_pgct_stopgrad)
        self.assertEqual(migrated.raw_teacher_pgct_metric_norm, 'none')
        with self.assertRaises(ValueError):
            tiny_cfg(teacher_global_token=True, raw_teacher_pgct_weight=1.0,
                     raw_teacher_pgct_mode='fixed')
        with self.assertRaises(ValueError):
            tiny_cfg(raw_teacher_pgct_metric_norm='bogus')
        with self.assertRaises(ValueError):
            tiny_cfg(raw_teacher_pgct_metric_norm='trace', raw_teacher_pgct_weight=0.0)
        with self.assertRaises(ValueError):
            tiny_cfg(raw_teacher_pgct_basis='some.pt', raw_teacher_pgct_weight=0.0)
        with self.assertRaises(ValueError):
            tiny_cfg(teacher_global_token=True, raw_teacher_pgct_weight=1.0,
                     raw_teacher_pgct_mode='online', raw_teacher_mean_target_center=True,
                     z_output_center=True)
        ok = tiny_cfg(teacher_global_token=True, raw_teacher_pgct_weight=1.0,
                      raw_teacher_pgct_mode='online', raw_teacher_pgct_online_capacity=16,
                      raw_teacher_pgct_online_min_fit=8, raw_teacher_pgct_metric_norm='trace',
                      semantic_pool_token=True, native_text_no_mask=True,
                      image_frontend='siglip2', text_frontend='siglip2_text')
        self.assertEqual(ok.raw_teacher_pgct_mode, 'online')
        self.assertEqual(ok.raw_teacher_pgct_metric_norm, 'trace')

    def test_pgct_online_buffers_save_resume_and_old_ckpt_missing_allowed(self):
        from types import SimpleNamespace
        from model.optin.pgct import PGCTOperator
        cfg = tiny_cfg()
        op_cfg = SimpleNamespace(
            dim=cfg.dim, raw_teacher_pgct_mode='online', raw_teacher_pgct_basis='',
            raw_teacher_pgct_private_weight=1.0, raw_teacher_pgct_ridge=1e-2,
            raw_teacher_pgct_cov_ridge=1e-4, raw_teacher_pgct_online_capacity=16,
            raw_teacher_pgct_online_min_fit=8, raw_teacher_pgct_online_refit_every=8)
        model = MultimodalJEPA(cfg, 11)
        model.pgct = PGCTOperator(op_cfg)
        model.cfg.raw_teacher_pgct_weight = 1.0
        d = int(cfg.dim)
        g = torch.Generator().manual_seed(5)
        gi = torch.randn(8, d, generator=g); gt = torch.randn(8, d, generator=g)
        ci = torch.randn(8, d, generator=g); ct = torch.randn(8, d, generator=g)
        model.pgct.train()
        with torch.no_grad():
            model.pgct.observe(gi, gt, ci, ct)
        self.assertTrue(model.pgct.ready)
        saved = model.state_dict_for_save()
        restored = MultimodalJEPA(cfg, 11)
        restored.pgct = PGCTOperator(op_cfg)
        restored.cfg.raw_teacher_pgct_weight = 1.0
        result = restored.load_state_dict_for_restore(saved)
        self.assertEqual(result.unexpected_keys, [])
        self.assertTrue(restored.pgct.ready)
        self.assertEqual(int(restored.pgct.q_count), int(model.pgct.q_count))
        old_saved = {k: v for k, v in saved.items() if not k.startswith('pgct.')}
        fresh = MultimodalJEPA(cfg, 11)
        fresh.pgct = PGCTOperator(op_cfg)
        fresh.cfg.raw_teacher_pgct_weight = 1.0
        result_old = fresh.load_state_dict_for_restore(old_saved)
        self.assertEqual(result_old.unexpected_keys, [])
        self.assertFalse(fresh.pgct.ready)


if __name__ == '__main__':
    unittest.main()

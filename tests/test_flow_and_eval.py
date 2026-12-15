import contextlib; import io; import unittest; import torch; from dataclasses import asdict; from unittest import mock
from evaluation.metrics import evaluate; from model.config import build_config, config_from_checkpoint
from model.flow import cached_projection, euler_sample, flow_loss, conditional_flow_loss, _flow_mse
from model.jepa import MultimodalJEPA; from training.train import StationarityTracker, train_flow_stage
import model.flow as flow_mod
class RecordingVelocity(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.calls = []; self.proj = torch.nn.Linear(4, 4)
    def forward(self, z, t, c=None):
        self.calls.append(c); return self.proj(z) * 0.01
class FlowSamplerTests(unittest.TestCase):
    def test_every_solver_stage_receives_condition(self):
        for solver, expected_calls in (('euler', 2), ('midpoint', 4), ('heun', 4)):
            velocity = RecordingVelocity(); z0 = torch.randn(1, 3, 4); c = torch.randn(1, 3, 4); euler_sample(velocity, z0, 2, solver=solver, c=c)
            self.assertEqual(len(velocity.calls), expected_calls)
            for got in velocity.calls:
                self.assertIs(got, c)
    def test_unconditional_default_remains_none(self):
        velocity = RecordingVelocity(); euler_sample(velocity, torch.randn(1, 3, 4), 1); self.assertTrue(all((c is None for c in velocity.calls)))
class StationarityTrackerTests(unittest.TestCase):
    def test_tensor_and_numpy_paths_agree(self):
        values = [torch.randn(8) for _ in range(6)]; tensor_tracker = StationarityTracker(4); numpy_tracker = StationarityTracker(4)
        for value in values[:4]:
            tensor_tracker.update(value); numpy_tracker.update(value.numpy())
        self.assertAlmostEqual(tensor_tracker.drift(), numpy_tracker.drift(), places=6)
class ProjectionCacheTests(unittest.TestCase):
    def test_full_rank_identity_is_cached_as_none(self):
        cache = {}; weight = torch.eye(4); self.assertIsNone(cached_projection(cache, 'decoder', weight)); self.assertIn('decoder', cache); weight.zero_()
        self.assertIsNone(cached_projection(cache, 'decoder', weight))
    def test_low_rank_projection_is_cached(self):
        cache = {}; weight = torch.randn(2, 8); p1 = cached_projection(cache, 'decoder', weight); p2 = cached_projection(cache, 'decoder', torch.randn(2, 8))
        self.assertIsNotNone(p1); self.assertIs(p1, p2)
    def test_projection_matches_input_dtype(self):
        weight = torch.randn(2, 8); projection = cached_projection({}, 'decoder', weight)
        for dtype in (torch.float32, torch.bfloat16):
            v = torch.randn(3, 4, 8, dtype=dtype); out = projection(v); self.assertEqual(out.dtype, dtype); self.assertEqual(out.shape, v.shape)
class FlowDepthLoopTests(unittest.TestCase):
    def _cfg(self, **overrides):
        values = dict(dim=8, hidden_dim=8, depth=1, heads=2, image_size=8, patch_size=8,
                      flow_depth=1, flow_heads=2, flow_cond_enabled=True,
                      score_enabled=False, psi_enabled=False, cross_mask=False,
                      anchor_frozen=False)
        values.update(overrides)
        return build_config('tiny', **values)

    def test_loop_outputs_and_depth_embedding_gradient(self):
        torch.manual_seed(0)
        from model.flow import VelocityField
        velocity = VelocityField(8, 1, 2, loop_depth=3)
        z = torch.randn(2, 3, 8)
        loops = velocity(z, torch.rand(2), return_loops=True)
        self.assertEqual(len(loops), 3)
        self.assertTrue(all(tuple(x.shape) == (2, 3, 8) for x in loops))
        loss = flow_loss(velocity, z)
        loss.backward()
        self.assertIsNotNone(velocity.depth_embed[-1].weight.grad)
        self.assertGreater(float(velocity.depth_embed[-1].weight.grad.abs().sum()), 0.0)

    def test_loop_loss_is_equal_weight_mean_and_empty_mask_zero(self):
        from model.flow import VelocityField
        torch.manual_seed(1)
        velocity = VelocityField(8, 1, 2, loop_depth=2)
        z1 = torch.randn(1, 3, 8)
        z0 = torch.randn_like(z1)
        t = torch.rand(1)
        zt = (1 - t.view(1, 1, 1)) * z0 + t.view(1, 1, 1) * z1
        preds = [p.detach().requires_grad_(True) for p in velocity(zt, t, return_loops=True)]
        target = z1 - z0
        valid = torch.ones(1, 3, dtype=torch.bool)
        expected = sum(_flow_mse(p, target, valid) for p in preds) / 2
        with mock.patch.object(flow_mod, '_flow_path', return_value=(z0, t, zt)), \
                mock.patch.object(velocity, 'forward', return_value=preds) as forward:
            got = flow_loss(velocity, z1, target_valid=valid)
        self.assertTrue(torch.allclose(got, expected))
        self.assertTrue(forward.call_args.kwargs['return_loops'])
        empty = torch.zeros(1, 3, dtype=torch.bool)
        zero = flow_loss(velocity, z1, target_valid=empty)
        self.assertEqual(float(zero.detach()), 0.0)
        zero.backward()

    def test_conditional_flow_uses_all_loop_outputs_and_source_mask(self):
        from model.flow import VelocityField
        velocity = VelocityField(8, 1, 2, loop_depth=2)
        z1 = torch.randn(1, 3, 8)
        c = torch.randn(1, 4, 8)
        preds = [torch.randn(1, 3, 8, requires_grad=True) for _ in range(2)]
        source_valid = torch.ones(1, 4, dtype=torch.bool)
        with mock.patch.object(velocity, 'forward', return_value=preds) as forward:
            loss = conditional_flow_loss(
                velocity, c, z1, source_valid=source_valid,
                target_valid=torch.ones(1, 3, dtype=torch.bool))
        self.assertTrue(torch.isfinite(loss))
        self.assertIs(forward.call_args.kwargs['source_valid'], source_valid)
        self.assertTrue(forward.call_args.kwargs['return_loops'])

    def test_k_one_has_no_depth_embedding_and_old_forward_signature(self):
        from model.flow import VelocityField
        velocity = VelocityField(8, 1, 2, loop_depth=1)
        self.assertFalse(hasattr(velocity, 'depth_embed'))
        out = velocity(torch.randn(1, 3, 8), torch.zeros(1), return_loops=True)
        self.assertIsInstance(out, list)
        self.assertEqual(len(out), 1)

    def test_model_b1_g4_flow_update_and_checkpoint_restore(self):
        cfg = self._cfg(flow_loop_depth=2)
        torch.manual_seed(2)
        model = MultimodalJEPA(cfg, 11)
        images = torch.rand(1, 3, 8, 8)
        ids = torch.full((1, 1), 2, dtype=torch.long)
        opt = torch.optim.AdamW(model.velocity.parameters(), lr=1e-3)
        losses = []
        for _ in range(4):
            loss, parts, _ = model(images, ids, mode='flow')
            (loss / 4).backward()
            losses.append(float(loss.detach()))
        opt.step(); opt.zero_grad()
        self.assertTrue(all(torch.isfinite(torch.tensor(x)) for x in losses))
        blob = {'cfg': asdict(cfg), 'model': model.state_dict_for_save()}
        restored_cfg = config_from_checkpoint(blob['cfg'])
        self.assertEqual(restored_cfg.flow_loop_depth, 2)
        rebuilt = MultimodalJEPA(restored_cfg, 11)
        rebuilt.load_state_dict_for_restore(blob['model'])
        self.assertEqual(rebuilt.velocity.loop_depth, 2)
        for key, value in model.velocity.state_dict().items():
            self.assertTrue(torch.equal(value, rebuilt.velocity.state_dict()[key]), key)

    def test_strict_single_sample_g1_update_is_finite(self):
        cfg = self._cfg(flow_loop_depth=2)
        torch.manual_seed(3)
        model = MultimodalJEPA(cfg, 11)
        opt = torch.optim.AdamW(model.velocity.parameters(), lr=1e-3)
        images = torch.rand(1, 3, 8, 8)
        ids = torch.full((1, 1), 2, dtype=torch.long)
        loss, _, _ = model(images, ids, mode='flow')
        opt.zero_grad(); loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.velocity.parameters(), 1.0)
        opt.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(grad_norm))

    def test_high_k_checkpoint_can_initialize_k_one(self):
        source_cfg = self._cfg(flow_loop_depth=2)
        source = MultimodalJEPA(source_cfg, 11)
        target_cfg = self._cfg(flow_loop_depth=1)
        target = MultimodalJEPA(target_cfg, 11)
        result = target.load_state_dict_for_restore(source.state_dict_for_save(), strict=True)
        self.assertFalse(any('depth_embed' in k for k in result.unexpected_keys))
        self.assertFalse(hasattr(target.velocity, 'depth_embed'))

    def test_legacy_checkpoint_missing_depth_embedding_is_allowed(self):
        cfg = self._cfg(flow_loop_depth=2)
        model = MultimodalJEPA(cfg, 11)
        state = model.state_dict_for_save()
        state = {k: v for k, v in state.items() if not k.startswith('velocity.depth_embed.')}
        result = model.load_state_dict_for_restore(state, strict=True)
        self.assertTrue(any('velocity.depth_embed.' in k for k in result.missing_keys))

class FlowCheckpointScheduleTests(unittest.TestCase):
    def test_intermediate_save_uses_interval_and_skips_final(self):
        cfg = build_config('tiny', dim=8, hidden_dim=8, depth=1, heads=2, image_size=8, patch_size=8, flow_depth=1, flow_heads=2, flow_cond_enabled=False, score_enabled=False, psi_enabled=False, cross_mask=False, anchor_frozen=False)
        model = MultimodalJEPA(cfg, 11); images = torch.rand(1, 3, 8, 8); ids = torch.full((1, 1), 2, dtype=torch.long); saved = []
        train_flow_stage(model, lambda: (images, ids), torch.device('cpu'), steps=5, lr=0.0001, optim='adamw', save_every=2, save_callback=lambda step, opt: saved.append(step))
        self.assertEqual(saved, [2, 4])
    def test_zero_interval_disables_intermediate_saves(self):
        cfg = build_config('tiny', dim=8, hidden_dim=8, depth=1, heads=2, image_size=8, patch_size=8, flow_depth=1, flow_heads=2, flow_cond_enabled=False, score_enabled=False, psi_enabled=False, cross_mask=False, anchor_frozen=False)
        model = MultimodalJEPA(cfg, 11); images = torch.rand(1, 3, 8, 8); ids = torch.full((1, 1), 2, dtype=torch.long); saved = []
        train_flow_stage(model, lambda: (images, ids), torch.device('cpu'), steps=3, lr=0.0001, optim='adamw', save_every=0, save_callback=lambda step, opt: saved.append(step))
        self.assertEqual(saved, [])
class EvaluationTests(unittest.TestCase):
    def test_evaluate_uses_actual_sample_count_and_pad(self):
        cfg = build_config('tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8, flow_heads=2, psi_enabled=False, cross_mask=False, anchor_frozen=False)
        model = MultimodalJEPA(cfg, 11); images = torch.rand(4, 3, 16, 16); ids = torch.randint(2, 11, (4, 4)); ids[:, 2:] = 0
        class Tok:
            pad_id = 0
            @staticmethod
            def decode(row):
                return 'x'
        with contextlib.redirect_stdout(io.StringIO()):
            i2t, t2i = evaluate(model, images, ids, ['a'] * 4, Tok(), torch.device('cpu'), num=16, pad_id=0)
        self.assertGreaterEqual(i2t, 0.0); self.assertGreaterEqual(t2i, 0.0)
    def test_single_retrieval_candidate_does_not_report_fake_top1(self):
        cfg = build_config('tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8, flow_heads=2, psi_enabled=False, cross_mask=False, anchor_frozen=False)
        model = MultimodalJEPA(cfg, 11); images = torch.rand(1, 3, 16, 16); ids = torch.tensor([[1, 2, 0, 0]])
        class Tok:
            pad_id = 0
        with contextlib.redirect_stdout(io.StringIO()):
            i2t, t2i = evaluate(model, images, ids, ['a'], Tok(), torch.device('cpu'), num=1, pad_id=0)
        self.assertIsNone(i2t); self.assertIsNone(t2i)
class ChunkedTextDecodeTests(unittest.TestCase):
    def _model(self):
        cfg = build_config('tiny', dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8, flow_heads=2, psi_enabled=False, cross_mask=False, anchor_frozen=False)
        model = MultimodalJEPA(cfg, 11); model.eval(); return cfg, model
    def test_chunked_argmax_matches_full_batch(self):
        import evaluation.metrics as metrics
        cfg, model = self._model()
        z = torch.randn(5, 4, cfg.dim); valid = torch.ones(5, 4)
        with torch.no_grad():
            full = model.text_decoder(z, valid=valid).argmax(-1)
        old = metrics._TEXT_DECODE_LOGIT_BUDGET
        try:
            metrics._TEXT_DECODE_LOGIT_BUDGET = 4 * 11 * 4  # 预算只够 1 条序列
            chunked = metrics.text_decode_argmax(model, z, valid=valid)
        finally:
            metrics._TEXT_DECODE_LOGIT_BUDGET = old
        self.assertTrue(torch.equal(full, chunked))
    def test_valid_none_path_keeps_shape(self):
        from evaluation.metrics import text_decode_argmax
        cfg, model = self._model()
        out = text_decode_argmax(model, torch.randn(3, 4, cfg.dim))
        self.assertEqual(tuple(out.shape), (3, 4))
if __name__ == '__main__':
    unittest.main()

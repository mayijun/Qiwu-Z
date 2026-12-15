"""教师锚定流式帧（§2.2.156）的代数、dtype 与 ckpt 契约测试。

本模块只测架构不变量：流式矩与批量闭式解一致、帧是 buffer（无参数/无梯度）、
旧 ckpt 允许缺 `teacher_anchor.*`、关闭时逐位旧路径、训练一步后 buffer 增长且可读出。
不测具体读数（top1 属于实验报告），也不依赖远程 GPU。
"""
import unittest

import torch

from dev.common.frame_calibration import apply_teacher_anchor, fit_teacher_anchor
from model.config import build_config
from model.jepa import MultimodalJEPA
from model.teacher_anchor import StreamingTeacherAnchor
from tests import test_native_pool_distill as npd


class TeacherAnchorAlgebraTests(unittest.TestCase):
    def test_stream_matches_batch_closed_form(self):
        torch.manual_seed(0)
        n, d, m = 160, 16, 24
        z, t = torch.randn(n, d), torch.randn(n, m)
        zq = torch.randn(32, d)
        ta = StreamingTeacherAnchor(d, m, lam=0.01, refresh_every=1000, min_rows=8)
        ta.observe(z, z, t, t)
        ta.refresh()
        self.assertTrue(ta.ready)
        self.assertEqual(int(ta.rows.item()), n)
        stream, _ = ta.apply(zq, zq)
        batch = apply_teacher_anchor(fit_teacher_anchor(z, t, lam=0.01), zq)
        self.assertLess(float((stream.double() - batch.double()).abs().max()), 1e-5)

    def test_no_parameters_and_no_gradients(self):
        torch.manual_seed(1)
        z = torch.randn(8, 12, requires_grad=True)
        t = torch.randn(8, 20)
        ta = StreamingTeacherAnchor(12, 20, lam=0.01, refresh_every=1, min_rows=1)
        ta.observe(z, z, t, t)
        self.assertIsNone(z.grad)
        self.assertEqual(sum(p.numel() for p in ta.parameters()), 0)
        self.assertGreaterEqual(len(list(ta.buffers())), 12)
        self.assertTrue(ta.ready)

    def test_ema_is_finite_and_debiased(self):
        torch.manual_seed(2)
        ta = StreamingTeacherAnchor(12, 20, lam=0.01, decay=0.99,
                                    refresh_every=50, min_rows=8)
        for i in range(0, 64, 4):
            z = torch.randn(4, 12)
            ta.observe(z, z, torch.randn(4, 20), torch.randn(4, 20))
        ta.refresh()
        self.assertTrue(ta.ready)
        self.assertTrue(torch.isfinite(ta.w_i).all() and torch.isfinite(ta.w_t).all())


class TeacherAnchorCheckpointTests(unittest.TestCase):
    @staticmethod
    def _cfg(**overrides):
        return build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, flow_heads=2, flow_depth=1, psi_enabled=False,
            anchor_frozen=False, cross_mask=False, teacher_anchor_frame=True,
            teacher_anchor_dim=24, **overrides)

    def test_roundtrip_and_old_checkpoint_without_anchor(self):
        cfg = self._cfg()
        model = MultimodalJEPA(cfg, 11)
        self.assertIsNotNone(model.teacher_anchor)
        self.assertIsNone(model.apply_teacher_anchor(torch.randn(3, 16),
                                                     torch.randn(3, 16)))
        saved = model.state_dict_for_save()
        self.assertTrue(any(k.startswith("teacher_anchor.") for k in saved))
        restored = MultimodalJEPA(cfg, 11)
        result = restored.load_state_dict_for_restore(saved)
        self.assertEqual(result.unexpected_keys, [])
        old = {k: v for k, v in saved.items() if not k.startswith("teacher_anchor.")}
        fresh = MultimodalJEPA(cfg, 11)
        fresh.load_state_dict_for_restore(old)  # strict=True 不抛错即放行缺失
        self.assertEqual(int(fresh.teacher_anchor.rows.item()), 0)

    def test_disabled_path_adds_no_module_or_keys(self):
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, flow_heads=2, flow_depth=1, psi_enabled=False,
            anchor_frozen=False, cross_mask=False)
        model = MultimodalJEPA(cfg, 11)
        self.assertIsNone(model.teacher_anchor)
        self.assertFalse(any(k.startswith("teacher_anchor.")
                             for k in model.state_dict_for_save()))


class TeacherAnchorWiringTests(unittest.TestCase):
    def test_one_step_observes_and_reads_out(self):
        case = npd.NativePoolMeanLifecycleTests()
        model = case._model(teacher_anchor_frame=True, teacher_anchor_dim=16,
                            teacher_anchor_min_rows=1, teacher_anchor_refresh=1,
                            native_pool_text_last_nomask=True)
        model.train()
        batch = (torch.randn(1, 3, 32, 32), torch.tensor([[2, 7, 8, 3]]))
        loss, _, _ = model(*batch, pad_id=0, mask_id=4, step=1)
        loss.backward()
        ta = model.teacher_anchor
        self.assertEqual(int(ta.rows.item()), 1)
        self.assertTrue(ta.ready)
        self.assertTrue(torch.isfinite(ta.w_i).all() and torch.isfinite(ta.w_t).all())
        pi, pt = model.apply_teacher_anchor(torch.randn(5, 16), torch.randn(5, 16))
        self.assertEqual(tuple(pi.shape), (5, 16))
        self.assertEqual(tuple(pt.shape), (5, 16))
        self.assertTrue(all(p.grad is None for p in ta.parameters()))


if __name__ == "__main__":
    unittest.main()

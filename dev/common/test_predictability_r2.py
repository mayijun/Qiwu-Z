"""predictability_r2 工具级不变量测试（dev/common/predictability_r2.py）。

只断言与具体 ckpt/run/数据无关的口径不变量：KRR/ridge 形状与线性恢复、信号臂
ΔR²(μ) 方向、非劣性判定、确定性、输入文件加载与行数校验。
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from dev.common import predictability_r2 as pr2


class PredictabilityR2Test(unittest.TestCase):
    def test_self_test_passes(self):
        result = pr2.self_test(0)
        self.assertTrue(result["ok"], result)
        self.assertTrue(all(result["checks"].values()), result["checks"])

    def test_signal_beats_noise_and_deterministic(self):
        g = torch.Generator().manual_seed(3)
        n, d_x, d_y = 80, 6, 4
        tx = torch.randn(n, d_x, generator=g, dtype=torch.float64)
        w = torch.randn(d_x, d_y, generator=g, dtype=torch.float64)
        mu = tx @ w
        ty = mu + 0.05 * torch.randn(n, d_y, generator=g, dtype=torch.float64)
        students = {
            "a0": torch.randn(n, d_y, generator=g, dtype=torch.float64),
            "a1": mu + 0.02 * torch.randn(n, d_y, generator=g, dtype=torch.float64),
        }
        r1 = pr2.run_r2_probe_from_tensors(
            tx, ty, students, split_seeds=[42, 43, 44], baseline="a0",
            delta_ni=0.05, bootstrap_reps=100, seed=0,
        )
        r2 = pr2.run_r2_probe_from_tensors(
            tx, ty, students, split_seeds=[42, 43, 44], baseline="a0",
            delta_ni=0.05, bootstrap_reps=100, seed=0,
        )
        self.assertEqual(r1, r2)
        self.assertGreater(r1["summary"]["deltas"]["a1"]["delta_R2_mu"]["mean"], 0.2)
        self.assertTrue(r1["summary"]["noninferiority"]["a1"]["pass"])
        self.assertEqual(r1["verdict"], "predictable_component_preserved")

    def test_noninferiority_fail_when_signal_lost(self):
        g = torch.Generator().manual_seed(4)
        n, d = 80, 4
        tx = torch.randn(n, d, generator=g, dtype=torch.float64)
        ty = tx @ torch.randn(d, d, generator=g, dtype=torch.float64)
        students = {
            "base": ty + 0.01 * torch.randn(n, d, generator=g, dtype=torch.float64),
            "worse": torch.randn(n, d, generator=g, dtype=torch.float64),
        }
        out = pr2.run_r2_probe_from_tensors(
            tx, ty, students, split_seeds=[42, 43], baseline="base",
            delta_ni=0.01, bootstrap_reps=50, seed=1,
        )
        self.assertFalse(out["summary"]["noninferiority"]["worse"]["pass"])
        self.assertEqual(out["verdict"], "noninferiority_fail")

    def test_load_feature_files_and_row_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            tx = torch.randn(20, 3, dtype=torch.float64)
            ty = torch.randn(20, 2, dtype=torch.float64)
            torch.save({"image_pool": tx, "text_pool": ty}, p / "teacher.pt")
            torch.save({"image_final_mean": tx}, p / "s.pt")
            mx, meta_x = pr2.load_feature_matrix(p / "teacher.pt", "image_pool")
            my, _ = pr2.load_feature_matrix(p / "teacher.pt", "text_pool")
            ms, meta_s = pr2.load_feature_matrix(p / "s.pt")
            self.assertEqual(tuple(mx.shape), (20, 3))
            self.assertEqual(tuple(my.shape), (20, 2))
            self.assertEqual(meta_x["key"], "image_pool")
            self.assertEqual(meta_s["key"], "image_final_mean")
            with self.assertRaises(ValueError):
                pr2.load_feature_matrix(p / "teacher.pt", "missing_key")
            with self.assertRaises(ValueError):
                pr2.probe_split(mx, my, {"bad": torch.randn(19, 2)}, seed=42)


if __name__ == "__main__":
    unittest.main()

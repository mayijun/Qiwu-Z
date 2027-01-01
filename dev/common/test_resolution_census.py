"""工具单测：RICD-RS 只读 census 完整执行（DEV §2.2.345 / manifest → 估计 → 选择）。"""
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from dev.common import resolution_census as rc
from dev.common import resolution_selection as rs


def _write_manifest(td: Path, *, estimator="krr", null_reps=0,
                    bootstrap_reps=40, split_seeds=None, capacity=100.0):
    g = torch.Generator().manual_seed(123)
    n_img, n_tok, d = 24, 3, 3
    u = torch.randn(n_img, d, generator=g, dtype=torch.float64)
    v = torch.randn(n_img, n_tok, d, generator=g, dtype=torch.float64)
    x = (u[:, None, :] + v).reshape(n_img * n_tok, d)
    y = x + 0.01 * torch.randn_like(x)
    clusters = torch.tensor([i for i in range(n_img) for _ in range(n_tok)], dtype=torch.long)
    torch.save(x, td / "x.pt")
    torch.save(y, td / "y.pt")
    torch.save(clusters, td / "clusters.pt")
    torch.save(clusters, td / "groups.pt")
    manifest = {
        "schema": rc.SCHEMA_MANIFEST,
        "split_seeds": split_seeds or [42],
        "train_frac": 0.5,
        "estimator": estimator,
        "krr_lambda": 1e-2,
        "ridge_lambda": 1e-2,
        "bootstrap_reps": bootstrap_reps,
        "null_reps": null_reps,
        "tau_step": 0.0,
        "tie_tol": 0.0,
        "capacity": capacity,
        "chains": [{
            "modality_target": "text",
            "modality_condition": "image",
            "condition_role": "cross_fine",
            "condition_name": "unit",
            "nesting": "yes",
            "resolutions": [
                {"resolution": "tok", "resolution_index": 0, "cost": 64.0,
                 "target": {"path": "y.pt"}, "condition": {"path": "x.pt"},
                 "clusters": {"path": "clusters.pt"}},
                {"resolution": "caption", "resolution_index": 1, "cost": 8.0,
                 "target": {"path": "y.pt", "group_ids": {"path": "groups.pt"}},
                 "condition": {"path": "x.pt", "group_ids": {"path": "groups.pt"}},
                 "clusters": {"path": "clusters.pt"}},
            ],
        }],
    }
    mp = td / "manifest.json"
    mp.write_text(json.dumps(manifest), encoding="utf-8")
    return mp, manifest


class ResolutionCensusTest(unittest.TestCase):
    def test_coarsen_by_group(self):
        feats = torch.tensor([[1.0, 3.0], [3.0, 5.0], [10.0, 20.0]], dtype=torch.float64)
        clusters = ["a", "a", "b"]
        groups = ["w1", "w1", "w1"]
        pooled, new_clusters = rc.coarsen_by_group(feats, clusters, groups)
        self.assertEqual(new_clusters, ["a", "b"])
        self.assertTrue(torch.allclose(pooled, torch.tensor([[2.0, 4.0], [10.0, 20.0]],
                                                            dtype=torch.float64)))
        with self.assertRaises(ValueError):
            rc.coarsen_by_group(feats, clusters[:2], groups)

    def test_self_test_ok(self):
        out = rc.self_test()
        self.assertTrue(out["ok"], out)

    def test_manifest_census_outputs_and_selection(self):
        with tempfile.TemporaryDirectory() as td:
            mp, _ = _write_manifest(Path(td))
            out = rc.run_census_manifest(mp)
        self.assertEqual(out["schema"], rc.SCHEMA_BUNDLE)
        census, sel = out["census"], out["selection"]
        self.assertEqual(census["schema"], rc.SCHEMA_CENSUS)
        self.assertEqual(sel["schema"], rs.SCHEMA_OUT)
        self.assertEqual(len(census["cells"]), 2)
        self.assertEqual(len(census["provenance"]), 2)
        tok, cap = census["cells"]
        for cell in census["cells"]:
            for key in ("n_records", "n_images", "n_eff", "deff", "mde80", "g_hat",
                        "g_ci95", "v_hat", "rho_hat", "null_g_hat"):
                self.assertIn(key, cell)
            self.assertTrue(math.isfinite(cell["g_hat"]))
            self.assertTrue(math.isfinite(cell["deff"]) and cell["deff"] > 0)
            self.assertGreaterEqual(cell["g_ci95"][0], 0.0)
            self.assertLessEqual(cell["g_ci95"][0], cell["g_ci95"][1])
        self.assertAlmostEqual(tok["delta_g_hat"], tok["g_hat"] - cap["g_hat"], places=12)
        self.assertEqual(tok["target_resolution_next_coarser"], "caption")
        self.assertIsNone(cap["delta_g_hat"])
        self.assertEqual(tok["verdict"], "fine_gain_supported")
        self.assertEqual(sel["verdict"], "fine_gain_supported")
        self.assertEqual(sel["chains"][0]["selected_resolution"], "tok")
        # 容量只够粗分辨率
        with tempfile.TemporaryDirectory() as td:
            mp, _ = _write_manifest(Path(td))
            out2 = rc.run_census_manifest(mp, capacity=10.0)
        self.assertEqual(out2["selection"]["chains"][0]["selected_resolution"], "caption")

    def test_ridge_estimator_runs_without_null(self):
        with tempfile.TemporaryDirectory() as td:
            mp, _ = _write_manifest(Path(td), estimator="ridge", null_reps=0,
                                    bootstrap_reps=30)
            out = rc.run_census_manifest(mp)
        self.assertEqual(len(out["census"]["cells"]), 2)
        self.assertIsNone(out["census"]["cells"][0]["null_g_hat"])

    def test_ridge_lambda_grid_inner_selection(self):
        with tempfile.TemporaryDirectory() as td:
            mp, _ = _write_manifest(Path(td), estimator="ridge", null_reps=0,
                                    bootstrap_reps=20)
            out = rc.run_census_manifest(mp, ridge_lambdas=[0.1, 1.0])
        self.assertEqual(out["census"]["config"]["ridge_lambdas"], [0.1, 1.0])
        for cell in out["census"]["cells"]:
            sel = cell.get("ridge_lambda_selected_mean")
            self.assertIsNotNone(sel)
            self.assertTrue(math.isfinite(sel))
            self.assertGreaterEqual(sel, 0.1)
            self.assertLessEqual(sel, 1.0)
        with self.assertRaises(ValueError):
            with tempfile.TemporaryDirectory() as td:
                mp, _ = _write_manifest(Path(td), estimator="ridge")
                rc.run_census_manifest(mp, ridge_lambdas=[])  # type: ignore[arg-type]

    def test_invalid_manifests_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mp, base_manifest = _write_manifest(td_p)
            with self.assertRaises(ValueError):
                rc.run_census_manifest({"schema": "wrong", "chains": []})
            with self.assertRaises(ValueError):
                rc.run_census_manifest({**base_manifest, "capacity": None})
            # cluster 集合不一致
            clusters2 = torch.tensor([i % 12 for i in range(24 * 3)], dtype=torch.long)
            torch.save(clusters2, td_p / "clusters2.pt")
            bad_cluster = json.loads(mp.read_text(encoding="utf-8"))
            bad_cluster["chains"][0]["resolutions"][1]["clusters"] = {"path": "clusters2.pt"}
            mp2 = td_p / "m_cluster.json"
            mp2.write_text(json.dumps(bad_cluster), encoding="utf-8")
            with self.assertRaises(ValueError):
                rc.run_census_manifest(mp2)
            # condition 行数不匹配
            x_bad = torch.randn(5, 3, dtype=torch.float64)
            torch.save(x_bad, td_p / "x_bad.pt")
            bad_rows = json.loads(mp.read_text(encoding="utf-8"))
            bad_rows["chains"][0]["resolutions"][0]["condition"] = {"path": "x_bad.pt"}
            mp3 = td_p / "m_rows.json"
            mp3.write_text(json.dumps(bad_rows), encoding="utf-8")
            with self.assertRaises(ValueError):
                rc.run_census_manifest(mp3)
            # 非有限特征
            x_nan = torch.randn_like(torch.zeros(24 * 3, 3, dtype=torch.float64))
            x_nan[0, 0] = float("nan")
            torch.save(x_nan, td_p / "x_nan.pt")
            bad_nan = json.loads(mp.read_text(encoding="utf-8"))
            bad_nan["chains"][0]["resolutions"][0]["condition"] = {"path": "x_nan.pt"}
            mp4 = td_p / "m_nan.json"
            mp4.write_text(json.dumps(bad_nan), encoding="utf-8")
            with self.assertRaises(ValueError):
                rc.run_census_manifest(mp4)
            # 缺少 resolution 必备字段
            bad_res = json.loads(mp.read_text(encoding="utf-8"))
            del bad_res["chains"][0]["resolutions"][0]["target"]
            mp5 = td_p / "m_res.json"
            mp5.write_text(json.dumps(bad_res), encoding="utf-8")
            with self.assertRaises(ValueError):
                rc.run_census_manifest(mp5)


if __name__ == "__main__":
    unittest.main()

"""§2.2.38/接口审计：v2 训练清单中心构建与 TeacherBank 接口回归。"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dev.build_teacher_bank_centers import build_centers, main as build_main
from dev.eval_teacher_bank_interface import main as eval_main
from evaluation.teacher_bank import TeacherBank


def _bank(dim=8, metadata=None):
    return TeacherBank(
        torch.eye(dim), torch.eye(dim), torch.zeros(dim), torch.zeros(dim),
        metadata=metadata or {"projection": {"shared": True}})


class TeacherBankCenterTests(unittest.TestCase):
    def test_build_centers_uses_train_means(self):
        dim = 8
        bank = _bank(dim)
        ti = torch.randn(16, dim)
        tt = torch.randn(12, dim)
        ci, ct, report = build_centers(
            bank, {"teacher_image": ti, "teacher_text_nomask": tt})
        torch.testing.assert_close(ci, ti.mean(0))
        torch.testing.assert_close(ct, tt.mean(0))
        self.assertEqual(report["rows_image"], 16)
        self.assertEqual(report["rows_text"], 12)
        self.assertTrue(report["shared_projection"])

    def test_build_centers_rejects_dim_mismatch(self):
        bank = _bank(8)
        with self.assertRaises(ValueError):
            build_centers(
                bank, {"teacher_image": torch.randn(4, 7),
                       "teacher_text_nomask": torch.randn(4, 8)})

    def test_builder_main_writes_provenance_metadata(self):
        dim = 8
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            v1 = td / "v1.pt"
            _bank(dim).save(v1, overwrite=True)
            feats = td / "feats.pt"
            torch.save({"teacher_image": torch.randn(10, dim),
                        "teacher_text_nomask": torch.randn(10, dim)}, feats)
            out = td / "v2.pt"
            rc = build_main([
                "--artifact", str(v1), "--train-features", str(feats),
                "--output", str(out)])
            self.assertEqual(rc, 0)
            v2 = TeacherBank.load(out)
            self.assertEqual(v2.metadata["center_source"],
                             "train_manifest_teacher_mean")
            self.assertEqual(v2.metadata["center_rows_image"], 10)
            torch.testing.assert_close(
                v2.image_center,
                torch.load(feats, map_location="cpu", weights_only=True)[
                    "teacher_image"].mean(0))


class TeacherBankInterfaceTests(unittest.TestCase):
    def test_identity_bank_retrieves_paired_onehots(self):
        dim, n = 16, 16
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            bank_path = td / "bank.pt"
            _bank(dim).save(bank_path, overwrite=True)
            feats = torch.eye(dim)[:n]
            npz = td / "eval.npz"
            np.savez(npz, teacher_image=feats.numpy(),
                     teacher_text_nomask=feats.numpy())
            out = td / "eval.json"
            rc = eval_main([
                "--bank", str(bank_path), "--eval-teacher", str(npz),
                "--output", str(out), "--seed", "1"])
            self.assertEqual(rc, 0)
            d = json.loads(out.read_text(encoding="utf-8"))
            ho = d["split"]["holdout"]
            self.assertEqual(d["bank"]["image_to_text"]["i2t_correct"], ho)
            self.assertEqual(d["bank"]["text_to_image"]["i2t_correct"], ho)


if __name__ == "__main__":
    unittest.main()

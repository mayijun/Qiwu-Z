"""Tests for manifest_image_audit probe."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from dev.common import manifest_image_audit as mia


class ManifestImageAuditTest(unittest.TestCase):
    def test_pass_missing_and_remap(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            img = root / "img"
            img.mkdir()
            Image.new("RGB", (4, 5), (0, 0, 0)).save(root / "a.png")
            Image.new("RGB", (4, 5), (0, 0, 0)).save(img / "a.png")
            manifest = root / "m.jsonl"
            manifest.write_text(json.dumps({"id": "x", "image_path": "a.png"}) + "\n")
            ok = mia.audit_manifest(manifest, relative_to_manifest=True)
            self.assertTrue(ok["pass"])
            self.assertEqual(ok["n_unique_paths"], 1)
            self.assertEqual(ok["sizes"], {"4x5": 1})
            bad = root / "bad.jsonl"
            bad.write_text(json.dumps({"id": "x", "image_path": "missing.png"}) + "\n")
            res = mia.audit_manifest(bad, relative_to_manifest=True)
            self.assertFalse(res["pass"])
            self.assertEqual(res["n_missing"], 1)
            remap_manifest = root / "remap.jsonl"
            remap_manifest.write_text(
                json.dumps({"id": "x", "image_path": str(root / "gone.png")}) + "\n")
            remapped = mia.audit_manifest(
                remap_manifest, remaps=[(str(root) + "/", str(img) + "/")])
            self.assertFalse(remapped["pass"])
            remap_manifest.write_text(
                json.dumps({"id": "x", "image_path": str(root / "a.png")}) + "\n")
            remapped = mia.audit_manifest(
                remap_manifest, remaps=[(str(root) + "/", str(img) + "/")])
            self.assertTrue(remapped["pass"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Tests for generic eval_arm probe."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from dev.common import eval_arm as ea


class EvalArmTest(unittest.TestCase):
    def test_run_specs_parameterized(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            mbc = root / "bc.jsonl"
            ma = root / "a.jsonl"
            mbc.write_text("{}\n")
            ma.write_text("{}\n")
            args = SimpleNamespace(
                manifest_bc=str(mbc), manifest_a=str(ma),
                split="custom_split", seed=7, runs="bc,a_image")
            specs = ea.build_run_specs(args, [{"id": 1}], [{"id": 2}])
            self.assertEqual([s[0] for s in specs], ["bc", "a_image"])
            self.assertEqual(specs[0][2]["split"], "custom_split")
            self.assertEqual(specs[0][2]["manifest"], str(mbc))
            self.assertEqual(specs[1][2]["input_set"], "image_self")
            self.assertEqual(specs[1][2]["manifest"], str(ma))
            with self.assertRaises(SystemExit):
                ea.build_run_specs(
                    SimpleNamespace(manifest_bc=str(mbc), manifest_a=str(ma),
                                    split="s", seed=7, runs="bogus"),
                    [], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Tests for stream_pair_coverage probe."""
from __future__ import annotations

import unittest

from dev.common import stream_pair_coverage as spc


class StreamPairCoverageTest(unittest.TestCase):
    def test_synthetic_self_test(self):
        out = spc.synthetic_test()
        self.assertTrue(out["ok"])

    def test_predict_and_mismatch(self):
        pairs = {"a": {}, "b": {}}
        paths = ["a", "b", "c", "a", "b", "a"]
        res = spc.analyze_stream_paths(paths, pairs, microbatch_size=3,
                                       base_step=100,
                                       observed_zero_steps=[101])
        self.assertEqual(res["n_unpaired_in_window"], 1)
        self.assertEqual(res["predicted_zero_active_rows_steps"], [100])
        self.assertFalse(res["observed_matches_predicted"])
        with self.assertRaises(ValueError):
            spc.analyze_stream_paths(paths, pairs, microbatch_size=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

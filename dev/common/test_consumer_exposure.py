"""Standard-library tests for dev.common.consumer_exposure.

Run: python3 -m unittest dev.common.test_consumer_exposure -v
These test generic JSON/row statistics only; they are not architecture tests
and do not belong in the repository's gated tests/ capability suite.
"""

from __future__ import annotations

import json
import math
import unittest

from dev.common.consumer_exposure import (
    ExposureInputError,
    ExposureRow,
    compare_arms,
    load_arm_rows,
    paired_differences,
    rows_from_records,
)


class ConsumerExposureTest(unittest.TestCase):
    def rows(self, values, units=("a", "a", "b", "b"), prefix="k"):
        return [ExposureRow(unit=unit, key=f"{prefix}{i}", value=value)
                for i, (unit, value) in enumerate(zip(units, values))]

    def test_join_rejects_missing_and_extra_rows(self):
        clean = self.rows([1, 2])
        perturbed = self.rows([1, 2])[:1]
        with self.assertRaises(ExposureInputError):
            paired_differences(clean, perturbed)

    def test_duplicate_identity_rejected(self):
        records = [
            {"unit": "a", "key": [1, 0], "value": 1.0},
            {"unit": "a", "key": [1, 0], "value": 2.0},
        ]
        with self.assertRaises(ExposureInputError):
            rows_from_records(records)

    def test_nonfinite_value_rejected(self):
        with self.assertRaises(ExposureInputError):
            rows_from_records([{"unit": "a", "key": 1, "value": math.nan}])

    def test_structured_keys_round_trip(self):
        rows = rows_from_records([
            {"unit": 7, "key": [7, 12, "x"], "value": 0.25}])
        self.assertEqual(rows[0].unit, "7")
        self.assertEqual(rows[0].key, json.dumps([7, 12, "x"],
                                                  ensure_ascii=False,
                                                  sort_keys=True,
                                                  separators=(",", ":")))

    def test_paired_mean_and_reconciliation(self):
        clean = self.rows([1.0, 2.0, 3.0, 4.0])
        perturbed = self.rows([2.0, 1.0, 5.0, 8.0])
        result = compare_arms(clean, perturbed, replicates=0)
        self.assertEqual(result["n_rows"], 4)
        self.assertEqual(result["n_units"], 2)
        self.assertAlmostEqual(result["clean_mean"], 2.5)
        self.assertAlmostEqual(result["perturbed_mean"], 4.0)
        self.assertAlmostEqual(result["mean_difference"], 1.5)
        self.assertIsNone(result["ci95"])

    def test_unit_bootstrap_interval_excludes_zero(self):
        clean = self.rows([1.0, 1.0, 1.0, 1.0])
        perturbed = self.rows([2.0, 2.0, 2.0, 2.0])
        result = compare_arms(clean, perturbed, replicates=200, seed=7)
        self.assertTrue(result["interval_excludes_zero"])
        self.assertTrue(result["perturbation_hurts"])
        self.assertGreater(result["ci95"][0], 0.0)

    def test_single_unit_does_not_fake_interval(self):
        clean = self.rows([1.0, 2.0], units=("only", "only"))
        perturbed = self.rows([2.0, 3.0], units=("only", "only"))
        result = compare_arms(clean, perturbed, replicates=100)
        self.assertFalse(result["ci_valid"])
        self.assertEqual(result["ci_invalid_reason"], "LESS_THAN_2_UNITS")
        self.assertIsNone(result["ci95"])

    def test_load_object_with_rows(self):
        payload = {"schema": "x", "rows": [
            {"unit": "u", "key": "k", "value": 3.0}]}
        rows = load_arm_rows(payload)
        self.assertEqual(rows[0].value, 3.0)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from dev.common import eval_pair_bootstrap as epb


def _record(rid, variant, pair, subtype, *, own_allow, own_lo, don_lo, q_lo, own_top1=1.0, qc_allow=0.2):
    return {
        "id": rid,
        "strata": {"variant_id": variant, "token_pair": pair, "image_id": rid, "subtype": subtype},
        "C": {
            "support_by_branch": {
                "own": {
                    "roles": {
                        "source_decidable": {
                            "allowed_logprob": own_allow,
                            "support_log_odds": own_lo,
                            "exact_top1_supported_rate": own_top1,
                        },
                        "query_context": {
                            "allowed_logprob": qc_allow,
                            "exact_top1_supported_rate": 0.8,
                        },
                    }
                },
                "donor": {"roles": {"source_decidable": {"support_log_odds": don_lo}}},
                "query_only": {"roles": {"source_decidable": {"support_log_odds": q_lo}}},
            }
        },
    }


def _write(path: Path, records):
    path.write_text(json.dumps({"records": records}), encoding="utf-8")


class EvalPairBootstrapTest(unittest.TestCase):
    def test_compare_extracts_metrics_clusters_and_multiplicity(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a.json"
            b = Path(td) / "b.json"
            _write(
                a,
                [
                    _record("r1", "v1", "p1", "object", own_allow=-1.0, own_lo=1.0, don_lo=0.5, q_lo=0.4, own_top1=1.0),
                    _record("r2", "v1", "p2", "object", own_allow=-1.2, own_lo=1.2, don_lo=0.6, q_lo=0.5, own_top1=0.0),
                    _record("r3", "v2", "p3", "color", own_allow=-0.8, own_lo=0.9, don_lo=0.4, q_lo=0.3, own_top1=1.0),
                    _record("only_a", "v3", "p4", "color", own_allow=-1.0, own_lo=1.0, don_lo=0.5, q_lo=0.4),
                ],
            )
            _write(
                b,
                [
                    _record("r1", "v1", "p1", "object", own_allow=-0.8, own_lo=0.8, don_lo=0.5, q_lo=0.2, own_top1=1.0),
                    _record("r2", "v1", "p2", "object", own_allow=-1.0, own_lo=1.0, don_lo=0.6, q_lo=0.3, own_top1=0.0),
                    _record("r3", "v2", "p3", "color", own_allow=-0.6, own_lo=0.7, don_lo=0.4, q_lo=0.1, own_top1=1.0),
                    _record("only_b", "v4", "p5", "color", own_allow=-1.0, own_lo=1.0, don_lo=0.5, q_lo=0.4),
                ],
            )
            report = epb.compare_eval_pair(a, b, reps=200, seed=7, primary_metric="sd_ce")
            self.assertEqual(report["n_common_records"], 3)
            self.assertEqual(len(report["inputs"]["a_sha256"]), 64)
            self.assertTrue(report["metrics"]["sd_ce"]["is_primary"])
            sd = report["metrics"]["sd_ce"]
            self.assertAlmostEqual(sd["mean_delta"], 0.2, places=6)
            self.assertAlmostEqual(sd["iid"]["mde80"], 2.8016 * sd["iid"]["sd"], places=6)
            self.assertGreaterEqual(sd["iid"]["p_holm"], sd["iid"]["p_value"])
            self.assertGreaterEqual(sd["iid"]["p_bh"], sd["iid"]["p_value"])
            variant = sd["clusters"]["variant_id"]
            self.assertEqual(variant["clusters"], 2)
            self.assertGreaterEqual(variant["p_holm"], variant["p_value"])
            self.assertIn("p_bh", sd["clusters"]["token_pair"])
            # own_minus_q = (own_lo - q_lo): both arms have the same margin here.
            self.assertAlmostEqual(report["metrics"]["own_minus_q"]["mean_delta"], 0.0, places=6)
            self.assertAlmostEqual(report["metrics"]["primary"]["mean_delta"], 0.2, places=6)

    def test_missing_metric_skipped_and_deterministic(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a.json"
            b = Path(td) / "b.json"
            _write(a, [_record("r1", "v1", "p1", "object", own_allow=None, own_lo=1.0, don_lo=0.5, q_lo=0.4)])
            _write(b, [_record("r1", "v1", "p1", "object", own_allow=None, own_lo=0.8, don_lo=0.5, q_lo=0.3)])
            r1 = epb.compare_eval_pair(a, b, reps=100, seed=3)
            r2 = epb.compare_eval_pair(a, b, reps=100, seed=3)
            self.assertEqual(r1["metrics"]["sd_ce"]["skipped"], "no finite paired values")
            self.assertEqual(r1["metrics"]["primary"]["iid"]["ci95"], r2["metrics"]["primary"]["iid"]["ci95"])


if __name__ == "__main__":
    unittest.main()

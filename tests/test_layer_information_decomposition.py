import json
import tempfile
import unittest
from pathlib import Path

import torch

from dev import eval_layer_information_decomposition as lid


class LayerInformationDecompositionTests(unittest.TestCase):
    def test_retrieval_perfect_and_permutation_null(self):
        gen = torch.Generator().manual_seed(3)
        y = torch.randn(12, 5, generator=gen)
        result = lid.retrieval(y, y, y.mean(0), nulls=3)
        self.assertEqual(result["top1"], 12)
        self.assertEqual(result["n"], 12)
        self.assertEqual(result["ranks"], [1] * 12)
        self.assertEqual(len(result["gallery_permutation_null"]), 3)

    def test_bootstrap_paired_gain_detects_improvement(self):
        first = torch.ones(20)
        second = torch.full((20,), 10)
        out = lid.bootstrap_rank_gain(first, second, samples=200)
        self.assertGreater(out["reciprocal_rank_gain_mean"], 0.8)
        self.assertEqual(out["first_better_count"], 20)
        self.assertGreater(out["bootstrap95"][0], 0)

    def test_bootstrap_rejects_mismatched_ranks(self):
        self.assertIsNone(lid.bootstrap_rank_gain(torch.ones(3), torch.ones(4)))

    def test_feature_archive_rejects_missing_and_nonfinite(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.pt"
            blob = {lid.feature_key(m, l): torch.randn(8, 3)
                    for m in lid.MODALITIES for l in lid.LAYERS}
            del blob["text_final_mean"]
            torch.save(blob, path)
            with self.assertRaisesRegex(ValueError, "missing text_final_mean"):
                lid.load_archive(str(path))
            blob["text_final_mean"] = torch.full((8, 3), float("nan"))
            torch.save(blob, path)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                lid.load_archive(str(path))

    def test_npz_string_metadata_is_ignored(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "features.npz"
            arrays = {lid.feature_key(m, l): torch.randn(6, 3).numpy()
                      for m in lid.MODALITIES for l in lid.LAYERS}
            arrays["metadata"] = np.array(["json metadata"])
            np.savez(path, **arrays)
            data = lid.load_archive(str(path))
            self.assertEqual(len(data), 8)
            self.assertEqual(data[("image", "head")].shape, (6, 3))

    def test_stage_classifier_requires_both_windows_and_significance(self):
        def item(window, gain, lo, hi):
            return {"window": window, "kind": "source_anchored", "source": "image",
                    "gallery": None, "stage": "frontend_to_head",
                    "reciprocal_rank_gain_mean": gain, "bootstrap95": [lo, hi]}
        records = [item("w1", 0.1, 0.05, 0.15), item("test", 0.08, 0.03, 0.12)]
        verdict = lid.classify_stage_changes(records)[0]["verdict"]
        self.assertEqual(verdict, "reproducible_readout_loss")
        records[1] = item("test", -0.01, -0.04, 0.02)
        verdict = lid.classify_stage_changes(records)[0]["verdict"]
        self.assertEqual(verdict, "no_stable_rank_difference")
        records[1] = item("test", -0.08, -0.12, -0.03)
        verdict = lid.classify_stage_changes(records)[0]["verdict"]
        self.assertEqual(verdict, "opposite_significant_effects")

    def test_end_to_end_fixed_bridge_and_external_provenance(self):
        n, d = 24, 4
        gen = torch.Generator().manual_seed(11)

        def archive(seed):
            g = torch.Generator().manual_seed(seed)
            out = {}
            base_i = torch.randn(n, d, generator=g)
            base_t = base_i + 0.1 * torch.randn(n, d, generator=g)
            for m, base in (("image", base_i), ("text", base_t)):
                for j, layer in enumerate(lid.LAYERS):
                    # Later layers are deterministic invertible transforms in
                    # this synthetic fixture, so every map is learnable.
                    out[lid.feature_key(m, layer)] = base * (1.0 + 0.1 * j)
            return out

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            train = td / "train.pt"
            window = td / "window.pt"
            torch.save(archive(21), train)
            torch.save(archive(22), window)
            output = td / "report.json"
            lid.main([
                "--train", str(train), "--windows", f"w1={window}",
                "--output", str(output), "--lambdas", "0.1,1",
                "--nulls", "2",
            ])
            report = json.loads(output.read_text())
            self.assertEqual(report["protocol"]["n_train"], 14)
            self.assertEqual(report["protocol"]["n_val"], 5)
            self.assertEqual(report["protocol"]["n_internal_holdout"], 5)
            self.assertIn("sha256", report["source"]["train"])
            self.assertEqual(len(report["paired_stage_changes"]), 8)
            self.assertEqual(sum(x["kind"] == "source_anchored"
                                 for x in report["paired_stage_changes"]), 4)
            self.assertEqual(sum(x["kind"] == "fixed_target_gallery"
                                 for x in report["paired_stage_changes"]), 4)

            # Every gallery layer must reuse exactly the same query predictions
            # for a fixed source/window; only gallery predictions may differ.
            for query_source, gallery_target in (("image", "text"), ("text", "image")):
                prefix = f"{query_source}_query_{gallery_target}_gallery_"
                hashes = {
                    item["w1"]["query_prediction_sha256"]
                    for name, item in report["results"]["fixed_bridge"].items()
                    if name.startswith(prefix)
                }
                self.assertEqual(len(hashes), 1)
                galleries = {
                    item["w1"]["gallery_prediction_sha256"]
                    for name, item in report["results"]["fixed_bridge"].items()
                    if name.startswith(prefix) and "identity" not in name
                }
                self.assertEqual(len(galleries), 4)

            # Synthetic invertible features should be easy to reconstruct.
            reconstruction = report["results"]["self_reconstruction"][
                "image_final_to_embed"]["w1"]["prediction"]
            self.assertGreater(reconstruction["r2_centered_about_rows"], 0.99)


if __name__ == "__main__":
    unittest.main()

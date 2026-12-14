import json
import tempfile
import unittest
from pathlib import Path

import torch

from dev import eval_paired_length_null as epn


class PairedLengthNullTests(unittest.TestCase):
    def test_assignment_stays_inside_strata_and_singletons_are_fixed(self):
        lengths = torch.tensor([10, 10, 11, 20, 21, 21, 30])
        gen = torch.Generator().manual_seed(7)
        for width in (1, 2):
            assignment = epn.make_assignment(lengths, width, gen)
            self.assertEqual(assignment.numel(), lengths.numel())
            self.assertEqual(len(assignment.unique()), lengths.numel())
            for i, j in enumerate(assignment.tolist()):
                self.assertEqual(lengths[i] // width, lengths[j] // width)
            # Length 30 is the only member of its exact stratum.
            if width == 1:
                self.assertEqual(int(assignment[6]), 6)

    def test_matched_null_keeps_full_gallery_and_excludes_singleton_queries(self):
        # Strata: [0,0], [1,1], [2] singleton.
        lengths = torch.tensor([10, 10, 20, 20, 30])
        scores = torch.eye(5) * 10.0
        out = epn.null_distribution(
            scores, lengths, width=1, permutations=4, seed=3,
            include_values=True)
        self.assertTrue(out["valid"])
        self.assertEqual(out["eligible_n"], 4)
        self.assertEqual(out["excluded_singleton_or_nonmulti_n"], 1)
        self.assertEqual(out["observed"]["n"], 4)
        self.assertEqual(out["observed"]["top1"], 4)
        self.assertEqual(out["observed_ranks"], [1, 1, 1, 1])
        # Every rank was computed against all five gallery columns.
        self.assertLessEqual(max(out["observed_ranks"]), 5)

    def test_no_multi_member_stratum_is_invalid(self):
        lengths = torch.tensor([10, 20, 30, 40])
        out = epn.null_distribution(
            torch.eye(4), lengths, width=1, permutations=2, seed=1)
        self.assertFalse(out["valid"])
        self.assertEqual(out["eligible_n"], 0)

    def test_external_window_does_not_change_lambda_selection(self):
        g = torch.Generator().manual_seed(11)
        n, d, nw = 30, 4, 12
        x = torch.randn(n, d, generator=g)
        y = x + 0.1 * torch.randn(n, d, generator=g)
        lengths = torch.randint(8, 30, (n,), generator=g)
        train, val, _ = epn.deterministic_split(n, seed=123)
        fitval = torch.cat([train, val])

        class Args:
            pass

        args = Args()
        args._train, args._val = train, val
        args.nuisance_lambda = 1e-6
        args.permutations = 3
        args.seed = 5
        xw = torch.randn(nw, d, generator=g)
        yw = xw + 0.1 * torch.randn(nw, d, generator=g)
        lw = torch.randint(8, 30, (nw,), generator=g)
        first = epn.evaluate_map(
            x, y, fitval, {"w": (xw, yw, lw)}, lengths[fitval], args,
            [0.1, 1.0])
        yw2 = torch.randn(nw, d, generator=g) * 100 + 50
        second = epn.evaluate_map(
            x, y, fitval, {"w": (xw, yw2, lw)}, lengths[fitval], args,
            [0.1, 1.0])
        self.assertEqual(first["lambda"], second["lambda"])
        self.assertEqual(first["selection"], second["selection"])

    def test_end_to_end_archive_and_provenance(self):
        g = torch.Generator().manual_seed(19)
        n, nw, d = 30, 12, 3

        def archive(rows):
            lengths = torch.randint(8, 32, (rows,), generator=g)
            base = torch.randn(rows, d, generator=g)
            data = {"text_length": lengths}
            for modality in ("image", "text"):
                for layer in epn.LAYERS:
                    data[epn.feature_key(modality, layer)] = base + 0.05 * torch.randn(
                        rows, d, generator=g)
            return data

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            train, window = td / "train.pt", td / "window.pt"
            torch.save(archive(n), train)
            torch.save(archive(nw), window)
            output = td / "report.json"
            epn.main([
                "--train", str(train), "--window", f"w1={window}",
                "--output", str(output), "--layers", "embed",
                "--permutations", "3", "--lambdas", "0.1,1",
            ])
            report = json.loads(output.read_text())
            self.assertEqual(report["protocol"]["fitval_n"], 24)
            self.assertEqual(report["source"]["windows"]["w1"]["n"], nw)
            self.assertIn("sha256", report["source"]["train"])
            for direction in ("i2t", "t2i"):
                result = report["results"]["embed"][direction]
                for variant in ("raw", "length_residualized_quadratic"):
                    win = result[variant]["windows"]["w1"]
                    self.assertEqual(win["n"], nw)
                    self.assertIn("exact", win)
                    self.assertIn("width2", win)
                self.assertIn("length_only_target", result)

    def test_missing_feature_and_nonfinite_fail_closed(self):
        data = {"text_length": torch.tensor([10, 11, 12, 13, 14])}
        for modality in ("image", "text"):
            for layer in epn.LAYERS:
                data[epn.feature_key(modality, layer)] = torch.randn(5, 3)
        data["text_final_mean"][0, 0] = float("nan")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.pt"
            torch.save(data, path)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                epn.load_archive(str(path))


if __name__ == "__main__":
    unittest.main()

"""CPU controls for the head identity-retention readout (read-only geometry).

These tests only exercise the analytic null, the frozen-head decomposition and
the cross-fitted subspace selector on synthetic data.  They are not evidence
about any checkpoint.
"""
import unittest

import torch

from dev.common.supply import (
    bootstrap_retention,
    effective_head_linear,
    identifying_subspace,
    identity_retention_report,
    match_subspace,
    pca_subspace,
    random_subspace,
    row_space_basis,
    subspace_retention,
    window_verdict,
)
from model.head_geometry import JLResidualHead, LowRankJLHead


class EffectiveHeadTests(unittest.TestCase):
    def test_lowrank_and_residual_heads_report_effective_weight(self):
        lin = torch.nn.Linear(16, 4, bias=False)
        got = effective_head_linear(lin)
        self.assertEqual(got["kind"], "linear")
        torch.testing.assert_close(got["W"], lin.weight.double())

        low = LowRankJLHead(4, 16, 20261211, 2)
        with torch.no_grad():
            low.v.normal_()
        got = effective_head_linear(low)
        expected = low.base.double() + low.u.double() @ low.v.double().t()
        self.assertEqual(got["kind"], "lowrank_jl")
        self.assertEqual(got["residual_rank"], 2)
        torch.testing.assert_close(got["W"], expected)
        self.assertGreater(got["residual_relative_norm"], 0.0)

        res = JLResidualHead(4, 16, 20261211, 0.5)
        got = effective_head_linear(res)
        torch.testing.assert_close(
            got["W"], res.weight.double() + 0.5 * res.jl_proj.double())

    def test_identity_head_is_rejected(self):
        with self.assertRaises(ValueError):
            effective_head_linear(torch.nn.Identity())


class RowSpaceGeometryTests(unittest.TestCase):
    def test_random_full_row_rank_map_has_analytic_null_quarter(self):
        gen = torch.Generator().manual_seed(3)
        w = torch.randn(256, 1024, generator=gen, dtype=torch.float64)
        geo = row_space_basis(w)
        self.assertEqual(geo["rank"], 256)
        self.assertAlmostEqual(geo["analytic_null"], 0.25, places=12)
        rho = [subspace_retention(
            w, random_subspace(1024, 8, gen))["rho"] for _ in range(5)]
        self.assertAlmostEqual(sum(rho) / len(rho), 0.25, delta=0.03)

    def test_retention_is_one_inside_and_zero_outside_the_row_space(self):
        w = torch.zeros(4, 8, dtype=torch.float64)
        w[:, :4] = torch.eye(4, dtype=torch.float64)
        inside = torch.eye(8, dtype=torch.float64)[:, :4]
        outside = torch.eye(8, dtype=torch.float64)[:, 4:]
        self.assertAlmostEqual(subspace_retention(w, inside)["rho"], 1.0, places=12)
        self.assertAlmostEqual(subspace_retention(w, outside)["rho"], 0.0, places=12)
        self.assertEqual(row_space_basis(w)["rank"], 4)
        self.assertEqual(
            subspace_retention(w, outside)["orthonormality_error"], 0.0)

    def test_match_subspace_separates_identical_and_orthogonal(self):
        gen = torch.Generator().manual_seed(5)
        a = random_subspace(16, 4, gen)
        self.assertAlmostEqual(match_subspace(a, a), 1.0, places=12)
        full, _s, _vh = torch.linalg.svd(a, full_matrices=True)
        self.assertAlmostEqual(
            match_subspace(a, full[:, 4:8].contiguous()), 0.0, places=10)


class IdentifyingSubspaceTests(unittest.TestCase):
    @staticmethod
    def _planted(n=160, d=32, rank=4, noise=0.0, seed=11):
        gen = torch.Generator().manual_seed(seed)
        images = torch.randn(n, d, generator=gen, dtype=torch.float64)
        basis = torch.zeros(d, rank, dtype=torch.float64)
        for j in range(rank):
            basis[j, j] = 1.0
        texts = images @ basis @ basis.t()
        if noise:
            texts = texts + noise * torch.randn(
                n, d, generator=gen, dtype=torch.float64)
        return images, texts, basis

    def test_planted_identity_recovers_its_rank(self):
        images, texts, _basis = self._planted()
        sub = identifying_subspace(images, texts, rank_cap=12, permutations=8)
        self.assertTrue(sub["valid"])
        self.assertIsNotNone(sub["r"])
        self.assertLessEqual(sub["r"], 4)
        self.assertGreater(sub["top1_at_r"], sub["null_p99_at_r"])
        self.assertGreater(sub["top1_by_rank"][3], sub["top1_by_rank"][0])
        gram = sub["basis"].t() @ sub["basis"]
        self.assertLess(
            float((gram - torch.eye(sub["r"], dtype=torch.float64)).abs().max()), 1e-10)

    def test_rank_cap_not_reached_is_marked_unmeasurable(self):
        gen = torch.Generator().manual_seed(13)
        images = torch.randn(64, 8, generator=gen, dtype=torch.float64)
        texts = torch.randn(64, 8, generator=gen, dtype=torch.float64)
        sub = identifying_subspace(images, texts, rank_cap=2, permutations=16, seed=7)
        self.assertTrue(sub["valid"])
        self.assertTrue(sub["unmeasurable"])
        self.assertIsNone(sub["r"])

    def test_bootstrap_reports_paired_difference(self):
        images, texts, _basis = self._planted(noise=0.05)
        gen = torch.Generator().manual_seed(17)
        w = torch.cat([torch.eye(32, dtype=torch.float64)[:4],
                       torch.randn(12, 32, generator=gen, dtype=torch.float64)], 0)
        boot = bootstrap_retention(w, images, texts, 4, draws=8, seed=23)
        self.assertTrue(boot["valid"])
        self.assertEqual(boot["used"], 8)
        self.assertLessEqual(boot["rho"]["ci_low"], boot["rho"]["ci_high"])
        self.assertLessEqual(boot["diff"]["ci_low"], boot["diff"]["ci_high"])


class VerdictTests(unittest.TestCase):
    def test_criteria_follow_the_preregistered_thresholds(self):
        ok = window_verdict(rho=0.18, rho_ci_high=0.19, rho_pca=0.25,
                            diff_ci_high=-0.01, tau=0.01, tau_null_p95=0.5,
                            sanity_ok=True, r=6, bootstrap_done=True)
        self.assertEqual(ok["status"], "supported")
        self.assertTrue(all(ok["criteria"].values()))

        self.assertEqual(window_verdict(
            rho=0.24, rho_ci_high=0.26, rho_pca=0.25, diff_ci_high=-0.01,
            tau=0.01, tau_null_p95=0.5, sanity_ok=True, r=6,
            bootstrap_done=True)["status"], "refuted")
        self.assertEqual(window_verdict(
            rho=0.18, rho_ci_high=0.19, rho_pca=0.25, diff_ci_high=-0.01,
            tau=0.01, tau_null_p95=0.5, sanity_ok=False, r=6,
            bootstrap_done=True)["status"], "unmeasurable")
        self.assertEqual(window_verdict(
            rho=0.18, rho_ci_high=0.19, rho_pca=0.25, diff_ci_high=-0.01,
            tau=0.01, tau_null_p95=0.5, sanity_ok=True, r=None,
            bootstrap_done=True)["status"], "unmeasurable")
        self.assertEqual(window_verdict(
            rho=0.18, rho_ci_high=None, rho_pca=0.25, diff_ci_high=None,
            tau=0.01, tau_null_p95=0.5, sanity_ok=True, r=6,
            bootstrap_done=False)["status"], "incomplete")


class ReportAssemblyTests(unittest.TestCase):
    def test_report_on_synthetic_data_is_json_ready(self):
        # 64 x 256 head: same rank/d_in = 0.25 null as the real 256 x 1024 head.
        gen = torch.Generator().manual_seed(4)
        n, d, d_out = 160, 256, 64
        images = torch.randn(n, d, generator=gen, dtype=torch.float64)
        texts = torch.zeros(n, d, dtype=torch.float64)
        mix = torch.randn(4, 4, generator=gen, dtype=torch.float64)
        texts[:, :4] = images[:, :4] @ mix
        texts[:, :4] -= texts[:, :4].mean(0)
        texts = texts + 0.05 * torch.randn(n, d, generator=gen, dtype=torch.float64)
        weight = torch.randn(d_out, d, generator=gen, dtype=torch.float64)
        weight[:4] = torch.eye(d, dtype=torch.float64)[:4]
        head = torch.nn.Linear(d, d_out, bias=False)
        with torch.no_grad():
            head.weight.copy_(weight)
        layers = {"frontend_norm": texts, "core": texts[:, :d_out].contiguous()}
        img = {"frontend_norm": images}
        report = identity_retention_report(
            text_layers=layers, image_layers=img, head_module=head,
            layers=("frontend_norm",), folds=2, rank_cap=4, permutations=8,
            bootstrap=4, random_draws=2)
        self.assertEqual(report["head"]["shape"], [d_out, d])
        self.assertEqual(report["head"]["rank"], d_out)
        self.assertEqual(report["head"]["analytic_null"], 0.25)
        self.assertTrue(report["retention"]["sanity_ok"])
        self.assertLessEqual(report["retention"]["r"], 4)
        self.assertGreater(report["retention"]["rho"], 0.99)
        self.assertGreater(report["controls"]["N2_pca_rho"], 0.99)
        self.assertEqual(report["verdict"]["status"], "refuted")
        self.assertIn("N1_random_rho", report["controls"])
        self.assertNotIn("head_projection", report)
        self.assertEqual(pca_subspace(layers["frontend_norm"], 4).shape, (d, 4))

    def test_lowrank_head_projection_decomposition_has_base_and_random_nulls(self):
        gen = torch.Generator().manual_seed(7)
        n, d, d_out = 96, 256, 64
        images = torch.randn(n, d, generator=gen, dtype=torch.float64)
        texts = torch.randn(n, d, generator=gen, dtype=torch.float64)
        head = LowRankJLHead(d_out, d, 20261211, 4)
        with torch.no_grad():
            head.u.normal_(generator=gen)
            head.v.normal_(generator=gen)
            text_head = head(texts.float()).double()
        report = identity_retention_report(
            text_layers={"frontend_norm": texts, "head": text_head},
            image_layers={"frontend_norm": images, "head": images[:, :d_out].contiguous()},
            head_module=head, layers=("frontend_norm", "head"),
            folds=2, rank_cap=2, permutations=4, bootstrap=0, random_draws=2)
        projection = report["head_projection"]
        self.assertIsNotNone(projection["text_H_to_image_head"])
        self.assertIsNotNone(projection["text_head_to_image_head"])
        self.assertIsNotNone(projection["frozen_base_to_image_head"])
        self.assertEqual(len(projection["random_to_dout_to_image_head"]), 2)


if __name__ == "__main__":
    unittest.main()

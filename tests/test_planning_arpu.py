import math
import unittest
from pathlib import Path
from statistics import NormalDist
from typing import Any
from unittest.mock import patch

import numpy as np
from conftest import invoke_fails, invoke_ok, run_cli
from statsmodels.stats.power import TTestIndPower

from abwise import planning
from abwise.connectors import build_duration_request_from_rows, read_table
from abwise.engine import msprt_statistic
from abwise.planning import (
    bayesian_duration_arpu,
    fixed_horizon_duration_arpu,
    sequential_duration_arpu,
)
from abwise.stats import default_sequential_tau


class ArpuPlanningTests(unittest.TestCase):
    def test_fixed_horizon_matches_statsmodels_t_test_power(self):
        # analyze runs Welch's t on means; with equal arms and a shared SD that is Student's t
        # at 2n - 2 df, statsmodels' TTestIndPower (#651). The z-test size is one or two less.
        cases = [
            (10.0, 20.0, 0.05, 50_000, 2, 0.05, 0.8),
            (-15.0, 20.0, 0.10, 20_000, 2, 0.05, 0.8),
            (12.5, 30.0, -0.10, 40_000, 4, 0.01, 0.9),
            (100.0, 30.0, 0.45, 16, 2, 0.05, 0.8),
        ]
        nd = NormalDist()
        for mean, sd, mde, traffic, n_variants, alpha, power in cases:
            with self.subTest(mean=mean, sd=sd, mde=mde, n_variants=n_variants):
                plan = fixed_horizon_duration_arpu(
                    baseline_mean=mean,
                    baseline_sd=sd,
                    relative_mde=mde,
                    daily_total_traffic=traffic,
                    n_variants=n_variants,
                    alpha=alpha,
                    power=power,
                )
                delta = abs(mean * mde)
                alpha_adj = alpha / (n_variants - 1)
                expected = math.ceil(
                    float(
                        TTestIndPower().solve_power(
                            effect_size=delta / sd,
                            alpha=alpha_adj,
                            power=power,
                            ratio=1.0,
                            alternative="two-sided",
                        )
                    )
                )
                z_size = math.ceil(
                    2.0
                    * (sd**2)
                    * ((nd.inv_cdf(1 - alpha_adj / 2) + nd.inv_cdf(power)) ** 2)
                    / (delta**2)
                )
                assert plan.n_per_variant is not None
                self.assertEqual(plan.n_per_variant, expected)
                self.assertIn(plan.n_per_variant - z_size, (1, 2))

    def test_baseline_cv_matches_equivalent_sd(self):
        mean, cv, mde, traffic = 12.5, 2.0, 0.05, 50_000
        sd = abs(mean) * cv

        fixed_sd = fixed_horizon_duration_arpu(mean, mde, traffic, baseline_sd=sd)
        fixed_cv = fixed_horizon_duration_arpu(mean, mde, traffic, baseline_cv=cv)
        self.assertEqual(fixed_sd.n_per_variant, fixed_cv.n_per_variant)
        assert fixed_sd.estimated_days is not None and fixed_cv.estimated_days is not None
        self.assertAlmostEqual(fixed_sd.estimated_days, fixed_cv.estimated_days)
        self.assertAlmostEqual(fixed_cv.assumptions["baseline_sd"], sd)

        seq_sd = sequential_duration_arpu(mean, mde, traffic, baseline_sd=sd)
        seq_cv = sequential_duration_arpu(mean, mde, traffic, baseline_cv=cv)
        self.assertEqual(seq_sd.n_per_variant, seq_cv.n_per_variant)

        bayes_sd = bayesian_duration_arpu(
            mean, mde, traffic, baseline_sd=sd, max_days=5, sims=40, posterior_draws=300
        )
        bayes_cv = bayesian_duration_arpu(
            mean, mde, traffic, baseline_cv=cv, max_days=5, sims=40, posterior_draws=300
        )
        self.assertEqual(bayes_sd.estimated_days, bayes_cv.estimated_days)
        self.assertEqual(bayes_sd.n_per_variant, bayes_cv.n_per_variant)

    def test_sequential_plan_achieves_target_power(self):
        baseline_mean, baseline_sd, mde, power = 10.0, 20.0, 0.15, 0.8
        plan = sequential_duration_arpu(
            baseline_mean=baseline_mean,
            baseline_sd=baseline_sd,
            relative_mde=mde,
            daily_total_traffic=10_000,
            power=power,
        )
        n = plan.n_per_variant
        assert n is not None

        rng = np.random.default_rng(1)
        sims = 2000
        mu_t = baseline_mean * (1.0 + mde)
        # Simulate exact sample means and sample variances for normal ARPU draws.
        c_means = rng.normal(baseline_mean, baseline_sd / math.sqrt(n), size=sims)
        t_means = rng.normal(mu_t, baseline_sd / math.sqrt(n), size=sims)
        c_vars = (baseline_sd**2) * rng.chisquare(n - 1, size=sims) / (n - 1)
        t_vars = (baseline_sd**2) * rng.chisquare(n - 1, size=sims) / (n - 1)

        hits = 0
        for cm, tm, cv_i, tv_i in zip(c_means, t_means, c_vars, t_vars, strict=True):
            se = math.sqrt((float(cv_i) + float(tv_i)) / n)
            # The tau `analyze` would use for these sample means.
            tau = default_sequential_tau("arpu", float(cm), float(tm), se)
            hits += msprt_statistic(float(tm - cm), se, tau) >= 20
        # Seeded; Monte Carlo SE = sqrt(0.8 * 0.2 / 2000) ~= 0.009, so 0.04 is ~4.5 SE.
        self.assertAlmostEqual(hits / sims, power, delta=0.04)

    def test_sequential_tau_default_and_override(self):
        # No absolute floor (issue #93): 10% of the average planned mean, whatever the unit.
        tiny = sequential_duration_arpu(1e-8, 0.5, 10_000, baseline_sd=1e-8)
        self.assertAlmostEqual(tiny.assumptions["sequential_tau"], 1.25e-9, delta=1e-24)

        default = sequential_duration_arpu(10.0, 0.10, 20_000, baseline_sd=20.0)
        same = sequential_duration_arpu(10.0, 0.10, 20_000, baseline_sd=20.0, sequential_tau=1.05)
        wide = sequential_duration_arpu(10.0, 0.10, 20_000, baseline_sd=20.0, sequential_tau=100.0)
        self.assertAlmostEqual(default.assumptions["sequential_tau"], 1.05)
        self.assertEqual(default.n_per_variant, same.n_per_variant)
        assert wide.n_per_variant is not None and default.n_per_variant is not None
        self.assertGreater(wide.n_per_variant, default.n_per_variant)

    def test_bayesian_arpu_determinism_and_assurance(self):
        kwargs: dict[str, Any] = {
            "baseline_mean": 10.0,
            "baseline_sd": 15.0,
            "relative_mde": 0.10,
            "daily_total_traffic": 20_000,
            "max_expected_loss": 0.05,
            "max_days": 15,
            "sims": 120,
            "posterior_draws": 600,
            "seed": 42,
        }
        a = bayesian_duration_arpu(**kwargs)
        b = bayesian_duration_arpu(**kwargs)
        self.assertEqual(a.estimated_days, b.estimated_days)
        self.assertEqual(a.n_per_variant, b.n_per_variant)
        self.assertEqual(
            a.diagnostics["assurance_at_selected_day"],
            b.diagnostics["assurance_at_selected_day"],
        )
        self.assertIsNotNone(a.estimated_days)
        self.assertGreaterEqual(a.diagnostics["assurance_at_selected_day"], 0.8)

    def test_bayesian_arpu_unreachable_target_returns_no_plan(self):
        plan = bayesian_duration_arpu(
            baseline_mean=10.0,
            baseline_sd=50.0,
            relative_mde=0.01,
            daily_total_traffic=200,
            max_days=2,
            sims=30,
            posterior_draws=200,
        )
        self.assertIsNone(plan.estimated_days)
        self.assertIsNone(plan.n_per_variant)
        self.assertIsNone(plan.diagnostics["assurance_at_selected_day"])

    def test_bayesian_arpu_draws_do_not_grow_with_traffic(self):
        # Sampling uses sufficient statistics, so no draw scales with n: 10M users a day would
        # need tens of millions of draws per simulation if each user's revenue were drawn.
        sizes: list[int] = []
        real_rng = np.random.default_rng

        class CountingRng:
            def __init__(self, seed):
                self._rng = real_rng(seed)

            def __getattr__(self, name):
                draw = getattr(self._rng, name)

                def counted(*args, **kwargs):
                    out = draw(*args, **kwargs)
                    sizes.append(int(np.size(out)))
                    return out

                return counted

        with patch.object(planning.np.random, "default_rng", CountingRng):
            plan = bayesian_duration_arpu(
                baseline_mean=10.0,
                baseline_sd=20.0,
                relative_mde=0.05,
                daily_total_traffic=10_000_000,
                max_expected_loss=0.05,
                max_days=3,
                sims=60,
                posterior_draws=500,
                seed=7,
            )
        self.assertIsNotNone(plan.estimated_days)
        self.assertTrue(sizes)
        self.assertLessEqual(max(sizes), 60 * 500)

    def test_bayesian_arpu_plan_is_unit_invariant_across_scales(self):
        # Issue #118: mean=12.5/sd=25 vs mean=0.000125/sd=0.00025 (and across 1e-6..1e6)
        # must return the exact same estimated_days under both relative and scaled absolute cutoffs.
        ref_rel = bayesian_duration_arpu(
            baseline_mean=12.5,
            baseline_sd=25.0,
            relative_mde=0.05,
            daily_total_traffic=5_000,
            max_relative_expected_loss=0.005,
            max_days=60,
            sims=120,
            posterior_draws=600,
            seed=7,
        )
        self.assertIsNotNone(ref_rel.estimated_days)
        for scale in (1e-6, 1e6):
            with self.subTest(kind="relative", scale=scale):
                scaled = bayesian_duration_arpu(
                    baseline_mean=12.5 * scale,
                    baseline_sd=25.0 * scale,
                    relative_mde=0.05,
                    daily_total_traffic=5_000,
                    max_relative_expected_loss=0.005,
                    max_days=60,
                    sims=120,
                    posterior_draws=600,
                    seed=7,
                )
                self.assertEqual(scaled.estimated_days, ref_rel.estimated_days)
                self.assertEqual(scaled.n_per_variant, ref_rel.n_per_variant)

        ref_abs = bayesian_duration_arpu(
            baseline_mean=12.5,
            baseline_sd=25.0,
            relative_mde=0.05,
            daily_total_traffic=5_000,
            max_expected_loss=0.05,
            max_days=60,
            sims=120,
            posterior_draws=600,
            seed=7,
        )
        self.assertIsNotNone(ref_abs.estimated_days)
        for scale in (1e-6, 1e6):
            with self.subTest(kind="absolute", scale=scale):
                scaled = bayesian_duration_arpu(
                    baseline_mean=12.5 * scale,
                    baseline_sd=25.0 * scale,
                    relative_mde=0.05,
                    daily_total_traffic=5_000,
                    max_expected_loss=0.05 * scale,
                    max_days=60,
                    sims=120,
                    posterior_draws=600,
                    seed=7,
                )
                self.assertEqual(scaled.estimated_days, ref_abs.estimated_days)
                self.assertEqual(scaled.n_per_variant, ref_abs.n_per_variant)

    def test_invalid_inputs_raise(self):
        with self.assertRaisesRegex(ValueError, "baseline_mean"):
            fixed_horizon_duration_arpu(0.0, 0.05, 10_000, baseline_sd=5.0)
        with self.assertRaisesRegex(ValueError, "baseline_sd"):
            fixed_horizon_duration_arpu(10.0, 0.05, 10_000, baseline_sd=-2.0)
        with self.assertRaisesRegex(ValueError, "daily_total_traffic"):
            fixed_horizon_duration_arpu(10.0, 0.05, 0, baseline_sd=5.0)
        with self.assertRaisesRegex(ValueError, "n_variants"):
            fixed_horizon_duration_arpu(10.0, 0.05, 10_000, baseline_sd=5.0, n_variants=1)
        with self.assertRaisesRegex(ValueError, "sequential_tau"):
            sequential_duration_arpu(10.0, 0.05, 10_000, baseline_sd=5.0, sequential_tau=0.0)


ARPU_BASE = [
    "--metric",
    "arpu",
    "--baseline-mean",
    "12.5",
    "--baseline-sd",
    "25.0",
    "--relative-mde",
    "0.05",
    "--daily-traffic",
    "50000",
]


class TestArpuDurationCliAndConnector:
    def test_connector_parses_arpu_columns_csv(self, tmp_path: Path):
        csv_path = tmp_path / "arpu.csv"
        csv_path.write_text(
            "Metric,Method,Baseline_Mean,Baseline_CV,Relative_MDE,Daily_Traffic,N_Variants\n"
            "ARPU,Fixed,12.5,2.0,0.05,50000,3\n",
            encoding="utf-8",
        )
        req = build_duration_request_from_rows(read_table(str(csv_path)))
        assert req == {
            "metric": "arpu",
            "method": "fixed",
            "baseline_mean": 12.5,
            "baseline_cv": 2.0,
            "relative_mde": 0.05,
            "daily_traffic": 50000,
            "n_variants": 3,
        }

    def test_cli_overrides_over_file(self, tmp_path: Path):
        arpu_csv = tmp_path / "arpu.csv"
        arpu_csv.write_text(
            "metric,method,baseline_mean,baseline_sd,relative_mde,daily_traffic,alpha,power\n"
            "arpu,sequential,12.5,25.0,0.05,50000,0.05,0.8\n",
            encoding="utf-8",
        )
        # Override baseline_sd in file with --baseline-cv on CLI.
        data_cv = invoke_ok("duration", "--input", arpu_csv, "--baseline-cv", "1.0")
        assert data_cv["assumptions"]["baseline_sd"] == 12.5
        assert data_cv["assumptions"]["baseline_cv"] == 1.0

        # Override method from sequential to bayesian ignores alpha/power from file.
        data_bayes = invoke_ok(
            "duration", "--input", arpu_csv, "--method", "bayesian", "--max-days", "2"
        )
        assert data_bayes["method"] == "bayesian"

        # Override metric from arpu to conversion_rate ignores ARPU columns from file.
        data_conv = invoke_ok(
            "duration",
            "--input",
            arpu_csv,
            "--metric",
            "conversion_rate",
            "--baseline-rate",
            "0.04",
        )
        assert data_conv["assumptions"]["metric"] == "conversion_rate"

    def test_rejected_combinations_exit_2(self):
        cases = [
            # --baseline-rate with --metric arpu
            [*ARPU_BASE, "--baseline-rate", "0.04"],
            # Both --baseline-sd and --baseline-cv
            [*ARPU_BASE, "--baseline-cv", "2.0"],
            # Method-inapplicable flag with --metric arpu
            [*ARPU_BASE, "--method", "bayesian", "--alpha", "0.05"],
        ]
        for args in cases:
            invoke_fails(run_cli("duration", *args), 2)

    def test_rejected_file_combinations_exit_1(self, tmp_path: Path):
        # Both baseline_sd and baseline_cv in file
        both_csv = tmp_path / "both.csv"
        both_csv.write_text(
            "metric,baseline_mean,baseline_sd,baseline_cv,relative_mde,daily_traffic\n"
            "arpu,10,20,2,0.05,50000\n",
            encoding="utf-8",
        )
        invoke_fails(run_cli("duration", "--input", both_csv), 1)

        # baseline_rate in an arpu file
        mixed_csv = tmp_path / "mixed.csv"
        mixed_csv.write_text(
            "metric,baseline_rate,baseline_mean,baseline_sd,relative_mde,daily_traffic\n"
            "arpu,0.04,10,20,0.05,50000\n",
            encoding="utf-8",
        )
        invoke_fails(run_cli("duration", "--input", mixed_csv), 1)


if __name__ == "__main__":
    unittest.main()

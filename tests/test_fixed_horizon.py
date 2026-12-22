import json
import unittest

import numpy as np
from conftest import arpu_payload, arpu_variant, conversion_payload, conversion_variants
from scipy.stats import t as scipy_t
from scipy.stats import ttest_ind
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

from abwise.engine import (
    analyze,
    parse_payload,
    student_t_ppf,
    student_t_two_sided_p,
)
from abwise.planning import fixed_horizon_duration_conversion


class StudentTReferenceTests(unittest.TestCase):
    def test_student_t_two_sided_p_matches_scipy(self):
        for df in (1.0, 4.7, 35.2, 1e6, 1e8):
            for t_val in (0.0, 1.0, 4.5, 9.0):
                with self.subTest(df=df, t_val=t_val):
                    got = student_t_two_sided_p(t_val, df)
                    expected = float(2.0 * scipy_t.sf(abs(t_val), df))
                    self.assertAlmostEqual(got, expected, places=7)
                    self.assertAlmostEqual(student_t_two_sided_p(-t_val, df), got, places=14)

    def test_student_t_ppf_matches_scipy(self):
        for df in (1.0, 4.7, 35.2, 1e6, 1e8):
            for alpha in (0.2, 0.05, 0.001):
                q = 1.0 - alpha / 2.0
                with self.subTest(df=df, alpha=alpha):
                    got = student_t_ppf(q, df)
                    expected = float(scipy_t.ppf(q, df))
                    self.assertAlmostEqual(got, expected, delta=max(1e-6, abs(expected) * 1e-6))
                    self.assertAlmostEqual(student_t_ppf(1.0 - q, df), -got, places=12)


class FixedHorizonConversionTests(unittest.TestCase):
    def test_two_variant_matches_statsmodels_ztest_and_newcombe_ci(self):
        cases = [
            (10_000, 500, 10_000, 620, 0.05),
            (5_000, 200, 7_500, 270, 0.01),
            (2_000, 100, 2_000, 105, 0.10),
        ]
        for n1, x1, n2, x2, alpha in cases:
            with self.subTest(n1=n1, x1=x1, n2=n2, x2=x2, alpha=alpha):
                payload = conversion_payload(
                    "fixed",
                    (n1, x1),
                    (n2, x2),
                    experiment_name="fixed_cr",
                    alpha=alpha,
                    expected_split=[n1, n2],
                )
                result = analyze(parse_payload(payload))
                comp = result.comparisons[0]
                ref_z, ref_p = proportions_ztest([x2, x1], [n2, n1])
                ref_ci_low, ref_ci_high = confint_proportions_2indep(
                    x2, n2, x1, n1, method="newcombe", compare="diff", alpha=alpha
                )

                assert comp.test_statistic is not None and comp.p_value is not None
                assert comp.raw_p_value is not None
                assert comp.ci_low is not None and comp.ci_high is not None
                self.assertAlmostEqual(comp.test_statistic, float(ref_z), places=10)
                self.assertAlmostEqual(comp.raw_p_value, float(ref_p), places=10)
                self.assertAlmostEqual(comp.p_value, float(ref_p), places=10)
                self.assertAlmostEqual(comp.ci_low, float(ref_ci_low), places=10)
                self.assertAlmostEqual(comp.ci_high, float(ref_ci_high), places=10)
                self.assertEqual(comp.significant, bool(ref_p <= alpha))
                self.assertIsNone(comp.degrees_of_freedom)
                self.assertIsNone(comp.e_value)
                self.assertIsNone(comp.e_threshold)
                self.assertIsNone(comp.probability_beats_control)
                self.assertIsNone(result.bayesian_arms)

    def test_multivariant_bonferroni_matches_duration_fixed(self):
        # Construct v1 with raw p-value between 0.025 and 0.05 so it is significant
        # in 2-arm (alpha=0.05) but NOT in 3-arm (alpha_per_comparison=0.025).
        two_arm = analyze(
            parse_payload(
                conversion_payload(
                    "fixed",
                    (10000, 500),
                    (10000, 565),
                    experiment_name="two_arm",
                    treatment_name="v1",
                    alpha=0.05,
                )
            )
        )
        three_arm = analyze(
            parse_payload(
                {
                    "experiment_name": "three_arm",
                    "method": "fixed",
                    "alpha": 0.05,
                    "variants": [
                        *conversion_variants((10000, 500), (10000, 565), treatment_name="v1"),
                        {"name": "v2", "visitors": 10000, "conversions": 500},
                    ],
                }
            )
        )
        plan = fixed_horizon_duration_conversion(
            baseline_rate=0.05,
            relative_mde=0.1,
            daily_total_traffic=10000,
            n_variants=3,
            alpha=0.05,
        )

        two_arm_raw_p = two_arm.comparisons[0].raw_p_value
        assert two_arm_raw_p is not None
        self.assertTrue(two_arm.comparisons[0].significant)
        self.assertGreater(two_arm_raw_p, 0.025)
        self.assertLess(two_arm_raw_p, 0.05)

        comp_v1 = three_arm.comparisons[0]
        assert comp_v1.p_value is not None and comp_v1.raw_p_value is not None
        assert comp_v1.ci_low is not None and comp_v1.ci_high is not None
        self.assertFalse(comp_v1.significant)
        self.assertAlmostEqual(comp_v1.p_value, comp_v1.raw_p_value * 2.0, places=12)

        mc = three_arm.analysis_settings.multiple_comparisons
        self.assertEqual(mc["correction"], "bonferroni")
        self.assertEqual(mc["n_comparisons"], 2)
        self.assertAlmostEqual(mc["alpha_per_comparison"], plan.diagnostics["alpha_per_comparison"])

        # Simultaneous Bonferroni CI matches statsmodels at alpha / 2.
        ref_lo, ref_hi = confint_proportions_2indep(
            565, 10000, 500, 10000, method="newcombe", compare="diff", alpha=0.025
        )
        self.assertAlmostEqual(comp_v1.ci_low, float(ref_lo), places=10)
        self.assertAlmostEqual(comp_v1.ci_high, float(ref_hi), places=10)

    def test_rare_events_at_huge_traffic_match_pooled_ztest(self):
        # Pooled variances here are about 1e-21 and 1e-24, below any absolute floor (#241).
        for n, x1, x2 in ((10**10, 10, 20), (10**12, 1_000, 2_000)):
            with self.subTest(n=n, x1=x1, x2=x2):
                payload = conversion_payload("fixed", (n, x1), (n, x2), experiment_name="rare")
                comp = analyze(parse_payload(payload)).comparisons[0]
                ref_z, ref_p = proportions_ztest([x2, x1], [n, n])

                assert comp.test_statistic is not None and comp.p_value is not None
                self.assertAlmostEqual(comp.test_statistic, float(ref_z), places=9)
                self.assertEqual(comp.significant, bool(ref_p <= 0.05))
                # Relative, not absolute: the 1e12 case has p ~ 1.8e-74, which once
                # underflowed to 0.0 (#234).
                self.assertGreater(comp.p_value, 0.0)
                self.assertLess(abs(comp.p_value - float(ref_p)), 1e-9 * float(ref_p))

    def test_zero_conversion_edge_case(self):
        result = analyze(
            parse_payload(
                conversion_payload(
                    "fixed", (500, 0), (500, 0), experiment_name="zeros", treatment_name="v1"
                )
            )
        )
        comp = result.comparisons[0]
        assert comp.p_value is not None
        assert comp.ci_low is not None and comp.ci_high is not None
        self.assertAlmostEqual(comp.p_value, 1.0)
        self.assertFalse(comp.significant)
        # 0/500 vs 0/500 is not certainty of zero difference (Wald gave [0, 0], see #38).
        self.assertLess(comp.ci_low, -0.005)
        self.assertGreater(comp.ci_high, 0.005)
        self.assertIsNone(result.recommendation)
        self.assertIn("sparse_conversions", result.risk_flags)


class FixedHorizonArpuTests(unittest.TestCase):
    def test_welch_t_test_matches_scipy_for_small_and_large_samples(self):
        rng = np.random.default_rng(42)
        cases = [
            (rng.normal(10.0, 2.0, size=12), rng.normal(13.0, 4.5, size=18), 0.05),
            (rng.normal(25.0, 15.0, size=500), rng.normal(27.5, 20.0, size=600), 0.01),
            (rng.exponential(5.0, size=3000), rng.exponential(5.3, size=3000), 0.05),
        ]
        for c_vals, t_vals, alpha in cases:
            with self.subTest(n1=len(c_vals), n2=len(t_vals), alpha=alpha):
                payload = arpu_payload(
                    "fixed",
                    {
                        "control": (
                            len(c_vals),
                            float(np.mean(c_vals)),
                            float(np.std(c_vals, ddof=1)),
                        ),
                        "treatment": (
                            len(t_vals),
                            float(np.mean(t_vals)),
                            float(np.std(t_vals, ddof=1)),
                        ),
                    },
                    experiment_name="welch_arpu",
                    alpha=alpha,
                    expected_split=[len(c_vals), len(t_vals)],
                )
                result = analyze(parse_payload(payload))
                comp = result.comparisons[0]

                ref = ttest_ind(t_vals, c_vals, equal_var=False)
                ref_ci = ref.confidence_interval(confidence_level=1.0 - alpha)

                assert comp.test_statistic is not None and comp.p_value is not None
                assert comp.raw_p_value is not None
                assert comp.ci_low is not None and comp.ci_high is not None
                assert comp.degrees_of_freedom is not None
                self.assertAlmostEqual(comp.test_statistic, float(ref.statistic), places=10)
                self.assertAlmostEqual(comp.degrees_of_freedom, float(ref.df), places=9)
                self.assertAlmostEqual(comp.raw_p_value, float(ref.pvalue), places=10)
                self.assertAlmostEqual(comp.p_value, float(ref.pvalue), places=10)
                self.assertAlmostEqual(comp.ci_low, float(ref_ci.low), places=8)
                self.assertAlmostEqual(comp.ci_high, float(ref_ci.high), places=8)
                self.assertEqual(comp.significant, bool(ref.pvalue <= alpha))

    def test_welch_arpu_multivariant_bonferroni(self):
        rng = np.random.default_rng(101)
        c = rng.normal(20.0, 5.0, size=200)
        t1 = rng.normal(21.5, 6.0, size=200)
        t2 = rng.normal(19.5, 4.0, size=200)

        def row(name: str, vals: np.ndarray, is_control: bool = False) -> dict:
            return arpu_variant(
                name,
                len(vals),
                float(np.mean(vals)),
                float(np.std(vals, ddof=1)),
                is_control=is_control,
            )

        result = analyze(
            parse_payload(
                {
                    "experiment_name": "welch_multi",
                    "method": "fixed",
                    "primary_metric": "arpu",
                    "alpha": 0.05,
                    "variants": [row("control", c, True), row("t1", t1), row("t2", t2)],
                }
            )
        )
        for comp, t_vals in zip(result.comparisons, (t1, t2), strict=True):
            ref = ttest_ind(t_vals, c, equal_var=False)
            ref_ci = ref.confidence_interval(confidence_level=1.0 - 0.025)
            self.assertAlmostEqual(comp.raw_p_value, float(ref.pvalue), places=10)
            self.assertAlmostEqual(comp.p_value, min(1.0, float(ref.pvalue) * 2.0), places=10)
            self.assertAlmostEqual(comp.ci_low, float(ref_ci.low), places=8)
            self.assertAlmostEqual(comp.ci_high, float(ref_ci.high), places=8)

    def test_arpu_edge_cases_valid_json(self):
        # Single visitor cannot estimate variance.
        single = analyze(
            parse_payload(
                arpu_payload(
                    "fixed",
                    {"control": (1, 10.0, 0.0), "v1": (1, 15.0, 0.0)},
                    experiment_name="n1",
                )
            )
        )
        comp = single.comparisons[0]
        self.assertIsNone(comp.p_value)
        self.assertIsNone(comp.significant)
        self.assertIn("insufficient_arpu_variance", single.risk_flags)
        self.assertIsNone(comp.ci_low)
        self.assertIsNone(comp.degrees_of_freedom)

        # Distinct zero-variance constants stay strict JSON (no inf/nan).
        zero_var = analyze(
            parse_payload(
                arpu_payload(
                    "fixed",
                    {"control": (10, 5.0, 0.0), "v1": (10, 8.0, 0.0)},
                    experiment_name="const",
                )
            )
        )
        serialized = json.dumps(zero_var.to_dict(), allow_nan=False)
        self.assertIn('"significant": true', serialized)
        self.assertEqual(zero_var.comparisons[0].ci_low, 3.0)
        self.assertEqual(zero_var.comparisons[0].ci_high, 3.0)


class FixedHorizonRecommendationAndReportTests(unittest.TestCase):
    def test_all_losers_returns_do_not_ship(self):
        result = analyze(
            parse_payload(
                {
                    "experiment_name": "fixed_loss",
                    "method": "fixed",
                    "decision_policy": {"enabled": True},
                    "variants": [
                        *conversion_variants((10000, 600), (10000, 420), treatment_name="v1"),
                        {"name": "v2", "visitors": 10000, "conversions": 400},
                    ],
                }
            )
        )
        assert result.recommendation is not None
        self.assertEqual(result.recommendation.action, "do_not_ship")
        self.assertIn("negative lift", result.recommendation.rationale)


if __name__ == "__main__":
    unittest.main()

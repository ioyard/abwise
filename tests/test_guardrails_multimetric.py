import math
import unittest

from abwise.engine import analyze, parse_payload
from abwise.models import AnalysisInput, GuardrailInput, SecondaryMetricInput, VariantInput


def bayes_only(method, **settings):
    """Posterior-sampling settings are only accepted (and only used) for bayesian runs."""
    return settings if method == "bayesian" else {}


def _abn_primary_variants():
    # Both v1 (+15% rel) and v2 (+25% rel) clearly beat control (4.0%).
    return [
        {"name": "control", "visitors": 50000, "conversions": 2000, "is_control": True},
        {"name": "v1", "visitors": 50000, "conversions": 2300, "is_control": False},
        {"name": "v2", "visitors": 50000, "conversions": 2500, "is_control": False},
    ]


def _abn_bounce_guardrail_v2_regressed(max_relative_change: float = 0.03):
    # control bounce = 30.0%, v1 = 30.1% (within noise), v2 = 34.0% (+13.3% relative regression)
    return {
        "name": "bounce_rate",
        "metric": "conversion_rate",
        "direction": "decrease",
        "max_relative_change": max_relative_change,
        "variants": [
            {"name": "control", "conversions": 15000},
            {"name": "v1", "conversions": 15050},
            {"name": "v2", "conversions": 17000},
        ],
    }


def _policy(method):
    # The thresholds only apply under bayesian; other methods reject them (#438).
    if method != "bayesian":
        return {"enabled": True}
    return {
        "enabled": True,
        "bayes_prob_beats_control": 0.95,
        "max_expected_loss": 0.005,
    }


class StatisticalGuardrailTests(unittest.TestCase):
    def test_conversion_rate_guardrail_all_methods_pass_and_fail(self):
        for method in ("bayesian", "sequential", "fixed"):
            payload = {
                "experiment_name": f"gr_{method}",
                "method": method,
                **bayes_only(method, samples=4000, random_seed=11),
                "variants": _abn_primary_variants(),
                "guardrails": [_abn_bounce_guardrail_v2_regressed()],
                "decision_policy": _policy(method),
            }
            result = analyze(parse_payload(payload))
            self.assertEqual(len(result.guardrails), 2, method)
            by_var = {g.variant: g for g in result.guardrails}
            self.assertEqual(set(by_var), {"v1", "v2"}, method)

            self.assertEqual(by_var["v1"].mode, "statistical")
            self.assertTrue(by_var["v1"].passed, method)
            self.assertIsNotNone(by_var["v1"].comparison)

            self.assertEqual(by_var["v2"].mode, "statistical")
            self.assertFalse(by_var["v2"].passed, method)
            self.assertIsNotNone(by_var["v2"].comparison)
            self.assertFalse(result.guardrails_passed, method)

            # v2 has higher lift, but failed bounce_rate guardrail -> ship v1!
            self.assertIsNotNone(result.recommendation, method)
            assert result.recommendation is not None
            self.assertEqual(result.recommendation.action, "ship_v1", method)
            self.assertIn("other_variant_guardrail_failure", result.recommendation.risk_flags)
            self.assertNotIn("guardrail_failure", result.recommendation.risk_flags)
            self.assertIn("v2", result.recommendation.rationale)

    def test_arpu_guardrail_direction_increase_all_methods(self):
        # Guardrail: retention/revenue per user should not drop by > 3%.
        # v1 holds steady at 10.0; v2 drops to 8.5 (-15%).
        arpu_guardrail = {
            "name": "session_revenue",
            "metric": "arpu",
            "direction": "increase",
            "max_relative_change": 0.03,
            "variants": [
                {
                    "name": "control",
                    "visitors": 20000,
                    "revenue_sum": 200000.0,
                    "revenue_sum_squares": 2500000.0,
                },
                {
                    "name": "v1",
                    "visitors": 20000,
                    "revenue_sum": 200500.0,
                    "revenue_sum_squares": 2510000.0,
                },
                {
                    "name": "v2",
                    "visitors": 20000,
                    "revenue_sum": 170000.0,
                    "revenue_sum_squares": 1950000.0,
                },
            ],
        }
        for method in ("bayesian", "sequential", "fixed"):
            payload = {
                "experiment_name": f"arpu_gr_{method}",
                "method": method,
                **bayes_only(method, samples=4000, random_seed=7),
                "variants": _abn_primary_variants(),
                "guardrails": [arpu_guardrail],
                "decision_policy": _policy(method),
            }
            result = analyze(parse_payload(payload))
            by_var = {g.variant: g for g in result.guardrails}
            self.assertTrue(by_var["v1"].passed, method)
            self.assertFalse(by_var["v2"].passed, method)
            assert result.recommendation is not None
            self.assertEqual(result.recommendation.action, "ship_v1", method)

    def test_noisy_small_sample_guardrail_does_not_false_alarm(self):
        # Point estimate is +10% worse (11/100 vs 10/100), exceeding 2% threshold,
        # yet statistically indistinguishable from noise at n=100 per arm.
        for method in ("bayesian", "sequential", "fixed"):
            payload = {
                "method": method,
                **bayes_only(method, samples=4000, random_seed=7),
                "variants": [
                    {"name": "control", "visitors": 50000, "conversions": 2000, "is_control": True},
                    {"name": "v1", "visitors": 50000, "conversions": 2300, "is_control": False},
                ],
                "guardrails": [
                    {
                        "name": "error_rate",
                        "metric": "conversion_rate",
                        "direction": "decrease",
                        "max_relative_change": 0.02,
                        "variants": [
                            {"name": "control", "visitors": 100, "conversions": 10},
                            {"name": "v1", "visitors": 100, "conversions": 11},
                        ],
                    }
                ],
                "decision_policy": _policy(method),
            }
            result = analyze(parse_payload(payload))
            self.assertTrue(result.guardrails[0].passed, method)
            self.assertTrue(result.guardrails_passed, method)
            assert result.recommendation is not None
            self.assertEqual(result.recommendation.action, "ship_v1", method)

    def test_all_treatments_failing_per_variant_guardrail_blocks_ship(self):
        both_fail = {
            "name": "bounce_rate",
            "metric": "conversion_rate",
            "direction": "decrease",
            "max_relative_change": 0.03,
            "variants": [
                {"name": "control", "conversions": 15000},
                {"name": "v1", "conversions": 17000},
                {"name": "v2", "conversions": 17500},
            ],
        }
        for method in ("bayesian", "sequential", "fixed"):
            payload = {
                "method": method,
                **bayes_only(method, samples=4000, random_seed=7),
                "variants": _abn_primary_variants(),
                "guardrails": [both_fail],
                "decision_policy": _policy(method),
            }
            result = analyze(parse_payload(payload))
            self.assertFalse(result.guardrails_passed, method)
            assert result.recommendation is not None
            self.assertEqual(result.recommendation.action, "do_not_ship", method)
            self.assertIn("guardrail_failure", result.recommendation.risk_flags)
            self.assertIn("v1", result.recommendation.rationale)
            self.assertIn("v2", result.recommendation.rationale)

    def test_remaining_eligible_treatment_is_loser_after_guardrail_exclusion(self):
        # v1 is a significant loser on primary, v2 is a winner on primary but fails guardrail.
        variants = [
            {"name": "control", "visitors": 50000, "conversions": 2500, "is_control": True},
            {"name": "v1", "visitors": 50000, "conversions": 2000, "is_control": False},
            {"name": "v2", "visitors": 50000, "conversions": 3000, "is_control": False},
        ]
        expected_action = {
            "bayesian": "do_not_ship",
            "fixed": "do_not_ship",
            "sequential": "stop_and_rollback",
        }
        for method, action in expected_action.items():
            payload = {
                "method": method,
                **bayes_only(method, samples=4000, random_seed=7),
                "variants": variants,
                "guardrails": [_abn_bounce_guardrail_v2_regressed()],
                "decision_policy": _policy(method),
            }
            result = analyze(parse_payload(payload))
            assert result.recommendation is not None
            self.assertEqual(result.recommendation.action, action, method)
            self.assertIn("guardrail_failure", result.recommendation.risk_flags)

    def test_remaining_eligible_treatment_inconclusive_after_guardrail_exclusion(self):
        # v1 is flat/inconclusive on primary, v2 wins on primary but fails guardrail.
        variants = [
            {"name": "control", "visitors": 50000, "conversions": 2000, "is_control": True},
            {"name": "v1", "visitors": 50000, "conversions": 2010, "is_control": False},
            {"name": "v2", "visitors": 50000, "conversions": 2500, "is_control": False},
        ]
        expected_action = {
            "bayesian": "continue_collecting_data",
            "sequential": "continue_collecting_data",
            "fixed": "do_not_ship",
        }
        for method, action in expected_action.items():
            payload = {
                "method": method,
                **bayes_only(method, samples=4000, random_seed=7),
                "variants": variants,
                "guardrails": [_abn_bounce_guardrail_v2_regressed()],
                "decision_policy": _policy(method),
            }
            result = analyze(parse_payload(payload))
            assert result.recommendation is not None
            self.assertEqual(result.recommendation.action, action, method)
            self.assertIn("some_variants_guardrail_failure", result.recommendation.risk_flags)

    def test_legacy_threshold_guardrail_remains_backwards_compatible(self):
        payload = {
            "method": "sequential",
            "variants": _abn_primary_variants(),
            "guardrails": [
                {
                    "name": "p95_latency_ms",
                    "control": 400.0,
                    "treatment": 450.0,
                    "direction": "decrease",
                    "max_relative_change": 0.05,
                }
            ],
            "decision_policy": {"enabled": True},
        }
        result = analyze(parse_payload(payload))
        self.assertEqual(len(result.guardrails), 1)
        g = result.guardrails[0]
        self.assertIsNone(g.variant)
        self.assertEqual(g.mode, "threshold")
        self.assertIsNone(g.comparison)
        self.assertFalse(g.passed)
        assert result.recommendation is not None
        self.assertEqual(result.recommendation.action, "do_not_ship")
        self.assertEqual(result.recommendation.risk_flags, ["guardrail_failure"])


class ThresholdGuardrailLimitTests(unittest.TestCase):
    def _guardrail(self, control, treatment, direction, max_relative_change):
        payload = {
            "method": "fixed",
            "variants": [
                {"name": "c", "visitors": 1000, "conversions": 100, "is_control": True},
                {"name": "t", "visitors": 1000, "conversions": 200},
            ],
            "guardrails": [
                {
                    "name": "g",
                    "control": control,
                    "treatment": treatment,
                    "direction": direction,
                    "max_relative_change": max_relative_change,
                }
            ],
            "decision_policy": {"enabled": True},
        }
        result = analyze(parse_payload(payload))
        assert result.recommendation is not None
        return result.guardrails[0], result.recommendation.action

    def test_change_exactly_at_the_limit_passes_in_any_unit(self):
        cases = [
            (0.1, 0.09, "increase", 0.1),
            (10, 9, "increase", 0.1),
            (0.2, 0.194, "increase", 0.03),
            (20, 19.4, "increase", 0.03),
            (0.3, 0.33, "decrease", 0.1),
            (30, 33, "decrease", 0.1),
        ]
        for control, treatment, direction, limit in cases:
            with self.subTest(control=control, treatment=treatment, direction=direction):
                g, action = self._guardrail(control, treatment, direction, limit)
                self.assertTrue(g.passed)
                self.assertEqual(action, "ship_t")

    def test_change_just_beyond_the_limit_fails(self):
        cases = [
            (0.1, 0.0899999999999, "increase", 0.1),
            (10, 8.99999999999, "increase", 0.1),
            (0.3, 0.3300000000001, "decrease", 0.1),
            (30, 33.00000000001, "decrease", 0.1),
            (1, 0.89999999999999, "increase", 0.1),
            (1, 1.10000000000001, "decrease", 0.1),
            (1, 1.7e308, "decrease", 1e308),
        ]
        for control, treatment, direction, limit in cases:
            with self.subTest(control=control, treatment=treatment, direction=direction):
                g, action = self._guardrail(control, treatment, direction, limit)
                self.assertFalse(g.passed)
                self.assertEqual(action, "do_not_ship")


class SecondaryMetricsTests(unittest.TestCase):
    def test_secondary_metrics_conversion_and_arpu_all_methods(self):
        secondary = [
            {
                "name": "add_to_cart",
                "metric": "conversion_rate",
                "variants": [
                    {"name": "control", "conversions": 10000},
                    {"name": "v1", "conversions": 11000},
                    {"name": "v2", "conversions": 9000},
                ],
            },
            {
                "name": "revenue_per_visitor",
                "metric": "arpu",
                "variants": [
                    {
                        "name": "control",
                        "revenue_sum": 250000.0,
                        "revenue_sum_squares": 4000000.0,
                    },
                    {
                        "name": "v1",
                        "revenue_sum": 275000.0,
                        "revenue_sum_squares": 4400000.0,
                    },
                    {
                        "name": "v2",
                        "revenue_sum": 180000.0,
                        "revenue_sum_squares": 3000000.0,
                    },
                ],
            },
        ]
        for method in ("bayesian", "sequential", "fixed"):
            payload = {
                "method": method,
                **bayes_only(method, samples=4000, random_seed=7),
                "variants": _abn_primary_variants(),
                "secondary_metrics": secondary,
                "decision_policy": _policy(method),
            }
            result = analyze(parse_payload(payload))
            self.assertEqual(len(result.secondary_metrics), 2, method)
            atc, rev = result.secondary_metrics
            self.assertEqual(atc.name, "add_to_cart")
            self.assertEqual(atc.metric, "conversion_rate")
            self.assertEqual([c.treatment for c in atc.comparisons], ["v1", "v2"])

            self.assertEqual(rev.name, "revenue_per_visitor")
            self.assertEqual(rev.metric, "arpu")
            self.assertEqual([c.treatment for c in rev.comparisons], ["v1", "v2"])

            if method == "bayesian":
                self.assertIsNotNone(atc.bayesian_arms)
                self.assertIsNotNone(rev.bayesian_arms)
                assert atc.bayesian_arms is not None
                self.assertEqual(len(atc.bayesian_arms), 3)
            else:
                self.assertIsNone(atc.bayesian_arms)
                self.assertIsNone(rev.bayesian_arms)

            # Secondary metric drop on v2 does NOT block shipping v2 (primary winner).
            assert result.recommendation is not None
            self.assertEqual(result.recommendation.action, "ship_v2", method)


class GuardrailAndSecondaryValidationTests(unittest.TestCase):
    def _base(self):
        return {
            "method": "fixed",
            "variants": [
                {"name": "control", "visitors": 1000, "conversions": 100, "is_control": True},
                {"name": "v1", "visitors": 1000, "conversions": 120, "is_control": False},
            ],
        }

    def test_missing_and_unknown_variant_names_rejected(self):
        payload = self._base()
        payload["guardrails"] = [
            {
                "name": "bounce",
                "metric": "conversion_rate",
                "variants": [{"name": "control", "conversions": 300}],
            }
        ]
        with self.assertRaisesRegex(ValueError, "missing variant"):
            analyze(parse_payload(payload))

        payload["guardrails"] = [
            {
                "name": "bounce",
                "metric": "conversion_rate",
                "variants": [
                    {"name": "control", "conversions": 300},
                    {"name": "v1", "conversions": 310},
                    {"name": "ghost", "conversions": 300},
                ],
            }
        ]
        with self.assertRaisesRegex(ValueError, "unknown variant"):
            analyze(parse_payload(payload))

    def test_contradicting_is_control_rejected(self):
        payload = self._base()
        payload["secondary_metrics"] = [
            {
                "name": "clicks",
                "metric": "conversion_rate",
                "variants": [
                    {"name": "control", "conversions": 200, "is_control": False},
                    {"name": "v1", "conversions": 210},
                ],
            }
        ]
        with self.assertRaisesRegex(ValueError, "contradicts primary variant"):
            parse_payload(payload)

    def test_non_finite_and_negative_max_relative_change_rejected(self):
        for bad in (-0.01, math.nan, math.inf, True):
            payload = self._base()
            payload["guardrails"] = [
                {
                    "name": "latency",
                    "control": 100.0,
                    "treatment": 105.0,
                    "max_relative_change": bad,
                }
            ]
            with self.assertRaisesRegex(ValueError, "max_relative_change"):
                analyze(parse_payload(payload))

    def test_secondary_metric_rejects_scalar_cuped_fields_json(self):
        # Exact issue #518 repro: secondary metric with scalar CUPED moments.
        payload = self._base()
        payload["secondary_metrics"] = [
            {
                "name": "revenue",
                "metric": "arpu",
                "variants": [
                    {
                        "name": "control",
                        "revenue_sum": 5000.0,
                        "revenue_sum_squares": 60000.0,
                        "covariate_sum": 4000.0,
                        "covariate_sum_squares": 40000.0,
                        "outcome_covariate_sum": 35000.0,
                    },
                    {
                        "name": "v1",
                        "revenue_sum": 5300.0,
                        "revenue_sum_squares": 64000.0,
                        "covariate_sum": 4000.0,
                        "covariate_sum_squares": 40000.0,
                        "outcome_covariate_sum": 36000.0,
                    },
                ],
            }
        ]
        with self.assertRaises(ValueError) as ctx:
            parse_payload(payload)
        msg = str(ctx.exception)
        self.assertIn("Secondary metric 'revenue'", msg)
        self.assertIn("'control'", msg)
        self.assertIn("covariate_sum", msg)

    def test_guardrail_rejects_scalar_cuped_fields_json(self):
        payload = self._base()
        payload["guardrails"] = [
            {
                "name": "revenue_guard",
                "metric": "arpu",
                "direction": "increase",
                "max_relative_change": 0.05,
                "variants": [
                    {
                        "name": "control",
                        "revenue_sum": 5000.0,
                        "revenue_sum_squares": 60000.0,
                    },
                    {
                        "name": "v1",
                        "revenue_sum": 5100.0,
                        "revenue_sum_squares": 61000.0,
                        "covariate_sum": 4000.0,
                        "covariate_sum_squares": 40000.0,
                        "outcome_covariate_sum": 35000.0,
                    },
                ],
            }
        ]
        with self.assertRaises(ValueError) as ctx:
            parse_payload(payload)
        msg = str(ctx.exception)
        self.assertIn("Guardrail 'revenue_guard'", msg)
        self.assertIn("'v1'", msg)
        self.assertIn("covariate_sum", msg)

    def test_submetrics_reject_multivariate_and_null_cuped_fields_json(self):
        multi_fields = {
            "covariate_sums": [4000.0, 2000.0],
            "covariate_gram": [[40000.0, 9000.0], [9000.0, 10000.0]],
            "outcome_covariate_sums": [35000.0, 12000.0],
        }
        for section, extra_entry, expected_label in (
            (
                "secondary_metrics",
                {"name": "rev_sec", "metric": "arpu"},
                "Secondary metric 'rev_sec'",
            ),
            (
                "guardrails",
                {
                    "name": "rev_gr",
                    "metric": "arpu",
                    "direction": "increase",
                    "max_relative_change": 0.05,
                },
                "Guardrail 'rev_gr'",
            ),
        ):
            for cuped_patch, expected_field in (
                (multi_fields, "covariate_sums"),
                ({"covariate_sum": None}, "covariate_sum"),
                ({"covariate_gram": None}, "covariate_gram"),
            ):
                payload = self._base()
                payload[section] = [
                    {
                        **extra_entry,
                        "variants": [
                            {
                                "name": "control",
                                "revenue_sum": 5000.0,
                                "revenue_sum_squares": 60000.0,
                                **cuped_patch,
                            },
                            {
                                "name": "v1",
                                "revenue_sum": 5300.0,
                                "revenue_sum_squares": 64000.0,
                            },
                        ],
                    }
                ]
                with self.assertRaises(ValueError) as ctx:
                    parse_payload(payload)
                msg = str(ctx.exception)
                self.assertIn(expected_label, msg)
                self.assertIn("'control'", msg)
                self.assertIn(expected_field, msg)

    def test_python_api_rejects_submetric_cuped_fields(self):
        primary = [
            VariantInput(name="control", visitors=1000, conversions=100, is_control=True),
            VariantInput(name="v1", visitors=1000, conversions=120, is_control=False),
        ]
        # Secondary metric with scalar CUPED field
        sec_inp = AnalysisInput(
            experiment_name="py_sec_cuped",
            method="fixed",
            variants=primary,
            secondary_metrics=[
                SecondaryMetricInput(
                    name="revenue",
                    metric="arpu",
                    variants=[
                        VariantInput(
                            name="control",
                            visitors=1000,
                            revenue_sum=5000.0,
                            revenue_sum_squares=60000.0,
                            covariate_sum=4000.0,
                            is_control=True,
                        ),
                        VariantInput(
                            name="v1",
                            visitors=1000,
                            revenue_sum=5300.0,
                            revenue_sum_squares=64000.0,
                            is_control=False,
                        ),
                    ],
                )
            ],
        )
        with self.assertRaises(ValueError) as ctx:
            analyze(sec_inp)
        msg = str(ctx.exception)
        self.assertIn("Secondary metric 'revenue'", msg)
        self.assertIn("'control'", msg)
        self.assertIn("covariate_sum", msg)

        # Statistical guardrail with multivariate CUPED field
        gr_inp = AnalysisInput(
            experiment_name="py_gr_cuped",
            method="fixed",
            variants=primary,
            guardrails=[
                GuardrailInput(
                    name="rev_guard",
                    metric="arpu",
                    direction="increase",
                    max_relative_change=0.05,
                    variants=[
                        VariantInput(
                            name="control",
                            visitors=1000,
                            revenue_sum=5000.0,
                            revenue_sum_squares=60000.0,
                            is_control=True,
                        ),
                        VariantInput(
                            name="v1",
                            visitors=1000,
                            revenue_sum=5300.0,
                            revenue_sum_squares=64000.0,
                            covariate_sums=[4000.0, 2000.0],
                            covariate_gram=[[40000.0, 9000.0], [9000.0, 10000.0]],
                            outcome_covariate_sums=[35000.0, 12000.0],
                            is_control=False,
                        ),
                    ],
                )
            ],
        )
        with self.assertRaises(ValueError) as ctx:
            analyze(gr_inp)
        msg = str(ctx.exception)
        self.assertIn("Guardrail 'rev_guard'", msg)
        self.assertIn("'v1'", msg)
        self.assertIn("covariate_sums", msg)


if __name__ == "__main__":
    unittest.main()

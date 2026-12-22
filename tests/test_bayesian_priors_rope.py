"""Tests for configurable Bayesian priors and ROPE (issue #54)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from conftest import arpu_variant, conversion_variants, invoke_ok, run_cli
from scipy import stats

from abwise.engine import (
    _parse_payload,
    analyze,
    compute_input_hash,
    sample_mean_posterior_from_moments,
    validate_input,
)
from abwise.models import (
    AnalysisInput,
    BayesianPriors,
    BetaPrior,
    DecisionPolicy,
    DecisionThresholds,
    GuardrailInput,
    NigPrior,
    SecondaryMetricInput,
    VariantInput,
)


def _conv_variants() -> list[VariantInput]:
    return [VariantInput(**v) for v in conversion_variants((500, 25), (500, 35))]


def _arpu_variants() -> list[VariantInput]:
    return [
        VariantInput(**arpu_variant("control", 200, 10.0, 5.0, is_control=True)),
        VariantInput(**arpu_variant("treatment", 200, 11.0, 5.0, is_control=False)),
    ]


def _cuped_conv_variants() -> list[VariantInput]:
    return [
        VariantInput(
            name="control",
            visitors=400,
            conversions=40,
            covariate_sum=40.0,
            covariate_sum_squares=40.0,
            outcome_covariate_sum=24.0,
            is_control=True,
        ),
        VariantInput(
            name="treatment",
            visitors=400,
            conversions=56,
            covariate_sum=40.0,
            covariate_sum_squares=40.0,
            outcome_covariate_sum=28.0,
            is_control=False,
        ),
    ]


def _ratio_variants() -> list[VariantInput]:
    return [
        VariantInput(
            name="control",
            visitors=500,
            numerator_sum=1000.0,
            numerator_sum_squares=3500.0,
            denominator_sum=500.0,
            denominator_sum_squares=800.0,
            numerator_denominator_sum=1300.0,
            is_control=True,
        ),
        VariantInput(
            name="treatment",
            visitors=500,
            numerator_sum=1120.0,
            numerator_sum_squares=4100.0,
            denominator_sum=500.0,
            denominator_sum_squares=800.0,
            numerator_denominator_sum=1420.0,
            is_control=False,
        ),
    ]


class TestDefaultEquivalenceAndMath:
    def test_explicit_default_beta_matches_omitted_bit_for_bit(self) -> None:
        base = AnalysisInput(
            experiment_name="beta_default",
            method="bayesian",
            primary_metric="conversion_rate",
            variants=_conv_variants(),
            samples=10000,
            random_seed=42,
        )
        explicit = AnalysisInput(
            experiment_name="beta_default",
            method="bayesian",
            primary_metric="conversion_rate",
            variants=_conv_variants(),
            priors=BayesianPriors(beta=BetaPrior(alpha_prior=1.0, beta_prior=1.0)),
            samples=10000,
            random_seed=42,
        )
        r_base = analyze(base)
        r_exp = analyze(explicit)

        c_base = r_base.comparisons[0]
        c_exp = r_exp.comparisons[0]
        assert c_base.probability_beats_control == c_exp.probability_beats_control
        assert c_base.expected_loss == c_exp.expected_loss
        assert c_base.ci_low == c_exp.ci_low
        assert c_base.ci_high == c_exp.ci_high
        assert r_base.analysis_settings.rope is None
        assert c_base.probability_in_rope is None
        assert c_base.probability_above_rope is None
        assert c_base.probability_below_rope is None
        assert r_exp.analysis_settings.priors == {
            "family": "beta_binomial",
            "alpha_prior": 1.0,
            "beta_prior": 1.0,
        }

    def test_beta_custom_prior_matches_analytical_posterior_and_shrinks_small_n(self) -> None:
        # Strong prior Beta(50, 950) (mean 0.05) on small sample: control 1/10, treatment 3/10
        alpha_p, beta_p = 50.0, 950.0
        n_c, k_c = 10, 1
        n_t, k_t = 10, 3
        variants = [
            VariantInput(name="control", visitors=n_c, conversions=k_c, is_control=True),
            VariantInput(name="treatment", visitors=n_t, conversions=k_t, is_control=False),
        ]
        res_uninf = analyze(
            AnalysisInput(
                experiment_name="beta_shrink",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=variants,
                samples=30000,
                random_seed=7,
            )
        )
        res_inf = analyze(
            AnalysisInput(
                experiment_name="beta_shrink",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=variants,
                priors=BayesianPriors(beta=BetaPrior(alpha_prior=alpha_p, beta_prior=beta_p)),
                samples=30000,
                random_seed=7,
            )
        )

        # Observed point estimates remain unchanged
        c_uninf = res_uninf.comparisons[0]
        c_inf = res_inf.comparisons[0]
        assert c_inf.control_rate == pytest.approx(0.1, abs=1e-12)
        assert c_inf.treatment_rate == pytest.approx(0.3, abs=1e-12)
        assert c_inf.absolute_lift == pytest.approx(0.2, abs=1e-12)

        # Informative prior shrinks credible interval width dramatically
        assert c_uninf.ci_low is not None and c_uninf.ci_high is not None
        assert c_inf.ci_low is not None and c_inf.ci_high is not None
        assert c_inf.probability_beats_control is not None
        width_uninf = c_uninf.ci_high - c_uninf.ci_low
        width_inf = c_inf.ci_high - c_inf.ci_low
        assert width_inf < width_uninf * 0.2

        # Analytical posterior difference distribution via independent scipy draws
        rng = np.random.default_rng(999)
        ref_c = stats.beta.rvs(alpha_p + k_c, beta_p + (n_c - k_c), size=200000, random_state=rng)
        ref_t = stats.beta.rvs(alpha_p + k_t, beta_p + (n_t - k_t), size=200000, random_state=rng)
        ref_diff = ref_t - ref_c
        ref_q025, ref_q975 = np.quantile(ref_diff, [0.025, 0.975])
        ref_pbeat = float(np.mean(ref_diff > 0))
        assert c_inf.ci_low == pytest.approx(float(ref_q025), abs=0.002)
        assert c_inf.ci_high == pytest.approx(float(ref_q975), abs=0.002)
        assert c_inf.probability_beats_control == pytest.approx(ref_pbeat, abs=0.015)

        assert res_inf.analysis_settings.priors == {
            "family": "beta_binomial",
            "alpha_prior": alpha_p,
            "beta_prior": beta_p,
        }

    def test_nig_custom_prior_matches_analytical_student_t_marginal(self) -> None:
        mu0, kappa0, alpha0, beta0 = 15.0, 20.0, 5.0, 200.0
        for n, mean, ss in ((25, 10.0, 625.0), (1, 10.0, 0.0)):
            kappa_n = kappa0 + n
            mu_n = (kappa0 * mu0 + n * mean) / kappa_n
            alpha_n = alpha0 + 0.5 * n
            beta_n = beta0 + 0.5 * ss + (kappa0 * n / (2.0 * kappa_n)) * ((mean - mu0) ** 2)
            df = 2.0 * alpha_n
            scale = math.sqrt(beta_n / (alpha_n * kappa_n))

            rng = np.random.default_rng(17)
            draws = sample_mean_posterior_from_moments(
                n=n,
                mean=mean,
                ss=ss,
                num_samples=40000,
                rng=rng,
                mu0=mu0,
                kappa0=kappa0,
                alpha0=alpha0,
                beta0=beta0,
            )
            expected_q025, expected_q50, expected_q975 = stats.t.ppf(
                [0.025, 0.5, 0.975], df=df, loc=mu_n, scale=scale
            )
            q025, q50, q975 = np.quantile(draws, [0.025, 0.5, 0.975])
            assert float(np.mean(draws)) == pytest.approx(mu_n, abs=0.05 * scale)
            assert float(q50) == pytest.approx(float(expected_q50), abs=0.05 * scale)
            assert float(q025) == pytest.approx(float(expected_q025), abs=0.08 * scale)
            assert float(q975) == pytest.approx(float(expected_q975), abs=0.08 * scale)

    def test_large_n_convergence_diminishes_prior_effect(self) -> None:
        variants = [
            VariantInput(name="control", visitors=200000, conversions=10000, is_control=True),
            VariantInput(name="treatment", visitors=200000, conversions=10600, is_control=False),
        ]
        r_def = analyze(
            AnalysisInput(
                experiment_name="large_n",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=variants,
                samples=20000,
                random_seed=7,
            )
        )
        r_custom = analyze(
            AnalysisInput(
                experiment_name="large_n",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=variants,
                priors=BayesianPriors(beta=BetaPrior(alpha_prior=10.0, beta_prior=90.0)),
                samples=20000,
                random_seed=7,
            )
        )
        c_def = r_def.comparisons[0]
        c_custom = r_custom.comparisons[0]
        assert c_def.probability_beats_control is not None
        assert c_custom.probability_beats_control is not None
        assert c_def.ci_low is not None and c_custom.ci_low is not None
        assert c_def.probability_beats_control == pytest.approx(
            c_custom.probability_beats_control, abs=0.005
        )
        assert c_def.ci_low == pytest.approx(c_custom.ci_low, abs=0.0005)


class TestRopeBehavior:
    def test_rope_partition_across_all_bayesian_metrics(self) -> None:
        cases = [
            ("arpu", _arpu_variants(), (-0.5, 0.5)),
            ("ratio", _ratio_variants(), (-0.1, 0.1)),
        ]
        for metric, variants, rope in cases:
            res = analyze(
                AnalysisInput(
                    experiment_name=f"rope_{metric}",
                    method="bayesian",
                    primary_metric=metric,
                    variants=variants,
                    rope=rope,
                    samples=10000,
                    random_seed=7,
                )
            )
            assert res.analysis_settings.rope == [rope[0], rope[1]]
            comp = res.comparisons[0]
            assert comp.probability_below_rope is not None
            assert comp.probability_in_rope is not None
            assert comp.probability_above_rope is not None
            for p in (
                comp.probability_below_rope,
                comp.probability_in_rope,
                comp.probability_above_rope,
            ):
                assert 0.0 <= p <= 1.0
            assert (
                comp.probability_below_rope + comp.probability_in_rope + comp.probability_above_rope
            ) == pytest.approx(1.0, abs=1e-12)

    def test_rope_directional_and_zero_variance_boundaries(self) -> None:
        # Strong positive lift -> above ROPE near 1.0
        pos = analyze(
            AnalysisInput(
                experiment_name="rope_pos",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=[
                    VariantInput(name="control", visitors=10000, conversions=500, is_control=True),
                    VariantInput(name="t", visitors=10000, conversions=900, is_control=False),
                ],
                rope=(-0.01, 0.01),
                samples=10000,
                random_seed=7,
            )
        ).comparisons[0]
        assert pos.probability_above_rope is not None and pos.probability_in_rope is not None
        assert pos.probability_above_rope > 0.99
        assert pos.probability_in_rope < 0.01

        # Strong negative lift -> below ROPE near 1.0
        neg = analyze(
            AnalysisInput(
                experiment_name="rope_neg",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=[
                    VariantInput(name="control", visitors=10000, conversions=900, is_control=True),
                    VariantInput(name="t", visitors=10000, conversions=500, is_control=False),
                ],
                rope=(-0.01, 0.01),
                samples=10000,
                random_seed=7,
            )
        ).comparisons[0]
        assert neg.probability_below_rope is not None
        assert neg.probability_below_rope > 0.99

        # Zero-variance zero-mean equal ARPU arms: diff == 0.0 for all draws; inclusive endpoints
        zero_var = [
            VariantInput(
                name="control",
                visitors=50,
                revenue_sum=0.0,
                revenue_sum_squares=0.0,
                is_control=True,
            ),
            VariantInput(
                name="t",
                visitors=50,
                revenue_sum=0.0,
                revenue_sum_squares=0.0,
                is_control=False,
            ),
        ]
        for rope, expected in (
            ((-0.1, 0.1), (0.0, 1.0, 0.0)),
            ((0.0, 0.1), (0.0, 1.0, 0.0)),
        ):
            comp = analyze(
                AnalysisInput(
                    experiment_name="rope_zero",
                    method="bayesian",
                    primary_metric="arpu",
                    variants=zero_var,
                    rope=rope,
                    samples=2000,
                    random_seed=7,
                )
            ).comparisons[0]
            assert (
                comp.probability_below_rope,
                comp.probability_in_rope,
                comp.probability_above_rope,
            ) == expected

        # Zero-variance negative lift (diff == -1.0): below ROPE and inclusive lower endpoint
        zero_var_neg = [
            VariantInput(
                name="control",
                visitors=50,
                revenue_sum=50.0,
                revenue_sum_squares=50.0,
                is_control=True,
            ),
            VariantInput(
                name="t",
                visitors=50,
                revenue_sum=0.0,
                revenue_sum_squares=0.0,
                is_control=False,
            ),
        ]
        for rope, expected in (
            ((-0.5, 0.5), (1.0, 0.0, 0.0)),
            ((-1.0, 0.5), (0.0, 1.0, 0.0)),
        ):
            comp = analyze(
                AnalysisInput(
                    experiment_name="rope_zero_neg",
                    method="bayesian",
                    primary_metric="arpu",
                    variants=zero_var_neg,
                    rope=rope,
                    samples=2000,
                    random_seed=7,
                )
            ).comparisons[0]
            assert (
                comp.probability_below_rope,
                comp.probability_in_rope,
                comp.probability_above_rope,
            ) == expected

    def test_submetric_isolation_priors_and_rope_do_not_leak(self) -> None:
        secondary = [
            SecondaryMetricInput(
                name="sec_conv",
                metric="conversion_rate",
                variants=[
                    VariantInput(name="control", visitors=500, conversions=50, is_control=True),
                    VariantInput(name="treatment", visitors=500, conversions=65, is_control=False),
                ],
            )
        ]
        guardrails = [
            GuardrailInput(
                name="err_rate",
                direction="decrease",
                max_relative_change=0.1,
                metric="conversion_rate",
                variants=[
                    VariantInput(name="control", visitors=500, conversions=10, is_control=True),
                    VariantInput(name="treatment", visitors=500, conversions=11, is_control=False),
                ],
            )
        ]
        base = analyze(
            AnalysisInput(
                experiment_name="iso",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=_conv_variants(),
                secondary_metrics=secondary,
                guardrails=guardrails,
                samples=10000,
                random_seed=7,
            )
        )
        with_pr = analyze(
            AnalysisInput(
                experiment_name="iso",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=_conv_variants(),
                secondary_metrics=secondary,
                guardrails=guardrails,
                priors=BayesianPriors(beta=BetaPrior(alpha_prior=50.0, beta_prior=950.0)),
                rope=(-0.01, 0.01),
                samples=10000,
                random_seed=7,
            )
        )

        # Primary has ROPE; secondary & guardrail do not and stay identical to baseline
        assert with_pr.comparisons[0].probability_in_rope is not None

        sec_base = base.secondary_metrics[0].comparisons[0]
        sec_pr = with_pr.secondary_metrics[0].comparisons[0]
        assert sec_pr.probability_in_rope is None
        assert sec_pr.probability_above_rope is None
        assert sec_pr.probability_below_rope is None
        assert sec_base.probability_beats_control == sec_pr.probability_beats_control
        assert sec_base.ci_low == sec_pr.ci_low

        g_base = base.guardrails[0].comparison
        g_pr = with_pr.guardrails[0].comparison
        assert g_base is not None and g_pr is not None
        assert g_pr.probability_in_rope is None
        assert g_base.probability_beats_control == g_pr.probability_beats_control
        assert g_base.ci_low == g_pr.ci_low


class TestValidationAndHash:
    def test_validate_input_rejects_method_and_family_mismatches(self) -> None:
        # Non-Bayesian rejects priors
        with pytest.raises(ValueError, match="only apply when method is 'bayesian'"):
            validate_input(
                AnalysisInput(
                    experiment_name="m",
                    method="fixed",
                    primary_metric="conversion_rate",
                    variants=_conv_variants(),
                    priors=BayesianPriors(beta=BetaPrior(2.0, 18.0)),
                )
            )

        # Empty BayesianPriors
        with pytest.raises(ValueError, match="beta.*nig"):
            validate_input(
                AnalysisInput(
                    experiment_name="e",
                    method="bayesian",
                    primary_metric="conversion_rate",
                    variants=_conv_variants(),
                    priors=BayesianPriors(),
                )
            )

        # Family mismatches
        with pytest.raises(ValueError, match="Beta"):
            validate_input(
                AnalysisInput(
                    experiment_name="f1",
                    method="bayesian",
                    primary_metric="conversion_rate",
                    variants=_conv_variants(),
                    priors=BayesianPriors(nig=NigPrior(0.0, 1.0, 2.0, 1.0)),
                )
            )
        with pytest.raises(ValueError, match="Normal-Inverse-Gamma"):
            validate_input(
                AnalysisInput(
                    experiment_name="f2",
                    method="bayesian",
                    primary_metric="arpu",
                    variants=_arpu_variants(),
                    priors=BayesianPriors(beta=BetaPrior(2.0, 18.0)),
                )
            )
        with pytest.raises(ValueError, match="CUPED"):
            validate_input(
                AnalysisInput(
                    experiment_name="f3",
                    method="bayesian",
                    primary_metric="conversion_rate",
                    variants=_cuped_conv_variants(),
                    priors=BayesianPriors(beta=BetaPrior(2.0, 18.0)),
                )
            )
        with pytest.raises(ValueError, match="Delta-method"):
            validate_input(
                AnalysisInput(
                    experiment_name="f4",
                    method="bayesian",
                    primary_metric="ratio",
                    variants=_ratio_variants(),
                    priors=BayesianPriors(nig=NigPrior(0.0, 1.0, 2.0, 1.0)),
                )
            )

    def test_validate_and_parse_numeric_constraints(self) -> None:
        with pytest.raises(ValueError):
            validate_input(
                AnalysisInput(
                    experiment_name="b",
                    method="bayesian",
                    primary_metric="conversion_rate",
                    variants=_conv_variants(),
                    priors=BayesianPriors(beta=BetaPrior(0.0, 1.0)),
                )
            )

        with pytest.raises(ValueError):
            validate_input(
                AnalysisInput(
                    experiment_name="n",
                    method="bayesian",
                    primary_metric="arpu",
                    variants=_arpu_variants(),
                    priors=BayesianPriors(nig=NigPrior(0.0, 0.0, 1.0, 1.0)),
                )
            )

        for bad_rope in ((0.02, 0.01), (-0.05, -0.01)):
            with pytest.raises(ValueError):
                validate_input(
                    AnalysisInput(
                        experiment_name="r",
                        method="bayesian",
                        primary_metric="conversion_rate",
                        variants=_conv_variants(),
                        rope=bad_rope,
                    )
                )

        base_payload = {
            "experiment_name": "p",
            "method": "bayesian",
            "primary_metric": "conversion_rate",
            "variants": conversion_variants((100, 10), (100, 12)),
            "priors": {},
        }
        with pytest.raises(ValueError):
            _parse_payload(base_payload)

    def test_input_hash_changes_with_priors_and_rope(self) -> None:
        base = AnalysisInput(
            experiment_name="hash_test",
            method="bayesian",
            primary_metric="conversion_rate",
            variants=_conv_variants(),
            samples=10000,
            random_seed=7,
        )
        with_prior = AnalysisInput(
            experiment_name="hash_test",
            method="bayesian",
            primary_metric="conversion_rate",
            variants=_conv_variants(),
            priors=BayesianPriors(beta=BetaPrior(2.0, 18.0)),
            samples=10000,
            random_seed=7,
        )
        with_rope = AnalysisInput(
            experiment_name="hash_test",
            method="bayesian",
            primary_metric="conversion_rate",
            variants=_conv_variants(),
            rope=(-0.01, 0.01),
            samples=10000,
            random_seed=7,
        )
        hashes = {
            compute_input_hash(base),
            compute_input_hash(with_prior),
            compute_input_hash(with_rope),
        }
        assert len(hashes) == 3

    def test_input_hash_canonicalizes_prior_and_rope_numeric_types(self) -> None:
        beta_int = AnalysisInput(
            experiment_name="hash_canon",
            method="bayesian",
            primary_metric="conversion_rate",
            variants=_conv_variants(),
            priors=BayesianPriors(beta=BetaPrior(2, 18)),
            rope=(-1, 1),
            samples=10000,
            random_seed=7,
        )
        beta_float = AnalysisInput(
            experiment_name="hash_canon",
            method="bayesian",
            primary_metric="conversion_rate",
            variants=_conv_variants(),
            priors=BayesianPriors(beta=BetaPrior(2.0, 18.0)),
            rope=cast(Any, [-1.0, 1.0]),
            samples=10000,
            random_seed=7,
        )
        assert compute_input_hash(beta_int) == compute_input_hash(beta_float)

        nig_int = AnalysisInput(
            experiment_name="hash_canon_nig",
            method="bayesian",
            primary_metric="arpu",
            variants=_arpu_variants(),
            priors=BayesianPriors(nig=NigPrior(10, 1, 2, 50)),
            rope=(-1, 2),
            samples=10000,
            random_seed=7,
        )
        nig_float = AnalysisInput(
            experiment_name="hash_canon_nig",
            method="bayesian",
            primary_metric="arpu",
            variants=_arpu_variants(),
            priors=BayesianPriors(nig=NigPrior(10.0, 1.0, 2.0, 50.0)),
            rope=cast(Any, [-1.0, 2.0]),
            samples=10000,
            random_seed=7,
        )
        assert compute_input_hash(nig_int) == compute_input_hash(nig_float)


class TestInformativePriorRecommendation:
    def test_informative_prior_ship_when_posterior_wins_despite_negative_observed_lift(
        self,
    ) -> None:
        # Prior Beta(10, 990) (mean 0.01) shrinks small control arm (30/200 -> 0.15 observed)
        # strongly downward while large treatment arm (2800/20000 -> 0.14 observed) stays near 0.14.
        # Observed absolute_lift = -0.01 < 0, yet posterior P(win) ~ 1.0 and expected_loss ~ 0.0.
        res = analyze(
            AnalysisInput(
                experiment_name="prior_ship",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=[
                    VariantInput(name="control", visitors=200, conversions=30, is_control=True),
                    VariantInput(
                        name="treatment", visitors=20000, conversions=2800, is_control=False
                    ),
                ],
                expected_split=[200, 20000],
                priors=BayesianPriors(beta=BetaPrior(10.0, 990.0)),
                decision_policy=DecisionPolicy(
                    enabled=True,
                    thresholds=DecisionThresholds(
                        bayes_prob_beats_control=0.95, max_expected_loss=0.001
                    ),
                ),
                samples=20000,
                random_seed=7,
            )
        )
        comp = res.comparisons[0]
        assert comp.probability_beats_control is not None and comp.expected_loss is not None
        assert res.recommendation is not None
        assert comp.absolute_lift < 0.0
        assert comp.probability_beats_control > 0.999
        assert comp.expected_loss < 0.001
        assert res.recommendation.action == "ship_treatment"

    def test_identical_zero_variance_arpu_arms_continue_not_do_not_ship(self) -> None:
        for mean_val in (7.0, 0.0):
            n = 50
            rev_sum = n * mean_val
            rev_sq = n * (mean_val**2)
            # Row-level input centres the values exactly (revenue_centred_ss); sums alone
            # at 7.0 are rejected because rounding could hide a spread (#240).
            res = analyze(
                AnalysisInput(
                    experiment_name="zero_var_equal",
                    method="bayesian",
                    primary_metric="arpu",
                    variants=[
                        VariantInput(
                            name="control",
                            visitors=n,
                            revenue_sum=rev_sum,
                            revenue_sum_squares=rev_sq,
                            revenue_centred_ss=0.0,
                            is_control=True,
                        ),
                        VariantInput(
                            name="treatment",
                            visitors=n,
                            revenue_sum=rev_sum,
                            revenue_sum_squares=rev_sq,
                            revenue_centred_ss=0.0,
                            is_control=False,
                        ),
                    ],
                    decision_policy=DecisionPolicy(
                        enabled=True,
                        thresholds=DecisionThresholds(
                            bayes_prob_beats_control=0.95, max_expected_loss=0.01
                        ),
                    ),
                    samples=5000,
                    random_seed=7,
                )
            )
            assert res.recommendation is not None
            assert res.recommendation.action == "continue_collecting_data"


class TestCliConfigAndReporting:
    def test_cli_flags_and_errors(self) -> None:
        conv_csv = (
            "variant,visitors,conversions,is_control\ncontrol,500,25,true\ntreatment,500,35,false\n"
        )
        # Symmetric half-width --rope 0.005 and --prior-beta
        out = invoke_ok(
            "analyze",
            "-",
            "--no-config",
            "--method",
            "bayesian",
            "--samples",
            "5000",
            "--prior-beta",
            "2,18",
            "--rope",
            "0.005",
            stdin=conv_csv,
        )
        assert out["analysis_settings"]["priors"] == {
            "family": "beta_binomial",
            "alpha_prior": 2.0,
            "beta_prior": 18.0,
        }
        assert out["analysis_settings"]["rope"] == [-0.005, 0.005]
        comp = out["comparisons"][0]
        assert (
            comp["probability_below_rope"]
            + comp["probability_in_rope"]
            + comp["probability_above_rope"]
        ) == pytest.approx(1.0, abs=1e-12)

        # Flag conflict (exit 2)
        r_conflict = run_cli(
            "analyze",
            "-",
            "--no-config",
            "--method",
            "bayesian",
            "--prior-beta",
            "2,18",
            "--prior-nig",
            "0,1,2,10",
            stdin=conv_csv,
        )
        assert r_conflict.exit_code == 2, r_conflict.output

        # Out-of-range parsed value (exit 1)
        r_bad = run_cli(
            "analyze",
            "-",
            "--no-config",
            "--method",
            "bayesian",
            "--prior-beta",
            "0,18",
            stdin=conv_csv,
        )
        assert r_bad.exit_code == 1, r_bad.output

    def test_config_dual_priors_filtering_and_precedence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        toml_body = (
            "[tool.abwise]\n"
            'method = "bayesian"\n'
            "samples = 3000\n\n"
            "[tool.abwise.priors.beta]\n"
            "alpha_prior = 2.0\n"
            "beta_prior = 18.0\n\n"
            "[tool.abwise.priors.nig]\n"
            "mu0 = 10.0\n"
            "kappa0 = 1.0\n"
            "alpha0 = 2.0\n"
            "beta0 = 50.0\n\n"
            "[tool.abwise.rope]\n"
            "conversion_rate = [-0.01, 0.01]\n"
            "arpu = [-0.5, 0.5]\n"
        )
        (tmp_path / "pyproject.toml").write_text(toml_body, encoding="utf-8")

        conv_csv = tmp_path / "conv.csv"
        conv_csv.write_text(
            "variant,visitors,conversions,is_control\ncontrol,500,25,true\nt,500,35,false\n",
            encoding="utf-8",
        )
        arpu_csv = tmp_path / "arpu.csv"
        arpu_csv.write_text(
            "variant,visitors,revenue_sum,revenue_sum_squares,is_control\n"
            "control,200,2000,25000,true\n"
            "t,200,2200,29200,false\n",
            encoding="utf-8",
        )
        cuped_conv_csv = tmp_path / "cuped_conv_rows.csv"
        conv_rows = ["variant,converted,pre_cov"]
        for i in range(40):
            conv_rows.append(f"control,{1 if i % 4 == 0 else 0},{i % 5}")
            conv_rows.append(f"t,{1 if i % 3 == 0 else 0},{i % 5}")
        cuped_conv_csv.write_text("\n".join(conv_rows) + "\n", encoding="utf-8")

        cuped_arpu_csv = tmp_path / "cuped_arpu_rows.csv"
        arpu_rows = ["variant,revenue,pre_cov"]
        for i in range(40):
            arpu_rows.append(f"control,{10.0 + (i % 5) * 2.0},{i % 5}")
            arpu_rows.append(f"t,{11.0 + (i % 5) * 2.0},{i % 5}")
        cuped_arpu_csv.write_text("\n".join(arpu_rows) + "\n", encoding="utf-8")

        monkeypatch.chdir(tmp_path)

        # 1. Conversion CSV picks config beta + conversion_rate ROPE
        d_conv = invoke_ok("analyze", str(conv_csv))
        assert d_conv["analysis_settings"]["priors"] == {
            "family": "beta_binomial",
            "alpha_prior": 2.0,
            "beta_prior": 18.0,
        }
        assert d_conv["analysis_settings"]["rope"] == [-0.01, 0.01]

        # 2. Raw ARPU CSV picks config nig + arpu ROPE
        d_arpu = invoke_ok("analyze", str(arpu_csv))
        assert d_arpu["analysis_settings"]["priors"]["family"] == "normal_inverse_gamma"
        assert d_arpu["analysis_settings"]["priors"]["mu0"] == 10.0
        assert d_arpu["analysis_settings"]["priors"]["beta0_scale"] == "fixed"
        assert d_arpu["analysis_settings"]["rope"] == [-0.5, 0.5]

        # 3. CUPED ARPU CSV picks config nig + arpu ROPE
        d_cuped_arpu = invoke_ok("analyze", str(cuped_arpu_csv), "--covariate-column", "pre_cov")
        assert d_cuped_arpu["analysis_settings"]["priors"]["family"] == "cuped_normal_inverse_gamma"
        assert d_cuped_arpu["analysis_settings"]["priors"]["beta0_scale"] == "fixed"
        assert d_cuped_arpu["analysis_settings"]["priors"]["mu0"] == 10.0
        assert d_cuped_arpu["analysis_settings"]["rope"] == [-0.5, 0.5]

        # 4. CUPED conversion_rate does NOT auto-apply currency-scale config priors.nig
        # (matches --no-config posterior identically), while still getting conversion_rate ROPE
        d_cuped_conv = invoke_ok("analyze", str(cuped_conv_csv), "--covariate-column", "pre_cov")
        d_cuped_noconfig = invoke_ok(
            "analyze",
            str(cuped_conv_csv),
            "--no-config",
            "--method",
            "bayesian",
            "--samples",
            "3000",
            "--covariate-column",
            "pre_cov",
        )
        assert (
            d_cuped_conv["analysis_settings"]["priors"]
            == d_cuped_noconfig["analysis_settings"]["priors"]
        )
        assert d_cuped_conv["analysis_settings"]["priors"]["beta0_scale"] == "reference"
        assert (
            d_cuped_conv["comparisons"][0]["probability_beats_control"]
            == d_cuped_noconfig["comparisons"][0]["probability_beats_control"]
        )
        assert d_cuped_conv["analysis_settings"]["rope"] == [-0.01, 0.01]

        # Explicit --prior-nig still works on CUPED conversion_rate
        d_cuped_cli_nig = invoke_ok(
            "analyze",
            str(cuped_conv_csv),
            "--covariate-column",
            "pre_cov",
            "--prior-nig",
            "0.1,5,3,0.2",
        )
        assert d_cuped_cli_nig["analysis_settings"]["priors"]["beta0_scale"] == "fixed"
        assert d_cuped_cli_nig["analysis_settings"]["priors"]["mu0"] == 0.1

        # 5. Ratio JSON drops both config priors AND unconfigured ratio ROPE
        ratio_json = {
            "experiment_name": "ratio_cfg",
            "primary_metric": "ratio",
            "variants": [
                {
                    "name": "control",
                    "visitors": 500,
                    "numerator_sum": 1000.0,
                    "numerator_sum_squares": 3500.0,
                    "denominator_sum": 500.0,
                    "denominator_sum_squares": 800.0,
                    "numerator_denominator_sum": 1300.0,
                    "is_control": True,
                },
                {
                    "name": "t",
                    "visitors": 500,
                    "numerator_sum": 1120.0,
                    "numerator_sum_squares": 4100.0,
                    "denominator_sum": 500,
                    "denominator_sum_squares": 800.0,
                    "numerator_denominator_sum": 1420.0,
                    "is_control": False,
                },
            ],
        }
        d_ratio = invoke_ok("analyze", "-", stdin=json.dumps(ratio_json))
        assert d_ratio["analysis_settings"]["priors"]["family"] == "delta_normal_asymptotic"
        assert d_ratio["analysis_settings"]["rope"] is None

        # 6. Precedence: JSON overrides config; CLI overrides both
        json_override = {
            "experiment_name": "prec",
            "method": "bayesian",
            "primary_metric": "conversion_rate",
            "variants": conversion_variants((500, 25), (500, 35), treatment_name="t"),
            "priors": {"beta": {"alpha_prior": 5.0, "beta_prior": 45.0}},
            "rope": [-0.02, 0.02],
        }
        d_json = invoke_ok("analyze", "-", stdin=json.dumps(json_override))
        assert d_json["analysis_settings"]["priors"]["alpha_prior"] == 5.0
        assert d_json["analysis_settings"]["rope"] == [-0.02, 0.02]

        d_cli = invoke_ok(
            "analyze",
            "-",
            "--prior-beta",
            "9,91",
            "--rope",
            "0.03",
            stdin=json.dumps(json_override),
        )
        assert d_cli["analysis_settings"]["priors"]["alpha_prior"] == 9.0
        assert d_cli["analysis_settings"]["rope"] == [-0.03, 0.03]

        # 7. Explicit mismatched JSON prior is STILL rejected even with valid config
        bad_json = {
            **json_override,
            "priors": {"nig": {"mu0": 0.0, "kappa0": 1.0, "alpha0": 2.0, "beta0": 1.0}},
        }
        r_bad = run_cli("analyze", "-", stdin=json.dumps(bad_json))
        assert r_bad.exit_code == 1, r_bad.output

    def test_config_flat_rope_scoping_and_malformed_rope_table(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        conv_csv = tmp_path / "conv.csv"
        conv_csv.write_text(
            "variant,visitors,conversions,is_control\ncontrol,500,25,true\nt,500,35,false\n",
            encoding="utf-8",
        )
        arpu_csv = tmp_path / "arpu.csv"
        arpu_csv.write_text(
            "variant,visitors,revenue_sum,revenue_sum_squares,is_control\n"
            "control,200,2000,25000,true\n"
            "t,200,2200,29200,false\n",
            encoding="utf-8",
        )
        pyproject = tmp_path / "pyproject.toml"
        monkeypatch.chdir(tmp_path)

        # Flat rope without config primary_metric applies to conversion_rate only
        pyproject.write_text(
            '[tool.abwise]\nmethod = "bayesian"\nsamples = 2000\nrope = [-0.005, 0.005]\n',
            encoding="utf-8",
        )
        assert invoke_ok("analyze", str(conv_csv))["analysis_settings"]["rope"] == [-0.005, 0.005]
        assert invoke_ok("analyze", str(arpu_csv))["analysis_settings"]["rope"] is None

        # Flat rope with primary_metric = "arpu" applies to ARPU, drops on conversion_rate
        pyproject.write_text(
            "[tool.abwise]\n"
            'method = "bayesian"\n'
            'primary_metric = "arpu"\n'
            "samples = 2000\n"
            "rope = [-0.5, 0.5]\n",
            encoding="utf-8",
        )
        assert invoke_ok("analyze", str(arpu_csv))["analysis_settings"]["rope"] == [-0.5, 0.5]
        assert (
            invoke_ok("analyze", str(conv_csv), "--primary-metric", "conversion_rate")[
                "analysis_settings"
            ]["rope"]
            is None
        )

        # Malformed [tool.abwise.rope] table fails cleanly
        pyproject.write_text(
            '[tool.abwise]\nmethod = "bayesian"\n[tool.abwise.rope]\nrevenue = [-1, 1]\n',
            encoding="utf-8",
        )
        r_bad_csv = run_cli("analyze", str(conv_csv))
        assert r_bad_csv.exit_code == 1, r_bad_csv.output

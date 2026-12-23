"""Non-inferiority margin on the primary metric of ``analyze`` (issues #372 and #494).

The test is one-sided at alpha_per_comparison / 2: a treatment is non-inferior when the lower
bound of its reported (1 - alpha_per_comparison) relative interval lies above -margin.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest
from click.testing import Result
from conftest import arpu_variant, invoke_fails, invoke_ok, run_cli
from statsmodels.stats.proportion import confint_proportions_2indep
from statsmodels.stats.proportion import test_proportions_2indep as score_test
from test_schema import validate_json_schema

from abwise.schemas import get_schema


def _analyze_csv(csv: str, *args: str) -> dict:
    return invoke_ok("analyze", "-", "--no-config", *args, stdin=csv)


def _analyze_json(body: dict, *args: str) -> dict:
    return invoke_ok("analyze", "-", "--no-config", *args, stdin=json.dumps(body))


def two_arms(c: tuple[int, int], t: tuple[int, int]) -> str:
    return f"variant,visitors,conversions\ncontrol,{c[0]},{c[1]}\ntreatment,{t[0]},{t[1]}\n"


# Treatment conversions against 1,000 of 20,000 in the control: with a 10% margin at alpha 0.05
# the boundary sits between 983 (passes) and 980 (fails).
@pytest.mark.parametrize(
    ("treatment", "alpha"),
    [(1000, 0.05), (983, 0.05), (980, 0.10), (930, 0.05)],
)
def test_fixed_conversion_matches_the_statsmodels_score_test_of_the_rate_ratio(
    treatment: int, alpha: float
) -> None:
    n, control, margin = 20_000, 1000, 0.10
    data = _analyze_csv(
        two_arms((n, control), (n, treatment)),
        "--method",
        "fixed",
        "--alpha",
        str(alpha),
        "--non-inferiority-margin",
        str(margin),
    )
    (comp,) = data["comparisons"]
    # The deciding bound is the Koopman score interval's lower bound for the rate ratio.
    low, _ = confint_proportions_2indep(
        treatment, n, control, n, method="score", compare="ratio", alpha=alpha, correction=False
    )
    ni = comp["non_inferiority"]
    assert ni["margin"] == margin
    assert ni["deciding_bound"] == comp["relative_ci_low"]
    assert ni["deciding_bound"] == pytest.approx(low - 1.0, rel=1e-7, abs=1e-9)
    # One-sided score test of H0: p_t / p_c <= 1 - margin at alpha / 2.
    p = score_test(
        treatment,
        n,
        control,
        n,
        value=1.0 - margin,
        method="score",
        compare="ratio",
        alternative="larger",
        correction=False,
    ).pvalue
    assert ni["non_inferior"] == (p < alpha / 2)
    assert ni["null_reason"] is None


@pytest.mark.parametrize("treatment_mean", [9.85, 9.6])
def test_fixed_arpu_matches_the_closed_form_one_sided_test_at_the_margin(
    treatment_mean: float,
) -> None:
    """Fieller's lower bound clears 1 - margin exactly when the one-sided test of
    H0: mu_t <= (1 - margin) mu_c rejects at alpha / 2 (z at these sample sizes)."""
    n, sd, margin, alpha = 20_000, 8.0, 0.03, 0.05
    body = {
        "method": "fixed",
        "primary_metric": "arpu",
        "alpha": alpha,
        "non_inferiority_margin": margin,
        "variants": [
            arpu_variant("control", n, 10.0, sd, is_control=True, conversions=n // 2),
            arpu_variant("treatment", n, treatment_mean, sd, conversions=n // 2),
        ],
    }
    (comp,) = _analyze_json(body)["comparisons"]
    k = 1.0 - margin
    z = (treatment_mean - k * 10.0) / math.sqrt(sd * sd / n + k * k * sd * sd / n)
    critical = NormalDist().inv_cdf(1 - alpha / 2)
    assert abs(z - critical) > 0.05, "too close to the boundary to tell t from z"
    ni = comp["non_inferiority"]
    assert ni["deciding_bound"] == comp["relative_ci_low"]
    assert ni["non_inferior"] == (z > critical)


def three_arms() -> str:
    return "variant,visitors,conversions\ncontrol,20000,1000\nsame,20000,1000\nworse,20000,930\n"


@pytest.mark.parametrize(("correction", "per_comparison"), [("bonferroni", 0.025), ("none", 0.05)])
def test_bonferroni_and_none_set_the_level_of_the_deciding_bound(
    correction: str, per_comparison: float
) -> None:
    data = _analyze_csv(
        three_arms(),
        "--method",
        "fixed",
        "--correction",
        correction,
        "--non-inferiority-margin",
        "0.08",
    )
    assert data["analysis_settings"]["non_inferiority"] == {
        "margin": 0.08,
        "scale": "relative",
        "one_sided_alpha": pytest.approx(per_comparison / 2),
    }
    for comp in data["comparisons"]:
        conversions = 1000 if comp["treatment"] == "same" else 930
        low, _ = confint_proportions_2indep(
            conversions,
            20_000,
            1000,
            20_000,
            method="score",
            compare="ratio",
            alpha=per_comparison,
            correction=False,
        )
        ni = comp["non_inferiority"]
        assert ni["deciding_bound"] == pytest.approx(low - 1.0, rel=1e-7)
        assert ni["non_inferior"] == (low - 1.0 > -0.08)


def test_cuped_decides_on_the_adjusted_relative_interval() -> None:
    rng = np.random.default_rng(372)
    arms = []
    for name, lift in (("control", 1.0), ("treatment", 0.99)):
        x = rng.standard_normal(4000)
        y = (10.0 + 3.0 * (0.7 * x + 0.714 * rng.standard_normal(4000))) * lift
        arms.append(
            {
                "name": name,
                "visitors": 4000,
                "conversions": 4000,
                "revenue_sum": float(y.sum()),
                "revenue_sum_squares": float((y * y).sum()),
                "covariate_sum": float(x.sum()),
                "covariate_sum_squares": float((x * x).sum()),
                "outcome_covariate_sum": float((x * y).sum()),
                "is_control": name == "control",
            }
        )
    body = {"method": "fixed", "primary_metric": "arpu", "variants": arms}
    plain = _analyze_json(body)["comparisons"][0]
    data = _analyze_json({**body, "non_inferiority_margin": 0.02})
    (comp,) = data["comparisons"]
    assert data["analysis_settings"]["input_interpretation"]["cuped"] is not None
    ni = comp["non_inferiority"]
    # The margin changes no estimate; it only reads the CUPED-adjusted interval.
    assert comp["relative_ci_low"] == plain["relative_ci_low"]
    assert ni["deciding_bound"] == comp["relative_ci_low"]
    assert ni["non_inferior"] == (comp["relative_ci_low"] > -0.02)


def test_no_finite_relative_bound_gives_no_verdict() -> None:
    data = _analyze_csv(
        two_arms((20_000, 0), (20_000, 3)),
        "--method",
        "fixed",
        "--non-inferiority-margin",
        "0.05",
    )
    ni = data["comparisons"][0]["non_inferiority"]
    assert ni["deciding_bound"] is None
    assert ni["non_inferior"] is None
    assert "no finite relative interval" in ni["null_reason"]


def test_without_a_margin_nothing_changes() -> None:
    data = _analyze_csv(three_arms(), "--method", "fixed")
    assert data["analysis_settings"]["non_inferiority"] is None
    assert all(c["non_inferiority"] is None for c in data["comparisons"])


STRATIFIED = (
    "segment,variant,visitors,conversions\n"
    "mobile,control,2000,100\nmobile,treatment,2000,140\n"
    "desktop,control,2000,200\ndesktop,treatment,2000,205\n"
)


@pytest.mark.parametrize(
    ("csv", "args", "message"),
    [
        (
            three_arms(),
            ["--method", "group-sequential", "--state", "gs.json", "--max-n-total", "90000"],
            "only applies to --method fixed or sequential",
        ),
        (STRATIFIED, ["--method", "fixed", "--stratum-column", "segment"], "--stratum-column"),
        (three_arms(), ["--method", "fixed", "--correction", "holm"], "--correction holm"),
        (three_arms(), ["--method", "fixed", "--rope", "0.001"], "--rope or --relative-rope"),
        (three_arms(), ["--method", "sequential", "--correction", "ebh"], "--correction ebh"),
    ],
)
def test_combinations_without_a_non_inferiority_test_are_usage_errors(
    tmp_path: Path, csv: str, args: list[str], message: str
) -> None:
    result = run_cli(
        "analyze",
        "-",
        "--no-config",
        *args,
        "--non-inferiority-margin",
        "0.02",
        stdin=csv,
        cwd=tmp_path,
    )
    invoke_fails(result, 2, message, stderr_only=True)
    assert not (tmp_path / "gs.json").exists()


def test_a_margin_in_the_json_names_the_json_field() -> None:
    body = {
        "method": "bayesian",
        "primary_metric": "arpu",
        "non_inferiority_margin": 0.02,
        "variants": [
            arpu_variant("c", 100, 5.0, 2.0, is_control=True, conversions=50),
            arpu_variant("t", 100, 5.0, 2.0, conversions=50),
        ],
    }
    result = run_cli("analyze", "-", "--no-config", stdin=json.dumps(body))
    invoke_fails(
        result, 2, "non_inferiority_margin only applies to method 'fixed'", stderr_only=True
    )


@pytest.mark.parametrize("margin", ["0", "1"])
def test_a_margin_outside_0_and_1_is_a_value_error(margin: str) -> None:
    result = run_cli(
        "analyze",
        "-",
        "--no-config",
        "--method",
        "fixed",
        f"--non-inferiority-margin={margin}",
        stdin=three_arms(),
    )
    invoke_fails(result, 1, "strictly between 0 and 1", stderr_only=True)


def test_the_engine_rejects_what_the_cli_rejects() -> None:
    from abwise.engine import analyze, parse_payload

    base = {
        "primary_metric": "arpu",
        "non_inferiority_margin": 0.02,
        "variants": [
            arpu_variant("c", 100, 5.0, 2.0, is_control=True, conversions=50),
            arpu_variant("t", 100, 5.0, 2.0, conversions=50),
        ],
    }
    for extra, message in (
        ({"method": "bayesian"}, "only applies to method 'fixed' or 'sequential'"),
        ({"method": "fixed", "correction": "bh"}, "correction 'bh'"),
        ({"method": "fixed", "rope": [-0.1, 0.1]}, "rope or relative_rope"),
    ):
        with pytest.raises(ValueError, match=message):
            analyze(parse_payload({**base, **extra}))


# --- --recommend ---------------------------------------------------------------------------


def recommend(csv: str, margin: str = "0.10", *args: str) -> dict:
    return _analyze_csv(
        csv, "--method", "fixed", "--recommend", "--non-inferiority-margin", margin, *args
    )


def test_ships_the_non_inferior_arm_and_cites_its_deciding_bound() -> None:
    data = recommend(three_arms())
    same, worse = data["comparisons"]
    assert same["non_inferiority"]["non_inferior"] is True
    assert worse["non_inferiority"]["non_inferior"] is False
    rec = data["recommendation"]
    assert rec["action"] == "ship_same"
    assert rec["evidence"] == {
        "kind": "relative_ci_low",
        "value": same["non_inferiority"]["deciding_bound"],
    }
    assert "non-inferior" in rec["rationale"]
    assert "worse than the control" not in rec["rationale"]
    # Not significant against 0: the plain fixed test would not ship it.
    assert same["significant"] is False
    plain = _analyze_csv(three_arms(), "--method", "fixed", "--recommend")
    assert plain["recommendation"]["action"] == "do_not_ship"


def test_ships_the_non_inferior_arm_with_the_largest_relative_lift() -> None:
    csv = "variant,visitors,conversions\ncontrol,20000,1000\na,20000,1010\nb,20000,1030\n"
    data = recommend(csv)
    assert [c["non_inferiority"]["non_inferior"] for c in data["comparisons"]] == [True, True]
    rec = data["recommendation"]
    assert rec["action"] == "ship_b"
    assert rec["evidence"]["value"] == data["comparisons"][1]["non_inferiority"]["deciding_bound"]


@pytest.mark.parametrize("method", ["fixed", "sequential"])
@pytest.mark.parametrize("others", ["", "worse,1000000,95000\n"], ids=["one", "several"])
def test_shipping_a_significant_loss_within_the_margin_says_so(
    tmp_path: Path, method: str, others: str
) -> None:
    csv = two_arms((1_000_000, 100_000), (1_000_000, 97_000)) + others
    report = tmp_path / "report.md"
    data = recommend(csv, "0.10", "--method", method, "--report", str(report))
    rec = data["recommendation"]
    assert rec["action"] == "ship_treatment"
    assert data["comparisons"][0]["significant"] is True
    sentence = "treatment is also significantly worse than the control (-3.00%), within the margin."
    assert sentence in rec["rationale"]
    assert sentence in report.read_text(encoding="utf-8")


def test_superiority_is_claimed_only_when_the_test_against_0_is_significant() -> None:
    # Sparse: Fisher's exact test decides `significant` and no interval inverts it, so an
    # interval above 0 must not be read as beating the control (review of #398).
    data = recommend(two_arms((20, 1), (20, 6)))
    (comp,) = data["comparisons"]
    assert "sparse_conversions" in data["risk_flags"]
    assert comp["non_inferiority"]["deciding_bound"] > 0
    assert comp["significant"] is False
    rec = data["recommendation"]
    assert rec["action"] == "ship_treatment"
    assert "beats the control" not in rec["rationale"]
    # A large significant win still says so.
    win = recommend(two_arms((20_000, 1000), (20_000, 1200)))
    assert win["comparisons"][0]["significant"] is True
    assert "beats the control" in win["recommendation"]["rationale"]


def test_no_non_inferior_arm_does_not_ship_and_cites_the_closest_bound() -> None:
    csv = "variant,visitors,conversions\ncontrol,20000,1000\nworse,20000,930\nworst,20000,900\n"
    data = recommend(csv)
    rec = data["recommendation"]
    assert rec["action"] == "do_not_ship"
    bounds = [c["non_inferiority"]["deciding_bound"] for c in data["comparisons"]]
    assert rec["evidence"] == {"kind": "relative_ci_low", "value": max(bounds)}
    assert "-10.00%" in rec["rationale"]


def test_no_finite_bound_does_not_ship_on_a_rule() -> None:
    data = recommend(two_arms((20_000, 0), (20_000, 3)), "0.05")
    rec = data["recommendation"]
    assert rec["action"] == "do_not_ship"
    assert rec["evidence"] == {"kind": "rule", "value": None}


def test_srm_still_gates_before_non_inferiority() -> None:
    csv = "variant,visitors,conversions\ncontrol,20000,1000\nsame,23000,1150\n"
    rec = recommend(csv)["recommendation"]
    assert rec["action"] == "investigate_data_quality"
    assert rec["evidence"]["kind"] == "srm_p_value"


def test_a_failed_guardrail_excludes_its_arm_from_shipping() -> None:
    def arm(name: str, conversions: int, bounces: int) -> tuple[dict, dict]:
        return (
            {"name": name, "visitors": 20_000, "conversions": conversions},
            {"name": name, "visitors": 20_000, "conversions": bounces},
        )

    arms = [arm("control", 1000, 6000), arm("a", 1010, 6000), arm("b", 1030, 7000)]
    body = {
        "method": "fixed",
        "primary_metric": "conversion_rate",
        "non_inferiority_margin": 0.10,
        "decision_policy": {"enabled": True},
        "variants": [{**a, "is_control": a["name"] == "control"} for a, _ in arms],
        "guardrails": [
            {
                "name": "bounce_rate",
                "metric": "conversion_rate",
                "direction": "decrease",
                "max_relative_change": 0.02,
                "variants": [g for _, g in arms],
            }
        ],
    }
    data = _analyze_json(body)
    rec = data["recommendation"]
    assert rec["action"] == "ship_a"
    assert "other_variant_guardrail_failure" in rec["risk_flags"]
    # The guardrail's own comparison is not the primary metric, so it has no verdict.
    assert data["guardrails"][0]["comparison"]["non_inferiority"] is None


# --- Contract: schema, config, report --------------------------------------------------------


@pytest.mark.parametrize(
    "csv",
    [
        three_arms(),
        two_arms((20_000, 0), (20_000, 3)),
    ],
)
def test_output_matches_the_published_schema(csv: str) -> None:
    out = recommend(csv)
    assert validate_json_schema(out, get_schema("analyze-output")) == []


def test_the_margin_can_come_from_tool_abwise(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.abwise]\nmethod = "fixed"\nnon_inferiority_margin = 0.1\n', encoding="utf-8"
    )
    data = invoke_ok("analyze", "-", "--recommend", stdin=three_arms(), cwd=tmp_path)
    assert data["analysis_settings"]["non_inferiority"]["margin"] == 0.1
    assert data["recommendation"]["action"] == "ship_same"


def test_a_tool_abwise_margin_with_another_method_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[tool.abwise]\nnon_inferiority_margin = 0.1\n", encoding="utf-8"
    )
    result = run_cli("analyze", "-", "--method", "bayesian", stdin=three_arms(), cwd=tmp_path)
    invoke_fails(
        result, 2, "non_inferiority_margin only applies to method 'fixed'", stderr_only=True
    )


def test_the_report_states_the_margin_and_each_verdict(tmp_path: Path) -> None:
    report = tmp_path / "report.md"
    result = run_cli(
        "analyze",
        "-",
        "--no-config",
        "--method",
        "fixed",
        "--recommend",
        "--non-inferiority-margin",
        "0.10",
        "--output",
        tmp_path / "out.json",
        "--report",
        report,
        stdin=three_arms(),
    )
    assert result.exit_code == 0, result.output
    text = report.read_text(encoding="utf-8")
    assert "Non-inferiority margin (relative lift): `-10.00%`" in text
    assert "Non-inferiority: non-inferior (lower bound -9.30% > -10.00%)" in text
    assert "Non-inferiority: not shown (lower bound -15.81% <= -10.00%)" in text
    assert "`relative_ci_low` = -0.0930" in text


# --- --method sequential (issue #494) --------------------------------------------------------


def sequential(*args: str, margin: str | None = "0.10") -> list[str]:
    margin_args = [] if margin is None else ["--non-inferiority-margin", margin]
    return ["analyze", "-", "--no-config", "--method", "sequential", *margin_args, *args]


def recommend_sequential(csv: str, *args: str) -> dict:
    return invoke_ok(*sequential("--recommend", *args), stdin=csv)


@pytest.mark.parametrize("treatment", [4785, 4784])
def test_sequential_decides_on_the_msprt_of_the_contrast_at_the_margin(treatment: int) -> None:
    """Non-inferior exactly when the closed-form mSPRT of T - (1 - M) C at 0 crosses 1 / alpha."""
    n, control, margin, alpha = 100_000, 5000, 0.10, 0.05
    (comp,) = recommend_sequential(two_arms((n, control), (n, treatment)))["comparisons"]

    def agresti_caffo(x: int) -> float:
        p = (x + 1) / (n + 2)
        return p * (1 - p) / (n + 2)

    c, t, k = control / n, treatment / n, 1 - margin
    pooled = (control + treatment + 1) / (2 * n + 2)
    var_c = agresti_caffo(control)
    var_d = max(pooled * (1 - pooled) * 2 / n, var_c + agresti_caffo(treatment))
    # Var(D + M C) with Cov(D, C) = -Var(C), and tau scaled as the standard error is.
    var = var_d - 2 * margin * var_c + margin**2 * var_c
    tau2 = (0.05 * (c + t)) ** 2 * var / var_d
    estimate = t - k * c
    log_e = 0.5 * math.log(var / (var + tau2)) + estimate**2 * tau2 / (2 * var * (var + tau2))
    ni = comp["non_inferiority"]
    assert ni["deciding_bound"] == comp["relative_ci_low"]
    assert ni["non_inferior"] == (log_e > math.log(1 / alpha))
    assert ni["non_inferior"] == (treatment == 4785)


def test_sequential_ships_waits_or_rolls_back() -> None:
    csv = "variant,visitors,conversions\ncontrol,100000,5000\na,100000,5010\nb,100000,5100\n"
    data = recommend_sequential(csv)
    assert data["recommendation"]["action"] == "ship_b"
    assert data["recommendation"]["evidence"] == {
        "kind": "relative_ci_low",
        "value": data["comparisons"][1]["relative_ci_low"],
    }
    assert "evaluated once" not in data["recommendation"]["rationale"]

    data = recommend_sequential(two_arms((20_000, 1000), (20_000, 1000)))
    assert data["recommendation"]["action"] == "continue_collecting_data"
    assert data["recommendation"]["evidence"]["kind"] == "relative_ci_low"

    data = recommend_sequential(two_arms((100_000, 5000), (100_000, 4300)))
    assert data["recommendation"]["action"] == "stop_and_rollback"
    assert data["recommendation"]["evidence"]["kind"] == "always_valid_p_value"


SHOWN = two_arms((100_000, 5000), (100_000, 5000))
# A 6.7% fall: within the 10% margin, but this look's own bound is -11.8%.
WITHIN = two_arms((120_000, 6000), (120_000, 5600))
BEYOND = two_arms((140_000, 7000), (140_000, 6200))


def look(tmp_path: Path, csv: str, *args: str, margin: str | None = "0.10") -> Result:
    state = str(tmp_path / "ni.state.json")
    extra = ["--experiment-name", "ni", "--state", state, "--recommend", *args]
    return run_cli(*sequential(*extra, margin=margin), stdin=csv)


def look_ok(tmp_path: Path, csv: str, *args: str, margin: str | None = "0.10") -> dict:
    result = look(tmp_path, csv, *args, margin=margin)
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def test_non_inferiority_stands_unless_the_estimate_is_beyond_the_margin(tmp_path: Path) -> None:
    first = look_ok(tmp_path, SHOWN)["comparisons"][0]["non_inferiority"]
    assert (first["non_inferior"], first["non_inferior_look"]) == (True, 1)

    second = look_ok(tmp_path, WITHIN)
    (comp,) = second["comparisons"]
    assert comp["relative_ci_low"] < -0.10
    assert comp["non_inferiority"] == first
    assert second["recommendation"]["action"] == "ship_treatment"
    assert second["recommendation"]["evidence"]["value"] == first["deciding_bound"]
    rationale = second["recommendation"]["rationale"]
    assert "at look 1" in rationale
    assert f"This look alone has a bound of {comp['relative_ci_low']:+.2%}." in rationale
    assert validate_json_schema(second, get_schema("analyze-output")) == []

    # A retried look gives the same verdict and records nothing (#809).
    state = tmp_path / "ni.state.json"
    before = state.read_bytes()
    replay = look_ok(tmp_path, WITHIN)
    assert replay["analysis_settings"]["replayed_look"] is True
    assert replay["comparisons"] == second["comparisons"]
    assert replay["recommendation"] == second["recommendation"]
    assert state.read_bytes() == before
    assert validate_json_schema(json.loads(before), get_schema("sequential-state")) == []

    third = look_ok(tmp_path, BEYOND)
    (comp,) = third["comparisons"]
    assert comp["non_inferiority"]["non_inferior"] is False
    assert comp["non_inferiority"]["deciding_bound"] == comp["relative_ci_low"]
    assert third["recommendation"]["action"] == "stop_and_rollback"

    # That interval still reached inside the margin, so the verdict can return.
    assert comp["relative_ci_high"] > -0.10
    within_again = look_ok(tmp_path, two_arms((160_000, 8000), (160_000, 7500)))
    assert within_again["comparisons"][0]["non_inferiority"] == first

    # A whole interval beyond the margin ends it: later looks are decided on their own bound.
    worse = look_ok(tmp_path, two_arms((400_000, 20_000), (400_000, 16_800)))
    assert worse["comparisons"][0]["relative_ci_high"] < -0.10
    assert worse["recommendation"]["action"] == "stop_and_rollback"
    worse_state = state.read_text(encoding="utf-8")
    fixed = two_arms((800_000, 40_000), (800_000, 36_800))
    after = look_ok(tmp_path, fixed)
    (comp,) = after["comparisons"]
    assert comp["relative_lift"] > -0.10 > comp["relative_ci_low"]
    assert comp["non_inferiority"]["non_inferior"] is False
    assert comp["non_inferiority"]["non_inferior_look"] is None
    assert after["recommendation"]["action"] == "stop_and_rollback"
    recovered = look_ok(tmp_path, two_arms((3_200_000, 160_000), (3_200_000, 152_000)))
    (comp,) = recovered["comparisons"]
    assert comp["non_inferiority"]["non_inferior_look"] == 7
    assert comp["non_inferiority"]["deciding_bound"] == comp["relative_ci_low"] > -0.10

    # Without an upper bound that look did not show a loss beyond the margin.
    unbounded = json.loads(worse_state)
    unbounded["looks"][-1]["comparisons"]["treatment"]["relative_ci_high"] = None
    state.write_text(json.dumps(unbounded), encoding="utf-8")
    assert look_ok(tmp_path, fixed)["comparisons"][0]["non_inferiority"] == first


@pytest.mark.parametrize("bound", ["relative_ci_low", "relative_ci_high"])
def test_a_recorded_relative_bound_must_be_a_number_or_null(tmp_path: Path, bound: str) -> None:
    look_ok(tmp_path, SHOWN)
    state = tmp_path / "ni.state.json"
    data = json.loads(state.read_text(encoding="utf-8"))
    data["looks"][0]["comparisons"]["treatment"][bound] = "0.1"
    assert validate_json_schema(data, get_schema("sequential-state")) != []
    state.write_text(json.dumps(data), encoding="utf-8")
    invoke_fails(look(tmp_path, WITHIN), 1, "relative_ci_high")


@pytest.mark.parametrize(("first", "then"), [("0.10", "0.11"), ("0.10", None), (None, "0.10")])
def test_a_margin_changed_between_looks_is_a_mismatch(
    tmp_path: Path, first: str | None, then: str | None
) -> None:
    look_ok(tmp_path, SHOWN, margin=first)
    invoke_fails(look(tmp_path, WITHIN, margin=then), 1, "non_inferiority_margin:")

    forced = look_ok(tmp_path, WITHIN, "--force", margin=then)
    assert "state_mismatch" in forced["risk_flags"]
    assert forced["recommendation"]["action"] == "investigate_data_quality"
    if then is not None:
        # Look 1's verdict was not at this margin.
        assert forced["comparisons"][0]["non_inferiority"]["non_inferior"] is False


def test_a_state_file_from_before_margins_were_recorded_starts_tracking_one(
    tmp_path: Path,
) -> None:
    look_ok(tmp_path, SHOWN, margin=None)
    state = tmp_path / "ni.state.json"
    old = json.loads(state.read_text(encoding="utf-8"))
    del old["non_inferiority_margin"]
    del old["looks"][0]["comparisons"]["treatment"]["relative_ci_low"]
    del old["looks"][0]["comparisons"]["treatment"]["relative_ci_high"]
    state.write_text(json.dumps(old), encoding="utf-8")

    data = look_ok(tmp_path, two_arms((120_000, 6000), (120_000, 6000)))
    assert data["comparisons"][0]["non_inferiority"]["non_inferior_look"] == 2
    invoke_fails(look(tmp_path, BEYOND, margin="0.2"), 1, "0.1 in the state file, 0.2 now")


def test_sequential_holds_a_non_inferior_leader_for_a_pending_guardrail() -> None:
    def arms(*conversions: int) -> list[dict]:
        names = ("control", "a", "b")
        return [
            {"name": n, "visitors": 100_000, "conversions": x, "is_control": n == "control"}
            for n, x in zip(names, conversions, strict=True)
        ]

    body = {
        "method": "sequential",
        "primary_metric": "conversion_rate",
        "non_inferiority_margin": 0.10,
        "decision_policy": {"enabled": True},
        "variants": arms(5000, 5010, 5100),
        "guardrails": [
            {
                "name": "errors",
                "metric": "conversion_rate",
                "direction": "decrease",
                "max_relative_change": 0.10,
                "test": "non_inferiority",
                "variants": [
                    {k: v for k, v in arm.items() if k != "is_control"}
                    for arm in arms(5000, 4900, 5300)
                ],
            }
        ],
    }
    data = _analyze_json(body)
    assert [g["outcome"] for g in data["guardrails"]] == ["non_inferior", "inconclusive"]
    rec = data["recommendation"]
    assert rec["action"] == "continue_collecting_data"
    assert "guardrail_inconclusive" in rec["risk_flags"]
    assert "runner-up: a" in rec["rationale"]

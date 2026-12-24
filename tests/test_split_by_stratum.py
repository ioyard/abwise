"""Strata that ran at different traffic splits, such as the phases of a ramp (#487)."""

from __future__ import annotations

import copy
import json
import math
from typing import Any

import numpy as np
import pytest
from conftest import invoke_fails, invoke_ok, run_cli
from scipy.signal import fftconvolve
from scipy.stats import binom, chi2, chisquare, norm
from test_schema import validate_json_schema

from abwise.engine import analyze, validate_analysis_input
from abwise.frequentist import evaluate_srm
from abwise.models import AnalysisResult, VariantInput
from abwise.parsing import parse_payload
from abwise.reporting import build_markdown_report
from abwise.schemas import get_schema

# The issue's test: +0.30 pp in both phases, 4% baseline at 90/10 and then 5% at 50/50.
RAMP = {
    "p1": (
        {"control": 0.9, "treatment": 0.1},
        {"control": (90000, 3600), "treatment": (10000, 430)},
    ),
    "p2": (
        {"control": 0.5, "treatment": 0.5},
        {"control": (50000, 2500), "treatment": (50000, 2650)},
    ),
}
COLUMNS = "variant=arm,visitors=users,conversions=orders,stratum=phase,expected_share=share"
CSV = "phase,arm,users,orders,share\n" + "".join(
    f"{phase},{arm},{n},{x},{split[arm]}\n"
    for phase, (split, arms) in RAMP.items()
    for arm, (n, x) in arms.items()
)


def _payload(phases: dict[str, Any] = RAMP, **extra: Any) -> dict[str, Any]:
    return {
        "method": "fixed",
        "decision_policy": {"enabled": True},
        "strata": [
            {
                "name": name,
                "expected_split": split,
                "variants": [
                    {
                        "name": arm,
                        "visitors": n,
                        "conversions": x,
                        "is_control": arm == "control",
                    }
                    for arm, (n, x) in arms.items()
                ],
            }
            for name, (split, arms) in phases.items()
        ],
        **extra,
    }


def _arpu_payload(means: dict[str, tuple[float, ...]], **extra: Any) -> dict[str, Any]:
    """Three arms at 80/10/10 then equal thirds, unit variance; ``means`` holds each phase's."""
    splits = {"p1": (8000, 1000, 1000), "p2": (4000, 4000, 4000)}
    return {
        "primary_metric": "arpu",
        "strata": [
            {
                "name": phase,
                "expected_split": list(sizes),
                "variants": [
                    {
                        "name": arm,
                        "visitors": n,
                        "revenue_sum": n * mean,
                        "revenue_sum_squares": (n - 1) + n * mean**2,
                        "is_control": arm == "control",
                    }
                    for arm, n, mean in zip(("control", "a", "b"), sizes, means[phase], strict=True)
                ],
            }
            for phase, sizes in splits.items()
        ],
        **extra,
    }


def _run(payload: dict[str, Any], **kwargs: Any) -> AnalysisResult:
    result = analyze(parse_payload(payload), **kwargs)
    assert validate_json_schema(payload, get_schema("analyze-input")) == []
    out = json.loads(json.dumps(result.to_dict()))
    assert validate_json_schema(out, get_schema("analyze-output")) == []
    return result


def test_ramp_ships_on_the_stratified_estimate() -> None:
    result = _run(_payload())
    overall = result.to_dict()["stratified"]["overall"][0]

    # Cochran-Mantel-Haenszel variance with weights N_s / N.
    diff = var = 0.0
    for _, arms in RAMP.values():
        (n_c, x_c), (n_t, x_t) = arms["control"], arms["treatment"]
        n = n_c + n_t
        pooled = (x_c + x_t) / n
        diff += (n / 200_000) * (x_t / n_t - x_c / n_c)
        var += (n / 200_000) ** 2 * pooled * (1 - pooled) * n / (n - 1) * (1 / n_c + 1 / n_t)
    assert overall["absolute_lift"] == pytest.approx(0.003)
    assert overall["p_value"] == pytest.approx(2 * norm.sf(diff / math.sqrt(var)), rel=1e-9)

    assert result.recommendation is not None
    assert result.recommendation.action == "ship_treatment"
    assert result.recommendation.evidence.value == overall["p_value"]
    assert "stratified.overall" in result.recommendation.rationale
    assert result.risk_flags == []


@pytest.mark.parametrize("method", ["fixed", "sequential", "bayesian"])
def test_pooled_numbers_are_null_with_a_reason(method: str) -> None:
    out = _run(_payload(method=method)).to_dict()
    (row,) = out["comparisons"]
    assert "stratified.overall" in row.pop("null_reason")
    assert {k: v for k, v in row.items() if v is not None} == {
        "treatment": "treatment",
        "control": "control",
        "metric": "conversion_rate",
    }
    assert out["bayesian_arms"] is None
    assert out["stratified"]["overall"][0]["absolute_lift"] == pytest.approx(0.003)


def test_srm_checks_each_split_and_their_pooled_draws() -> None:
    phases = copy.deepcopy(RAMP)
    phases["p1"][1]["control"] = (90300, 3612)
    result = _run(_payload(phases))
    assert result.stratified is not None
    n1, n2 = 100_300, 100_000
    first, second = (s.srm for s in result.stratified.strata)
    assert first.p_value == pytest.approx(chisquare([90300, 10000], [n1 * 0.9, n1 * 0.1]).pvalue)
    assert second.p_value == pytest.approx(1.0)
    treated = n1 * 0.1 + n2 * 0.5
    assert result.srm.expected == pytest.approx([n1 + n2 - treated, treated])
    sd = math.sqrt(n1 * 0.1 * 0.9 + n2 * 0.5 * 0.5)
    assert result.srm.p_value == pytest.approx(2 * norm.sf(abs(60000 - treated) / sd))
    assert validate_analysis_input(parse_payload(_payload(phases)))["srm"]["passed"]


def _exact_two_sided(groups: list[tuple[int, float]], treated: int) -> float:
    """P(|T - E T| >= |t - E T|) for T a sum of independent binomials, by convolution."""
    pmf = np.ones(1)
    for n, share in groups:
        pmf = fftconvolve(pmf, binom.pmf(np.arange(n + 1), n, share))
    mean = sum(n * share for n, share in groups)
    counts = np.arange(len(pmf))
    return float(pmf[np.abs(counts - mean) >= abs(treated - mean) - 1e-6].sum())


@pytest.mark.parametrize(
    "phases",
    [
        [(0.1, 90000, 9770), (0.5, 50000, 49200)],
        [(0.1, 90000, 9770), (0.5, 50000, 49300), (0.9, 10000, 88200)],
    ],
)
def test_a_loss_spread_over_the_phases_blocks(phases: list[tuple[float, int, int]]) -> None:
    ramp = {
        f"p{i}": (
            {"control": 1 - share, "treatment": share},
            {"control": (n_c, n_c // 20), "treatment": (n_t, n_t // 18)},
        )
        for i, (share, n_c, n_t) in enumerate(phases)
    }
    result = _run(_payload(ramp))
    groups = [(n_c + n_t, share) for share, n_c, n_t in phases]
    exact = _exact_two_sided(groups, sum(n_t for *_, n_t in phases))
    assert result.srm.p_value == pytest.approx(exact, rel=0.02)
    assert "stratum_srm_detected" not in result.risk_flags
    assert "srm_detected" in result.risk_flags
    assert result.recommendation is not None
    assert result.recommendation.action == "investigate_data_quality"


@pytest.mark.parametrize("treated", [330, 360, 380])
def test_small_pooled_srm_matches_the_exact_distribution(treated: int) -> None:
    groups = [(1000, 0.1), (600, 0.5)]
    by_split = [(n, [1 - share, share]) for n, share in groups]
    arms = [VariantInput("c", 1600 - treated, is_control=True), VariantInput("t", treated)]
    srm = evaluate_srm(arms, by_split=by_split)
    assert srm.test == "monte_carlo"
    assert "at one of the splits" in srm.reason
    exact = _exact_two_sided(groups, treated)
    # The simulation stops at 1,000 exceedances or 1,000,000 draws.
    standard_error = exact / math.sqrt(min(1000, exact * 1e6))
    assert srm.p_value == pytest.approx(exact, abs=4 * standard_error + 1e-6)


@pytest.mark.parametrize("scale", [1, 100])
def test_three_arm_pooled_srm_uses_the_summed_covariance(scale: int) -> None:
    splits = [(1000 * scale, np.array([0.8, 0.1, 0.1])), (900 * scale, np.full(3, 1 / 3))]
    expected = np.sum([n * p for n, p in splits], axis=0)
    cov = np.sum([n * (np.diag(p) - np.outer(p, p)) for n, p in splits], axis=0)
    off = np.round(np.array([-50, 40, 10]) * math.sqrt(scale)).astype(int)
    counts = np.round(expected).astype(int) + off
    counts[0] += sum(n for n, _ in splits) - counts.sum()
    d = counts - expected
    reference = chi2.sf(d @ np.linalg.pinv(cov) @ d, 2)
    arms = [VariantInput(name, int(n)) for name, n in zip("cab", counts, strict=True)]
    srm = evaluate_srm(arms, by_split=[(n, list(p)) for n, p in splits])
    assert srm.test == ("monte_carlo" if scale == 1 else "chi_square")
    assert srm.p_value == pytest.approx(reference, rel=0.15 if scale == 1 else 1e-6)


def test_sequential_calls_its_repeated_look_error_approximate() -> None:
    result = _run(_payload(method="sequential"))
    assert result.recommendation is not None
    text = result.recommendation.rationale + result.recommendation.next_best_action
    assert "only approximately alpha" in text
    assert "safe to keep looking" not in text
    assert "no matter how often" not in text
    assert "only approximately alpha" in result.to_dict()["comparisons"][0]["null_reason"]


@pytest.mark.parametrize("recommend", [True, False])
@pytest.mark.parametrize(
    ("conversions", "outcome"),
    [
        (2650, "has not reached the significance boundary"),
        (3200, "crossed the significance boundary for"),
        (1900, "crossed the significance boundary against"),
    ],
)
def test_sequential_report_qualifies_its_evidence(
    conversions: int, outcome: str, recommend: bool
) -> None:
    phases = copy.deepcopy(RAMP)
    phases["p2"][1]["treatment"] = (50000, conversions)
    policy = {"enabled": recommend}
    report = build_markdown_report(
        _run(_payload(phases, method="sequential", decision_policy=policy))
    )
    evidence = next(line for line in report.splitlines() if line.startswith("- **Evidence**"))
    assert outcome in evidence
    assert "Its error rate over repeated looks is only approximately alpha" in evidence
    assert "peeking remains statistically valid" not in report


def test_a_phase_that_misses_its_own_split_still_blocks() -> None:
    phases = copy.deepcopy(RAMP)
    phases["p2"][1]["treatment"] = (48000, 2544)
    result = _run(_payload(phases))
    assert "stratum_srm_detected" in result.risk_flags
    assert result.recommendation is not None
    assert result.recommendation.action == "investigate_data_quality"


def test_next_steps_do_not_blame_a_split_change_that_was_declared() -> None:
    phases = copy.deepcopy(RAMP)
    phases["p2"][1]["treatment"] = (47000, 2491)
    declared = _payload(phases)
    undeclared = copy.deepcopy(declared)
    for stratum in undeclared["strata"]:
        del stratum["expected_split"]
    flags = ["srm_detected", "stratum_srm_detected"]
    steps = [
        {
            s["for"]: s["do"]
            for s in invoke_ok("analyze", "-", "--no-config", stdin=text)["next_steps"]
        }
        for text in (json.dumps(declared), json.dumps(undeclared))
    ]
    assert [list(s) for s in steps] == [flags, flags]
    for flag in flags:
        assert "declared split" in steps[0][flag]
        assert "first exposed after" not in steps[0][flag]
        assert "strata[].expected_split" in steps[1][flag]


def test_equal_splits_match_one_top_level_split() -> None:
    even = {"control": (50000, 2000), "treatment": (50000, 2150)}
    phases = {"p1": ({"control": 1, "treatment": 1}, even), "p2": ([0.5, 0.5], even)}
    per_stratum = _run(_payload(phases)).to_dict()
    single = _payload(phases, expected_split=[0.5, 0.5])
    for stratum in single["strata"]:
        del stratum["expected_split"]
    top_level = _run(single).to_dict()
    for out in (per_stratum, top_level):
        del out["analysis_settings"]
    assert per_stratum == top_level
    assert per_stratum["comparisons"][0]["absolute_lift"] is not None


def test_a_split_list_follows_the_stratum_s_own_arm_order() -> None:
    payload = _payload()
    payload["strata"][0]["variants"].reverse()
    payload["strata"][0]["expected_split"] = [0.1, 0.9]
    result = _run(payload)
    assert result.stratified is not None
    assert all(s.srm.passed for s in result.stratified.strata)
    assert result.srm.passed


def test_multi_arm_bayesian_regret_uses_the_stratum_weighted_draws() -> None:
    # Both treatments win in each phase, but their pooled means are below the control's.
    payload = _arpu_payload(
        {"p1": (2.0, 2.1, 2.09), "p2": (0.2, 0.3, 0.29)},
        method="bayesian",
        decision_policy={"enabled": True, "max_relative_expected_loss": 0.02},
    )
    result = _run(payload)
    weights = np.array([10000, 12000]) / 22000
    control = float(weights @ [2.0, 0.2])
    thresholds = result.to_dict()["analysis_settings"]["decision_policy"]["thresholds"]
    assert thresholds["max_expected_loss"] == pytest.approx(0.02 * control)
    assert result.recommendation is not None
    assert result.recommendation.action == "ship_a"
    assert result.recommendation.evidence.value == result.comparisons[0].probability_beats_control


def test_too_few_visitors_in_one_stratum_is_not_decided() -> None:
    payload = _arpu_payload(
        {"p1": (2.0, 2.1, 2.1), "p2": (0.2, 0.3, 0.3)},
        method="fixed",
        decision_policy={"enabled": True},
    )
    phase = payload["strata"][0]
    phase["expected_split"] = [10, 1, 1]
    for arm, n in zip(phase["variants"], (10, 1, 1), strict=True):
        arm.update(visitors=n, revenue_sum=2.0 * n, revenue_sum_squares=4.0 * n)
    result = _run(payload)
    assert result.recommendation is not None
    assert result.recommendation.action == "continue_collecting_data"
    assert "insufficient_arpu_variance" in result.recommendation.risk_flags


@pytest.mark.parametrize("method", ["fixed", "sequential", "bayesian"])
def test_aa_reads_the_stratified_estimate(method: str) -> None:
    null = copy.deepcopy(RAMP)
    null["p1"][1]["treatment"] = (10000, 400)
    null["p2"][1]["treatment"] = (50000, 2500)
    harmed = copy.deepcopy(null)
    harmed["p2"][1]["treatment"] = (50000, 3500)
    for phases, passes in ((null, True), (harmed, False)):
        payload = _payload(phases, method=method)
        check = _run(payload, aa_mode=True).aa_check
        assert check is not None
        assert check["passed"] is passes, check["reason"]


def test_report_shows_the_stratified_lift_and_no_pooled_rows() -> None:
    report = build_markdown_report(_run(_payload()))
    assert "+0.30 pp" in report.split("## Summary")[0]
    pooled = report.split("## Variant Comparisons")[1].split("## Stratified Analysis")[0]
    assert "Not estimated" in pooled
    assert "%" not in pooled


def test_existing_stratified_input_keeps_its_hash() -> None:
    payload = _payload()
    for stratum in payload["strata"]:
        del stratum["expected_split"]
    assert analyze(parse_payload(payload)).analysis_settings.input_hash == PINNED_HASH


PINNED_HASH = "sha256:54cef755a35c4591d91cf9efa54ccd72fa933c04e4f2a059a3a138374065b930"


def _without_first_split() -> dict[str, Any]:
    payload = _payload()
    del payload["strata"][0]["expected_split"]
    return payload


def _first_split(split: Any) -> dict[str, Any]:
    payload = _payload()
    payload["strata"][0]["expected_split"] = split
    return payload


def _shares(first: float) -> dict[str, Any]:
    payload = _payload()
    for stratum, treated in zip(payload["strata"], (first, 0.5), strict=True):
        del stratum["expected_split"]
        for arm, share in zip(stratum["variants"], (1 - treated, treated), strict=True):
            arm["expected_share"] = share
    return payload


def _split_and_share() -> dict[str, Any]:
    payload = _shares(0.5)
    payload["strata"][0]["expected_split"] = [0.5, 0.5]
    return payload


GUARDRAIL = {
    "name": "latency",
    "control": 100.0,
    "treatment": 101.0,
    "max_relative_change": 0.05,
}
SECONDARY = {
    "name": "signup",
    "metric": "conversion_rate",
    "variants": [
        {"name": "control", "visitors": 140000, "conversions": 700},
        {"name": "treatment", "visitors": 60000, "conversions": 300},
    ],
}


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (_without_first_split(), "every stratum or none; missing for: 'p1'"),
        (_payload(expected_split=[0.5, 0.5]), "top-level 'expected_split'"),
        (_split_and_share(), "Use only one"),
        (_first_split([0.9, 0.05, 0.05]), r"Stratum 'p1': expected_split length \(3\)"),
        (_first_split({"control": 0.9, "typo": 0.1}), "Stratum 'p1': .*typo"),
        (_first_split([0.9, 0]), "Stratum 'p1': .*positive"),
        (_shares(0.1), "give each stratum its own 'expected_split'"),
        (_payload(guardrails=[GUARDRAIL]), "guardrails cannot be combined"),
        (_payload(secondary_metrics=[SECONDARY]), "secondary_metrics cannot be combined"),
    ],
)
def test_rejected_input(payload: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        analyze(parse_payload(payload))


def test_expected_share_column_matches_json(tmp_path) -> None:
    table, payload = tmp_path / "ramp.csv", tmp_path / "ramp.json"
    table.write_text(CSV)
    payload.write_text(json.dumps(_payload()))
    args = ("--method", "fixed", "--recommend", "--no-config", "--experiment-name", "x")
    from_csv = run_cli("analyze", table, *args, "--columns", COLUMNS)
    from_json = run_cli("analyze", payload, *args)
    assert (from_csv.exit_code, from_json.exit_code) == (0, 0), from_csv.output
    csv_out, json_out = json.loads(from_csv.stdout), json.loads(from_json.stdout)
    roles = csv_out["analysis_settings"]["input_interpretation"]["column_roles"]
    assert roles["expected_share"] == "share"
    csv_hash, json_hash = (o.pop("analysis_settings")["input_hash"] for o in (csv_out, json_out))
    assert csv_hash == json_hash
    assert csv_out.pop("unmapped_columns") == []
    for out in (csv_out, json_out):
        out.pop("unmapped_columns", None)
        del out["unmapped_column_count"]
    assert csv_out == json_out


@pytest.mark.parametrize("source", ["csv", "json"])
def test_the_input_s_splits_win_over_the_config_split(tmp_path, source: str) -> None:
    (tmp_path / "pyproject.toml").write_text("[tool.abwise]\nexpected_split = [0.5, 0.5]\n")
    path = tmp_path / f"ramp.{source}"
    path.write_text(CSV if source == "csv" else json.dumps(_payload()))
    columns = ("--columns", COLUMNS) if source == "csv" else ()
    result = run_cli("analyze", path, "--method", "fixed", *columns, cwd=tmp_path)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["risk_flags"] == []


def test_expected_split_flag_cannot_replace_json_strata_splits(tmp_path) -> None:
    path = tmp_path / "ramp.json"
    path.write_text(json.dumps(_payload()))
    result = run_cli("analyze", path, "--method", "fixed", "--no-config", "--expected-split", "1,1")
    invoke_fails(result, 2, "--expected-split cannot be combined with strata[].expected_split")


def _share_csv(tmp_path, shares: list[float]) -> tuple[object, ...]:
    """The analyze arguments for two phases that both hold ``shares``, one arm each."""
    path = tmp_path / "shares.csv"
    rows = [f"{p},arm{i},1000,100,{s}\n" for p in ("p1", "p2") for i, s in enumerate(shares)]
    path.write_text("phase,arm,users,orders,share\n" + "".join(rows))
    return "analyze", path, "--method", "fixed", "--no-config", "--columns", COLUMNS


@pytest.mark.parametrize(
    "shares",
    [
        [0.9, 0.1],
        [90, 10],
        [99.5, 0.5],
        [0.33] * 3,
        [0.333] * 3,
        [33.3] * 3,
        [33] * 3,
        [0.17] * 6,
        [0.14] * 7,
    ],
)
def test_expected_shares_may_be_rounded(tmp_path, shares: list[float]) -> None:
    invoke_ok(*_share_csv(tmp_path, shares))


@pytest.mark.parametrize(
    ("shares", "total"),
    [
        ([0.1, 0.1], "0.2"),
        ([0.9, 0.9], "1.8"),
        ([10, 10], "20"),
        ([0.52, 0.52], "1.04"),
        ([1, 1], "2"),
        ([0.8, 0.1, 0.05], "0.95"),
        ([0.9, 10], "10.9"),
    ],
)
def test_expected_shares_must_add_up(tmp_path, shares: list[float], total: str) -> None:
    result = run_cli(*_share_csv(tmp_path, shares))
    message = f"Stratum 'p1': the expected_share= column 'share' adds up to {total}, not 1 or 100."
    invoke_fails(result, 1, message, "not the treatment share on every row")


def test_a_missing_arm_is_not_reported_as_a_bad_share_sum(tmp_path) -> None:
    path = tmp_path / "ramp.csv"
    path.write_text(CSV.replace("p2,treatment,50000,2650,0.5\n", ""))
    result = run_cli("analyze", path, "--method", "fixed", "--no-config", "--columns", COLUMNS)
    invoke_fails(result, 1, "Stratum 'p2' is missing variant(s): treatment")


AGGREGATED = "variant=arm,visitors=users,conversions=orders,expected_share=share"


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("--columns", AGGREGATED), "needs stratum="),
        (
            ("--columns", "variant=arm,outcome=orders,stratum=phase,expected_share=share"),
            "aggregated tables",
        ),
        (("--columns", COLUMNS, "--expected-split", "0.5,0.5"), "--expected-split"),
        (("--columns", COLUMNS, "--winsorize", "0.99"), "--winsorize"),
    ],
)
def test_rejected_column_combinations(tmp_path, args: tuple[str, ...], message: str) -> None:
    path = tmp_path / "ramp.csv"
    path.write_text(CSV)
    result = run_cli("analyze", path, "--method", "fixed", "--no-config", *args)
    invoke_fails(result, 2, message)


def test_state_stays_rejected(tmp_path) -> None:
    path, state = tmp_path / "ramp.csv", tmp_path / "state.json"
    path.write_text(CSV)
    result = run_cli(
        "analyze", path, "--method", "sequential", "--no-config", "--columns", COLUMNS,
        "--state", state,
    )  # fmt: skip
    invoke_fails(result, 2, "--state")
    assert not state.exists()

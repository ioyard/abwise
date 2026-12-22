"""Scale-aware Bayesian expected loss: ``max_relative_expected_loss`` (issue #34).

The relative threshold is a fraction of ``|control value|`` (the observed control rate, mean
or ratio), so the ship rule means the same thing for a 0.03% funnel and a $120 ARPU.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import Result
from conftest import arpu_variant, conversion_variants, run_cli

from abwise.engine import analyze, parse_payload
from abwise.planning import bayesian_duration_conversion


def _arpu_variants(n: int, means: tuple[float, ...], sd: float) -> list[dict[str, Any]]:
    names = ["control", *(f"v{i}" for i in range(1, len(means)))]
    return [
        arpu_variant(name, n, mean, sd, is_control=(i == 0))
        for i, (name, mean) in enumerate(zip(names, means, strict=True))
    ]


def _conversion_variants(n: int, conversions: tuple[int, int]) -> list[dict[str, Any]]:
    return conversion_variants((n, conversions[0]), (n, conversions[1]), treatment_name="v1")


# $120 ARPU, treatment +$2.70: P(win) ~0.965 but expected loss ~$0.02, far above the
# absolute default of 0.001 (a tenth of a cent) yet far below 1% of ARPU ($1.20).
ARPU_120_VARIANTS = _arpu_variants(20_000, (120.0, 122.7), 150.0)

# 0.03% funnel, 15 vs 26 conversions in 50k each: P(win) ~0.956 and expected loss ~0.75% of
# the baseline rate; the absolute default (0.001, >3x the baseline itself) never binds.
RARE_SMALL = _conversion_variants(50_000, (15, 26))
# Same baseline with far more data: expected loss ~0.16% of the baseline rate.
RARE_LARGE = _conversion_variants(300_000, (90, 118))


def _run(
    variants: list[dict[str, Any]], metric: str = "conversion_rate", **policy: Any
) -> dict[str, Any]:
    payload = {
        "method": "bayesian",
        "primary_metric": metric,
        "variants": variants,
        "decision_policy": {"enabled": True, **policy},
    }
    return analyze(parse_payload(payload)).to_dict()


def _action(result: dict[str, Any]) -> str:
    return result["recommendation"]["action"]


def _thresholds(result: dict[str, Any]) -> dict[str, Any]:
    return result["analysis_settings"]["decision_policy"]["thresholds"]


# --- the issue's two scenarios -------------------------------------------------------------


def test_arpu_120_borderline_ships_under_relative_threshold_only() -> None:
    absolute = _run(ARPU_120_VARIANTS, "arpu", max_expected_loss=0.001)
    default_arpu = _run(ARPU_120_VARIANTS, "arpu")
    relative = _run(ARPU_120_VARIANTS, "arpu", max_relative_expected_loss=0.01)

    assert _action(absolute) == "continue_collecting_data"
    assert _action(default_arpu) == "ship_v1"
    assert _action(relative) == "ship_v1"
    loss = relative["comparisons"][0]["expected_loss"]
    assert 0.001 < loss < 1.2


def test_rare_funnel_absolute_default_is_a_no_op_relative_threshold_binds() -> None:
    assert _action(_run(RARE_SMALL)) == "ship_v1"
    assert _action(_run(RARE_SMALL, max_relative_expected_loss=0.005)) == (
        "continue_collecting_data"
    )
    # With more data the same relative threshold is met.
    large = _run(RARE_LARGE, max_relative_expected_loss=0.005)
    assert _action(large) == "ship_v1"
    assert _thresholds(large)["max_expected_loss"] == pytest.approx(0.005 * 90 / 300_000)


# --- sign & multi-arm baseline -------------------------------------------------------------


def test_negative_control_value_uses_its_magnitude() -> None:
    # Net-refund metric: control mean -120 (losses), treatment less negative.
    result = _run(
        _arpu_variants(20_000, (-120.0, -117.3), 150.0), "arpu", max_relative_expected_loss=0.01
    )
    assert _thresholds(result)["max_expected_loss"] == pytest.approx(1.2)
    assert _action(result) == "ship_v1"


def test_multi_arm_uses_the_single_control_as_baseline() -> None:
    result = _run(
        _arpu_variants(20_000, (120.0, 122.7, 119.0), 150.0),
        "arpu",
        max_relative_expected_loss=0.01,
    )
    assert _thresholds(result)["max_expected_loss"] == pytest.approx(1.2)
    assert _action(result) == "ship_v1"


# --- control value of 0 --------------------------------------------------------------------


def test_zero_control_conversions_never_ship_and_say_why() -> None:
    result = _run(_conversion_variants(5_000, (0, 40)), max_relative_expected_loss=0.01)
    rec = result["recommendation"]
    assert rec["action"] == "continue_collecting_data"
    assert "relative_expected_loss_undefined" in rec["risk_flags"]
    assert "relative_expected_loss_undefined" in result["risk_flags"]
    assert "control value is 0" in rec["rationale"]
    assert _thresholds(result)["max_expected_loss"] is None
    assert _thresholds(result)["expected_loss_threshold"] == "relative"


def test_zero_control_does_not_block_a_do_not_ship_verdict() -> None:
    result = _run(
        [
            {
                "name": "control",
                "is_control": True,
                "visitors": 5_000,
                "revenue_sum": 0.0,
                "revenue_sum_squares": 20_000.0,
            },
            {
                "name": "v1",
                "visitors": 5_000,
                "revenue_sum": -2_000.0,
                "revenue_sum_squares": 22_000.0,
            },
        ],
        "arpu",
        max_relative_expected_loss=0.01,
    )
    assert _action(result) == "do_not_ship"


# --- validation and mutual exclusion -------------------------------------------------------


def test_payload_rejects_both_thresholds() -> None:
    with pytest.raises(ValueError, match="not both"):
        _run(RARE_SMALL, max_expected_loss=0.001, max_relative_expected_loss=0.01)


@pytest.mark.parametrize("bad", [-0.01, float("nan"), "0.01"])
def test_rejects_invalid_relative_threshold(bad: Any) -> None:
    with pytest.raises(ValueError, match="max_relative_expected_loss"):
        _run(RARE_SMALL, max_relative_expected_loss=bad)


# --- CLI: analyze --------------------------------------------------------------------------


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "arpu.json").write_text(
        json.dumps({"primary_metric": "arpu", "variants": ARPU_120_VARIANTS}),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _invoke(*args: str) -> Result:
    argv = list(args)
    if argv[0] == "analyze" and "--method" not in argv:
        argv += ["--method", "bayesian"]  # expected loss is a Bayesian rule
    return run_cli(*argv)


def _cli_thresholds(*args: str) -> dict[str, Any]:
    result = _invoke("analyze", *args)
    assert result.exit_code == 0, result.output
    out = json.loads(result.stdout)
    return {**_thresholds(out), "action": out["recommendation"]["action"]}


def test_cli_flag_applies_relative_threshold_and_implies_recommend(workdir: Path) -> None:
    t = _cli_thresholds(
        "arpu.json", "--primary-metric", "arpu", "--max-relative-expected-loss", "0.01"
    )
    assert t["expected_loss_threshold"] == "relative"
    assert t["max_expected_loss"] == pytest.approx(1.2)
    assert t["action"] == "ship_v1"


def test_cli_rejects_both_flags_with_usage_error(workdir: Path) -> None:
    result = _invoke(
        "analyze", "arpu.json", "--max-expected-loss", "0.5", "--max-relative-expected-loss", "0.01"
    )
    assert result.exit_code == 2
    assert "not both" in result.output


def test_cli_rejects_relative_flag_for_frequentist_methods(workdir: Path) -> None:
    result = _invoke(
        "analyze", "arpu.json", "--method", "fixed", "--max-relative-expected-loss", "0.01"
    )
    assert result.exit_code == 2
    assert "--max-relative-expected-loss" in result.output


def test_cli_pyproject_relative_threshold(workdir: Path) -> None:
    (workdir / "pyproject.toml").write_text(
        "[tool.abwise.decision_policy]\nenabled = true\nmax_relative_expected_loss = 0.01\n",
        encoding="utf-8",
    )
    t = _cli_thresholds("arpu.json", "--primary-metric", "arpu")
    assert t["expected_loss_threshold"] == "relative"
    assert t["action"] == "ship_v1"


def test_cli_pyproject_with_both_is_an_error(workdir: Path) -> None:
    (workdir / "pyproject.toml").write_text(
        "[tool.abwise.decision_policy]\nenabled = true\nmax_expected_loss = 0.5\n"
        "max_relative_expected_loss = 0.01\n",
        encoding="utf-8",
    )
    result = _invoke("analyze", "arpu.json")
    assert result.exit_code == 1
    assert "pyproject.toml" in result.output and "not both" in result.output
    # --no-config is the documented escape hatch.
    assert _invoke("analyze", "arpu.json", "--no-config").exit_code == 0


@pytest.mark.parametrize(
    ("config_key", "flag", "expected_kind"),
    [
        ("max_relative_expected_loss = 0.01", "--max-expected-loss", "absolute"),
        ("max_expected_loss = 0.5", "--max-relative-expected-loss", "relative"),
    ],
)
def test_cli_flag_replaces_the_other_threshold_from_config(
    workdir: Path, config_key: str, flag: str, expected_kind: str
) -> None:
    (workdir / "pyproject.toml").write_text(
        f"[tool.abwise.decision_policy]\nenabled = true\n{config_key}\n", encoding="utf-8"
    )
    t = _cli_thresholds("arpu.json", "--primary-metric", "arpu", flag, "0.02")
    assert t["expected_loss_threshold"] == expected_kind


def test_cli_flag_replaces_the_other_threshold_from_input_file(workdir: Path) -> None:
    payload = {
        "primary_metric": "arpu",
        "variants": ARPU_120_VARIANTS,
        "decision_policy": {"max_expected_loss": 0.5},
    }
    (workdir / "abs.json").write_text(json.dumps(payload), encoding="utf-8")
    t = _cli_thresholds("abs.json", "--max-relative-expected-loss", "0.01")
    assert t["expected_loss_threshold"] == "relative"


# --- duration planning ---------------------------------------------------------------------


def test_conversion_plan_applies_relative_threshold_to_planned_baseline() -> None:
    common: dict[str, Any] = {
        "baseline_rate": 0.04,
        "relative_mde": 0.08,
        "daily_total_traffic": 20_000,
        "max_days": 30,
    }
    relative = bayesian_duration_conversion(**common, max_relative_expected_loss=0.005)
    absolute = bayesian_duration_conversion(**common, max_expected_loss=0.005 * 0.04)
    assert relative.estimated_days == absolute.estimated_days
    assert relative.assumptions["max_expected_loss"] == pytest.approx(0.0002)
    assert relative.assumptions["max_relative_expected_loss"] == 0.005
    assert relative.assumptions["expected_loss_threshold"] == "relative"
    assert absolute.assumptions["expected_loss_threshold"] == "absolute"
    assert absolute.assumptions["max_relative_expected_loss"] is None


def test_duration_cli_rejects_both_flags(workdir: Path) -> None:
    result = _invoke(
        "duration",
        "--method",
        "bayesian",
        "--baseline-rate",
        "0.04",
        "--relative-mde",
        "0.08",
        "--daily-traffic",
        "20000",
        "--max-expected-loss",
        "0.001",
        "--max-relative-expected-loss",
        "0.01",
    )
    assert result.exit_code == 2
    assert "not both" in result.output


def test_duration_flag_replaces_the_other_threshold_from_input_file(workdir: Path) -> None:
    (workdir / "plan.json").write_text(
        json.dumps(
            {
                "method": "bayesian",
                "baseline_rate": 0.04,
                "relative_mde": 0.08,
                "daily_traffic": 20_000,
                "max_days": 10,
                "max_expected_loss": 0.001,
            }
        ),
        encoding="utf-8",
    )
    result = _invoke("duration", "--input", "plan.json", "--max-relative-expected-loss", "0.01")
    assert result.exit_code == 0, result.output
    assumptions = json.loads(result.stdout)["assumptions"]
    assert assumptions["expected_loss_threshold"] == "relative"
    assert assumptions["max_expected_loss"] == pytest.approx(0.0004)

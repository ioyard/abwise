"""``--primary-direction decrease`` (#618): a lower primary metric is better.

The decision logic is checked by symmetry: ``decrease`` on a metric must decide as the default does
on the negated metric. The Beta posterior probability comes from a normal approximation written
out here.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from conftest import invoke_fails, invoke_ok, run_cli
from test_schema import validate_json_schema

from abwise.schemas import get_schema

METHODS = ("fixed", "sequential", "bayesian")
SD = 8.0


def _arpu(name: str, n: int, mean: float, sign: int) -> dict:
    return {
        "name": name,
        "is_control": name == "control",
        "visitors": n,
        "revenue_sum": sign * n * mean,
        "revenue_sum_squares": SD**2 * (n - 1) + n * mean**2,
    }


def _payload(method: str, strata: dict[str, dict[str, float]], sign: int, **extra) -> str:
    """Two strata of 20,000 visitors per arm; ``sign=-1`` negates the metric."""
    rows: list[dict] = [
        {"name": s, "variants": [_arpu(arm, 20000, mean, sign) for arm, mean in means.items()]}
        for s, means in strata.items()
    ]
    pooled = [
        {
            **arm,
            **{
                field: sum(row["variants"][i][field] for row in rows)
                for field in ("visitors", "revenue_sum", "revenue_sum_squares")
            },
        }
        for i, arm in enumerate(rows[0]["variants"])
    ]
    policy = {"enabled": True, "must_not_break_strata": ["ios"]}
    data = {"method": method, "primary_metric": "arpu", "variants": pooled, "strata": rows}
    return json.dumps({**data, "decision_policy": policy, **extra})


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    ("ios", "expected"),
    [
        # Minutes to deliver, control 10. On android A is 0.5 faster, B 2.5 faster and C slower.
        ({"control": 10.0, "A": 9.5, "B": 10.6, "C": 10.7}, "ship_A"),  # B wins pooled, slows ios
        ({"control": 10.0, "A": 9.5, "B": 9.2, "C": 10.7}, "ship_B"),
    ],
)
def test_decrease_decides_as_the_default_does_on_the_negated_metric(
    method: str, ios: dict[str, float], expected: str
) -> None:
    strata = {"android": {"control": 10.0, "A": 9.5, "B": 7.5, "C": 10.7}, "ios": ios}
    lower = invoke_ok(
        "analyze", "-", stdin=_payload(method, strata, 1, primary_direction="decrease")
    )
    mirror = invoke_ok("analyze", "-", stdin=_payload(method, strata, -1))

    assert validate_json_schema(lower, get_schema("analyze-output")) == []
    assert lower["recommendation"]["action"] == expected
    assert mirror["recommendation"]["action"] == expected
    assert lower["risk_flags"] == mirror["risk_flags"]
    assert lower["stratified"]["regressions"] == mirror["stratified"]["regressions"]
    for ours, theirs in zip(lower["comparisons"], mirror["comparisons"], strict=True):
        assert ours["absolute_lift"] == pytest.approx(-theirs["absolute_lift"])
        assert ours["ci_low"] == pytest.approx(-theirs["ci_high"], abs=0.01)
        assert ours["p_value"] == pytest.approx(theirs["p_value"])
        for field in (
            "probability_beats_control",
            "expected_loss",
            "probability_best",
            "multi_arm_expected_loss",
        ):
            assert ours[field] == pytest.approx(theirs[field], abs=0.01), field


def _csv(path: Path, **conversions: int) -> Path:
    rows = [f"{name},50000,{count}" for name, count in conversions.items()]
    path.write_text("\n".join(["variant,visitors,conversions", *rows]) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("method", METHODS)
def test_a_rise_in_churn_is_rolled_back_and_reported_as_harm(tmp_path: Path, method: str) -> None:
    args = ["analyze", _csv(tmp_path / "churn.csv", control=3000, treatment=3450)]
    args += ["--method", method, "--recommend"]
    default = invoke_ok(*args)
    explicit = invoke_ok(*args, "--primary-direction", "increase")
    lower = invoke_ok(*args, "--primary-direction", "decrease")

    assert default["recommendation"]["action"] == "ship_treatment"
    stop = "stop_and_rollback" if method == "sequential" else "do_not_ship"
    assert lower["recommendation"]["action"] == stop
    assert lower["analysis_settings"]["primary_direction"] == "decrease"
    hashes = [out["analysis_settings"]["input_hash"] for out in (default, explicit, lower)]
    assert hashes[0] == hashes[1] != hashes[2]

    report = run_cli(*args, "--primary-direction", "decrease", "--text").stdout
    assert "lower is better" in report
    assert "positive" not in report


def test_near_tie_probability_is_the_chance_of_a_lower_rate(tmp_path: Path) -> None:
    path = _csv(tmp_path / "churn.csv", control=3000, treatment=2950)
    args = ("--method", "bayesian", "--primary-direction", "decrease", "--recommend")
    out = invoke_ok("analyze", path, *args)
    advice = out["recommendation"]["next_best_action"]
    assert "set --rope to the smallest drop worth shipping" in advice
    assert "duration --method bayesian --primary-direction decrease" in advice

    def mean_var(x: int) -> tuple[float, float]:
        mean = (1 + x) / 50002
        return mean, mean * (1 - mean) / 50003

    (mc, vc), (mt, vt) = mean_var(3000), mean_var(2950)
    lower = 0.5 * math.erfc(-(mc - mt) / math.sqrt(2 * (vc + vt)))
    assert out["comparisons"][0]["probability_beats_control"] == pytest.approx(lower, abs=0.01)


def test_guardrails_and_secondary_metrics_keep_their_own_direction() -> None:
    arms = [
        {"name": "control", "visitors": 50000, "conversions": 3000, "is_control": True},
        {"name": "treatment", "visitors": 50000, "conversions": 2600, "is_control": False},
    ]
    metric = {"metric": "conversion_rate", "variants": arms}
    payload = {
        "method": "bayesian",
        "primary_direction": "decrease",
        "variants": arms,
        "secondary_metrics": [{"name": "signup", **metric}],
        "guardrails": [{"name": "retention", "direction": "increase", **metric}],
    }
    out = invoke_ok("analyze", "-", stdin=json.dumps(payload))
    assert out["comparisons"][0]["probability_beats_control"] > 0.99
    secondary = out["secondary_metrics"][0]["comparisons"][0]
    assert secondary["probability_beats_control"] < 0.01
    assert out["guardrails"][0]["passed"] is False


def _means(method: str, sign: int, *means: float, n: Any = 20000, **extra: Any) -> str:
    names = ("control", "A", "B")
    arms = [_arpu(name, n, mean, sign) for name, mean in zip(names, means, strict=False)]
    data = {"method": method, "primary_metric": "arpu", "variants": arms}
    return json.dumps({**data, "decision_policy": {"enabled": True}, **extra})


FLIPPED = {"above_rope": "below_rope", "below_rope": "above_rope"}


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("field", ["rope", "relative_rope"])
@pytest.mark.parametrize(
    ("means", "statuses", "shipped"),
    [
        # Minutes to deliver, control 10. A drop of 0.5 is worth shipping, a rise of 0.6 is harm.
        ((10.0, 9.0, 10.95), ["below_rope", "above_rope"], "A"),
        ((10.0, 9.4, 11.5), ["inconclusive", "above_rope"], "A"),  # the estimate clears 0.5
        ((10.0, 9.6, 9.98), ["inconclusive", "equivalent"], None),
        ((10.0, 9.97, 10.5), ["equivalent", "futile"], None),
    ],
)
def test_a_rope_under_decrease_mirrors_the_default(
    method: str, field: str, means: tuple[float, ...], statuses: list[str], shipped: str | None
) -> None:
    scale = 1.0 if field == "rope" else 0.1
    ours, theirs = [-0.5 * scale, 0.6 * scale], [-0.6 * scale, 0.5 * scale]
    lower = invoke_ok(
        "analyze",
        "-",
        stdin=_means(method, 1, *means, primary_direction="decrease", **{field: ours}),
    )
    mirror = invoke_ok("analyze", "-", stdin=_means(method, -1, *means, **{field: theirs}))

    assert validate_json_schema(lower, get_schema("analyze-output")) == []
    assert [c["rope_status"] for c in lower["comparisons"]] == statuses
    mirrored = [c["rope_status"] for c in mirror["comparisons"]]
    assert mirrored == [FLIPPED.get(s, s) for s in statuses]
    action = lower["recommendation"]["action"]
    assert action == mirror["recommendation"]["action"]
    assert action.removeprefix("ship_") == shipped if shipped else "ship" not in action[:4]
    assert lower["risk_flags"] == mirror["risk_flags"]
    if method == "bayesian":
        for one, other in zip(lower["comparisons"], mirror["comparisons"], strict=True):
            below = one["probability_below_rope"]
            assert below == pytest.approx(other["probability_above_rope"], abs=0.02)


def test_a_flat_churn_test_is_reported_as_ruling_out_a_drop(tmp_path: Path) -> None:
    path = _csv(tmp_path / "churn.csv", control=3000, treatment=3100)
    args = ("--method", "fixed", "--primary-direction", "decrease", "--recommend")
    args = ("analyze", path, *args, "--rope=-0.004,0")
    out = invoke_ok(*args)
    assert out["comparisons"][0]["rope_status"] == "futile"
    assert "extends below the lower bound of ROPE [-0.004, 0]" in out["recommendation"]["rationale"]
    report = run_cli(*args, "--text").stdout
    assert "no meaningful drop" in report
    assert "rules out a drop beyond -0.4 pp" in report


@pytest.mark.parametrize("method", ["fixed", "sequential"])
@pytest.mark.parametrize(
    ("means", "fixed_action"),
    [
        ((10.0, 10.02, 9.98), "ship_B"),  # the lowest of two non-inferior arms
        ((10.0, 10.45, 10.6), "do_not_ship"),
    ],
)
def test_a_non_inferiority_margin_under_decrease_decides_on_the_upper_bound(
    method: str, means: tuple[float, ...], fixed_action: str
) -> None:
    margin = {"non_inferiority_margin": 0.05, "n": 60000}
    lower = invoke_ok(
        "analyze", "-", stdin=_means(method, 1, *means, primary_direction="decrease", **margin)
    )
    mirror = invoke_ok("analyze", "-", stdin=_means(method, -1, *means, **margin))
    assert validate_json_schema(lower, get_schema("analyze-output")) == []
    rec, theirs = lower["recommendation"], mirror["recommendation"]
    assert rec["action"] == theirs["action"]
    assert rec["risk_flags"] == theirs["risk_flags"]
    if method == "fixed":
        assert rec["action"] == fixed_action
        assert rec["evidence"]["kind"] == "relative_ci_high"
        assert "upper bound" in rec["rationale"]
        assert "the margin of +5.00%" in rec["rationale"]
    for ours, other in zip(lower["comparisons"], mirror["comparisons"], strict=True):
        verdict = ours["non_inferiority"]
        assert verdict["deciding_bound"] == ours["relative_ci_high"]
        assert verdict["non_inferior"] is other["non_inferiority"]["non_inferior"]


def test_a_non_inferiority_loss_stays_a_rollback_across_looks(tmp_path: Path) -> None:
    def look(sign: int, n: int, mean: float) -> dict:
        extra = {"primary_direction": "decrease"} if sign == 1 else {}
        payload = _means("sequential", sign, 10.0, mean, n=n, non_inferiority_margin=0.05, **extra)
        state = tmp_path / f"state{sign}.json"
        out = invoke_ok("analyze", "-", "--state", state, stdin=payload)
        assert validate_json_schema(out, get_schema("analyze-output")) == []
        return out

    seen = []
    # Non-inferior at look 1, then a rise whose whole interval is beyond the margin.
    for n, mean in ((60000, 9.9), (120000, 11.0), (180000, 10.7)):
        lower, mirror = look(1, n, mean), look(-1, n, mean)
        verdicts = [out["comparisons"][0]["non_inferiority"] for out in (lower, mirror)]
        assert verdicts[0]["non_inferior"] is verdicts[1]["non_inferior"]
        assert verdicts[0]["non_inferior_look"] == verdicts[1]["non_inferior_look"]
        action = lower["recommendation"]["action"]
        assert action == mirror["recommendation"]["action"]
        seen.append((action, verdicts[0]["non_inferior_look"]))
    assert seen == [("ship_A", 1), ("stop_and_rollback", None), ("stop_and_rollback", None)]


def test_a_rope_that_calls_no_drop_meaningful_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    path = _csv(tmp_path / "churn.csv", control=3000, treatment=2600)
    args = ("analyze", path, "--method", "fixed", "--primary-direction", "decrease")
    invoke_fails(run_cli(*args, "--rope=0,0.004"), 1, "--rope requires LOW < 0 <= HIGH")

    (tmp_path / "pyproject.toml").write_text("[tool.abwise]\nrelative_rope = [0, 0.02]\n")
    invoke_fails(run_cli(*args), 1, "low < 0 <= high", "This relative_rope is set in")

    (tmp_path / "pyproject.toml").write_text('[tool.abwise]\nprimary_direction = "decrease"\n')
    out = invoke_ok(*args[:4], "--rope=-0.004,0")
    assert out["analysis_settings"]["rope"] == [-0.004, 0.0]


def test_a_lower_p90_is_reported_as_an_improvement(tmp_path: Path) -> None:
    rows = [
        f"{arm},{value * k}" for arm, k in (("control", 1), ("fast", 0.8)) for value in range(2000)
    ]
    path = tmp_path / "latency.csv"
    path.write_text("\n".join(["variant,outcome", *rows]) + "\n", encoding="utf-8")
    args = ("analyze", path, "--method", "fixed", "--primary-metric", "quantile")
    args += ("--quantile", "0.9")
    default = invoke_ok(*args)
    lower = invoke_ok(*args, "--primary-direction", "decrease")
    assert lower["comparisons"] == default["comparisons"]
    assert lower["comparisons"][0]["absolute_lift"] < 0
    report = run_cli(*args, "--primary-direction", "decrease", "--text").stdout
    assert "Statistically significant improvement (a drop) for `fast`" in report
    failed = run_cli(*args, "--primary-direction", "decrease", "--recommend")
    invoke_fails(failed, 2, "no recommendation for a quantile")


def test_a_bayesian_plan_for_a_drop_takes_the_time_of_its_mirror(tmp_path: Path) -> None:
    def plan(rate: float, mde: float, *args: str) -> dict:
        plan = ("--absolute-mde", mde, "--daily-traffic", 4000)
        return invoke_ok("duration", "--method", "bayesian", "--baseline-rate", rate, *plan, *args)

    lower = plan(0.3, -0.02, "--primary-direction", "decrease")
    assert validate_json_schema(lower, get_schema("duration-output")) == []
    assert lower["assumptions"]["primary_direction"] == "decrease"
    assert lower["estimated_days"] == pytest.approx(plan(0.7, 0.02)["estimated_days"], abs=1)

    base = ("duration", "--method", "bayesian", "--baseline-rate", "0.3", "--daily-traffic", "4000")
    invoke_fails(run_cli(*base, "--absolute-mde=-0.02"), 1, "--primary-direction decrease")
    rise = run_cli(*base, "--absolute-mde=0.02", "--primary-direction", "decrease")
    invoke_fails(rise, 1, "raises the treatment")


def test_the_sequential_note_for_a_drop_gives_a_command_that_ends_a_flat_test(
    tmp_path: Path,
) -> None:
    plan = ("--baseline-rate", "0.06", "--relative-mde=-0.05", "--daily-traffic", "50000")
    note = invoke_ok("duration", "--method", "sequential", *plan)["diagnostics"]["note"]
    advice = "--primary-direction decrease --recommend --relative-rope BOUND"
    assert advice in note
    path = _csv(tmp_path / "churn.csv", control=3000, treatment=3010)
    path.write_text(path.read_text().replace("50000", "5000000").replace("30", "3000"))
    flags = advice.replace("BOUND", "0.04").split()
    out = invoke_ok("analyze", path, "--method", "sequential", *flags)
    assert out["recommendation"]["action"] == "do_not_ship"


def test_validate_only_prints_the_direction(tmp_path: Path) -> None:
    path = _csv(tmp_path / "churn.csv", control=3000, treatment=2600)
    args = ("--method", "fixed", "--primary-direction", "decrease", "--validate-only")
    out = invoke_ok("analyze", path, *args)
    assert out["primary_direction"] == "decrease"
    assert validate_json_schema(out, get_schema("validate-output")) == []


@pytest.mark.parametrize("method", ["sequential", "group-sequential", "bayesian"])
def test_a_state_file_keeps_its_direction_and_an_old_one_means_increase(
    tmp_path: Path, method: str
) -> None:
    state = tmp_path / "state.json"
    first = _csv(tmp_path / "churn.csv", control=300, treatment=290)
    args = ["--method", method, "--experiment-name", "churn", "--state", state]
    if method == "group-sequential":
        args += ["--max-n-total", "400000"]
    invoke_ok("analyze", first, *args)
    recorded = json.loads(state.read_text(encoding="utf-8"))
    assert recorded.pop("primary_direction") == "increase"
    state.write_text(json.dumps(recorded), encoding="utf-8")  # as written before #618

    assert invoke_ok("analyze", first, *args)["analysis_settings"]["replayed_look"] is True
    before = state.read_text(encoding="utf-8")
    turned = ("analyze", first, *args, "--primary-direction", "decrease")
    route = {
        "sequential": "this file's sequential_tau as --sequential-tau",
        "group-sequential": "replay every look in order into a new state file with "
        "--primary-direction decrease --max-n-total 400000 --spending obrien-fleming",
        "bayesian": "start a new state file",
    }[method]
    listed = "primary_direction: 'increase' in the state file, 'decrease' now"
    invoke_fails(run_cli(*turned), 1, listed, route)

    # A config value must not add "pass --no-config": that would go back to the recorded direction.
    config = tmp_path / "pyproject.toml"
    config.write_text('[tool.abwise]\nprimary_direction = "decrease"\n', encoding="utf-8")
    from_config = run_cli("analyze", first, *args, cwd=tmp_path)
    invoke_fails(from_config, 1, listed, route, f"set in [tool.abwise] in {config}.")
    assert "--no-config" not in from_config.stderr
    assert "override it" not in from_config.stderr

    forced = 2 if method == "group-sequential" else 1
    invoke_fails(run_cli(*turned, "--force"), forced, "--force")
    assert state.read_text(encoding="utf-8") == before

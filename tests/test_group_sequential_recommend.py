"""``--recommend`` at each look of a ``--method group-sequential`` test (issue #299)."""

from __future__ import annotations

import functools
import json
import math
from pathlib import Path

import numpy as np
import pytest
from conftest import invoke_fails, invoke_ok, run_cli
from test_group_sequential import DAYS, RAMP, forget_splits, run_look, run_look_ok, write_arms
from test_schema import validate_json_schema

from abwise import group_sequential
from abwise.engine import analyze
from abwise.group_sequential import GroupSequentialHistory
from abwise.models import AnalysisInput, DecisionPolicy, VariantInput
from abwise.schemas import get_schema

Arms = dict[str, tuple[int, int]]


def recommend(
    tmp_path: Path, looks: list[Arms], max_n_total: int, *flags: str, fields: dict | None = None
) -> list[dict]:
    """Each look's output. Every look expects the split it has, unless ``fields`` says otherwise."""
    out = []
    for number, arms in enumerate(looks, 1):
        split = {"expected_split": [n for n, _ in arms.values()]}
        data = write_arms(tmp_path / f"{number}.json", arms, **{**split, **(fields or {})})
        plan = ("--max-n-total", str(max_n_total)) if number == 1 else ()
        out.append(run_look_ok(tmp_path, data, *plan, "--recommend", *flags))
        forget_splits(tmp_path)
        assert validate_json_schema(out[-1], get_schema("analyze-output")) == []
    return out


def actions(outputs: list[dict]) -> list[str]:
    return [out["recommendation"]["action"] for out in outputs]


KEEP_GOING, KEEP_CONTROL = "continue_collecting_data", "do_not_ship"


def test_a_crossing_ships_and_says_guardrails_were_not_tested(tmp_path: Path) -> None:
    outputs = [run_look_ok(tmp_path, d, "--max-n-total", "72000", "--recommend") for d in DAYS]
    assert actions(outputs) == [KEEP_GOING, "ship_new_checkout", "ship_new_checkout"]
    first, crossed, carried = (out["recommendation"] for out in outputs)
    assert "24,000 of 72,000 planned visitors" in first["next_best_action"]
    assert crossed["evidence"] == {
        "kind": "repeated_p_value",
        "value": outputs[1]["comparisons"][0]["p_value"],
    }
    for rec in (crossed, carried):
        assert "Statistical guardrails were not tested" in rec["rationale"]
        assert "every guardrail passes in a --method sequential run" in rec["next_best_action"]
        assert "at look 2" in rec["rationale"]


FLAT: list[Arms] = [
    {"control": (5000, 500), "t": (5000, 510)},
    {"control": (9990, 999), "t": (9990, 1012)},
    {"control": (12000, 1200), "t": (12000, 1215)},
]


def test_an_uncrossed_test_ends_at_or_past_the_planned_maximum(tmp_path: Path) -> None:
    outputs = recommend(tmp_path, FLAT, 20000)
    # 19,980 of 20,000 visitors is not the final look. 24,000 is past it.
    assert actions(outputs) == [KEEP_GOING, KEEP_GOING, KEEP_CONTROL]
    last = outputs[-1]["recommendation"]
    assert "inconclusive, not as no effect" in last["rationale"]
    assert "do not re-run its data with another method" in last["next_best_action"]


@pytest.mark.parametrize(
    ("first", "later", "max_n_total", "expected"),
    [
        # Crossed as a gain, but the later lift is a loss: never shipped.
        ((1000, 200), (2000, 290), 8000, ["ship_t", KEEP_GOING]),
        ((1000, 200), (2000, 290), 4000, ["ship_t", KEEP_CONTROL]),
        # Crossed as a loss: a later positive lift does not turn it into a win.
        ((1000, 40), (2000, 310), 8000, ["stop_and_rollback"] * 2),
        ((1000, 40), (2000, 310), 4000, ["stop_and_rollback"] * 2),
    ],
)
def test_the_first_crossing_sets_the_direction(
    tmp_path: Path,
    first: tuple[int, int],
    later: tuple[int, int],
    max_n_total: int,
    expected: list[str],
) -> None:
    looks: list[Arms] = [
        {"control": (1000, 100), "t": first},
        {"control": (2000, 300), "t": later},
    ]
    outputs = recommend(tmp_path, looks, max_n_total)
    assert outputs[1]["comparisons"][0]["significant"] is True
    assert actions(outputs) == expected


# Look 1 crosses as a gain. Look 2 crosses as a loss, and look 3's estimate is flat again.
GAIN_THEN_LOSS: list[Arms] = [
    {"control": (5000, 500), "B": (5000, 700)},
    {"control": (20000, 2400), "B": (20000, 1900)},
    {"control": (25000, 2900), "B": (25000, 2895)},
]


@pytest.mark.parametrize("direction", ["increase", "decrease"])
def test_a_loss_proven_after_a_gain_is_rolled_back(tmp_path: Path, direction: str) -> None:
    looks = GAIN_THEN_LOSS
    if direction == "decrease":
        looks = [{arm: (n, n - x) for arm, (n, x) in look.items()} for look in looks]
    outputs = recommend(tmp_path, looks, 60_000, "--primary-direction", direction)
    assert actions(outputs) == ["ship_B", "stop_and_rollback", "stop_and_rollback"]
    assert "at look 2" in outputs[2]["recommendation"]["rationale"]
    report = run_look(
        tmp_path, tmp_path / "3.json", "--recommend", "--primary-direction", direction, "--text"
    ).output
    assert "Stop and roll back — `B`" in report
    assert "at look 2 for `B`" in report


@pytest.mark.parametrize(
    ("looks", "deciding"),
    [
        # The gain at look 1 has the smaller p-value, then the gain at look 2 does.
        (
            [
                {"control": (5000, 500), "B": (5000, 800)},
                {"control": (20000, 2400), "B": (20000, 2220)},
            ],
            1,
        ),
        (
            [
                {"control": (5000, 700), "B": (5000, 500)},
                {"control": (20000, 1900), "B": (20000, 2400)},
            ],
            0,
        ),
    ],
)
def test_a_rollback_quotes_the_p_value_of_the_loss(
    tmp_path: Path, looks: list[Arms], deciding: int
) -> None:
    outputs = recommend(tmp_path, looks, 60_000)
    own = [
        out["analysis_settings"]["group_sequential"]["repeated_p_values"]["B"] for out in outputs
    ]
    assert own[deciding] > own[1 - deciding]
    rec = outputs[1]["recommendation"]
    assert rec["action"] == "stop_and_rollback"
    assert rec["evidence"] == {"kind": "repeated_p_value", "value": own[deciding]}
    note = "B crossed as an improvement at look 1, but its later loss overrides that."
    assert (note in rec["rationale"]) == (deciding == 1)
    report = run_look(tmp_path, tmp_path / "2.json", "--recommend", "--text").output
    [evidence] = [x for x in report.splitlines() if x.startswith("- **Evidence**")]
    assert f"repeated p = {own[deciding]:.4f}" in evidence


@pytest.mark.parametrize("flags", [(), ("--recommend",)])
def test_a_look_with_a_broken_split_does_not_override_a_gain_in_the_report(
    tmp_path: Path, flags: tuple[str, ...]
) -> None:
    looks: list[Arms] = [
        {"control": (5000, 500), "B": (5000, 700)},
        {"control": (12000, 1700), "B": (9000, 900)},
    ]
    for number, arms in enumerate(looks, 1):
        data = write_arms(tmp_path / f"{number}.json", arms)
        report = run_look(tmp_path, data, "--max-n-total", "60000", *flags, "--text").output
    [evidence] = [x for x in report.splitlines() if x.startswith("- **Evidence**")]
    assert "crossed the upper boundary at look 1" in evidence
    assert "significant positive lift" in evidence


def test_a_crossing_at_a_look_with_a_broken_split_does_not_end_the_test(tmp_path: Path) -> None:
    data = write_arms(tmp_path / "1.json", {"control": (12000, 1200), "B": (9000, 1400)})
    report = run_look(tmp_path, data, "--max-n-total", "60000", "--recommend", "--text").output
    assert "investigate data quality first" in report
    assert "crossed the boundary at look 1" in report
    assert "the test can stop" not in report


def test_the_replay_advice_repeats_the_plan(tmp_path: Path) -> None:
    plan = ("--spending", "pocock", "--planned-split", "control=1,t=1")
    first = write_arms(tmp_path / "1.json", {"control": (5000, 500), "t": (5000, 520)})
    run_look_ok(tmp_path, first, "--max-n-total", "60000", *plan)
    later = write_arms(tmp_path / "2.json", {"control": (20000, 1900), "t": (20000, 2400)})
    turned = run_look(tmp_path, later, "--primary-direction", "decrease")
    advice = "--max-n-total 60000 --spending pocock --planned-split control=1,t=1."
    invoke_fails(turned, 1, f"--primary-direction decrease {advice}")


def test_a_loss_proven_when_alpha_runs_out_stands_at_later_looks(tmp_path: Path) -> None:
    looks: list[Arms] = [
        {"control": (9000, 900), "t": (1000, 200)},
        {"control": (24000, 2400), "t": (16000, 1300)},
        {"control": (34000, 3400), "t": (26000, 2400)},
    ]
    outputs = recommend(tmp_path, looks, 100_000)
    assert outputs[2]["comparisons"][0]["ci_low"] is None
    assert actions(outputs) == ["ship_t", "stop_and_rollback", "stop_and_rollback"]


@pytest.mark.parametrize(
    ("d", "expected"), [((20000, 2410), KEEP_GOING), ((20000, 1900), "stop_and_rollback")]
)
def test_a_reversed_arm_is_rolled_back_only_with_the_others(
    tmp_path: Path, d: tuple[int, int], expected: str
) -> None:
    looks: list[Arms] = [
        {"control": (5000, 500), "B": (5000, 750), "D": (5000, 505)},
        {"control": (20000, 2400), "B": (20000, 1900), "D": d},
    ]
    outputs = recommend(tmp_path, looks, 90_000)
    assert actions(outputs) == ["ship_B", expected]
    # B crossed as an improvement at look 1, so "No treatment crossed" would be false.
    assert "No treatment crossed" not in outputs[1]["recommendation"]["rationale"]


def test_the_final_look_reports_each_arm(tmp_path: Path) -> None:
    looks: list[Arms] = [
        {"control": (5000, 500), "B": (5000, 750), "D": (5000, 505)},
        {"control": (20000, 2400), "B": (20000, 2390), "D": (20000, 2410)},
    ]
    last = recommend(tmp_path, looks, 60_000)[1]["recommendation"]
    assert last["action"] == KEEP_CONTROL
    assert "B crossed a boundary as an improvement" in last["rationale"]
    assert "Report D as inconclusive, not as no effect." in last["rationale"]


def test_alpha_spent_early_ends_the_test_unless_the_split_was_planned(tmp_path: Path) -> None:
    # Look 2 of the 10% to 50% ramp spends all alpha against the first look's split. Look 4 has
    # z = 3.15, which only the planned split leaves alpha for.
    for name, flags in (("first", ()), ("planned", ("--planned-split", "control=1,t=1"))):
        (tmp_path / name).mkdir()
        outputs = recommend(tmp_path / name, RAMP, 100_000, *flags)
        if name == "planned":
            assert actions(outputs) == [KEEP_GOING, KEEP_GOING, KEEP_GOING, "ship_t"]
            continue
        assert actions(outputs) == [KEEP_GOING, KEEP_CONTROL, KEEP_CONTROL, KEEP_CONTROL]
        for out in outputs[1:]:
            assert "alpha_spent_before_final_look" in out["recommendation"]["risk_flags"]
            assert "t (look 2), so no later look can reject" in out["recommendation"]["rationale"]


def test_a_crossing_still_ships_after_alpha_is_spent(tmp_path: Path) -> None:
    looks: list[Arms] = [
        {"control": (9000, 360), "t": (1000, 44)},
        {"control": (24000, 960), "t": (16000, 880)},
        {"control": (34000, 1360), "t": (26000, 1400)},
    ]
    # Look 3 has no interval of its own, so the ROPE is read from look 2's.
    outputs = recommend(tmp_path, looks, 100_000, "--rope", "0.005")
    assert outputs[2]["comparisons"][0]["rope_status"] == "undefined"
    assert actions(outputs) == [KEEP_GOING, "ship_t", "ship_t"]


@pytest.mark.parametrize(
    ("b", "c", "max_n_total", "expected"),
    [
        ((10000, 1300), (10000, 1400), 90000, "ship_C"),
        ((10000, 1300), (10000, 700), 90000, "ship_B"),
        ((10000, 700), (10000, 800), 90000, "stop_and_rollback"),
        ((10000, 700), (10000, 1010), 90000, KEEP_GOING),
        ((10000, 700), (10000, 1010), 30000, KEEP_CONTROL),
    ],
)
def test_several_treatments(
    tmp_path: Path, b: tuple[int, int], c: tuple[int, int], max_n_total: int, expected: str
) -> None:
    arms: Arms = {"control": (10000, 1000), "B": b, "C": c}
    [out] = recommend(tmp_path, [arms], max_n_total)
    assert out["recommendation"]["action"] == expected


def test_one_arm_out_of_alpha_does_not_end_the_test_for_the_other(tmp_path: Path) -> None:
    # B ramps from 5% to 25%, so it reaches its planned information at look 2. C does not.
    looks: list[Arms] = [
        {"control": (9000, 900), "B": (500, 50), "C": (9500, 950)},
        {"control": (12000, 1200), "B": (4000, 402), "C": (12500, 1255)},
    ]
    outputs = recommend(tmp_path, looks, 60_000)
    assert outputs[1]["risk_flags"] == ["alpha_spent_before_final_look"]
    assert actions(outputs) == [KEEP_GOING, KEEP_GOING]
    assert "for B (look 2)" in outputs[1]["recommendation"]["rationale"]


def test_a_stopped_arm_moves_the_final_look(tmp_path: Path) -> None:
    # 72,000 visitors were planned over three arms, so the two left finish at 48,000.
    looks: list[Arms] = [
        {"control": (8000, 400), "A": (8000, 405), "B": (8000, 330)},
        {"control": (16000, 800), "A": (16000, 810)},
        {"control": (24000, 1200), "A": (24000, 1210)},
    ]
    outputs = recommend(tmp_path, looks[:1], 72000)
    for number, arms in enumerate(looks[1:], 2):
        data = write_arms(tmp_path / f"{number}.json", arms)
        stop = ("--stopped-arm", "B") if number == 2 else ()
        outputs.append(run_look_ok(tmp_path, data, "--recommend", *stop))
    assert actions(outputs) == [KEEP_GOING, KEEP_GOING, KEEP_CONTROL]
    assert "32,000 of 48,000" in outputs[1]["recommendation"]["next_best_action"]


@pytest.mark.parametrize(
    ("looks", "rope", "max_n_total", "expected"),
    [
        # The repeated interval rules out +5 pp at the first look.
        (FLAT[:1], "0.05", 20000, [KEEP_CONTROL]),
        (FLAT[:1], "0.005", 20000, [KEEP_GOING]),
        # Look 2 spent all alpha, and its interval ruled out +1 pp.
        (RAMP[:3], "0.01", 100_000, [KEEP_GOING, KEEP_CONTROL, KEEP_CONTROL]),
        # Significant, with a lift of 1.5 pp and an interval that reaches past +2 pp.
        ([{"control": (10000, 1000), "t": (10000, 1150)}], "0.02", 40000, [KEEP_GOING]),
        ([{"control": (10000, 1000), "t": (10000, 1150)}], "0.02", 20000, [KEEP_CONTROL]),
        ([{"control": (10000, 1000), "t": (10000, 1150)}], "0.01", 20000, ["ship_t"]),
    ],
)
def test_rope_gates_by_the_sequential_rules(
    tmp_path: Path, looks: list[Arms], rope: str, max_n_total: int, expected: list[str]
) -> None:
    outputs = recommend(tmp_path, looks, max_n_total, "--rope", rope)
    assert actions(outputs) == expected


@pytest.mark.parametrize(
    ("treated", "increase", "decrease"),
    [
        (1200, "ship_t", "stop_and_rollback"),
        (800, "stop_and_rollback", "ship_t"),
        (1010, KEEP_GOING, KEEP_GOING),
    ],
)
def test_the_primary_direction_turns_the_verdict(
    tmp_path: Path, treated: int, increase: str, decrease: str
) -> None:
    for direction, expected in (("increase", increase), ("decrease", decrease)):
        (tmp_path / direction).mkdir()
        arms: Arms = {"control": (10000, 1000), "t": (10000, treated)}
        [out] = recommend(tmp_path / direction, [arms], 40000, "--primary-direction", direction)
        assert out["recommendation"]["action"] == expected


def test_a_decrease_that_reversed_is_not_shipped(tmp_path: Path) -> None:
    looks: list[Arms] = [
        {"control": (1000, 200), "t": (1000, 100)},
        {"control": (2000, 290), "t": (2000, 300)},
    ]
    outputs = recommend(tmp_path, looks, 4000, "--primary-direction", "decrease")
    assert actions(outputs) == ["ship_t", KEEP_CONTROL]


def test_a_broken_split_wins_over_a_crossing_and_its_look_does_not_count(tmp_path: Path) -> None:
    looks: list[Arms] = [
        {"control": (1000, 100), "t": (1300, 260)},
        {"control": (3000, 300), "t": (3000, 305)},
        {"control": (4000, 400), "t": (4600, 900)},
    ]
    outputs = recommend(tmp_path, looks, 8000, fields={"expected_split": [1, 1]})
    # Look 1 is past its boundary, and look 3 is the final look.
    assert actions(outputs) == [
        "investigate_data_quality",
        KEEP_GOING,
        "investigate_data_quality",
    ]


def test_a_guessed_control_wins_over_a_crossing(tmp_path: Path) -> None:
    table = "variant,visitors,conversions\nold,10000,1000\nnew,10000,1200\n"
    args = ("--method", "group-sequential", "--state", tmp_path / "s.json", "--no-config")
    out = invoke_ok("analyze", "-", *args, "--max-n-total", "20000", "--recommend", stdin=table)
    assert out["recommendation"]["action"] == "investigate_data_quality"


def test_a_failed_threshold_guardrail_blocks_a_crossing(tmp_path: Path) -> None:
    guardrail = {"name": "p95", "control": 100, "treatment": 150, "max_relative_change": 0.1}
    [out] = recommend(
        tmp_path,
        [{"control": (10000, 1000), "t": (10000, 1200)}],
        20000,
        fields={"guardrails": [{**guardrail, "direction": "decrease"}]},
    )
    assert out["recommendation"]["action"] == KEEP_CONTROL


def test_a_recorded_look_can_be_rerun_for_its_recommendation(tmp_path: Path) -> None:
    for day in DAYS:
        plain = run_look_ok(tmp_path, day, "--max-n-total", "72000")
    state = (tmp_path / "gs.json").read_text(encoding="utf-8")
    again = run_look_ok(tmp_path, DAYS[-1], "--recommend")
    assert again["analysis_settings"]["replayed_look"] is True
    assert again["recommendation"]["action"] == "ship_new_checkout"
    assert again["comparisons"] == plain["comparisons"]
    assert (tmp_path / "gs.json").read_text(encoding="utf-8") == state


@pytest.mark.parametrize(
    ("looks", "rope", "decision"),
    [
        (FLAT, (), "Do not ship (inconclusive)"),
        (FLAT, ("--rope", "0.005"), "Do not ship (could not tell)"),
        (FLAT[:1], ("--rope", "0.05"), "Do not ship (no meaningful effect)"),
        (FLAT[:1], (), "Keep running"),
        ([{"control": (4000, 400), "t": (4000, 800)}], (), "Ship `t`."),
        ([{"control": (4000, 800), "t": (4000, 400)}], (), "Stop and roll back"),
        (
            [
                {"control": (4000, 400), "t": (4000, 800)},
                {"control": (10000, 1000), "t": (10000, 990)},
            ],
            (),
            "Do not ship — keep `control`.",
        ),
    ],
)
def test_the_report_headline_agrees(
    tmp_path: Path, looks: list[Arms], rope: tuple[str, ...], decision: str
) -> None:
    for number, arms in enumerate(looks, 1):
        data = write_arms(tmp_path / f"{number}.json", arms)
        plan = ("--max-n-total", "20000") if number == 1 else ()
        report = run_look(tmp_path, data, *plan, *rope, "--recommend", "--text").output
    assert f"- **Decision**: {decision}" in report
    assert "abwise duration" not in report


@pytest.mark.parametrize("srm_failed", [False, True])
def test_the_report_reads_a_held_crossing_after_alpha_is_spent(
    tmp_path: Path, srm_failed: bool
) -> None:
    looks: list[Arms] = [
        {"control": (9000, 900), "t": (1000, 103)},
        {"control": (24000, 2400), "t": (16000, 1800)},
        {"control": (34000, 3400), "t": (26000, 2900)},
    ]
    if srm_failed:  # look 1 crosses, and look 2 spends the last of alpha without counting
        looks[0]["t"] = (1000, 400)
    for number, arms in enumerate(looks, 1):
        split = [1, 1] if srm_failed and number == 2 else [n for n, _ in arms.values()]
        data = write_arms(tmp_path / f"{number}.json", arms, expected_split=split)
        args = ("--max-n-total", "100000", "--rope", "0.02", "--recommend", "--text")
        report = run_look(tmp_path, data, *args).output
        forget_splits(tmp_path)
    why = (
        "no interval is left to compare with the ROPE"
        if srm_failed
        else "its lift did not clear the upper bound of the ROPE"
    )
    assert f"Do not ship — `t` is significantly better than `control`, but {why}." in report


@pytest.mark.parametrize(
    ("looks", "rope", "decision"),
    [
        (
            [
                {"control": (4000, 400), "t": (4000, 800)},
                {"control": (8000, 1000), "t": (8000, 990)},
            ],
            (),
            "`t` crossed a boundary earlier, but is no better than `control` at this look.",
        ),
        (
            [{"control": (8000, 800), "t": (8000, 1000)}],
            ("--rope", "0.03"),
            "a lift above +3 pp is not ruled out yet.",
        ),
    ],
)
def test_a_report_that_keeps_running_does_not_say_the_test_can_stop(
    tmp_path: Path, looks: list[Arms], rope: tuple[str, ...], decision: str
) -> None:
    for number, arms in enumerate(looks, 1):
        data = write_arms(tmp_path / f"{number}.json", arms)
        args = ("--max-n-total", "20000", *rope, "--recommend", "--text")
        report = run_look(tmp_path, data, *args).output
    assert f"- **Decision**: Keep running — {decision}" in report
    assert "crossed the" in report
    assert "the test can stop" not in report


def test_the_rope_rationale_names_the_arm_that_is_still_open(tmp_path: Path) -> None:
    # B beat the control by less than 3 pp for certain. C may still be above it.
    arms: Arms = {"control": (40000, 4000), "B": (40000, 4500), "C": (2000, 220)}
    [out] = recommend(tmp_path, [arms], 160_000, "--rope", "0.03")
    b, c = out["comparisons"]
    assert (b["significant"], b["rope_status"]) == (True, "equivalent")
    assert (c["significant"], c["rope_status"]) == (False, "inconclusive")
    assert out["recommendation"]["action"] == KEEP_GOING
    assert (
        "still extends above the upper bound of ROPE [-0.03, 0.03] only for C."
        in (out["recommendation"]["rationale"])
    )


def test_a_recommendation_in_the_project_config_applies(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[tool.abwise.decision_policy]\nenabled = true\n", encoding="utf-8"
    )
    data = write_arms(tmp_path / "in.json", FLAT[0])
    args = ("--method", "group-sequential", "--state", "s.json", "--max-n-total", "20000")
    result = run_cli("analyze", data, *args, cwd=tmp_path)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["recommendation"]["action"] == KEEP_GOING


@pytest.mark.slow
@pytest.mark.parametrize("rope", [None, (-0.01, 0.01)])
def test_following_every_look_keeps_false_ships_at_the_one_sided_level(
    monkeypatch: pytest.MonkeyPatch, rope: tuple[float, float] | None
) -> None:
    # The boundaries repeat across runs, and only the side of alpha a p-value is on decides.
    monkeypatch.setattr(group_sequential, "boundaries", cached_boundaries)
    monkeypatch.setattr(
        group_sequential,
        "repeated_p_value",
        lambda fractions, z, alpha, critical, *_, **__: alpha / 2 if abs(z) >= critical else 1.0,
    )
    rng, reps = np.random.default_rng(299), 3000
    ends = [followed_to_the_end(rng, rope) for _ in range(reps)]
    assert set(ends) <= {"ship_t", "stop_and_rollback", KEEP_CONTROL}
    limit = 0.025 + 3 * math.sqrt(0.025 * 0.975 / reps)
    assert ends.count("ship_t") / reps <= limit
    if rope is None:
        assert ends.count("ship_t") / reps >= 0.05 - limit


def cached_boundaries(
    fractions: list[float], alpha: float, spending: str, *, final: bool = False
) -> tuple[list[float], list[float]]:
    critical, spent = _boundaries(tuple(fractions), alpha, spending, final=final)
    return list(critical), list(spent)


_boundaries = functools.cache(group_sequential.boundaries)


def followed_to_the_end(rng: np.random.Generator, rope: tuple[float, float] | None) -> str:
    """The action that ends a null test of five looks, 2,000 visitors per arm each."""
    conversions = np.cumsum(rng.binomial(2000, 0.1, (5, 2)), axis=0)
    state = None
    for look, (x_c, x_t) in enumerate(conversions, 1):
        n = 2000 * look
        inp = AnalysisInput(
            "sim",
            "group-sequential",
            [VariantInput("control", n, int(x_c), is_control=True), VariantInput("t", n, int(x_t))],
            decision_policy=DecisionPolicy(enabled=True, source="decision_policy"),
            rope=rope,
        )
        history = GroupSequentialHistory("sim.json", state)
        history.max_n_total = 20_000
        history.check(inp, correction="bonferroni", force=False)
        result = analyze(inp, history=history)
        assert result.recommendation is not None
        if result.recommendation.action != KEEP_GOING:
            return result.recommendation.action
        state = json.loads(history.record(inp, result, correction="bonferroni"))
    raise AssertionError("the final look must not ask for more data")

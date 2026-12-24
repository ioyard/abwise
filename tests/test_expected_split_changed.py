"""#878: a blended ``--expected-split`` after a ramp passes SRM but leaves the lift biased."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import invoke_ok
from test_schema import validate_json_schema

from abwise.schemas import get_schema

FLAG = "expected_split_changed"
Arms = dict[str, tuple[int, int]]

# No true effect: the baseline drifts from 5% to 7% while the split goes from 90/10 to 50/50.
RAMP: tuple[Arms, Arms] = (
    {"control": (18000, 900), "t": (2000, 100)},
    {"control": (28000, 1600), "t": (12000, 800)},
)


def _look(tmp_path: Path, method: str, arms: Arms, split: str | None, *flags: str) -> dict:
    rows = "".join(f"{name},{n},{x}\n" for name, (n, x) in arms.items())
    data, state = tmp_path / "exp.csv", tmp_path / f"{method}.state.json"
    data.write_text("variant,visitors,conversions\n" + rows, encoding="utf-8")
    first = method == "group-sequential" and not state.exists()
    plan = ("--max-n-total", "40000", "--planned-split", "control=0.7,t=0.3") if first else ()
    expected = () if split is None else ("--expected-split", split)
    base = ("analyze", data, "--method", method, "--state", state, "--no-config")
    base += () if "--validate-only" in flags else ("--recommend",)
    out = invoke_ok(*base, *plan, *expected, *flags)
    kind = "validate-output" if "--validate-only" in flags else "analyze-output"
    assert validate_json_schema(out, get_schema(kind)) == []
    if state.exists():
        recorded = json.loads(state.read_text(encoding="utf-8"))
        assert validate_json_schema(recorded, get_schema(f"{method}-state")) == []
    return out


@pytest.mark.parametrize("method", ["group-sequential", "sequential", "bayesian"])
def test_a_blended_split_after_a_ramp_cannot_ship(tmp_path: Path, method: str) -> None:
    first = _look(tmp_path, method, RAMP[0], "0.9,0.1")
    checked = _look(tmp_path, method, RAMP[1], "0.7,0.3", "--validate-only")
    out = _look(tmp_path, method, RAMP[1], "0.7,0.3", "--report", str(tmp_path / "r.md"))

    assert first["next_steps"] == []
    assert out["srm"]["passed"] is True
    assert FLAG in out["risk_flags"]
    assert FLAG in checked["risk_flags"]
    assert out["recommendation"]["action"] == "investigate_data_quality"
    [step] = out["next_steps"]
    assert "--method fixed over all phases" in step["do"]
    assert f"(`{FLAG}`)" in (tmp_path / "r.md").read_text(encoding="utf-8")


def test_a_split_that_changes_back_stays_flagged(tmp_path: Path) -> None:
    looks: list[tuple[Arms, str | None]] = [
        ({"control": (5000, 250), "t": (5000, 250)}, None),
        ({"control": (14000, 700), "t": (6000, 300)}, "0.7,0.3"),
        ({"control": (15000, 750), "t": (15000, 750)}, "0.5,0.5"),
    ]
    flagged = [FLAG in _look(tmp_path, "sequential", *look)["risk_flags"] for look in looks]
    assert flagged == [False, True, True]


def test_the_same_split_written_another_way_still_ships(tmp_path: Path) -> None:
    looks: list[tuple[Arms, str]] = [
        ({"control": (7000, 350), "t": (3000, 170)}, "0.7,0.3"),
        ({"t": (6000, 420), "control": (14000, 700)}, "t=30,control=70"),
    ]
    outputs = [_look(tmp_path, "group-sequential", *look) for look in looks]
    assert outputs[1]["recommendation"]["action"] == "ship_t"
    assert all(FLAG not in out["risk_flags"] + out["not_checked"] for out in outputs)


def test_stopping_an_arm_does_not_change_the_split_of_the_others(tmp_path: Path) -> None:
    first: Arms = {"control": (6000, 300), "a": (3000, 150), "b": (3000, 150)}
    later: Arms = {"control": (12000, 600), "a": (6000, 300)}
    _look(tmp_path, "sequential", first, "2,1,1")
    assert _look(tmp_path, "sequential", later, "2,1", "--stopped-arm", "b")["risk_flags"] == []


@pytest.mark.parametrize("method", ["group-sequential", "sequential", "bayesian"])
def test_a_look_without_a_recorded_split_is_reported_as_not_checked(
    tmp_path: Path, method: str
) -> None:
    _look(tmp_path, method, {"control": (9000, 450), "t": (1000, 50)}, "0.9,0.1")
    state = tmp_path / f"{method}.state.json"
    recorded = json.loads(state.read_text(encoding="utf-8"))
    del recorded["looks"][0]["expected_split"]  # as abwise 1.6.0 and older wrote it
    state.write_text(json.dumps(recorded), encoding="utf-8")

    second = _look(tmp_path, method, RAMP[0], "0.9,0.1")
    assert FLAG not in second["risk_flags"]
    assert FLAG in second["not_checked"]
    third = _look(tmp_path, method, RAMP[1], "0.7,0.3")
    assert FLAG in third["risk_flags"]
    assert FLAG not in third["not_checked"]

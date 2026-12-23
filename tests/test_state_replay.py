"""#469: retrying the last ``--state`` look returns it again and records nothing, in every method."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import Result
from conftest import conversion_payload, invoke_fails, run_cli

METHODS = ("sequential", "group-sequential", "bayesian")
# Look 3 has fewer visitors than look 2, so it needs --force.
LOOKS = {
    1: ((10000, 400), (10000, 450)),
    2: ((20000, 800), (20000, 900)),
    3: ((15000, 600), (15000, 690)),
}


def _look(tmp_path: Path, method: str, number: int, *extra: str) -> Result:
    payload = conversion_payload(method, *LOOKS[number], experiment_name="checkout")
    data = tmp_path / f"look{number}.json"
    data.write_text(json.dumps(payload), encoding="utf-8")
    if method == "group-sequential":
        extra = ("--max-n-total", "40000", *extra)
    state = str(tmp_path / "state.json")
    return run_cli("analyze", str(data), "--no-config", "--state", state, *extra)


def _json(result: Result) -> dict:
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def _assert_replay(first: dict, retry: dict) -> None:
    settings = [out["analysis_settings"] for out in (first, retry)]
    assert [s.pop("replayed_look") for s in settings] == [False, True]
    for s in settings:
        s.pop("run_at")
        s.pop("look_id")
    assert retry == first


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("last", [1, 2])
def test_a_retry_of_the_last_look_returns_it_and_records_nothing(
    tmp_path: Path, method: str, last: int
) -> None:
    # Look 2 is the group-sequential test's final look, which no new look may follow.
    outputs = [
        _json(_look(tmp_path, method, n, "--look-id", f"day-{n}")) for n in range(1, last + 1)
    ]
    state = tmp_path / "state.json"
    before = state.read_bytes()
    recorded = json.loads(before)["looks"][-1]
    assert recorded["look_id"] == f"day-{last}"
    assert recorded["input_hash"] == outputs[-1]["analysis_settings"]["input_hash"]

    # Another --look-id is another label for the same look.
    retry = _json(_look(tmp_path, method, last, "--look-id", "retry"))

    assert retry["analysis_settings"]["look_id"] == "retry"
    _assert_replay(outputs[-1], retry)
    assert state.read_bytes() == before


@pytest.mark.parametrize("method", ["sequential", "bayesian"])
def test_a_forced_look_is_replayed_with_or_without_force(tmp_path: Path, method: str) -> None:
    for number in (1, 2):
        _json(_look(tmp_path, method, number))
    forced = _look(tmp_path, method, 3, "--force")
    assert "state_mismatch" in _json(forced)["risk_flags"]
    before = (tmp_path / "state.json").read_bytes()
    for extra in (["--force"], []):
        _assert_replay(_json(forced), _json(_look(tmp_path, method, 3, *extra)))
    assert (tmp_path / "state.json").read_bytes() == before


@pytest.mark.parametrize("method", ["sequential", "group-sequential"])
def test_an_older_look_with_lower_counts_needs_force(tmp_path: Path, method: str) -> None:
    for number in (1, 2):
        _json(_look(tmp_path, method, number, "--look-id", f"day-{number}"))
    state = tmp_path / "state.json"
    before = state.read_bytes()
    stale = _look(tmp_path, method, 1)
    needle = "visitors for control decreased from 20000 to 10000"
    invoke_fails(stale, 1, "identical to look 1", "day-1", needle)
    assert ("--force" in stale.output) == (method != "group-sequential")
    assert ("start a new state file" in stale.output) == (method == "sequential")
    assert state.read_bytes() == before
    if method == "group-sequential":
        return

    forced = _json(_look(tmp_path, method, 1, "--force"))

    assert "state_mismatch" in forced["risk_flags"]
    assert forced["analysis_settings"]["replayed_look"] is False
    looks = json.loads(state.read_text(encoding="utf-8"))["looks"]
    assert [look["forced"] for look in looks] == [False, False, True]


def test_any_recorded_bayesian_look_is_replayed_with_or_without_force(tmp_path: Path) -> None:
    for number in (1, 2):
        _json(_look(tmp_path, "bayesian", number))
    before = (tmp_path / "state.json").read_bytes()

    for extra in ([], ["--force"]):
        replay = _json(_look(tmp_path, "bayesian", 1, *extra))
        assert replay["analysis_settings"]["replayed_look"] is True
        assert replay["risk_flags"] == ["bayesian_repeated_looks"]

    assert (tmp_path / "state.json").read_bytes() == before


@pytest.mark.parametrize("method", ["sequential", "bayesian"])
def test_commands_with_different_settings_take_turns_on_one_file(
    tmp_path: Path, method: str
) -> None:
    for extra in ([], ["--recommend"]):
        _json(_look(tmp_path, method, 1, *extra))

    turn = _json(_look(tmp_path, method, 1))

    assert "state_mismatch" not in turn["risk_flags"]
    state = tmp_path / "state.json"
    before = state.read_bytes()
    recorded = method == "sequential"
    assert len(json.loads(before)["looks"]) == (3 if recorded else 2)
    assert turn["analysis_settings"]["replayed_look"] is not recorded
    # Look 1 has this input too, but a retry still replays the last look.
    retry = _json(_look(tmp_path, method, 1))
    assert retry["analysis_settings"]["replayed_look"] is True
    assert retry["comparisons"] == turn["comparisons"]
    assert state.read_bytes() == before


def test_a_changed_winsorize_that_caps_nothing_is_not_a_replay(tmp_path: Path) -> None:
    # The cap leaves the data, and so input_hash, unchanged, but the state file records the option.
    data = tmp_path / "rows.csv"
    rows = [f"{arm},{value}" for value in (0, 5, 10, 10) * 25 for arm in ("control", "B")]
    data.write_text("\n".join(["variant,revenue", *rows]), encoding="utf-8")
    state = tmp_path / "state.json"
    look = ["analyze", str(data), "--no-config", "--method", "sequential"]
    look += ["--primary-metric", "arpu", "--state", str(state)]
    capped = [*look, "--winsorize", "0.99"]
    first = _json(run_cli(*look))
    invoke_fails(run_cli(*capped), 1, "(look 2)", "--winsorize 0.99 now", "Pass --force")

    forced = run_cli(*capped, "--force")

    hashes = [out["analysis_settings"]["input_hash"] for out in (first, _json(forced))]
    assert hashes[0] == hashes[1]
    assert "state_mismatch" in _json(forced)["risk_flags"]
    before = state.read_bytes()
    assert [look["forced"] for look in json.loads(before)["looks"]] == [False, True]
    for extra in (["--force"], []):
        _assert_replay(_json(forced), _json(run_cli(*capped, *extra)))
    assert state.read_bytes() == before

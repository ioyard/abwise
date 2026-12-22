"""#213: ``bayesian_repeated_looks`` fires on a recorded second look, not on ``--look-id``.

The evidence is the ``--method bayesian --state`` ledger: one entry per distinct ``input_hash``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from click.testing import Result
from conftest import conversion_payload, run_cli
from test_schema import validate_json_schema

from abwise.bayesian_looks import BayesianLookHistory
from abwise.engine import analyze, parse_payload, validate_analysis_input
from abwise.schemas import get_schema
from abwise.state import StateError

FLAG = "bayesian_repeated_looks"


def _payload(visitors: int = 20000, conversions: int = 900, **overrides: Any) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "experiment_name": "checkout_exp",
        "samples": 2000,
        "random_seed": 7,
    }
    defaults.update(overrides)
    return conversion_payload("bayesian", (visitors, 800), (visitors, conversions), **defaults)


def _write(tmp_path: Path, name: str, payload: dict[str, Any]) -> str:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def _run(*args: str) -> Result:
    return run_cli("analyze", *args, "--no-config")


def _flags(result: Result) -> list[str]:
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)["risk_flags"]


class TestFlagNeedsASecondLook:
    def test_single_tagged_look_is_not_flagged_with_or_without_state(self, tmp_path: Path):
        src = _write(tmp_path, "final.json", _payload())
        state = str(tmp_path / "exp.bayes.json")

        assert FLAG not in _flags(_run(src, "--look-id", "final"))
        tagged = _run(src, "--look-id", "final", "--state", state, "--recommend")
        assert FLAG not in _flags(tagged)
        data = json.loads(tagged.stdout)
        assert data["recommendation"]["action"] == "ship_treatment"
        assert data["recommendation"]["risk_flags"] == []

        ledger = json.loads(Path(state).read_text(encoding="utf-8"))
        assert validate_json_schema(ledger, get_schema("bayesian-state")) == []
        assert [look["look_id"] for look in ledger["looks"]] == ["final"]
        assert ledger["looks"][0]["input_hash"] == data["analysis_settings"]["input_hash"]
        assert ledger["looks"][0]["visitors"] == {"control": 20000, "treatment": 20000}
        assert ledger["looks"][0]["recommendation_action"] == "ship_treatment"

    def test_second_look_at_new_data_is_flagged_and_stays_flagged(self, tmp_path: Path):
        state = str(tmp_path / "exp.bayes.json")
        day1 = _write(tmp_path, "day1.json", _payload(visitors=10000, conversions=830))
        day2 = _write(tmp_path, "day2.json", _payload(visitors=20000, conversions=900))
        day3 = _write(tmp_path, "day3.json", _payload(visitors=30000, conversions=960))

        assert FLAG not in _flags(_run(day1, "--state", state))
        second = _run(day2, "--state", state, "--recommend")
        assert FLAG in _flags(second)
        # A diagnostic: the action is the one the same data gets with no state file.
        alone = json.loads(_run(day2, "--recommend").output)
        rec = json.loads(second.stdout)["recommendation"]
        assert rec["action"] == alone["recommendation"]["action"] == "ship_treatment"
        assert rec["risk_flags"] == [FLAG]
        assert FLAG in _flags(_run(day3, "--state", state))
        # Going back to the first payload is still a look at an experiment looked at before.
        assert FLAG in _flags(_run(day1, "--state", state))

        ledger = json.loads(Path(state).read_text(encoding="utf-8"))
        assert validate_json_schema(ledger, get_schema("bayesian-state")) == []
        assert [look["look_number"] for look in ledger["looks"]] == [1, 2, 3]

    def test_rerun_of_the_same_payload_is_not_a_new_look(self, tmp_path: Path):
        state = tmp_path / "exp.bayes.json"
        src = _write(tmp_path, "final.json", _payload())

        assert FLAG not in _flags(_run(src, "--state", str(state), "--look-id", "run-1"))
        before = state.read_text(encoding="utf-8")
        assert FLAG not in _flags(_run(src, "--state", str(state), "--look-id", "retry"))
        assert state.read_text(encoding="utf-8") == before

    @pytest.mark.parametrize("disable", ["flag", "input"])
    def test_a_rerun_with_recommendations_switched_off_is_not_a_new_look(
        self, disable: str, tmp_path: Path
    ):
        state = tmp_path / "exp.bayes.json"
        src = _write(tmp_path, "final.json", _payload())
        if disable == "flag":
            rerun_src, extra = src, ["--no-recommend"]
        else:
            off = _payload(decision_policy={"enabled": False})
            rerun_src, extra = _write(tmp_path, "off.json", off), []

        first = _run(src, "--state", str(state))
        assert FLAG not in _flags(first)
        before = state.read_text(encoding="utf-8")
        rerun = _run(rerun_src, "--state", str(state), *extra)
        assert FLAG not in _flags(rerun)
        assert state.read_text(encoding="utf-8") == before
        settings = [json.loads(r.stdout)["analysis_settings"] for r in (first, rerun)]
        assert settings[0]["input_hash"] == settings[1]["input_hash"]
        assert settings[0]["decision_policy"] == settings[1]["decision_policy"]

    def test_a_changed_rope_on_the_same_data_is_a_new_look(self, tmp_path: Path):
        state = str(tmp_path / "exp.bayes.json")
        src = _write(tmp_path, "final.json", _payload())

        narrow = _run(src, "--rope=0.001", "--state", state, "--recommend")
        assert FLAG not in _flags(narrow)
        wide = _run(src, "--rope=0.5", "--state", state, "--recommend")
        assert FLAG in _flags(wide)

        narrow_out, wide_out = json.loads(narrow.stdout), json.loads(wide.stdout)
        assert narrow_out["recommendation"]["action"] != wide_out["recommendation"]["action"]
        hashes = [out["analysis_settings"]["input_hash"] for out in (narrow_out, wide_out)]
        assert hashes[0] != hashes[1]
        ledger = json.loads(Path(state).read_text(encoding="utf-8"))
        assert [look["input_hash"] for look in ledger["looks"]] == hashes

    def test_repeated_looks_without_state_are_not_seen(self, tmp_path: Path):
        day1 = _write(tmp_path, "day1.json", _payload(visitors=10000))
        day2 = _write(tmp_path, "day2.json", _payload(visitors=20000))
        assert _flags(_run(day1, "--look-id", "day-1")) == []
        assert _flags(_run(day2, "--look-id", "day-2")) == []

    def test_validate_only_reports_the_flag_without_writing(self, tmp_path: Path):
        state = tmp_path / "exp.bayes.json"
        day1 = _write(tmp_path, "day1.json", _payload(visitors=10000))
        day2 = _write(tmp_path, "day2.json", _payload(visitors=20000))

        assert _flags(_run(day1, "--state", str(state), "--validate-only")) == []
        assert not state.exists()
        _flags(_run(day1, "--state", str(state)))
        before = state.read_text(encoding="utf-8")
        preflight = _run(day2, "--state", str(state), "--validate-only")
        assert _flags(preflight) == [FLAG]
        assert (
            validate_json_schema(json.loads(preflight.stdout), get_schema("validate-output")) == []
        )
        assert state.read_text(encoding="utf-8") == before

    def test_python_api_flags_from_the_history(self, tmp_path: Path):
        path = str(tmp_path / "exp.bayes.json")
        first, second = parse_payload(_payload(visitors=10000)), parse_payload(_payload())

        history = BayesianLookHistory.load(path)
        result = analyze(first, history=history)
        assert FLAG not in result.risk_flags
        Path(path).write_text(history.record(first, result, correction="none"), encoding="utf-8")

        history = BayesianLookHistory.load(path)
        history.check(second, correction="none", force=False)
        assert FLAG in analyze(second, history=history).risk_flags
        assert FLAG in validate_analysis_input(second, history=history)["risk_flags"]
        assert FLAG not in analyze(first, history=BayesianLookHistory.load(path)).risk_flags


class TestStateNeedsAChosenMethod:
    def test_state_with_no_method_exits_2(self, tmp_path: Path):
        state = tmp_path / "exp.state.json"
        payload = _payload()
        del payload["method"], payload["samples"], payload["random_seed"]
        src = _write(tmp_path, "exp.json", payload)
        csv = tmp_path / "exp.csv"
        csv.write_text(
            "variant,visitors,conversions\ncontrol,1000,50\ntreatment,1000,60\n", encoding="utf-8"
        )

        for source in (src, str(csv)):
            result = _run(source, "--state", str(state))
            assert result.exit_code == 2, result.output
            assert "analyze needs a method" in result.output
        assert not state.exists()

    def test_fixed_is_rejected(self, tmp_path: Path):
        state = str(tmp_path / "exp.state.json")
        fixed = _write(tmp_path, "fixed.json", {**_payload(), "method": "fixed"})
        del_keys = json.loads(Path(fixed).read_text(encoding="utf-8"))
        del del_keys["samples"], del_keys["random_seed"]
        Path(fixed).write_text(json.dumps(del_keys), encoding="utf-8")
        result = _run(fixed, "--state", state)
        assert result.exit_code == 2, result.output
        assert "not --method fixed" in result.output


class TestStateFilesDoNotCross:
    def test_methods_reject_each_others_state_files(self, tmp_path: Path):
        bayes_state = str(tmp_path / "exp.bayes.json")
        seq_state = str(tmp_path / "exp.seq.json")
        bayes = _write(tmp_path, "bayes.json", _payload())
        sequential = {**_payload(), "method": "sequential"}
        del sequential["samples"], sequential["random_seed"]
        seq = _write(tmp_path, "seq.json", sequential)
        assert _run(bayes, "--state", bayes_state).exit_code == 0
        assert _run(seq, "--state", seq_state).exit_code == 0

        result = _run(seq, "--state", bayes_state)
        assert result.exit_code == 1, result.output
        assert "analyze it with --method bayesian" in result.output
        result = _run(seq, "--method", "group-sequential", "--state", bayes_state)
        assert result.exit_code == 1, result.output
        assert "analyze it with --method bayesian" in result.output
        result = _run(bayes, "--state", seq_state)
        assert result.exit_code == 1, result.output
        assert "not a usable Bayesian state file" in result.output

    def test_another_experiment_is_rejected(self, tmp_path: Path):
        state = tmp_path / "exp.bayes.json"
        assert _run(_write(tmp_path, "a.json", _payload()), "--state", str(state)).exit_code == 0
        before = state.read_text(encoding="utf-8")

        other = _write(tmp_path, "b.json", _payload(experiment_name="pricing_exp"))
        result = _run(other, "--state", str(state))
        assert result.exit_code == 1, result.output
        assert "'checkout_exp' in the state file, 'pricing_exp' now" in result.output
        assert "pass --experiment-name checkout_exp" in result.output
        assert state.read_text(encoding="utf-8") == before

    def test_changed_arms_are_rejected(self, tmp_path: Path):
        def arms(treatment_name: str, visitors: int) -> dict[str, Any]:
            return _payload(visitors, treatment_name=treatment_name, conversions=850)

        state = tmp_path / "exp.bayes.json"
        src = _write(tmp_path, "a.json", arms("treatment", 20000))
        assert _run(src, "--state", str(state)).exit_code == 0
        before = state.read_text(encoding="utf-8")

        result = _run(_write(tmp_path, "b.json", arms("variant_b", 21000)), "--state", str(state))
        assert result.exit_code == 1, result.output
        assert "treatments: ['treatment'] in the state file, ['variant_b'] now" in result.output
        assert state.read_text(encoding="utf-8") == before

    def test_engine_rejects_a_bayesian_history_for_another_method(self, tmp_path: Path):
        history = BayesianLookHistory.load(str(tmp_path / "missing.json"))
        sequential = {**_payload(), "method": "sequential"}
        del sequential["samples"], sequential["random_seed"]
        with pytest.raises(ValueError, match="Bayesian state file only applies"):
            analyze(parse_payload(sequential), history=history)

    def test_corrupt_state_file_is_rejected(self, tmp_path: Path):
        state = tmp_path / "exp.bayes.json"
        src = _write(tmp_path, "exp.json", _payload())
        assert _run(src, "--state", str(state)).exit_code == 0
        data = json.loads(state.read_text(encoding="utf-8"))
        data["state_schema_version"] = "9"
        state.write_text(json.dumps(data), encoding="utf-8")

        with pytest.raises(StateError, match="unsupported state_schema_version"):
            BayesianLookHistory.load(str(state))
        result = _run(src, "--state", str(state))
        assert result.exit_code == 1, result.output
        assert "unsupported state_schema_version" in result.output


class TestContinuity:
    """#307: a look must continue the recorded experiment's metric, control and counts."""

    def _first_look(self, tmp_path: Path) -> tuple[Path, str]:
        state = tmp_path / "exp.bayes.json"
        assert _run(_write(tmp_path, "a.json", _payload()), "--state", str(state)).exit_code == 0
        return state, state.read_text(encoding="utf-8")

    def _rejected(self, tmp_path: Path, payload: dict[str, Any], *needles: str) -> None:
        state, before = self._first_look(tmp_path)
        result = _run(_write(tmp_path, "b.json", payload), "--state", str(state))
        assert result.exit_code == 1, result.output
        for needle in needles:
            assert needle in result.output
        assert state.read_text(encoding="utf-8") == before

    def test_the_header_records_the_metric_and_control(self, tmp_path: Path):
        state, _ = self._first_look(tmp_path)
        ledger = json.loads(state.read_text(encoding="utf-8"))
        assert ledger["primary_metric"] == "conversion_rate"
        assert ledger["control_variant"] == "control"
        assert validate_json_schema(ledger, get_schema("bayesian-state")) == []

    def test_a_swapped_control_is_rejected(self, tmp_path: Path):
        swapped = _payload(21000)
        swapped["variants"][0]["is_control"] = False
        swapped["variants"][1]["is_control"] = True
        self._rejected(
            tmp_path, swapped, "control_variant: 'control' in the state file, 'treatment' now"
        )

    def test_a_changed_metric_is_rejected(self, tmp_path: Path):
        arpu = _payload(21000, primary_metric="arpu")
        for v in arpu["variants"]:
            v.update(revenue_sum=float(v["visitors"]), revenue_sum_squares=3.0 * v["visitors"])
        self._rejected(
            tmp_path,
            arpu,
            "primary_metric: 'conversion_rate' in the state file, 'arpu' now",
            "Use one state file per experiment and primary metric.",
        )

    def test_decreasing_visitors_are_rejected(self, tmp_path: Path):
        self._rejected(
            tmp_path,
            _payload(19000),
            "visitors for control decreased from 20000 to 19000",
            "cumulative",
            "If the data was restated (deduplication, bot filtering), pass --force to record the "
            "look anyway (flagged state_mismatch)",
        )

    def test_validate_only_rejects_a_discontinuous_look(self, tmp_path: Path):
        state, before = self._first_look(tmp_path)
        src = _write(tmp_path, "b.json", _payload(19000))
        result = _run(src, "--state", str(state), "--validate-only")
        assert result.exit_code == 1, result.output
        assert "decreased from 20000 to 19000" in result.output
        assert state.read_text(encoding="utf-8") == before

    def test_a_ledger_without_the_header_fields_still_continues(self, tmp_path: Path):
        state, _ = self._first_look(tmp_path)
        # A ledger written before #307 records neither field, so neither can be checked.
        ledger = json.loads(state.read_text(encoding="utf-8"))
        del ledger["primary_metric"], ledger["control_variant"]
        state.write_text(json.dumps(ledger), encoding="utf-8")
        assert validate_json_schema(ledger, get_schema("bayesian-state")) == []

        swapped = _payload(21000)
        swapped["variants"][0]["is_control"] = False
        swapped["variants"][1]["is_control"] = True
        assert FLAG in _flags(_run(_write(tmp_path, "b.json", swapped), "--state", str(state)))
        later = json.loads(state.read_text(encoding="utf-8"))
        assert "control_variant" not in later and "primary_metric" not in later
        # The counts are recorded in every look, so a decrease is still caught.
        result = _run(_write(tmp_path, "c.json", _payload(19000)), "--state", str(state))
        assert result.exit_code == 1, result.output
        assert "decreased from 21000 to 19000" in result.output

    def test_invalid_input_without_control_exits_cleanly_with_state(self, tmp_path: Path):
        state = tmp_path / "bayesian.state.json"
        first = _write(tmp_path, "first.json", _payload(20000))
        res1 = run_cli("analyze", first, "--method", "bayesian", "--state", str(state))
        assert res1.exit_code == 0, res1.output
        before = state.read_text(encoding="utf-8")

        bad = _payload(25000)
        for variant in bad["variants"]:
            variant["is_control"] = False
        second = _write(tmp_path, "bad.json", bad)
        res2 = run_cli("analyze", second, "--method", "bayesian", "--state", str(state))
        assert res2.exit_code == 1, res2.output
        assert "Exactly one variant must have is_control=true." in res2.output
        assert res2.exception is None or isinstance(res2.exception, SystemExit)
        assert state.read_text(encoding="utf-8") == before


FIXTURES = Path(__file__).parent / "fixtures"


def _ledger(state: Path) -> dict[str, Any]:
    return json.loads(state.read_text(encoding="utf-8"))


class TestForce:
    """#354: --force records a look past a visitor decrease, flagged state_mismatch."""

    def _looks(self, tmp_path: Path, *visitors: int) -> Path:
        state = tmp_path / "exp.bayes.json"
        for i, v in enumerate(visitors):
            src = _write(tmp_path, f"look{i}.json", _payload(v))
            assert _run(src, "--state", str(state)).exit_code == 0
        return state

    def _forced(self, tmp_path: Path, payload: dict[str, Any], state: Path) -> Result:
        src = _write(tmp_path, "forced.json", payload)
        result = _run(src, "--state", str(state), "--recommend", "--force")
        assert result.exit_code == 0, result.output
        return result

    def test_a_restated_look_is_recorded_and_gates_recommend(self, tmp_path: Path):
        state = self._looks(tmp_path, 10000, 20000)
        result = self._forced(tmp_path, _payload(19000), state)

        out = json.loads(result.stdout)
        assert set(out["risk_flags"]) == {FLAG, "state_mismatch"}
        rec = out["recommendation"]
        assert rec["action"] == "investigate_data_quality"
        assert set(rec["risk_flags"]) == {"state_mismatch", FLAG}
        assert "forced past a visitor decrease" in rec["rationale"]
        # Without the state file the same data ships: the gate is the forced look's only change.
        alone = json.loads(
            _run(_write(tmp_path, "alone.json", _payload(19000)), "--recommend").stdout
        )
        assert alone["recommendation"]["action"] == "ship_treatment"

        ledger = _ledger(state)
        assert validate_json_schema(ledger, get_schema("bayesian-state")) == []
        assert [look["forced"] for look in ledger["looks"]] == [False, False, True]
        assert ledger["looks"][2]["mismatches"] == [
            f"visitors for {arm} decreased from 20000 to 19000 (looks must use cumulative "
            "totals, not one period's data)"
            for arm in ("control", "treatment")
        ]
        assert ledger["looks"][2]["recommendation_action"] == "investigate_data_quality"

    def test_later_looks_continue_from_the_forced_look_ungated(self, tmp_path: Path):
        state = self._looks(tmp_path, 20000)
        self._forced(tmp_path, _payload(18000), state)

        # Below the 20000 before the restatement, above the forced look's 18000: one --force.
        later = _run(
            _write(tmp_path, "later.json", _payload(19000)), "--state", str(state), "--recommend"
        )
        out = json.loads(later.stdout)
        assert out["risk_flags"] == [FLAG]
        assert out["recommendation"]["action"] == "ship_treatment"
        assert [look["forced"] for look in _ledger(state)["looks"]] == [False, True, False]

        before = state.read_text(encoding="utf-8")
        result = _run(_write(tmp_path, "lower.json", _payload(18500)), "--state", str(state))
        assert result.exit_code == 1, result.output
        assert "visitors for control decreased from 19000 to 18500" in result.output
        assert state.read_text(encoding="utf-8") == before

    def test_other_restatements_need_force(self, tmp_path: Path):
        state = self._looks(tmp_path, 10000, 20000)
        payload = _payload(10000, samples=3000)
        before = state.read_text(encoding="utf-8")
        refused = _run(_write(tmp_path, "old.json", payload), "--state", str(state))
        assert refused.exit_code == 1, refused.output
        assert "pass --force" in refused.output
        assert state.read_text(encoding="utf-8") == before

        out = json.loads(self._forced(tmp_path, payload, state).stdout)
        assert "state_mismatch" in out["risk_flags"]
        assert _ledger(state)["looks"][2]["forced"] is True

    def test_a_rerun_of_the_forced_look_is_flagged_like_it(self, tmp_path: Path):
        state = self._looks(tmp_path, 20000)
        self._forced(tmp_path, _payload(19000), state)
        before = state.read_text(encoding="utf-8")

        rerun = _run(str(tmp_path / "forced.json"), "--state", str(state), "--recommend")
        out = json.loads(rerun.stdout)
        assert "state_mismatch" in out["risk_flags"]
        assert out["recommendation"]["action"] == "investigate_data_quality"
        assert state.read_text(encoding="utf-8") == before

    def test_force_without_a_mismatch_records_an_ordinary_look(self, tmp_path: Path):
        state = self._looks(tmp_path, 10000)
        out = json.loads(self._forced(tmp_path, _payload(20000), state).stdout)
        assert out["risk_flags"] == [FLAG]
        assert out["recommendation"]["action"] == "ship_treatment"
        assert _ledger(state)["looks"][1] | {"timestamp": None, "input_hash": None} == {
            "look_number": 2,
            "timestamp": None,
            "look_id": None,
            "input_hash": None,
            "visitors": {"control": 20000, "treatment": 20000},
            "recommendation_action": "ship_treatment",
            "forced": False,
            "mismatches": [],
        }

    def test_validate_only_with_force_flags_without_writing(self, tmp_path: Path):
        state = self._looks(tmp_path, 20000)
        before = state.read_text(encoding="utf-8")
        src = _write(tmp_path, "b.json", _payload(19000))
        result = _run(src, "--state", str(state), "--validate-only", "--force")
        assert set(_flags(result)) == {FLAG, "state_mismatch"}
        assert state.read_text(encoding="utf-8") == before

    def _swapped_control(self) -> dict[str, Any]:
        swapped = _payload(19000)
        swapped["variants"][0]["is_control"] = False
        swapped["variants"][1]["is_control"] = True
        return swapped

    def _arpu(self) -> dict[str, Any]:
        arpu = _payload(19000, primary_metric="arpu")
        for v in arpu["variants"]:
            v.update(revenue_sum=float(v["visitors"]), revenue_sum_squares=3.0 * v["visitors"])
        return arpu

    @pytest.mark.parametrize(
        ("change", "needle"),
        [
            ("control", "control_variant: 'control' in the state file, 'treatment' now"),
            ("metric", "primary_metric: 'conversion_rate' in the state file, 'arpu' now"),
        ],
    )
    def test_force_cannot_override_a_different_decision(
        self, change: str, needle: str, tmp_path: Path
    ):
        state = self._looks(tmp_path, 20000)
        before = state.read_text(encoding="utf-8")
        payload = {"control": self._swapped_control, "metric": self._arpu}[change]()
        result = _run(_write(tmp_path, "b.json", payload), "--state", str(state), "--force")
        assert result.exit_code == 1, result.output
        assert needle in result.output
        assert state.read_text(encoding="utf-8") == before
        assert "--force cannot record a look with another metric or control." in result.output


class TestOldLedgers:
    """Ledgers written by abwise 0.9.0 and 0.10.0 (#347) record no forced or mismatches."""

    @pytest.mark.parametrize("version", ["0.9.0", "0.10.0"])
    def test_an_old_ledger_loads_continues_and_takes_a_forced_look(
        self, version: str, tmp_path: Path
    ):
        state = tmp_path / "old.bayes.json"
        state.write_text(
            (FIXTURES / f"bayesian_state_{version}.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        assert validate_json_schema(_ledger(state), get_schema("bayesian-state")) == []
        assert all("forced" not in look for look in _ledger(state)["looks"])

        def look(name: str, visitors: int, *args: str) -> Result:
            payload = _payload(visitors, experiment_name="checkout")
            return _run(_write(tmp_path, name, payload), "--state", str(state), *args)

        assert _flags(look("c.json", 25000)) == [FLAG]
        refused = look("d.json", 15000)
        assert refused.exit_code == 1, refused.output
        assert "decreased from 25000 to 15000" in refused.output
        assert "state_mismatch" in _flags(look("d.json", 15000, "--force"))
        assert _flags(look("e.json", 16000)) == [FLAG]

        ledger = _ledger(state)
        assert validate_json_schema(ledger, get_schema("bayesian-state")) == []
        assert [look.get("forced") for look in ledger["looks"]] == [None, None, False, True, False]


class TestForceFieldsAreChecked:
    @pytest.mark.parametrize(
        ("fields", "message"),
        [
            ({"forced": True, "mismatches": []}, ".forced must be true exactly when"),
            ({"forced": False, "mismatches": ["x"]}, ".forced must be true exactly when"),
        ],
    )
    def test_inconsistent_force_fields_are_corrupt(
        self, fields: dict[str, Any], message: str, tmp_path: Path
    ):
        state = tmp_path / "exp.bayes.json"
        assert _run(_write(tmp_path, "a.json", _payload()), "--state", str(state)).exit_code == 0
        ledger = _ledger(state)
        look = {k: v for k, v in ledger["looks"][0].items() if k not in ("forced", "mismatches")}
        ledger["looks"][0] = look | fields
        state.write_text(json.dumps(ledger), encoding="utf-8")
        with pytest.raises(StateError, match=re.escape(message)):
            BayesianLookHistory.load(str(state))
        assert validate_json_schema(ledger, get_schema("bayesian-state")) != []

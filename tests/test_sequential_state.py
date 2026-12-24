"""`abwise analyze --method sequential --state PATH`: look-by-look state for the mSPRT.

The always-valid guarantee assumes every look re-analyzes the cumulative data of one
experiment with one fixed test. The state file records the experiment's configuration on the
first look and every look after it, rejects looks that break those assumptions (unless
`--force`), and keeps a rejection sticky through the running maximum e-value.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from click.testing import Result
from conftest import EXAMPLES, invoke_fails, invoke_ok, run_cli
from test_schema import validate_json_schema

from abwise.schemas import get_schema

# (visitors, conversions) per arm, cumulative across looks.
LOOK_1 = {"control": (10000, 400), "B": (10000, 520)}  # e-value ~118: crosses 1/alpha = 20
LOOK_2 = {"control": (20000, 800), "B": (20000, 900)}  # e-value ~5: below 20 on its own
LOOK_3 = {"control": (30000, 1200), "B": (30000, 1290)}
TAU = "0.004"


def write_input(path: Path, arms: dict[str, tuple[int, int]], **fields: object) -> str:
    variants = [
        {"name": name, "visitors": n, "conversions": x, "is_control": i == 0}
        for i, (name, (n, x)) in enumerate(arms.items())
    ]
    payload: dict[str, object] = {
        "experiment_name": "checkout",
        "method": "sequential",
        "variants": variants,
        **fields,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def run_look(
    tmp_path: Path, arms: dict[str, tuple[int, int]], *extra: str, **fields: object
) -> Result:
    data = write_input(tmp_path / "look.json", arms, **fields)
    return run_cli("analyze", data, "--no-config", "--state", tmp_path / "exp.state.json", *extra)


def ok(result: Result) -> dict:
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def read_state(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "exp.state.json").read_text(encoding="utf-8"))


class TestFirstLook:
    def test_creates_a_versioned_state_file_with_the_config_and_the_look(self, tmp_path):
        out = ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))

        state = read_state(tmp_path)
        assert state["state_schema_version"] == "1"
        assert state["experiment_name"] == "checkout"
        assert state["primary_metric"] == "conversion_rate"
        assert state["alpha"] == 0.05
        assert state["correction"] == "bonferroni"
        assert state["control_variant"] == "control"
        assert state["treatments"] == ["B"]
        assert state["sequential_tau"] == {"B": 0.004}
        [look] = state["looks"]
        assert look["look_number"] == 1
        assert look["timestamp"].endswith("Z")
        assert look["forced"] is False
        assert look["mismatches"] == []
        assert look["arms"] == {
            "control": {"visitors": 10000, "conversions": 400},
            "B": {"visitors": 10000, "conversions": 520},
        }
        comp = out["comparisons"][0]
        assert look["comparisons"]["B"] == {
            "e_value": comp["e_value"],
            "running_max_e_value": comp["e_value"],
            "p_value": comp["p_value"],
            "significant": True,
            "absolute_lift": comp["absolute_lift"],
            "sequential_tau": 0.004,
            "ci_low": comp["ci_low"],
            "ci_high": comp["ci_high"],
            "running_ci_low": comp["ci_low"],
            "running_ci_high": comp["ci_high"],
            "relative_ci_low": comp["relative_ci_low"],
            "relative_ci_high": comp["relative_ci_high"],
        }
        assert look["recommendation_action"] is None

    def test_reports_the_look_in_analysis_settings(self, tmp_path):
        out = ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))
        seq = out["analysis_settings"]["sequential_state"]
        assert seq["look_number"] == 1
        assert seq["previous_looks"] == []
        assert seq["stopping_rule"] == "running_max"
        assert seq["sequential_tau"] == {"B": 0.004}
        assert seq["running_max_e_values"] == {"B": out["comparisons"][0]["e_value"]}
        assert seq["forced"] is False
        assert seq["mismatches"] == []
        assert "state_mismatch" not in out["risk_flags"]

    def test_pins_the_default_tau_so_later_looks_reuse_it(self, tmp_path):
        first = ok(run_look(tmp_path, LOOK_1))
        pinned = first["analysis_settings"]["sequential_state"]["sequential_tau"]["B"]
        assert read_state(tmp_path)["sequential_tau"] == {"B": pinned}

        second = ok(run_look(tmp_path, LOOK_2))
        assert second["analysis_settings"]["sequential_state"]["sequential_tau"] == {"B": pinned}
        # The same e-value as an explicit --sequential-tau set to the pinned value, not the
        # data-dependent default the second look's rates would give.
        data = write_input(tmp_path / "plain.json", LOOK_2)
        plain = invoke_ok("analyze", data, "--no-config", "--sequential-tau", repr(pinned))
        assert second["comparisons"][0]["e_value"] == plain["comparisons"][0]["e_value"]


class TestLaterLooks:
    def test_monotonic_looks_append(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))
        ok(run_look(tmp_path, LOOK_2))
        out = ok(run_look(tmp_path, LOOK_3, "--sequential-tau", TAU))

        state = read_state(tmp_path)
        assert [look["look_number"] for look in state["looks"]] == [1, 2, 3]
        assert state["looks"][2]["arms"]["B"] == {"visitors": 30000, "conversions": 1290}
        e_values = [look["comparisons"]["B"]["e_value"] for look in state["looks"]]
        running = [look["comparisons"]["B"]["running_max_e_value"] for look in state["looks"]]
        assert running == [e_values[0], max(e_values[:2]), max(e_values)]

        seq = out["analysis_settings"]["sequential_state"]
        assert seq["look_number"] == 3
        assert seq["previous_looks"] == state["looks"][:2]
        assert seq["running_max_e_values"] == {"B": max(e_values)}

    def test_unchanged_counts_are_allowed(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1))
        ok(run_look(tmp_path, LOOK_1, "--rope=0.001"))
        assert len(read_state(tmp_path)["looks"]) == 2

    @pytest.mark.parametrize(
        ("later", "needles"),
        [
            (
                {"control": (9000, 400), "B": (20000, 900)},
                ("visitors", "control", "10000", "9000"),
            ),
            (
                {"control": (20000, 800), "B": (20000, 500)},
                ("conversions", "B", "520", "500"),
            ),
        ],
    )
    def test_a_decreasing_count_is_rejected_and_nothing_is_written(self, tmp_path, later, needles):
        ok(run_look(tmp_path, LOOK_1))
        before = (tmp_path / "exp.state.json").read_bytes()
        output = tmp_path / "out.json"

        result = run_look(tmp_path, later, "--output", str(output))

        invoke_fails(result, 1, *needles, "cumulative", "--force")
        assert (tmp_path / "exp.state.json").read_bytes() == before
        assert not output.exists()

    def test_a_decreasing_revenue_sum_is_accepted_while_decreasing_visitors_is_rejected(
        self, tmp_path
    ):
        def arpu(
            visitors_b: int,
            revenue_b: float,
            revenue_sq_b: float = 95000.0,
        ) -> dict:
            return {
                "experiment_name": "rev",
                "method": "sequential",
                "primary_metric": "arpu",
                "variants": [
                    {"name": "control", "visitors": 1000, "revenue_sum": 5000.0,
                     "revenue_sum_squares": 90000.0, "is_control": True},
                    {"name": "B", "visitors": visitors_b, "revenue_sum": revenue_b,
                     "revenue_sum_squares": revenue_sq_b},
                ],
            }  # fmt: skip

        data = tmp_path / "rev.json"
        state = str(tmp_path / "rev.state.json")
        data.write_text(json.dumps(arpu(1000, 5200.0)))
        invoke_ok("analyze", data, "--no-config", "--state", state)
        assert json.loads(Path(state).read_text())["looks"][0]["arms"]["B"] == {
            "visitors": 1000,
            "revenue_sum": 5200.0,
        }
        # Refunds or negative observations can reduce cumulative revenue_sum without dropping users.
        data.write_text(json.dumps(arpu(1050, -200.0, 96000.0)))
        out = invoke_ok("analyze", data, "--no-config", "--state", state)
        assert "state_mismatch" not in out["risk_flags"]
        assert json.loads(Path(state).read_text())["looks"][1]["arms"]["B"] == {
            "visitors": 1050,
            "revenue_sum": -200.0,
        }
        # Dropping visitors on ARPU is still rejected.
        data.write_text(json.dumps(arpu(900, 6000.0, 120000.0)))
        result = run_cli("analyze", data, "--no-config", "--state", state)
        invoke_fails(result, 1, "visitors", "B", "--force")

    def test_a_decreasing_ratio_sum_is_accepted_while_decreasing_visitors_is_rejected(
        self, tmp_path
    ):
        def ratio(visitors_b: int, num_b: float, den_b: float) -> dict:
            return {
                "experiment_name": "aov",
                "method": "sequential",
                "primary_metric": "ratio",
                "variants": [
                    {
                        "name": "control",
                        "visitors": 100,
                        "numerator_sum": 500.0,
                        "numerator_sum_squares": 4000.0,
                        "denominator_sum": 120.0,
                        "denominator_sum_squares": 200.0,
                        "numerator_denominator_sum": 650.0,
                        "is_control": True,
                    },
                    {
                        "name": "B",
                        "visitors": visitors_b,
                        "numerator_sum": num_b,
                        "numerator_sum_squares": num_b * num_b / visitors_b + 5000.0,
                        "denominator_sum": den_b,
                        "denominator_sum_squares": den_b * den_b / visitors_b + 200.0,
                        "numerator_denominator_sum": num_b * den_b / visitors_b,
                    },
                ],
            }

        data = tmp_path / "aov.json"
        state = str(tmp_path / "aov.state.json")
        data.write_text(json.dumps(ratio(100, 520.0, 125.0)))
        invoke_ok("analyze", data, "--no-config", "--state", state)
        # Signed numerator or refunded denominator can decrease while visitors increase.
        data.write_text(json.dumps(ratio(110, -40.0, 118.0)))
        out = invoke_ok("analyze", data, "--no-config", "--state", state)
        assert "state_mismatch" not in out["risk_flags"]
        assert json.loads(Path(state).read_text())["looks"][1]["arms"]["B"] == {
            "visitors": 110,
            "numerator_sum": -40.0,
            "denominator_sum": 118.0,
        }
        # Dropping visitors on ratio is still rejected.
        data.write_text(json.dumps(ratio(90, 600.0, 140.0)))
        result = run_cli("analyze", data, "--no-config", "--state", state)
        invoke_fails(result, 1, "visitors", "B", "--force")

    def test_a_changed_tau_is_rejected(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))
        result = run_look(tmp_path, LOOK_2, "--sequential-tau", "0.01")
        invoke_fails(result, 1, "sequential_tau", "0.004", "0.01")
        assert len(read_state(tmp_path)["looks"]) == 1

    def test_a_changed_setting_is_rejected(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1))
        invoke_fails(run_look(tmp_path, LOOK_2, alpha=0.1), 1, "alpha")

    def test_a_changed_metric_is_rejected(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1))
        arms = {"control": (20000, 800), "B": (20000, 900)}
        data = write_input(tmp_path / "look.json", arms)
        payload = json.loads(Path(data).read_text())
        payload["primary_metric"] = "arpu"
        for v in payload["variants"]:
            v.update(revenue_sum=float(v["visitors"]), revenue_sum_squares=float(v["visitors"]) * 3)
        Path(data).write_text(json.dumps(payload))
        result = run_cli("analyze", data, "--no-config", "--state", tmp_path / "exp.state.json")
        invoke_fails(result, 1, "primary_metric")

    @pytest.mark.parametrize(
        "arms", [["control", "A", "B", "C"], ["control", "A", "C"], ["A", "B"]]
    )
    def test_an_added_swapped_or_control_arm_change_asks_for_a_new_experiment(self, tmp_path, arms):
        ok(run_look(tmp_path, dict.fromkeys(["control", "A", "B"], (10000, 400))))
        result = run_look(tmp_path, dict.fromkeys(arms, (20000, 800)))
        invoke_fails(result, 1, "treatments", "start a new experiment")
        assert "--force" not in result.output and "Stopping one arm" not in result.output

    @pytest.mark.parametrize(
        "method", [["sequential"], ["group-sequential", "--max-n-total", "90000"]]
    )
    def test_a_stopped_arm_points_to_the_docs_not_to_force(self, tmp_path, method):
        """#627: --force on a look without the stopped arm blocks every later recommendation.

        Not even when another setting differs: here the new --alpha went to the old state file.
        """
        state = tmp_path / "s.json"
        looks = [
            {"control": (10000, 400), "A": (10000, 430), "B": (10000, 300)},
            {"control": (20000, 800), "A": (20000, 870)},
        ]
        for arms, alpha in zip(looks, (0.05, 0.025), strict=True):
            path = write_input(tmp_path / "look.json", arms, alpha=alpha)
            result = run_cli("analyze", path, "--no-config", "--state", state, "--method", *method)
        invoke_fails(result, 1, "treatments", "Stopping one arm")
        assert "--force" not in result.output

    def test_csv_name_mismatch_hints_at_experiment_name(self, tmp_path):
        state = str(tmp_path / "s.json")
        for day, rows in (("day1", LOOK_1), ("day2", LOOK_2)):
            csv = tmp_path / f"{day}.csv"
            body = "\n".join(f"{name},{n},{x}" for name, (n, x) in rows.items())
            csv.write_text("variant,visitors,conversions\n" + body + "\n")
            result = run_cli(
                "analyze", csv, "--method", "sequential", "--no-config", "--state", state
            )
        invoke_fails(result, 1, "experiment_name", "pass --experiment-name day1")
        assert "--force" not in result.output


class TestForce:
    def test_forced_look_is_recorded_with_its_mismatches_and_flagged(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))
        shrunk = {"control": (9000, 400), "B": (20000, 900)}

        out = ok(run_look(tmp_path, shrunk, "--sequential-tau", "0.01", "--force", "--recommend"))

        look = read_state(tmp_path)["looks"][1]
        assert look["forced"] is True
        assert len(look["mismatches"]) == 2
        assert any("visitors" in m and "control" in m for m in look["mismatches"])
        assert any("sequential_tau" in m for m in look["mismatches"])
        seq = out["analysis_settings"]["sequential_state"]
        assert seq["forced"] is True
        assert seq["mismatches"] == look["mismatches"]
        assert "state_mismatch" in out["risk_flags"]
        assert "state_mismatch" in out["recommendation"]["risk_flags"]

    def test_later_looks_stay_flagged_after_a_forced_look(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1))
        ok(run_look(tmp_path, LOOK_2, "--force", alpha=0.1))
        out = ok(run_look(tmp_path, LOOK_3))  # matches the recorded config again
        assert out["analysis_settings"]["sequential_state"]["forced"] is False
        assert "state_mismatch" in out["risk_flags"]
        assert read_state(tmp_path)["alpha"] == 0.05

    def test_after_a_forced_lower_look_counts_are_checked_against_the_earlier_maximum(
        self, tmp_path
    ):
        ok(run_look(tmp_path, {"control": (24000, 960), "B": (24000, 1080)}))
        ok(run_look(tmp_path, {"control": (12000, 480), "B": (12000, 540)}, "--force"))
        # Another per-day export, above the forced look but below the cumulative maximum.
        result = run_look(tmp_path, {"control": (13000, 520), "B": (13000, 585)})
        invoke_fails(result, 1, "visitors for control decreased from 24000 to 13000")
        assert len(read_state(tmp_path)["looks"]) == 2

    def test_a_lower_count_points_to_a_new_state_file(self, tmp_path):
        ok(run_look(tmp_path, {"control": (16000, 800), "B": (16000, 905)}))
        result = run_look(tmp_path, {"control": (15780, 796), "B": (15775, 899)})
        invoke_fails(result, 1, "start a new state file instead")


class TestStickyStopping:
    def test_a_crossed_threshold_stays_significant(self, tmp_path):
        first = ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))
        assert first["comparisons"][0]["significant"] is True

        out = ok(run_look(tmp_path, LOOK_2, "--sequential-tau", TAU, "--recommend"))

        comp = out["comparisons"][0]
        assert comp["e_value"] < comp["e_threshold"]  # this look alone would not reject
        assert comp["significant"] is True
        running = first["comparisons"][0]["e_value"]
        assert out["analysis_settings"]["sequential_state"]["running_max_e_values"] == {
            "B": running
        }
        # The always-valid p-value is the running minimum of 1/e (Johari et al. 2017).
        assert comp["raw_p_value"] == pytest.approx(1.0 / running)
        assert comp["p_value"] <= 0.05
        assert out["recommendation"]["action"] == "ship_B"
        assert "running max e-value" in out["recommendation"]["rationale"]

    def test_a_forced_look_does_not_count_toward_later_running_maxima(self, tmp_path):
        first = ok(
            run_look(
                tmp_path, {"control": (10000, 400), "B": (10000, 410)}, "--sequential-tau", TAU
            )
        )
        # Wrong data (one period's export, with a spurious lift), recorded with --force.
        forced = ok(
            run_look(
                tmp_path,
                {"control": (5000, 100), "B": (5000, 400)},
                "--sequential-tau",
                TAU,
                "--force",
            )
        )
        # Decided on the largest of its own e-value and the earlier unforced looks'.
        assert forced["comparisons"][0]["significant"] is True

        out = ok(
            run_look(
                tmp_path, {"control": (20000, 800), "B": (20000, 830)}, "--sequential-tau", TAU
            )
        )

        comp = out["comparisons"][0]
        e_first = first["comparisons"][0]["e_value"]
        assert out["analysis_settings"]["sequential_state"]["running_max_e_values"] == {
            "B": max(e_first, comp["e_value"])
        }
        assert comp["significant"] is False
        assert read_state(tmp_path)["looks"][2]["comparisons"]["B"]["running_max_e_value"] == max(
            e_first, comp["e_value"]
        )

    def test_a_forced_look_keeps_an_earlier_crossed_threshold(self, tmp_path):
        first = ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))
        # One period's export: lower counts, a lift far too small to cross on its own.
        forced = ok(
            run_look(
                tmp_path,
                {"control": (5000, 200), "B": (5000, 205)},
                "--sequential-tau",
                TAU,
                "--force",
            )
        )
        comp = forced["comparisons"][0]
        seq = forced["analysis_settings"]["sequential_state"]
        assert comp["e_value"] < comp["e_threshold"]
        assert seq["decision_e_values"] == {"B": first["comparisons"][0]["e_value"]}
        assert comp["significant"] is True
        assert seq["running_intervals"]["B"] == {
            "ci_low": max(first["comparisons"][0]["ci_low"], comp["ci_low"]),
            "ci_high": min(first["comparisons"][0]["ci_high"], comp["ci_high"]),
            "null_reason": None,
        }

    def test_not_sticky_once_the_estimate_changes_sign(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))
        reversed_ = {"control": (20000, 900), "B": (20000, 880)}
        out = ok(run_look(tmp_path, reversed_, "--sequential-tau", TAU))
        comp = out["comparisons"][0]
        assert comp["absolute_lift"] < 0
        assert comp["significant"] is False
        assert comp["raw_p_value"] == pytest.approx(min(1.0, 1.0 / comp["e_value"]))

    def test_not_sticky_when_the_running_max_had_the_other_sign(self, tmp_path):
        """Regression for #400: B's running max came from a positive look that Holm did not
        reject; once C crosses, Holm's threshold for B halves, but B's lift is now negative."""
        args = ("--sequential-tau", "0.02", "--correction", "holm")
        look_1 = {"control": (10000, 1000), "B": (10000, 1135), "C": (10000, 1000)}
        first = ok(run_look(tmp_path, look_1, *args))
        b_first = first["comparisons"][0]
        assert b_first["absolute_lift"] > 0
        assert b_first["significant"] is False  # e ~20.4: below Holm's top threshold of 40
        assert b_first["e_value"] > 20  # but above the second threshold

        look_2 = {"control": (40000, 4400), "B": (40000, 4200), "C": (40000, 5000)}
        out = ok(run_look(tmp_path, look_2, *args))

        b, c = out["comparisons"]
        seq = out["analysis_settings"]["sequential_state"]
        assert c["significant"] is True
        assert b["absolute_lift"] < 0
        # The running max is still reported (from look 1) but not decided on.
        assert seq["running_max_e_values"]["B"] == b_first["e_value"]
        assert seq["running_max_look_numbers"]["B"] == 1
        assert seq["decision_e_values"]["B"] == b["e_value"]
        assert b["significant"] is False
        assert b["raw_p_value"] == pytest.approx(min(1.0, 1.0 / b["e_value"]))

    def test_not_sticky_when_this_look_has_zero_lift(self, tmp_path):
        args = ("--sequential-tau", "0.02", "--correction", "holm")
        ok(run_look(tmp_path, {"control": (10000, 1000), "B": (10000, 1135)}, *args))
        out = ok(run_look(tmp_path, {"control": (40000, 4400), "B": (40000, 4400)}, *args))
        b = out["comparisons"][0]
        assert b["absolute_lift"] == 0
        assert out["analysis_settings"]["sequential_state"]["decision_e_values"] == {
            "B": b["e_value"]
        }
        assert b["significant"] is False

    def test_sticky_when_the_running_max_had_the_same_sign(self, tmp_path):
        """The #400 guard only drops a running max whose sign differs from this look's."""
        args = ("--sequential-tau", "0.02", "--correction", "holm")
        look_1 = {"control": (10000, 1000), "B": (10000, 1135), "C": (10000, 1000)}
        first = ok(run_look(tmp_path, look_1, *args))
        look_2 = {"control": (40000, 4400), "B": (40000, 4440), "C": (40000, 5000)}
        out = ok(run_look(tmp_path, look_2, *args))
        b = out["comparisons"][0]
        seq = out["analysis_settings"]["sequential_state"]
        assert b["absolute_lift"] > 0
        assert b["e_value"] < 20  # this look alone would not reject
        assert seq["decision_e_values"]["B"] == first["comparisons"][0]["e_value"]
        assert b["significant"] is True

    @pytest.mark.parametrize("correction", ["bh"])
    def test_fdr_corrections_decide_on_the_current_look(self, tmp_path, correction):
        args = ("--sequential-tau", TAU, "--correction", correction)
        ok(run_look(tmp_path, {**LOOK_1, "C": (10000, 400)}, *args))
        out = ok(run_look(tmp_path, {**LOOK_2, "C": (20000, 800)}, *args))
        seq = out["analysis_settings"]["sequential_state"]
        assert seq["stopping_rule"] == "current_look"
        comp = next(c for c in out["comparisons"] if c["treatment"] == "B")
        assert comp["significant"] is False
        # The running maximum is still tracked for the audit trail.
        assert seq["running_max_e_values"]["B"] > comp["e_value"]

    @pytest.mark.parametrize("correction", ["ebh"])
    def test_with_one_treatment_fdr_corrections_are_sticky(self, tmp_path, correction):
        # With one treatment bh and ebh reject exactly when bonferroni does.
        ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU, "--correction", correction))
        out = ok(run_look(tmp_path, LOOK_2, "--sequential-tau", TAU, "--correction", correction))
        seq = out["analysis_settings"]["sequential_state"]
        assert seq["stopping_rule"] == "running_max"
        assert out["comparisons"][0]["significant"] is True
        assert seq["decision_e_values"] == seq["running_max_e_values"]

    def test_holm_is_sticky(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU, "--correction", "holm"))
        out = ok(run_look(tmp_path, LOOK_2, "--sequential-tau", TAU, "--correction", "holm"))
        assert out["analysis_settings"]["sequential_state"]["stopping_rule"] == "running_max"
        assert out["comparisons"][0]["significant"] is True


class TestUsageAndCorruptState:
    def test_state_does_not_apply_to_the_fixed_method(self, tmp_path):
        # An explicit bayesian method keeps a look ledger (tests/test_bayesian_looks.py).
        result = run_look(tmp_path, LOOK_1, method="fixed")
        invoke_fails(result, 2, "--state", "sequential")
        assert not (tmp_path / "exp.state.json").exists()

    def test_state_cannot_be_the_output_file(self, tmp_path):
        state = str(tmp_path / "exp.state.json")
        result = run_look(tmp_path, LOOK_1, "--output", state)
        invoke_fails(result, 2, "--state", "--output")

    @pytest.mark.parametrize(
        ("content", "needle"),
        [
            ("{not json", "not valid JSON"),
            ('{"state_schema_version": "99"}', "state_schema_version"),
        ],
    )
    def test_a_corrupt_state_file_is_a_clean_exit_1(self, tmp_path, content, needle):
        (tmp_path / "exp.state.json").write_text(content, encoding="utf-8")
        result = run_look(tmp_path, LOOK_1)
        invoke_fails(result, 1, "exp.state.json", needle)
        assert (tmp_path / "exp.state.json").read_text(encoding="utf-8") == content

    def test_an_unreadable_state_file_is_a_clean_exit_1(self, tmp_path):
        (tmp_path / "exp.state.json").write_bytes(b"\xff\xfe not utf-8")
        invoke_fails(run_look(tmp_path, LOOK_1), 1, "exp.state.json")


def arpu_input(path: Path, revenue: dict[str, tuple[int, float, float]]) -> str:
    """Write an ARPU look: (visitors, revenue_sum, revenue_sum_squares) per arm."""
    variants = [
        {"name": name, "visitors": n, "revenue_sum": s, "revenue_sum_squares": ss,
         "is_control": i == 0}
        for i, (name, (n, s, ss)) in enumerate(revenue.items())
    ]  # fmt: skip
    payload = {
        "experiment_name": "rev",
        "method": "sequential",
        "primary_metric": "arpu",
        "variants": variants,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def plain_e_value(data: str, *extra: str) -> float:
    """This look's e-value without --state (the default tau from this look's data)."""
    out = invoke_ok("analyze", data, "--no-config", *extra)
    return out["comparisons"][0]["e_value"]


class TestDegenerateFirstLook:
    """A default tau from data with no signal (both means 0, or sparse conversions) is not
    pinned (review of #116)."""

    def test_zero_conversion_first_look_does_not_pin_the_floor_tau(self, tmp_path):
        ok(run_look(tmp_path, {"control": (1000, 0), "B": (1000, 0)}))
        assert read_state(tmp_path)["sequential_tau"] == {"B": None}

        later = {"control": (50000, 2000), "B": (50000, 3000)}  # 4% vs 6%
        out = ok(run_look(tmp_path, later))

        expected = plain_e_value(write_input(tmp_path / "plain.json", later))
        assert expected > 1e40
        assert out["comparisons"][0]["e_value"] == expected
        assert out["comparisons"][0]["significant"] is True
        tau = out["analysis_settings"]["sequential_state"]["sequential_tau"]["B"]
        assert tau == pytest.approx(0.05 * (0.04 + 0.06))
        assert read_state(tmp_path)["sequential_tau"] == {"B": tau}

    def test_the_output_says_whether_tau_is_pinned(self, tmp_path):
        first = ok(run_look(tmp_path, {"control": (1000, 0), "B": (1000, 0)}))
        seq = first["analysis_settings"]["sequential_state"]
        assert seq["sequential_tau"] == {"B": 1e-6}
        assert seq["sequential_tau_pinned"] == {"B": False}
        second = ok(run_look(tmp_path, LOOK_1))
        assert second["analysis_settings"]["sequential_state"]["sequential_tau_pinned"] == {
            "B": True
        }

    def test_a_sparse_first_look_does_not_pin_its_tau(self, tmp_path):
        # 1 conversion in 2,000 visitors: an expected cell count of 0.5, far below 5.
        first = ok(run_look(tmp_path, {"control": (1000, 1), "B": (1000, 0)}))
        assert first["analysis_settings"]["sequential_state"]["sequential_tau_pinned"] == {
            "B": False
        }
        assert read_state(tmp_path)["sequential_tau"] == {"B": None}

        later = {"control": (50000, 2000), "B": (50000, 3000)}  # 4% vs 6%
        out = ok(run_look(tmp_path, later))

        assert out["comparisons"][0]["e_value"] == plain_e_value(
            write_input(tmp_path / "plain.json", later)
        )
        assert out["comparisons"][0]["significant"] is True
        assert read_state(tmp_path)["sequential_tau"] == {"B": pytest.approx(0.005)}

    def test_a_look_with_expected_counts_of_five_pins_its_tau(self, tmp_path):
        # 10 conversions in 2,000 visitors: the smallest expected cell count is exactly 5.
        ok(run_look(tmp_path, {"control": (1000, 5), "B": (1000, 5)}))
        assert read_state(tmp_path)["sequential_tau"] == {"B": pytest.approx(0.0005)}

    def test_an_explicit_tau_is_pinned_even_on_degenerate_data(self, tmp_path):
        ok(run_look(tmp_path, {"control": (1000, 0), "B": (1000, 0)}, "--sequential-tau", TAU))
        assert read_state(tmp_path)["sequential_tau"] == {"B": 0.004}

    def test_zero_revenue_first_look_writes_a_valid_state_and_later_looks_run(self, tmp_path):
        state = str(tmp_path / "rev.state.json")
        zero = arpu_input(tmp_path / "d1.json", {"control": (500, 0.0, 0.0), "B": (500, 0.0, 0.0)})
        first = invoke_ok("analyze", zero, "--no-config", "--state", state)
        assert validate_json_schema(first, get_schema("analyze-output")) == []
        written = json.loads(Path(state).read_text(encoding="utf-8"))
        assert validate_json_schema(written, get_schema("sequential-state")) == []
        assert written["sequential_tau"] == {"B": None}

        later = arpu_input(
            tmp_path / "d2.json",
            {"control": (2000, 10000.0, 200000.0), "B": (2000, 12000.0, 260000.0)},
        )
        out = invoke_ok("analyze", later, "--no-config", "--state", state)
        assert out["comparisons"][0]["e_value"] == plain_e_value(later)
        written = json.loads(Path(state).read_text(encoding="utf-8"))
        assert written["sequential_tau"]["B"] > 0
        assert validate_json_schema(written, get_schema("sequential-state")) == []


# A first look whose default tau is pinned at 0.0005 (0.5% in both arms, expected cells 10).
SMALL_FIRST_LOOK = {"control": (2000, 10), "B": (2000, 10)}


class TestStaleTau:
    """A pinned default tau far from the current look's default is flagged (review of #116)."""

    @pytest.mark.parametrize(
        ("first", "later", "default"),
        [
            # 5% vs 7% later: the default is 0.006, 12x the pinned 0.0005.
            (SMALL_FIRST_LOOK, {"control": (50000, 2500), "B": (50000, 3500)}, 0.006),
            # 50% first (pinned 0.05), 2.5% later: the default is 0.0025, 1/20 of the pin.
            (
                {"control": (1000, 500), "B": (1000, 500)},
                {"control": (100000, 2500), "B": (100000, 2500)},
                0.0025,
            ),
        ],
    )
    def test_a_pinned_default_more_than_10x_off_is_flagged(self, tmp_path, first, later, default):
        ok(run_look(tmp_path, first))
        out = ok(run_look(tmp_path, later, "--recommend"))
        seq = out["analysis_settings"]["sequential_state"]
        assert seq["default_sequential_tau"] == {"B": pytest.approx(default)}
        assert seq["stale_sequential_tau"] == ["B"]
        assert "stale_sequential_tau" in out["risk_flags"]
        assert "stale_sequential_tau" in out["recommendation"]["risk_flags"]
        assert validate_json_schema(out, get_schema("analyze-output")) == []

    def test_a_pinned_default_within_10x_is_not_flagged(self, tmp_path):
        ok(run_look(tmp_path, SMALL_FIRST_LOOK))
        out = ok(run_look(tmp_path, {"control": (50000, 2000), "B": (50000, 2400)}))  # 4%, 4.8%
        seq = out["analysis_settings"]["sequential_state"]
        assert seq["default_sequential_tau"] == {"B": pytest.approx(0.0044)}
        assert seq["stale_sequential_tau"] == []
        assert "stale_sequential_tau" not in out["risk_flags"]

    def test_a_tau_pinned_from_an_explicit_sequential_tau_is_not_flagged(self, tmp_path):
        ok(run_look(tmp_path, SMALL_FIRST_LOOK, "--sequential-tau", "0.0005"))
        assert read_state(tmp_path)["sequential_tau_explicit"] == ["B"]
        out = ok(run_look(tmp_path, {"control": (50000, 2500), "B": (50000, 3500)}))
        assert out["analysis_settings"]["sequential_state"]["stale_sequential_tau"] == []
        assert "stale_sequential_tau" not in out["risk_flags"]

    def test_passing_the_already_pinned_tau_marks_it_as_chosen(self, tmp_path):
        # Issue #251: an explicit --sequential-tau equal to the pinned default still counts.
        ok(run_look(tmp_path, SMALL_FIRST_LOOK))
        pinned = read_state(tmp_path)["sequential_tau"]["B"]
        ok(run_look(tmp_path, SMALL_FIRST_LOOK, "--sequential-tau", repr(pinned)))
        assert read_state(tmp_path)["sequential_tau_explicit"] == ["B"]
        out = ok(run_look(tmp_path, {"control": (50000, 2500), "B": (50000, 3500)}))
        assert "stale_sequential_tau" not in out["risk_flags"]

    def test_forcing_a_different_tau_does_not_mark_the_pinned_default_as_chosen(self, tmp_path):
        # A forced tau other than the pin leaves the pin a default, so it can still go stale.
        ok(run_look(tmp_path, SMALL_FIRST_LOOK))
        pinned = read_state(tmp_path)["sequential_tau"]["B"]
        ok(run_look(tmp_path, SMALL_FIRST_LOOK, "--sequential-tau", repr(pinned * 3), "--force"))
        assert read_state(tmp_path)["sequential_tau_explicit"] == []
        out = ok(run_look(tmp_path, {"control": (50000, 2500), "B": (50000, 3500)}))
        assert "stale_sequential_tau" in out["risk_flags"]


def run_demo_look(tmp_path: Path, day: int, *extra: str) -> dict:
    """One look of examples/sequential_looks (checkout, cumulative daily exports)."""
    return invoke_ok(
        "analyze",
        EXAMPLES / "sequential_looks" / f"day{day}.csv",
        "--method",
        "sequential",
        "--no-config",
        "--experiment-name",
        "checkout",
        "--state",
        tmp_path / "checkout.state.json",
        "--recommend",
        *extra,
    )


class TestRunningInterval:
    """Day 3 of the demo is significant through day 2's e-value (review of #116)."""

    def test_the_running_interval_is_the_intersection_of_the_looks_intervals(self, tmp_path):
        looks = [run_demo_look(tmp_path, day) for day in (1, 2, 3)]
        own = [(o["comparisons"][0]["ci_low"], o["comparisons"][0]["ci_high"]) for o in looks]
        assert own[2][0] < 0 < own[2][1]  # day 3's own interval contains 0

        seq = looks[2]["analysis_settings"]["sequential_state"]
        running = seq["running_intervals"]["new_checkout"]
        assert running == {
            "ci_low": max(lo for lo, _ in own),
            "ci_high": min(hi for _, hi in own),
            "null_reason": None,
        }
        assert running["ci_low"] > 0  # agrees with the significant verdict
        assert seq["running_max_look_numbers"] == {"new_checkout": 2}
        assert seq["decision_e_values"] == {"new_checkout": looks[1]["comparisons"][0]["e_value"]}

        recorded = read_demo_state(tmp_path)["looks"][2]["comparisons"]["new_checkout"]
        assert recorded["ci_low"] == own[2][0]
        assert recorded["ci_high"] == own[2][1]
        assert recorded["running_ci_low"] == running["ci_low"]
        assert recorded["running_ci_high"] == running["ci_high"]
        assert recorded["sequential_tau"] == seq["sequential_tau"]["new_checkout"]

    def test_a_forced_look_does_not_narrow_the_running_interval(self, tmp_path):
        run_demo_look(tmp_path, 1)
        own_1 = read_demo_state(tmp_path)["looks"][0]["comparisons"]["new_checkout"]
        # One period's export with a huge spurious lift, forced past the count check.
        bad = write_input(
            tmp_path / "bad.json",
            {"control": (5000, 100), "new_checkout": (5000, 400)},
            experiment_name="checkout",
        )
        invoke_ok(
            "analyze",
            bad,
            "--no-config",
            "--state",
            tmp_path / "checkout.state.json",
            "--recommend",
            "--force",
        )
        out = run_demo_look(tmp_path, 3)
        running = out["analysis_settings"]["sequential_state"]["running_intervals"]
        comp = out["comparisons"][0]
        assert running["new_checkout"] == {
            "ci_low": max(own_1["ci_low"], comp["ci_low"]),
            "ci_high": min(own_1["ci_high"], comp["ci_high"]),
            "null_reason": None,
        }


class TestFdrReportAgreesWithTheVerdict:
    """Under bh/ebh the report must not contradict its verdict (review of #116)."""

    @pytest.mark.parametrize("correction", ["bh"])
    def test_demo_day_3_with_one_treatment_is_decided_on_the_running_max(
        self, tmp_path, correction
    ):
        run_demo_look(tmp_path, 1, "--correction", correction)
        run_demo_look(tmp_path, 2, "--correction", correction)
        report = tmp_path / "day3.md"
        out = run_demo_look(tmp_path, 3, "--correction", correction, "--report", str(report))
        assert out["comparisons"][0]["significant"] is True
        assert out["recommendation"]["action"] == "ship_new_checkout"
        text = report.read_text(encoding="utf-8")
        assert "Keep running" not in text
        assert "crossed the significance boundary at look 2" in text

    def test_with_several_treatments_the_running_interval_is_labelled_and_kept_out_of_the_summary(
        self, tmp_path
    ):
        args = ("--sequential-tau", TAU, "--correction", "bh")
        ok(run_look(tmp_path, {**LOOK_1, "C": (10000, 400)}, *args))
        report = tmp_path / "look2.md"
        out = ok(run_look(tmp_path, {**LOOK_2, "C": (20000, 800)}, *args, "--report", str(report)))
        assert out["analysis_settings"]["sequential_state"]["stopping_rule"] == "current_look"
        text = report.read_text(encoding="utf-8")
        lift = next(line for line in text.splitlines() if line.startswith("- **Lift**"))
        assert "across looks" not in lift
        line = next(
            ln
            for ln in text.splitlines()
            if ln.startswith("  - 97.5% always-valid interval across looks")
        )
        assert "Bonferroni level" in line
        assert "not what the bh verdict is decided on" in line


def read_demo_state(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "checkout.state.json").read_text(encoding="utf-8"))


class TestContradictoryTau:
    """A look's tau that contradicts the pinned tau is a corrupt state file (#252)."""

    def _edited(self, tmp_path: Path, days: tuple[int, ...], look: int) -> bytes:
        for day in days:
            run_demo_look(tmp_path, day)
        state = read_demo_state(tmp_path)
        state["looks"][look]["comparisons"]["new_checkout"]["sequential_tau"] = 0.5
        path = tmp_path / "checkout.state.json"
        path.write_text(json.dumps(state), encoding="utf-8")
        return path.read_bytes()

    def test_a_later_look_with_another_tau_is_rejected(self, tmp_path):
        before = self._edited(tmp_path, (1, 2), look=1)
        result = run_cli(
            "analyze",
            EXAMPLES / "sequential_looks" / "day3.csv",
            "--method",
            "sequential",
            "--no-config",
            "--experiment-name",
            "checkout",
            "--state",
            tmp_path / "checkout.state.json",
        )
        invoke_fails(result, 1, "not a usable abwise state file", "looks[1]", "sequential_tau")
        assert (tmp_path / "checkout.state.json").read_bytes() == before

    def test_a_sparse_look_that_shared_the_later_pinned_tau_did_not_pin_it(self, tmp_path):
        # The default tau follows the rates alone, so the sparse look 1 and the first pinnable
        # look 3 (both 2%) get the same one; look 2 rightly ran with another.
        for arms in (
            {"control": (100, 2), "B": (100, 2)},
            {"control": (150, 5), "B": (150, 4)},
            {"control": (1000, 20), "B": (1000, 20)},
            {"control": (2000, 41), "B": (2000, 45)},
        ):
            ok(run_look(tmp_path, arms))
        state = read_state(tmp_path)
        assert [look["comparisons"]["B"]["sequential_tau"] for look in state["looks"]] == [
            0.002,
            0.003,
            0.002,
            0.002,
        ]

    def test_an_explicit_tau_may_pin_the_value_of_an_earlier_unpinned_look(self, tmp_path):
        # Looks 1 and 2 are too sparse to pin their default taus (0.002, then 0.00233...).
        # Look 3 pins 0.002 explicitly: look 3 pinned it, not look 1, so look 2 broke no pin
        # (#401).
        ok(run_look(tmp_path, {"control": (100, 2), "B": (100, 2)}))
        ok(run_look(tmp_path, {"control": (150, 3), "B": (150, 4)}))
        out = ok(
            run_look(tmp_path, {"control": (160, 3), "B": (160, 4)}, "--sequential-tau", "0.002")
        )

        seq = out["analysis_settings"]["sequential_state"]
        assert seq["sequential_tau_pinned"] == {"B": True}
        # Look 1 ran with the same tau, so it counts toward the running max: current behaviour,
        # pinned here so a change to which looks count is deliberate.
        assert seq["running_max_look_numbers"] == {"B": 1}
        state = read_state(tmp_path)
        assert state["sequential_tau"] == {"B": 0.002}
        assert state["sequential_tau_explicit"] == ["B"]
        assert [look["comparisons"]["B"]["sequential_tau"] for look in state["looks"]] == [
            0.002,
            pytest.approx(0.0023333333333333335),
            0.002,
        ]
        assert validate_json_schema(state, get_schema("sequential-state")) == []
        # The next look reuses the pin and loads the file look 3 wrote.
        out = ok(run_look(tmp_path, {"control": (170, 3), "B": (170, 4)}))
        assert out["analysis_settings"]["sequential_state"]["sequential_tau"] == {"B": 0.002}

    def test_an_explicit_tau_may_pin_the_value_of_an_earlier_zero_revenue_look(self, tmp_path):
        # ARPU with both means 0 does not pin its default tau, which still varies with the
        # variance; the sparse-conversions rule never applied to it (#401).
        state = str(tmp_path / "rev.state.json")

        def look(revenue: dict[str, tuple[int, float, float]], *extra: str) -> dict:
            data = arpu_input(tmp_path / "rev.json", revenue)
            return invoke_ok("analyze", data, "--no-config", "--state", state, *extra)[
                "analysis_settings"
            ]["sequential_state"]

        first = look({"control": (100, 0.0, 400.0), "B": (100, 0.0, 400.0)})
        second = look({"control": (200, 0.0, 900.0), "B": (200, 0.0, 900.0)})
        tau = first["sequential_tau"]["B"]
        assert second["sequential_tau"]["B"] != tau
        assert not first["sequential_tau_pinned"]["B"] and not second["sequential_tau_pinned"]["B"]
        third = look(
            {"control": (300, 0.0, 1000.0), "B": (300, 5.0, 1000.0)}, "--sequential-tau", repr(tau)
        )
        assert third["sequential_tau"] == {"B": tau}
        assert look({"control": (400, 0.0, 1100.0), "B": (400, 5.0, 1100.0)})["sequential_tau"] == {
            "B": tau
        }
        written = json.loads(Path(state).read_text(encoding="utf-8"))
        assert written["sequential_tau"] == {"B": tau}
        assert validate_json_schema(written, get_schema("sequential-state")) == []

    def test_a_forced_look_may_change_tau(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))
        ok(run_look(tmp_path, LOOK_2, "--sequential-tau", "0.01", "--force"))
        ok(run_look(tmp_path, LOOK_3))
        assert [
            look["comparisons"]["B"]["sequential_tau"] for look in read_state(tmp_path)["looks"]
        ] == [0.004, 0.01, 0.004]


class TestLoaderHardening:
    def test_an_inconsistent_state_file_is_a_clean_exit_1(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1))
        state = read_state(tmp_path)
        state["looks"][0]["comparisons"]["B"]["running_max_e_value"] = 0.5
        (tmp_path / "exp.state.json").write_text(json.dumps(state), encoding="utf-8")
        before = (tmp_path / "exp.state.json").read_bytes()
        invoke_fails(run_look(tmp_path, LOOK_2), 1, "exp.state.json", "running_max_e_value")
        assert (tmp_path / "exp.state.json").read_bytes() == before


    def _edited(self, tmp_path: Path, edit: Callable[[list[dict]], object]) -> Result:
        ok(run_look(tmp_path, LOOK_2))
        ok(run_look(tmp_path, LOOK_3))
        state = read_state(tmp_path)
        edit(state["looks"])
        path = tmp_path / "exp.state.json"
        path.write_text(json.dumps(state), encoding="utf-8")
        before = path.read_bytes()
        result = run_look(tmp_path, {"control": (40000, 1600), "B": (40000, 1690)})
        assert path.read_bytes() == before
        return result

    @pytest.mark.parametrize(
        ("look", "field", "value"),
        [
            (0, "e_value", 500.0),
            (1, "e_value", 0.1),
            (0, "sequential_tau", 0.01),
        ],
    )
    def test_an_e_value_that_the_counts_and_tau_do_not_give_is_rejected(
        self, tmp_path, look, field, value
    ):
        def edit(looks: list[dict]) -> None:
            comp = looks[look]["comparisons"]["B"]
            comp[field] = value
            comp["running_max_e_value"] = max(comp["running_max_e_value"], comp["e_value"])

        result = self._edited(tmp_path, edit)
        invoke_fails(result, 1, "exp.state.json", f"looks[{look}].comparisons.B.e_value")

    @pytest.mark.parametrize("counts", [{"visitors": 20000, "conversions": 30000}, {"visitors": 1}])
    def test_counts_that_no_test_accepts_are_rejected(self, tmp_path, counts):
        result = self._edited(tmp_path, lambda looks: looks[0]["arms"].update(B=counts))
        invoke_fails(result, 1, "looks[0].comparisons.B.e_value")

    def test_forced_must_agree_with_mismatches(self, tmp_path):
        result = self._edited(tmp_path, lambda looks: looks[0].update(forced=True))
        invoke_fails(result, 1, "looks[0].forced", "mismatches")

    def test_a_running_max_below_an_earlier_e_value_is_rejected(self, tmp_path):
        state = tmp_path / "rev.state.json"

        def look(n: int, revenue: float) -> Result:
            arms = {"control": (n, 2.0 * n, 8.0 * n), "B": (n, revenue, 8.0 * n)}
            data = arpu_input(tmp_path / "rev.json", arms)
            return run_cli("analyze", data, "--no-config", "--state", state)

        ok(look(1000, 2100.0))
        ok(look(2000, 4100.0))
        data = json.loads(state.read_text(encoding="utf-8"))
        first = data["looks"][0]["comparisons"]["B"]
        first["e_value"] = first["running_max_e_value"] = 500.0
        state.write_text(json.dumps(data), encoding="utf-8")
        invoke_fails(look(3000, 6100.0), 1, "looks[1].comparisons.B.running_max_e_value")


def with_covariate(arms: dict[str, tuple[int, int]]) -> list[dict]:
    """Variants with CUPED pre-period covariate sums (about 1 per visitor)."""
    return [
        {"name": name, "visitors": n, "conversions": x, "is_control": i == 0,
         "covariate_sum": float(n), "covariate_sum_squares": 2.0 * n,
         "outcome_covariate_sum": 1.5 * x}
        for i, (name, (n, x)) in enumerate(arms.items())
    ]  # fmt: skip


class TestCupedIsPinned:
    @pytest.mark.parametrize("cuped_first", [True])
    def test_switching_cuped_mid_test_is_a_mismatch(self, tmp_path, cuped_first):
        def look(arms: dict[str, tuple[int, int]], cuped: bool, *extra: str) -> Result:
            fields = {"variants": with_covariate(arms)} if cuped else {}
            return run_look(tmp_path, arms, *extra, **fields)

        ok(look(LOOK_1, cuped_first))
        assert read_state(tmp_path)["cuped"] is cuped_first
        invoke_fails(look(LOOK_2, not cuped_first), 1, "cuped", "--force")
        ok(look(LOOK_2, cuped_first))


class TestSrmFailedLooks:
    """Issue #619: an SRM-failed look must be recorded and excluded from later verdicts."""

    # Look 1 fails SRM (10k vs 12k) with a spurious lift (10% vs 11.67%, e-value > 100).
    # Looks 2 and 3 pass SRM with balanced cumulative totals and near-zero lift.
    SRM_BAD_LOOK_1 = {"control": (10000, 1000), "B": (12000, 1400)}
    SRM_OK_LOOK_2 = {"control": (25000, 2500), "B": (25000, 2525)}
    SRM_OK_LOOK_3 = {"control": (40000, 4000), "B": (40000, 4030)}

    def test_srm_failed_look_does_not_leak_into_later_looks(self, tmp_path):
        out1 = ok(run_look(tmp_path, self.SRM_BAD_LOOK_1, "--recommend"))
        assert out1["srm"]["passed"] is False
        assert "srm_detected" in out1["risk_flags"]
        assert out1["recommendation"]["action"] == "investigate_data_quality"
        assert out1["comparisons"][0]["e_value"] > 20.0
        assert out1["analysis_settings"]["sequential_state"]["srm_failed_looks"] == [1]

        state1 = read_state(tmp_path)
        assert state1["looks"][0]["srm_passed"] is False
        assert state1["looks"][0]["srm_p_value"] == pytest.approx(out1["srm"]["p_value"])

        out2 = ok(run_look(tmp_path, self.SRM_OK_LOOK_2, "--recommend"))
        assert out2["srm"]["passed"] is True
        assert "srm_detected" not in out2["risk_flags"]
        comp2 = out2["comparisons"][0]
        seq2 = out2["analysis_settings"]["sequential_state"]
        assert comp2["significant"] is False
        assert seq2["running_max_e_values"]["B"] == pytest.approx(comp2["e_value"])
        assert seq2["running_max_look_numbers"]["B"] == 2
        assert seq2["decision_e_values"]["B"] == pytest.approx(comp2["e_value"])
        assert seq2["running_intervals"]["B"] == {
            "ci_low": comp2["ci_low"],
            "ci_high": comp2["ci_high"],
            "null_reason": None,
        }
        assert seq2["srm_failed_looks"] == [1]
        assert out2["recommendation"]["action"] == "continue_collecting_data"

        report = tmp_path / "look3.md"
        out3 = ok(run_look(tmp_path, self.SRM_OK_LOOK_3, "--recommend", "--report", str(report)))
        comp3 = out3["comparisons"][0]
        seq3 = out3["analysis_settings"]["sequential_state"]
        assert comp3["significant"] is False
        assert out3["recommendation"]["action"] == "continue_collecting_data"
        assert seq3["srm_failed_looks"] == [1]
        assert seq3["running_max_look_numbers"]["B"] in (2, 3)
        assert seq3["running_intervals"]["B"] == {
            "ci_low": max(comp2["ci_low"], comp3["ci_low"]),
            "ci_high": min(comp2["ci_high"], comp3["ci_high"]),
            "null_reason": None,
        }
        assert validate_json_schema(out3, get_schema("analyze-output")) == []
        assert validate_json_schema(read_state(tmp_path), get_schema("sequential-state")) == []
        text = report.read_text(encoding="utf-8")
        assert "SRM failed at look(s): 1" in text

    def test_genuine_crossing_after_srm_failed_look_still_ships(self, tmp_path):
        ok(run_look(tmp_path, self.SRM_BAD_LOOK_1, "--recommend"))
        ok(run_look(tmp_path, self.SRM_OK_LOOK_2, "--recommend"))
        # Look 3 has balanced traffic (SRM passes) and a clear genuine positive lift.
        out3 = ok(run_look(tmp_path, {"control": (40000, 4000), "B": (40000, 4450)}, "--recommend"))
        seq3 = out3["analysis_settings"]["sequential_state"]
        assert out3["srm"]["passed"] is True
        assert out3["comparisons"][0]["significant"] is True
        assert out3["recommendation"]["action"] == "ship_B"
        assert seq3["running_max_look_numbers"]["B"] == 3
        assert seq3["srm_failed_looks"] == [1]

    def test_older_state_file_without_srm_fields_loads_cleanly(self, tmp_path):
        ok(run_look(tmp_path, {"control": (10000, 1000), "B": (10000, 1200)}))
        state = read_state(tmp_path)
        state["looks"][0].pop("srm_passed", None)
        state["looks"][0].pop("srm_p_value", None)
        (tmp_path / "exp.state.json").write_text(json.dumps(state), encoding="utf-8")

        out2 = ok(run_look(tmp_path, {"control": (20000, 2000), "B": (20000, 2050)}))
        seq2 = out2["analysis_settings"]["sequential_state"]
        assert seq2["srm_failed_looks"] == []
        assert seq2["running_max_look_numbers"]["B"] == 1
        assert validate_json_schema(out2, get_schema("analyze-output")) == []
        assert validate_json_schema(read_state(tmp_path), get_schema("sequential-state")) == []


class TestStoppedArm:
    """#627: ``--stopped-arm`` switches off one arm and keeps testing the others."""

    # B is significantly worse at look 2 and is switched off; A crosses 2 / alpha at look 4.
    LOOKS = (
        {"control": (10000, 500), "A": (10000, 545), "B": (10000, 380)},
        {"control": (20000, 1000), "A": (20000, 1100), "B": (20000, 750)},
        {"control": (30000, 1500), "A": (30000, 1660)},
        {"control": (40000, 2000), "A": (40000, 2280)},
    )

    def look(self, tmp_path: Path, number: int, *extra: str, **fields: object) -> Result:
        return run_look(tmp_path, self.LOOKS[number - 1], *extra, **fields)

    def two_looks(self, tmp_path: Path, *extra: str, **fields: object) -> dict:
        ok(self.look(tmp_path, 1, *extra, **fields))
        return ok(self.look(tmp_path, 2, *extra, **fields))

    def test_the_others_go_on_in_a_family_of_the_original_size(self, tmp_path):
        before = self.two_looks(tmp_path, "--recommend")
        assert "stopped_arms" not in before and "stopped_arms" not in read_state(tmp_path)

        third = ok(self.look(tmp_path, 3, "--stopped-arm", "B", "--recommend"))
        fourth = ok(self.look(tmp_path, 4, "--recommend"))  # the state file remembers

        assert read_state(tmp_path)["stopped_arms"] == {"B": 2}
        for out in (third, fourth):
            validate_json_schema(out, get_schema("analyze-output"))
            [comp] = out["comparisons"]
            assert (comp["treatment"], comp["e_threshold"]) == ("A", 40.0)
            assert comp["ci_level"] == 0.975
            [stopped] = out["stopped_arms"]
            assert (stopped["treatment"], stopped["last_look"]) == ("B", 2)
            assert stopped["arms"]["B"] == {"visitors": 20000, "conversions": 750}
            [_, b] = before["comparisons"]
            for field in ("significant", "p_value", "absolute_lift", "ci_low", "ci_high"):
                assert stopped["comparison"][field] == b[field]
            assert "state_mismatch" not in out["risk_flags"]
        assert third["srm_since_stop"]["observed"] == [10000, 10000]
        assert third["recommendation"]["action"] == "continue_collecting_data"
        assert fourth["recommendation"]["action"] == "ship_A"
        validate_json_schema(read_state(tmp_path), get_schema("sequential-state"))

        recorded = read_state(tmp_path)
        retry = ok(self.look(tmp_path, 4, "--recommend", "--stopped-arm", "B"))
        assert retry["analysis_settings"]["replayed_look"] is True
        assert retry["comparisons"] == fourth["comparisons"]
        assert read_state(tmp_path) == recorded

    def test_holm_keeps_the_stopped_arms_rejection(self, tmp_path):
        self.two_looks(tmp_path, "--correction", "holm")
        out = ok(self.look(tmp_path, 3, "--stopped-arm", "B", "--correction", "holm"))
        assert out["comparisons"][0]["e_threshold"] == 20.0

    def test_a_loss_of_users_after_the_stop_fails_srm(self, tmp_path):
        """5% of A's new users are lost, too few to show in the totals since the start."""
        self.two_looks(tmp_path)
        arms = {"control": (32000, 1600), "A": (31400, 1700)}
        out = ok(run_look(tmp_path, arms, "--stopped-arm", "B", "--recommend"))
        assert out["srm"]["passed"] is True
        assert out["srm_since_stop"]["observed"] == [12000, 11400]
        assert out["srm_since_stop"]["passed"] is False
        assert out["risk_flags"] == ["srm_detected"]
        assert out["recommendation"]["action"] == "investigate_data_quality"
        assert read_state(tmp_path)["looks"][-1]["srm_passed"] is False

    def test_secondary_metrics_keep_the_original_family(self, tmp_path):
        def secondary(number: int) -> list[dict]:
            arms = self.LOOKS[number - 1]
            rows = [{"name": n, "visitors": v, "conversions": x} for n, (v, x) in arms.items()]
            return [{"name": "signup", "metric": "conversion_rate", "variants": rows}]

        for number, extra in ((1, ()), (2, ()), (3, ("--stopped-arm", "B"))):
            out = ok(self.look(tmp_path, number, *extra, secondary_metrics=secondary(number)))
            assert out["secondary_metrics"][0]["comparisons"][0]["e_threshold"] == 40.0

    @pytest.mark.parametrize(
        ("arms", "extra", "needle"),
        [
            (["control", "A"], ["--stopped-arm", "control"], "control"),
            (["control", "A"], ["--stopped-arm", "Z"], "'Z'"),
            (["control", "A", "B"], ["--stopped-arm", "B"], "leave out"),
            (["control"], ["--stopped-arm", "A", "--stopped-arm", "B"], "every treatment"),
        ],
    )
    def test_a_stop_that_cannot_be_is_refused_even_with_force(self, tmp_path, arms, extra, needle):
        self.two_looks(tmp_path)
        before = read_state(tmp_path)
        result = run_look(tmp_path, dict.fromkeys(arms, (30000, 1500)), *extra, "--force")
        invoke_fails(result, 1, needle)
        assert read_state(tmp_path) == before

    def test_a_stopped_arm_cannot_come_back(self, tmp_path):
        self.two_looks(tmp_path)
        ok(self.look(tmp_path, 3, "--stopped-arm", "B"))
        arms = dict.fromkeys(["control", "A", "B"], (40000, 2000))
        invoke_fails(run_look(tmp_path, arms, "--force"), 1, "B", "stopped", "look 2")

    @pytest.mark.parametrize("extra", [["--method", "bayesian"], ["--correction", "bh"]])
    def test_methods_without_a_guarantee_across_looks_refuse_it(self, tmp_path, extra):
        invoke_fails(self.look(tmp_path, 3, "--stopped-arm", "B", *extra), 2, "--stopped-arm")

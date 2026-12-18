"""Statistical guardrails under `abwise analyze --method sequential --state PATH` (issue #484).

A guardrail's mSPRT is one fixed test across looks only when its tau is fixed, and by Ville's
inequality a regression it showed at an earlier look stands at every later one, as a crossed
threshold does for the primary metric.
"""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner, Result
from test_schema import validate_json_schema

from abwise.cli import cli
from abwise.schemas import get_schema

# Cumulative (visitors per arm, primary conversions control/treatment, guardrail errors
# control/treatment). The guardrail regresses at look 1 (e-value ~6,600); look 2's data alone
# would no longer show it (e-value ~2).
LOOK_1 = (20000, 800, 850, 200, 330)
LOOK_2 = (40000, 1600, 1900, 420, 480)
LOOK_3 = (60000, 2400, 2850, 640, 700)


def guardrail(n: int, c: int, t: int, **fields: object) -> dict:
    return {
        "name": "error_rate",
        "metric": "conversion_rate",
        "direction": "decrease",
        "max_relative_change": 0.0,
        "variants": [
            {"name": "control", "visitors": n, "conversions": c},
            {"name": "treatment", "visitors": n, "conversions": t},
        ],
        **fields,
    }


def payload(look: tuple[int, int, int, int, int], *guardrails: dict, **fields: object) -> dict:
    n, pc, pt, gc, gt = look
    return {
        "experiment_name": "g",
        "method": "sequential",
        "primary_metric": "conversion_rate",
        "variants": [
            {"name": "control", "visitors": n, "conversions": pc, "is_control": True},
            {"name": "treatment", "visitors": n, "conversions": pt, "is_control": False},
        ],
        "guardrails": list(guardrails) if guardrails else [guardrail(n, gc, gt)],
        **fields,
    }


def run(tmp_path: Path, data: dict, *extra: str) -> Result:
    path = tmp_path / "look.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    args = ["analyze", str(path), "--no-config", "--state", str(tmp_path / "g.state.json")]
    return CliRunner().invoke(cli, [*args, "--recommend", *extra])


def ok(result: Result) -> dict:
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def read_state(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "g.state.json").read_text(encoding="utf-8"))


def only_guardrail(out: dict) -> dict:
    (g,) = out["guardrails"]
    return g


class TestRegressionStands:
    def test_a_regression_crossed_at_look_1_stands_at_later_looks(self, tmp_path):
        first = only_guardrail(ok(run(tmp_path, payload(LOOK_1))))
        assert first["outcome"] == "regressed"

        # Look 2's data alone no longer shows the regression: without --state it passes.
        alone = tmp_path / "alone"
        alone.mkdir()
        assert only_guardrail(ok(run(alone, payload(LOOK_2))))["outcome"] == "inconclusive"

        for look in (LOOK_2, LOOK_3):
            out = ok(run(tmp_path, payload(look)))
            g = only_guardrail(out)
            assert g["outcome"] == "regressed"
            assert g["passed"] is False
            assert "look 1" in g["reason"]
            assert out["guardrails_passed"] is False
            assert out["recommendation"]["action"] != "ship_treatment"
            assert "guardrail_failure" in out["risk_flags"]
            tracked = out["analysis_settings"]["sequential_state"]["guardrails"]["error_rate"]
            assert tracked["treatment"]["regressed_look"] == 1
            assert tracked["treatment"]["look_outcome"] == "inconclusive"

    def test_the_guardrail_tau_is_pinned_at_its_first_look(self, tmp_path):
        first = only_guardrail(ok(run(tmp_path, payload(LOOK_1))))
        tau = first["comparison"]["sequential_tau"]
        assert read_state(tmp_path)["guardrails"]["error_rate"]["sequential_tau"] == {
            "treatment": tau
        }
        for look in (LOOK_2, LOOK_3):
            out = ok(run(tmp_path, payload(look)))
            assert only_guardrail(out)["comparison"]["sequential_tau"] == tau
            tracked = out["analysis_settings"]["sequential_state"]["guardrails"]["error_rate"]
            assert tracked["treatment"]["sequential_tau"] == tau
            assert tracked["treatment"]["sequential_tau_pinned"] is True


def non_inferiority(n: int, c: int, t: int) -> dict:
    return guardrail(n, c, t, max_relative_change=0.1, test="non_inferiority")


def ni_payload(n: int, c: int, t: int) -> dict:
    return payload((n, n // 25, n // 25, 0, 0), non_inferiority(n, c, t))


class TestNonInferiorityStands:
    def test_non_inferiority_shown_at_look_1_stands_while_the_estimate_is_within_the_margin(
        self, tmp_path
    ):
        first = only_guardrail(ok(run(tmp_path, ni_payload(100000, 10000, 9000))))
        assert first["outcome"] == "non_inferior"

        # 21,500 against 20,000 is within the 10% margin, but too close to show it alone.
        out = ok(run(tmp_path, ni_payload(200000, 20000, 21500)))
        g = only_guardrail(out)
        tracked = out["analysis_settings"]["sequential_state"]["guardrails"]["error_rate"]
        assert tracked["treatment"]["look_outcome"] == "inconclusive"
        assert g["outcome"] == "non_inferior"
        assert g["passed"] is True
        assert tracked["treatment"]["non_inferior_look"] == 1
        assert "look 1" in g["reason"]

    def test_non_inferiority_does_not_stand_once_the_estimate_is_beyond_the_margin(self, tmp_path):
        ok(run(tmp_path, ni_payload(100000, 10000, 9000)))
        # 33,600 against 30,000 is a 12% rise, beyond the 10% margin.
        g = only_guardrail(ok(run(tmp_path, ni_payload(300000, 30000, 33600))))
        assert g["outcome"] == "inconclusive"
        assert g["passed"] is False


class TestTauPinning:
    def test_a_default_from_sparse_errors_is_not_pinned_until_the_data_can_set_it(self, tmp_path):
        out = ok(run(tmp_path, payload((1000, 40, 40, 1, 2))))
        tracked = out["analysis_settings"]["sequential_state"]["guardrails"]["error_rate"]
        assert tracked["treatment"]["sequential_tau_pinned"] is False
        assert tracked["treatment"]["default_sequential_tau"] is None
        assert read_state(tmp_path)["guardrails"]["error_rate"]["sequential_tau"] == {
            "treatment": None
        }

        second = only_guardrail(ok(run(tmp_path, payload(LOOK_1))))
        tau = second["comparison"]["sequential_tau"]
        assert read_state(tmp_path)["guardrails"]["error_rate"]["sequential_tau"] == {
            "treatment": tau
        }

    def test_an_explicit_guardrail_tau_is_recorded_and_must_not_change(self, tmp_path):
        n, *_ = LOOK_1
        ok(run(tmp_path, payload(LOOK_1, guardrail(n, 200, 330, sequential_tau=0.002))))
        recorded = read_state(tmp_path)["guardrails"]["error_rate"]
        assert recorded["explicit_sequential_tau"] == 0.002
        assert recorded["sequential_tau"] == {"treatment": 0.002}

        n, *_ = LOOK_2
        result = run(tmp_path, payload(LOOK_2, guardrail(n, 420, 480, sequential_tau=0.003)))
        assert result.exit_code == 1, result.output
        assert "guardrail 'error_rate' explicit_sequential_tau: 0.002" in result.output


class TestMismatches:
    def start(self, tmp_path: Path) -> None:
        ok(run(tmp_path, payload(LOOK_1)))

    def assert_rejected(self, result: Result, needle: str) -> None:
        assert result.exit_code == 1, result.output
        assert "Traceback" not in result.output
        assert needle in result.output, result.output

    def test_a_guardrail_count_below_an_earlier_look_is_rejected(self, tmp_path):
        self.start(tmp_path)
        n, pc, pt, *_ = LOOK_2
        # The primary metric's counts grow, the guardrail's are one period's data.
        result = run(tmp_path, payload(LOOK_2, guardrail(n, 150, 160)))
        self.assert_rejected(
            result, "guardrail 'error_rate': conversions for control decreased from 200 to 150"
        )

    def test_a_decreasing_arpu_guardrail_revenue_sum_is_accepted(self, tmp_path):
        def arpu_guardrail(n: int, rev_c: float, rev_t: float) -> dict:
            return {
                "name": "net_revenue",
                "metric": "arpu",
                "direction": "increase",
                "max_relative_change": 0.05,
                "variants": [
                    {
                        "name": "control",
                        "visitors": n,
                        "revenue_sum": rev_c,
                        "revenue_sum_squares": 1_000_000.0,
                    },
                    {
                        "name": "treatment",
                        "visitors": n,
                        "revenue_sum": rev_t,
                        "revenue_sum_squares": 1_000_000.0,
                    },
                ],
            }

        ok(run(tmp_path, payload(LOOK_1, arpu_guardrail(20000, 50000.0, 51000.0))))
        # Refunds reduce revenue_sum while visitors increase.
        out = ok(run(tmp_path, payload(LOOK_2, arpu_guardrail(40000, 48000.0, 49000.0))))
        assert "state_mismatch" not in out["risk_flags"]
        assert read_state(tmp_path)["looks"][1]["guardrails"]["net_revenue"]["arms"]["control"] == {
            "visitors": 40000,
            "revenue_sum": 48000.0,
        }
        # Dropping guardrail visitors is still rejected.
        result = run(tmp_path, payload(LOOK_3, arpu_guardrail(30000, 60000.0, 61000.0)))
        self.assert_rejected(
            result, "guardrail 'net_revenue': visitors for control decreased from 40000 to 30000"
        )

    def test_a_decreasing_ratio_guardrail_sums_are_accepted(self, tmp_path):
        def ratio_guardrail(n: int, num_c: float, den_c: float) -> dict:
            return {
                "name": "margin_ratio",
                "metric": "ratio",
                "direction": "increase",
                "max_relative_change": 0.05,
                "variants": [
                    {
                        "name": "control",
                        "visitors": n,
                        "numerator_sum": num_c,
                        "numerator_sum_squares": num_c * num_c / n + 5000.0,
                        "denominator_sum": den_c,
                        "denominator_sum_squares": den_c * den_c / n + 200.0,
                        "numerator_denominator_sum": num_c * den_c / n,
                    },
                    {
                        "name": "treatment",
                        "visitors": n,
                        "numerator_sum": num_c + 10.0,
                        "numerator_sum_squares": (num_c + 10.0) ** 2 / n + 5000.0,
                        "denominator_sum": den_c,
                        "denominator_sum_squares": den_c * den_c / n + 200.0,
                        "numerator_denominator_sum": (num_c + 10.0) * den_c / n,
                    },
                ],
            }

        ok(run(tmp_path, payload(LOOK_1, ratio_guardrail(20000, 5000.0, 1200.0))))
        out = ok(run(tmp_path, payload(LOOK_2, ratio_guardrail(40000, -500.0, 1150.0))))
        assert "state_mismatch" not in out["risk_flags"]
        assert read_state(tmp_path)["looks"][1]["guardrails"]["margin_ratio"]["arms"][
            "control"
        ] == {
            "visitors": 40000,
            "numerator_sum": -500.0,
            "denominator_sum": 1150.0,
        }

    def test_a_dropped_guardrail_is_rejected(self, tmp_path):
        self.start(tmp_path)
        data = payload(LOOK_2)
        del data["guardrails"]
        self.assert_rejected(run(tmp_path, data), "guardrail 'error_rate': in the state file")

    def test_an_added_guardrail_is_rejected(self, tmp_path):
        self.start(tmp_path)
        n, *_ = LOOK_2
        extra = {**guardrail(n, 10, 12), "name": "latency"}
        result = run(tmp_path, payload(LOOK_2, guardrail(n, 420, 480), extra))
        self.assert_rejected(result, "guardrail 'latency': not in the state file")

    def test_a_redefined_guardrail_is_rejected(self, tmp_path):
        self.start(tmp_path)
        n, *_ = LOOK_2
        result = run(tmp_path, payload(LOOK_2, guardrail(n, 420, 480, max_relative_change=0.5)))
        self.assert_rejected(result, "guardrail 'error_rate' max_relative_change: 0.0")

    def test_a_forced_redefinition_is_flagged_and_decided_on_its_own_data(self, tmp_path):
        self.start(tmp_path)
        n, *_ = LOOK_2
        relaxed = payload(LOOK_2, guardrail(n, 420, 480, max_relative_change=0.5))
        out = ok(run(tmp_path, relaxed, "--force"))
        assert "state_mismatch" in out["risk_flags"]
        g = only_guardrail(out)
        assert g["outcome"] != "regressed"
        assert read_state(tmp_path)["guardrails"]["error_rate"]["max_relative_change"] == 0.0

    def test_a_forced_look_regression_does_not_carry_to_later_looks(self, tmp_path):
        ok(run(tmp_path, payload((20000, 800, 850, 200, 205))))
        # Forced past a primary count decrease, with a guardrail regression of its own.
        forced = ok(run(tmp_path, payload((15000, 600, 640, 400, 560)), "--force"))
        assert only_guardrail(forced)["outcome"] == "regressed"
        later = ok(run(tmp_path, payload((60000, 2400, 2550, 640, 650)), "--force"))
        assert only_guardrail(later)["outcome"] != "regressed"


class TestStateFile:
    def test_a_file_written_before_guardrails_were_tracked_continues(self, tmp_path):
        ok(run(tmp_path, payload(LOOK_1)))
        path = tmp_path / "g.state.json"
        legacy = read_state(tmp_path)
        del legacy["guardrails"]
        for look in legacy["looks"]:
            del look["guardrails"]
        path.write_text(json.dumps(legacy), encoding="utf-8")

        out = ok(run(tmp_path, payload(LOOK_2)))
        # Nothing recorded to carry: look 2 is decided on its own data, and starts tracking.
        assert only_guardrail(out)["outcome"] == "inconclusive"
        recorded = read_state(tmp_path)["guardrails"]["error_rate"]
        assert recorded["sequential_tau"] == {
            "treatment": only_guardrail(out)["comparison"]["sequential_tau"]
        }
        third = only_guardrail(ok(run(tmp_path, payload(LOOK_3))))
        assert third["comparison"]["sequential_tau"] == recorded["sequential_tau"]["treatment"]

    def test_the_state_file_and_output_match_their_schemas(self, tmp_path):
        for look in (LOOK_1, LOOK_2):
            out = ok(run(tmp_path, payload(look)))
            assert validate_json_schema(out, get_schema("analyze-output")) == []
            state = read_state(tmp_path)
            assert validate_json_schema(state, get_schema("sequential-state")) == []

    def test_a_malformed_guardrail_record_is_a_clean_error(self, tmp_path):
        ok(run(tmp_path, payload(LOOK_1)))
        path = tmp_path / "g.state.json"
        state = read_state(tmp_path)
        state["looks"][0]["guardrails"]["error_rate"]["comparisons"]["treatment"]["regressed"] = 1
        path.write_text(json.dumps(state), encoding="utf-8")
        result = run(tmp_path, payload(LOOK_2))
        assert result.exit_code == 1, result.output
        assert "looks[0].guardrails must map" in result.output


def test_statistical_guardrails_sharing_a_name_are_rejected_under_state(tmp_path):
    n, *_ = LOOK_1
    result = run(tmp_path, payload(LOOK_1, guardrail(n, 200, 330), guardrail(n, 10, 12)))
    assert result.exit_code == 1, result.output
    assert "'error_rate' is used more than once" in result.output
    assert not (tmp_path / "g.state.json").exists()


def test_statistical_guardrails_sharing_a_name_in_project_config_are_rejected_under_state(
    tmp_path, monkeypatch
):
    # Guardrails come only from the input file or [tool.abwise], never from a repeatable CLI
    # flag, so a duplicate name is invalid input (exit 1) on both paths, not a flag conflict.
    n, *_ = LOOK_1
    tables = "".join(
        f"""
[[tool.abwise.guardrails]]
name = "error_rate"
metric = "conversion_rate"
direction = "decrease"
max_relative_change = 0.0
variants = [
    {{ name = "control", visitors = {n}, conversions = {c} }},
    {{ name = "treatment", visitors = {n}, conversions = {t} }},
]
"""
        for c, t in ((200, 330), (10, 12))
    )
    (tmp_path / "pyproject.toml").write_text(f"[tool.abwise]\n{tables}", encoding="utf-8")
    data = payload(LOOK_1)
    del data["guardrails"]
    (tmp_path / "look.json").write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(cli, ["analyze", "look.json", "--state", "g.state.json"])
    assert result.exit_code == 1, result.output
    assert "'error_rate' is used more than once" in result.output
    assert not (tmp_path / "g.state.json").exists()

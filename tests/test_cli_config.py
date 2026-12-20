"""`[tool.abwise]` project config: --no-config and analysis_settings.config_source."""

import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

from click.testing import CliRunner
from test_schema import validate_json_schema

from abwise.cli import cli
from abwise.schemas import get_schema

CSV_BASIC = "variant,visitors,conversions\ncontrol,1000,40\nv1,1000,52\n"
JSON_BASIC = {
    "experiment_name": "cfg",
    "variants": [
        {"name": "control", "visitors": 1000, "conversions": 40, "is_control": True},
        {"name": "v1", "visitors": 1000, "conversions": 52, "is_control": False},
    ],
}


@contextmanager
def chdir(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class ProjectConfigTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name).resolve()
        (self.dir / "in.csv").write_text(CSV_BASIC, encoding="utf-8")
        (self.dir / "in.json").write_text(json.dumps(JSON_BASIC), encoding="utf-8")

    def pyproject(self, body):
        path = self.dir / "pyproject.toml"
        path.write_text(body, encoding="utf-8")
        return path

    def analyze(self, *args):
        with chdir(self.dir):
            result = CliRunner().invoke(cli, ["analyze", *map(str, args)])
        self.assertEqual(result.exit_code, 0, result.output)
        return json.loads(result.stdout)

    def test_config_source_reports_applied_pyproject_path(self):
        path = self.pyproject("[tool.abwise]\nalpha = 0.1\nsamples = 2000\n")
        for src in ("in.csv", "in.json"):
            with self.subTest(src=src):
                settings = self.analyze("--input", src, "--method", "bayesian")["analysis_settings"]
                self.assertEqual(settings["config_source"], str(path))
                self.assertEqual(settings["alpha"], 0.1)
                self.assertEqual(settings["samples"], 2000)

    def test_config_expected_split_error_names_pyproject(self):
        path = self.pyproject("[tool.abwise]\nexpected_split = [0.5, 0.3, 0.2]\n")
        for src in ("in.csv", "in.json"):
            with self.subTest(src=src), chdir(self.dir):
                result = CliRunner().invoke(cli, ["analyze", src, "--method", "fixed"])
                self.assertEqual(result.exit_code, 1, result.output)
                self.assertIn(
                    "expected_split length (3) must match number of variants (2). This "
                    f"expected_split is set in [tool.abwise] in {path}: fix it there, override "
                    "it with --expected-split, or pass --no-config.",
                    result.stderr,
                )

    def test_expected_split_from_the_command_line_does_not_blame_pyproject(self):
        self.pyproject("[tool.abwise]\nexpected_split = [0.5, 0.5]\n")
        with chdir(self.dir):
            result = CliRunner().invoke(
                cli, ["analyze", "in.csv", "--method", "fixed", "--expected-split", "1,1,1"]
            )
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("expected_split length (3)", result.stderr)
        self.assertNotIn("pyproject", result.stderr)

    def test_no_config_ignores_pyproject_completely(self):
        self.pyproject('[tool.abwise]\nalpha = 0.1\nsamples = 2000\nmethod = "fixed"\n')
        for src in ("in.csv", "in.json"):
            with self.subTest(src=src):
                # The config's method is ignored too, so no method is left.
                with chdir(self.dir):
                    unset = CliRunner().invoke(cli, ["analyze", "--input", src, "--no-config"])
                self.assertEqual(unset.exit_code, 2, unset.output)
                self.assertIn("analyze needs a method", unset.output)
                data = self.analyze("--input", src, "--no-config", "--method", "bayesian")
                settings = data["analysis_settings"]
                self.assertIsNone(settings["config_source"])
                self.assertEqual(settings["alpha"], 0.05)
                self.assertEqual(settings["samples"], 50000)

    def test_no_config_skips_malformed_pyproject(self):
        self.pyproject("[tool.abwise\nthis is not toml")
        settings = self.analyze("--input", "in.csv", "--no-config", "--method", "bayesian")[
            "analysis_settings"
        ]
        self.assertIsNone(settings["config_source"])


ROWS_CSV = "variant,revenue\ncontrol,1\ncontrol,0\ncontrol,5\nt,2\nt,0\nt,7\n"


class ConfigCase(NamedTuple):
    config_line: str
    src: str
    same_value_flag: str | None
    error_says: str


class ConfigValueErrorTests(unittest.TestCase):
    CASES = (
        ConfigCase("winsorize = 0.99", "in.csv", "--winsorize=0.99", "requires row-level ARPU"),
        ConfigCase(
            "winsorize = 0.3", "rows.csv", "--winsorize=0.3", "strictly between 0.5 and 1.0"
        ),
        ConfigCase("alpha = 1.5", "in.csv", "--alpha=1.5", "alpha must be in (0, 1)"),
        ConfigCase(
            "quantile = 0.95",
            "in.csv",
            "--quantile=0.95",
            "only applies with --primary-metric quantile",
        ),
        ConfigCase("bootstrap_samples = 50", "rows.csv", "--bootstrap-samples=50", ">= 100"),
        ConfigCase(
            "bootstrap_samples = 200", "in.csv", "--bootstrap-samples=200", "row-level ARPU"
        ),
        ConfigCase(
            'covariate_column = "x"', "in.csv", "--covariate-column=x", "row-level CSV/XLSX"
        ),
        ConfigCase(
            'cuped_missing = "indicator"', "in.csv", "--cuped-missing=indicator", "row-level"
        ),
        ConfigCase("cuped_folds = 1", "rows.csv", "--cuped-folds=1", ">= 2"),
        ConfigCase("winsorize = 0.99", "in.json", "--winsorize=0.99", "aggregated JSON inputs"),
        ConfigCase("rope = { foo = [0, 1] }", "in.csv", None, "unknown metric key(s): foo"),
    )

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name).resolve()
        (self.dir / "in.csv").write_text(CSV_BASIC, encoding="utf-8")
        (self.dir / "rows.csv").write_text(ROWS_CSV, encoding="utf-8")
        (self.dir / "in.json").write_text(json.dumps(JSON_BASIC), encoding="utf-8")

    def run_analyze(self, *args):
        with chdir(self.dir):
            return CliRunner().invoke(cli, ["analyze", *args, "--method", "fixed"])

    def test_error_names_the_key_and_pyproject_not_a_flag_or_the_input(self):
        path = self.dir / "pyproject.toml"
        for line, src, flag, says in self.CASES:
            key = line.split(" = ")[0]
            with self.subTest(config=line, src=src):
                path.write_text(f"[tool.abwise]\n{line}\n", encoding="utf-8")
                result = self.run_analyze(src)
                self.assertIn(says, result.stderr)
                self.assertIn(f"This {key} is set in [tool.abwise] in {path}", result.stderr)
                self.assertNotIn("Could not read", result.stderr)
                if flag is not None:
                    flag_name = flag.split("=")[0]
                    before_hint = result.stderr.split("This ")[0]
                    self.assertNotIn(flag_name, before_hint)
                    path.unlink()
                    from_flag = self.run_analyze(src, flag)
                    self.assertEqual(result.exit_code, from_flag.exit_code, from_flag.output)
                    self.assertNotIn("[tool.abwise]", from_flag.stderr)

    def test_input_value_is_not_blamed_on_the_config(self):
        (self.dir / "pyproject.toml").write_text("[tool.abwise]\nalpha = 0.1\n", encoding="utf-8")
        (self.dir / "in.json").write_text(json.dumps({**JSON_BASIC, "alpha": 1.5}))
        result = self.run_analyze("in.json")
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("alpha must be in (0, 1)", result.stderr)
        self.assertNotIn("[tool.abwise]", result.stderr)


class DecisionPolicyLayerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name).resolve()

    def write_json(self, **extra):
        payload = {**JSON_BASIC, "method": "bayesian", **extra}
        (self.dir / "in.json").write_text(json.dumps(payload), encoding="utf-8")

    def invoke(self, *args):
        with chdir(self.dir):
            return CliRunner().invoke(cli, ["analyze", *args])

    def policy(self, *args):
        result = self.invoke(*args)
        self.assertEqual(result.exit_code, 0, result.output)
        return json.loads(result.stdout)["analysis_settings"]["decision_policy"]

    def test_cli_flag_keeps_the_input_files_other_thresholds(self):
        self.write_json(
            decision_policy={"bayes_prob_beats_control": 0.99, "max_expected_loss": 1e-5}
        )
        thresholds = self.policy("in.json", "--prob-threshold", "0.9")["thresholds"]
        self.assertEqual(thresholds["bayes_prob_beats_control"], 0.9)
        self.assertEqual(thresholds["max_expected_loss"], 1e-5)

    def test_input_files_policy_overrides_config_policy_field_by_field(self):
        (self.dir / "pyproject.toml").write_text(
            "[tool.abwise.decision_policy]\nbayes_prob_beats_control = 0.5\n"
            "max_expected_loss = 0.01\n",
            encoding="utf-8",
        )
        self.write_json(decision_policy={"bayes_prob_beats_control": 0.99})
        thresholds = self.policy("in.json")["thresholds"]
        self.assertEqual(thresholds["bayes_prob_beats_control"], 0.99)
        self.assertEqual(thresholds["max_expected_loss"], 0.01)

    def test_cli_flag_keeps_config_thresholds_for_tables(self):
        (self.dir / "pyproject.toml").write_text(
            "[tool.abwise.decision_policy]\nmax_expected_loss = 1e-5\n", encoding="utf-8"
        )
        (self.dir / "in.csv").write_text(CSV_BASIC, encoding="utf-8")
        thresholds = self.policy("in.csv", "--method", "bayesian", "--prob-threshold", "0.9")[
            "thresholds"
        ]
        self.assertEqual(thresholds["bayes_prob_beats_control"], 0.9)
        self.assertEqual(thresholds["max_expected_loss"], 1e-5)

    def assert_points_to_decision_policy(self, result):
        # Exit 1: a setting that parses but is invalid (docs/agents.md, Exit codes).
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertEqual(result.stdout, "")
        self.assertIn("decision_thresholds", result.stderr)
        self.assertIn("decision_policy", result.stderr)
        self.assertNotIn("Traceback", result.output)

    def test_decision_thresholds_in_json_input_is_rejected(self):
        for method in ("bayesian", "sequential", "fixed"):
            with self.subTest(method=method):
                self.write_json(method=method, decision_thresholds={"max_expected_loss": 1e-5})
                self.assert_points_to_decision_policy(self.invoke("in.json"))

    def test_decision_thresholds_in_config_is_rejected(self):
        (self.dir / "pyproject.toml").write_text(
            "[tool.abwise.decision_thresholds]\nmax_expected_loss = 1e-5\n", encoding="utf-8"
        )
        (self.dir / "in.csv").write_text(CSV_BASIC, encoding="utf-8")
        self.write_json()
        for args in (("in.csv", "--method", "bayesian"), ("in.json",)):
            with self.subTest(args=args):
                self.assert_points_to_decision_policy(self.invoke(*args))


PLANNING_COMMANDS = {
    "duration": [
        "duration",
        "--metric",
        "conversion_rate",
        "--method",
        "fixed",
        "--baseline-rate",
        "0.05",
        "--relative-mde",
        "0.1",
        "--daily-traffic",
        "10000",
    ],
    "power": [
        "power",
        "--metric",
        "conversion_rate",
        "--method",
        "fixed",
        "--baseline-rate",
        "0.05",
        "--relative-mde",
        "0.1",
        "--n-per-variant",
        "20000",
    ],
}


class PlanningConfigSourceTests(unittest.TestCase):
    """duration and power say which pyproject.toml shaped the plan, like analyze does."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name).resolve()

    def plan(self, command, *extra):
        with chdir(self.dir):
            result = CliRunner().invoke(cli, [*PLANNING_COMMANDS[command], *extra])
        self.assertEqual(result.exit_code, 0, result.output)
        out = json.loads(result.stdout)
        errors = validate_json_schema(out, get_schema(f"{command}-output"))
        self.assertEqual(errors, [], f"{command}-output: {errors}")
        return out

    def test_config_source_names_the_pyproject_that_set_cuped_r_squared(self):
        path = self.dir / "pyproject.toml"
        path.write_text("[tool.abwise]\ncuped_r_squared = 0.3\n", encoding="utf-8")
        for command in PLANNING_COMMANDS:
            with self.subTest(command=command):
                out = self.plan(command)
                self.assertEqual(out["config_source"], str(path))
                self.assertEqual(out["assumptions"]["cuped_r_squared"], 0.3)

    def test_out_of_range_cuped_r_squared_names_pyproject(self):
        path = self.dir / "pyproject.toml"
        path.write_text("[tool.abwise]\ncuped_r_squared = 2.0\n", encoding="utf-8")
        for command in PLANNING_COMMANDS:
            with self.subTest(command=command), chdir(self.dir):
                result = CliRunner().invoke(cli, PLANNING_COMMANDS[command])
                self.assertEqual(result.exit_code, 1, result.output)
                self.assertIn("cuped_r_squared must be in [0, 1)", result.stderr)
                self.assertIn(
                    f"This cuped_r_squared is set in [tool.abwise] in {path}", result.stderr
                )

    def test_config_source_is_null_with_no_config(self):
        (self.dir / "pyproject.toml").write_text(
            "[tool.abwise]\ncuped_r_squared = 0.3\n", encoding="utf-8"
        )
        for command in PLANNING_COMMANDS:
            with self.subTest(command=command):
                out = self.plan(command, "--no-config")
                self.assertIsNone(out["config_source"])
                self.assertNotIn("cuped_r_squared", out["assumptions"])

    def test_config_source_is_null_without_a_tool_abwise_table(self):
        for body in (None, '[project]\nname = "x"\n'):
            if body is not None:
                (self.dir / "pyproject.toml").write_text(body, encoding="utf-8")
            for command in PLANNING_COMMANDS:
                with self.subTest(command=command, pyproject=body):
                    self.assertIsNone(self.plan(command)["config_source"])


class PlanningConfigMethodTests(unittest.TestCase):
    """duration and power read `method` from [tool.abwise] and report the keys they did not use."""

    DURATION = [
        "duration", "--baseline-rate", "0.05", "--relative-mde", "0.1", "--daily-traffic", "10000",
    ]  # fmt: skip
    POWER = [
        "power", "--baseline-rate", "0.05", "--relative-mde", "0.1", "--n-per-variant", "20000",
    ]  # fmt: skip
    COMMANDS = {"duration": DURATION, "power": POWER}

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name).resolve()
        self.path = self.dir / "pyproject.toml"

    def config(self, body):
        self.path.write_text(f"[tool.abwise]\n{body}\n", encoding="utf-8")

    def run_cli(self, command, *extra):
        with chdir(self.dir):
            return CliRunner().invoke(cli, [*self.COMMANDS[command], *extra])

    def plan(self, command, *extra):
        result = self.run_cli(command, *extra)
        self.assertEqual(result.exit_code, 0, result.output)
        out = json.loads(result.stdout)
        errors = validate_json_schema(out, get_schema(f"{command}-output"))
        self.assertEqual(errors, [], f"{command}-output: {errors}")
        return out

    def test_method_comes_from_config(self):
        self.config('method = "sequential"')
        for command in self.COMMANDS:
            with self.subTest(command=command):
                self.assertEqual(self.plan(command)["method"], "sequential")

    def test_flag_beats_config_method(self):
        self.config('method = "sequential"')
        for command in self.COMMANDS:
            with self.subTest(command=command):
                self.assertEqual(self.plan(command, "--method", "fixed")["method"], "fixed")

    def test_input_file_method_beats_config_method(self):
        self.config('method = "sequential"')
        (self.dir / "plan.json").write_text(
            json.dumps(
                {
                    "method": "fixed",
                    "baseline_rate": 0.05,
                    "relative_mde": 0.1,
                    "daily_traffic": 1e4,
                }
            ),
            encoding="utf-8",
        )
        with chdir(self.dir):
            result = CliRunner().invoke(cli, ["duration", "plan.json"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(json.loads(result.stdout)["method"], "fixed")

    def test_no_config_ignores_config_method(self):
        self.config('method = "sequential"')
        for command in self.COMMANDS:
            with self.subTest(command=command):
                result = self.run_cli(command, "--no-config")
                self.assertEqual(result.exit_code, 2, result.output)
                self.assertIn("method in [tool.abwise]", result.stderr)

    def test_power_rejects_config_methods_it_cannot_plan(self):
        for method in ("bayesian", "group-sequential"):
            with self.subTest(method=method):
                self.config(f'method = "{method}"')
                result = self.run_cli("power")
                self.assertEqual(result.exit_code, 1, result.output)
                self.assertIn("abwise duration", result.stderr)
                self.assertIn(f"This method is set in [tool.abwise] in {self.path}", result.stderr)
                self.assertIn("--method", result.stderr)
                self.assertEqual(self.run_cli("power", "--method", "fixed").exit_code, 0)

    def test_unknown_config_method_exits_1_naming_the_key(self):
        self.config('method = "bogus"')
        for command in self.COMMANDS:
            with self.subTest(command=command):
                result = self.run_cli(command)
                self.assertEqual(result.exit_code, 1, result.output)
                self.assertIn("Unknown method 'bogus'", result.stderr)
                self.assertIn(f"This method is set in [tool.abwise] in {self.path}", result.stderr)

    def test_duration_accepts_every_config_method_power_rejects(self):
        for method in ("bayesian", "group-sequential"):
            with self.subTest(method=method):
                self.config(f'method = "{method}"')
                self.assertEqual(self.plan("duration")["method"], method)

    def test_config_unused_lists_alpha_that_differs(self):
        self.config('method = "fixed"\nalpha = 0.1')
        for command in self.COMMANDS:
            with self.subTest(command=command):
                out = self.plan(command)
                self.assertEqual(out["config_unused"], ["alpha"])
                self.assertEqual(out["assumptions"]["alpha"], 0.05)

    def test_config_unused_skips_alpha_when_the_flag_matches(self):
        self.config('method = "fixed"\nalpha = 0.1')
        for command in self.COMMANDS:
            with self.subTest(command=command):
                self.assertEqual(self.plan(command, "--alpha", "0.1")["config_unused"], [])

    def test_config_unused_skips_alpha_for_bayesian_duration(self):
        self.config('method = "bayesian"\nalpha = 0.1')
        self.assertEqual(self.plan("duration")["config_unused"], [])

    def test_config_unused_compares_expected_split_with_the_plan(self):
        self.config('method = "fixed"\nexpected_split = [90, 10]')
        self.assertEqual(self.plan("duration", "--expected-split", "0.9,0.1")["config_unused"], [])
        self.assertEqual(self.plan("duration")["config_unused"], ["expected_split"])
        self.assertEqual(
            self.plan("duration", "--expected-split", "0.8,0.2")["config_unused"],
            ["expected_split"],
        )
        by_total = ["--n-total", "20000"]
        power = self.COMMANDS["power"][:-2]  # drop --n-per-variant 20000
        with chdir(self.dir):
            same = CliRunner().invoke(cli, [*power, *by_total, "--expected-split", "9,1"])
            equal = CliRunner().invoke(cli, [*power, *by_total])
        self.assertEqual(json.loads(same.stdout)["config_unused"], [])
        self.assertEqual(json.loads(equal.stdout)["config_unused"], ["expected_split"])

    def test_config_unused_equal_split_matches_an_equal_plan(self):
        self.config('method = "fixed"\nexpected_split = [1, 1, 1]')
        self.assertEqual(self.plan("duration", "--n-variants", "3")["config_unused"], [])
        self.assertEqual(self.plan("duration")["config_unused"], ["expected_split"])

    def test_config_unused_lists_a_table_split(self):
        self.config('method = "fixed"\n[tool.abwise.expected_split]\ncontrol = 1\nv1 = 1')
        for command in self.COMMANDS:
            with self.subTest(command=command):
                self.assertEqual(self.plan(command)["config_unused"], ["expected_split"])

    def test_config_unused_lists_both_sorted(self):
        self.config('method = "fixed"\nalpha = 0.1\nexpected_split = [3, 1]')
        for command in self.COMMANDS:
            with self.subTest(command=command):
                self.assertEqual(self.plan(command)["config_unused"], ["alpha", "expected_split"])

    def test_config_unused_is_empty_with_no_config(self):
        self.config('method = "fixed"\nalpha = 0.1\nexpected_split = [3, 1]')
        for command in self.COMMANDS:
            with self.subTest(command=command):
                out = self.plan(command, "--method", "fixed", "--no-config")
                self.assertEqual(out["config_unused"], [])


class TabularSecondaryMetricsConfigTests(unittest.TestCase):
    """[tool.abwise] secondary_metrics and secondary_correction apply to CSV/XLSX like JSON (#552)."""

    CONFIG = """\
[tool.abwise]
method = "fixed"
secondary_correction = "bh"

[[tool.abwise.secondary_metrics]]
name = "signup_rate"
metric = "conversion_rate"
variants = [
  { name = "control", visitors = 1000, conversions = 100 },
  { name = "treatment", visitors = 1000, conversions = 140 },
]

[[tool.abwise.secondary_metrics]]
name = "checkout_rate"
metric = "conversion_rate"
variants = [
  { name = "control", visitors = 1000, conversions = 200 },
  { name = "treatment", visitors = 1000, conversions = 205 },
]
"""

    CSV_AGG = "variant,visitors,conversions\ncontrol,1000,40\ntreatment,1000,52\n"
    CSV_STRATIFIED = (
        "variant,stratum,visitors,conversions\n"
        "control,us,500,20\n"
        "treatment,us,500,26\n"
        "control,eu,500,20\n"
        "treatment,eu,500,26\n"
    )
    JSON_AGG = {
        "variants": [
            {"name": "control", "visitors": 1000, "conversions": 40, "is_control": True},
            {"name": "treatment", "visitors": 1000, "conversions": 52, "is_control": False},
        ]
    }

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name).resolve()
        (self.dir / "pyproject.toml").write_text(self.CONFIG, encoding="utf-8")
        (self.dir / "in.csv").write_text(self.CSV_AGG, encoding="utf-8")
        (self.dir / "in.json").write_text(json.dumps(self.JSON_AGG), encoding="utf-8")

    def invoke(self, *args, input_text=None):
        with chdir(self.dir):
            return CliRunner().invoke(cli, ["analyze", *args], input=input_text)

    def test_aggregated_csv_matches_json_secondary_metrics_and_correction(self):
        json_res = self.invoke("in.json")
        csv_res = self.invoke("in.csv")
        self.assertEqual(json_res.exit_code, 0, json_res.output)
        self.assertEqual(csv_res.exit_code, 0, csv_res.output)
        json_out = json.loads(json_res.stdout)
        csv_out = json.loads(csv_res.stdout)
        self.assertEqual(len(csv_out["secondary_metrics"]), 2)
        self.assertEqual(csv_out["secondary_metrics"], json_out["secondary_metrics"])
        self.assertEqual(
            csv_out["analysis_settings"]["multiple_comparisons"]["secondary_metrics"],
            json_out["analysis_settings"]["multiple_comparisons"]["secondary_metrics"],
        )
        self.assertEqual(
            csv_out["analysis_settings"]["multiple_comparisons"]["secondary_metrics"]["correction"],
            "bh",
        )

    def test_xlsx_matches_json_secondary_metrics_and_correction(self):
        from openpyxl import Workbook

        wb = Workbook()
        ws = wb.active
        ws.append(["variant", "visitors", "conversions"])
        ws.append(["control", 1000, 40])
        ws.append(["treatment", 1000, 52])
        xlsx_path = self.dir / "in.xlsx"
        wb.save(xlsx_path)

        json_out = json.loads(self.invoke("in.json").stdout)
        xlsx_res = self.invoke("in.xlsx")
        self.assertEqual(xlsx_res.exit_code, 0, xlsx_res.output)
        xlsx_out = json.loads(xlsx_res.stdout)
        self.assertEqual(xlsx_out["secondary_metrics"], json_out["secondary_metrics"])
        self.assertEqual(
            xlsx_out["analysis_settings"]["multiple_comparisons"]["secondary_metrics"],
            json_out["analysis_settings"]["multiple_comparisons"]["secondary_metrics"],
        )

    def test_row_level_stdin_and_stratified_csv_apply_configured_secondary_metrics(self):
        json_out = json.loads(self.invoke("in.json").stdout)

        rows_lines = ["variant,converted"]
        rows_lines.extend(["control,1"] * 40 + ["control,0"] * 960)
        rows_lines.extend(["treatment,1"] * 52 + ["treatment,0"] * 948)
        (self.dir / "rows.csv").write_text("\n".join(rows_lines) + "\n", encoding="utf-8")
        (self.dir / "strat.csv").write_text(self.CSV_STRATIFIED, encoding="utf-8")

        cases = (
            ("row-level", ("rows.csv",), None),
            ("stdin-csv", ("-",), self.CSV_AGG),
            ("stratified", ("strat.csv", "--stratum-column", "stratum"), None),
        )
        for label, args, stdin in cases:
            with self.subTest(case=label):
                res = self.invoke(*args, input_text=stdin)
                self.assertEqual(res.exit_code, 0, res.output)
                out = json.loads(res.stdout)
                self.assertEqual(out["secondary_metrics"], json_out["secondary_metrics"])
                self.assertEqual(
                    out["analysis_settings"]["multiple_comparisons"]["secondary_metrics"],
                    json_out["analysis_settings"]["multiple_comparisons"]["secondary_metrics"],
                )

    def test_bayesian_override_on_csv_ignores_secondary_correction_and_keeps_secondary_metrics(
        self,
    ):
        res = self.invoke(
            "in.csv", "--method", "bayesian", "--samples", "2000", "--random-seed", "7"
        )
        self.assertEqual(res.exit_code, 0, res.output)
        out = json.loads(res.stdout)
        self.assertEqual(len(out["secondary_metrics"]), 2)
        self.assertNotIn("secondary_metrics", out["analysis_settings"]["multiple_comparisons"])

    def test_invalid_secondary_correction_and_metrics_in_config_blame_pyproject(self):
        path = self.dir / "pyproject.toml"
        cases = (
            (
                'secondary_correction = "holm"',
                "secondary_correction",
                "secondary_correction must be one of: per_metric, bh",
                "--secondary-correction",
            ),
            (
                "secondary_metrics = [1]",
                "secondary_metrics",
                "Each secondary_metrics entry must be a JSON object",
                "--secondary-metrics",
            ),
        )
        for line, key, expected_msg, nonexistent_flag in cases:
            for src in ("in.csv", "in.json"):
                with self.subTest(key=key, src=src):
                    path.write_text(f'[tool.abwise]\nmethod = "fixed"\n{line}\n', encoding="utf-8")
                    res = self.invoke(src)
                    self.assertEqual(res.exit_code, 1, res.output)
                    self.assertIn(expected_msg, res.stderr)
                    self.assertIn(f"This {key} is set in [tool.abwise] in {path}", res.stderr)
                    self.assertIn("--no-config", res.stderr)
                    self.assertNotIn(nonexistent_flag, res.stderr)

    def test_group_sequential_ignores_config_secondary_correction_without_secondary_metrics(self):
        path = self.dir / "pyproject.toml"
        path.write_text('[tool.abwise]\nsecondary_correction = "bh"\n', encoding="utf-8")
        state_file = self.dir / "gs_state.json"
        res = self.invoke(
            "in.csv",
            "--method",
            "group-sequential",
            "--state",
            str(state_file),
            "--max-n-total",
            "4000",
        )
        self.assertEqual(res.exit_code, 0, res.output)
        out = json.loads(res.stdout)
        self.assertNotIn("secondary_metrics", out["analysis_settings"]["multiple_comparisons"])


if __name__ == "__main__":
    unittest.main()

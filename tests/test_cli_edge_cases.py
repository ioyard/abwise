import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from conftest import chdir, conversion_payload, invoke_fails, run_cli
from openpyxl import Workbook

CSV_BASIC = "variant,visitors,conversions\ncontrol,1000,40\nv1,1000,52\n"

DURATION_ARGS = ["--baseline-rate", "0.04", "--relative-mde", "0.05", "--daily-traffic", "50000"]


class TmpDirCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def write(self, name, text):
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def write_json(self, name, payload):
        return self.write(name, json.dumps(payload))


class OutputFileTests(TmpDirCase):
    def test_output_writes_json_file_and_silences_stdout(self):
        src = self.write("in.csv", CSV_BASIC)
        out = self.dir / "a" / "b" / "result.json"
        result = run_cli(
            "analyze", "--input", src, "--method", "bayesian", "--output", out, "--samples", 2000
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(result.output.strip(), "")
        data = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(data["experiment_name"], "in")

    def test_report_dash_without_output_exits_2_and_creates_no_file(self):
        src = self.write("in.csv", CSV_BASIC)
        with chdir(self.dir):
            result = run_cli("analyze", "--input", src, "--report", "-", "--samples", 2000)
            dash_exists = (self.dir / "-").exists()
        invoke_fails(result, 2, "Error", "--output")
        self.assertFalse(dash_exists, "must not create a literal '-' file")

        # --output - sends JSON to stdout too, so it collides with --report - the same way.
        both = run_cli("analyze", src, "--output", "-", "--report", "-", "--samples", 2000)
        invoke_fails(both, 2, "Error", "--output")

    # The report footer names the run time, so both runs must read the same clock.
    @patch("abwise.cli._utc_now_iso", lambda: "2026-01-02T03:04:05Z")
    def test_text_prints_the_report_in_place_of_json(self):
        src = self.write("in.csv", CSV_BASIC)
        out, report = self.dir / "out.json", self.dir / "report.md"
        args = ["analyze", src, "--method", "sequential"]
        self.assertEqual(run_cli(*args, "--output", out, "--report", report).exit_code, 0)
        text = run_cli(*args, "--text", cwd=self.dir)
        self.assertEqual(text.exit_code, 0, text.output)
        self.assertEqual(text.stdout, report.read_text(encoding="utf-8"))
        self.assertTrue(text.stdout.endswith("\n") and not text.stdout.endswith("\n\n"))
        self.assertEqual(
            sorted(p.name for p in self.dir.iterdir()), ["in.csv", out.name, report.name]
        )

    def test_text_rejects_other_outputs_and_validate_only(self):
        src = self.write("in.csv", CSV_BASIC)
        for extra in (
            ["--output", "out.json"],
            ["--report", "report.md"],
            ["--validate-only"],
        ):
            with self.subTest(extra=extra):
                result = run_cli(
                    "analyze", src, "--method", "sequential", "--text", *extra, cwd=self.dir
                )
                invoke_fails(result, 2, "Error")
                self.assertEqual([p.name for p in self.dir.iterdir()], ["in.csv"])

    def test_text_still_writes_state_and_works_with_aa(self):
        src = self.write("in.csv", CSV_BASIC)
        state = self.dir / "look.state.json"
        result = run_cli("analyze", src, "--method", "sequential", "--text", "--state", state)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertTrue(result.stdout.startswith("# A/B Analysis Report"))
        self.assertEqual(len(json.loads(state.read_text(encoding="utf-8"))["looks"]), 1)

        aa = run_cli("analyze", src, "--method", "sequential", "--text", "--aa")
        self.assertEqual(aa.exit_code, 0, aa.output)
        self.assertIn("A/A Validation", aa.stdout)


class PrecedenceTests(TmpDirCase):
    def pyproject(self, body):
        self.write("pyproject.toml", body)

    def test_flag_beats_input_file_beats_pyproject_beats_default(self):
        payload = conversion_payload(
            method="bayesian",
            treatment=(1000, 52),
            experiment_name="from_json",
            treatment_name="v1",
            samples=3000,
            random_seed=11,
        )
        src = self.write_json("in.json", payload)
        self.pyproject("[tool.abwise]\nsamples = 5000\nrandom_seed = 5\nalpha = 0.1\n")

        settings = json.loads(run_cli("analyze", "--input", src.name, cwd=self.dir).stdout)[
            "analysis_settings"
        ]
        self.assertEqual(settings["samples"], 3000)  # input file > pyproject
        self.assertEqual(settings["random_seed"], 11)

        out = run_cli(
            "analyze", "--input", src.name, "--samples", 2000, "--random-seed", 99, cwd=self.dir
        )
        settings = json.loads(out.stdout)["analysis_settings"]
        self.assertEqual(settings["samples"], 2000)  # flag > input file
        self.assertEqual(settings["random_seed"], 99)
        self.assertEqual(settings["alpha"], 0.1)  # pyproject > default

    def test_no_recommend_disables_pyproject_policy(self):
        src = self.write("in.csv", CSV_BASIC)
        self.pyproject(
            "[tool.abwise]\nsamples = 2000\n\n[tool.abwise.decision_policy]\n"
            "enabled = true\nbayes_prob_beats_control = 0.8\nmax_expected_loss = 0.01\n"
        )
        result = run_cli(
            "analyze", "--method", "bayesian", "--input", src.name, "--no-recommend", cwd=self.dir
        )
        self.assertEqual(result.exit_code, 0, result.output)
        data = json.loads(result.stdout)
        self.assertIsNone(data["recommendation"])
        self.assertFalse(data["analysis_settings"]["decision_policy"]["enabled"])

    def test_prob_threshold_alone_enables_policy(self):
        src = self.write("in.csv", CSV_BASIC)
        result = run_cli(
            "analyze",
            "--method",
            "bayesian",
            "--input",
            src,
            "--prob-threshold",
            0.9,
            "--samples",
            2000,
        )
        self.assertEqual(result.exit_code, 0, result.output)
        data = json.loads(result.stdout)
        self.assertIsNotNone(data["recommendation"])
        self.assertTrue(data["analysis_settings"]["decision_policy"]["enabled"])


class XlsxSheetTests(TmpDirCase):
    def test_xlsx_one_sheet_with_data_needs_no_sheet(self):
        wb = Workbook()
        wb.active.title = "Notes"
        ws = wb.create_sheet("Results")
        for row in (["v", "n", "c"], ["control", 1000, 40], ["v1", 1000, 50]):
            ws.append(row)
        path = self.dir / "book.xlsx"
        wb.save(path)
        result = run_cli("analyze", path, "--method", "fixed")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(json.loads(result.stdout)["comparisons"][0]["treatment"], "v1")


def two_sheet_book(path, rows):
    """A workbook with sheets Jan and Feb holding the same ``rows``, saved with Feb active."""
    wb = Workbook()
    wb.active.title = "Jan"
    feb = wb.create_sheet("Feb")
    for row in rows:
        wb["Jan"].append(row)
        feb.append(row)
    wb.active = 1
    wb.save(path)
    return path


class AmbiguousSheetTests(TmpDirCase):
    def test_analyze_rejects_several_sheets_with_data(self):
        path = two_sheet_book(
            self.dir / "book.xlsx", [["v", "n", "c"], ["control", 1000, 40], ["v1", 1000, 50]]
        )
        invoke_fails(
            run_cli("analyze", path, "--method", "fixed"), 1, "Error", "Jan", "Feb", "--sheet"
        )
        chosen = run_cli("analyze", path, "--method", "fixed", "--sheet", "Jan")
        self.assertEqual(chosen.exit_code, 0, chosen.output)


class AnalyzeErrorTests(TmpDirCase):
    def test_blank_experiment_name_is_rejected(self):
        src = self.write("in.csv", CSV_BASIC)
        for blank in ("", "  "):
            with self.subTest(experiment_name=blank):
                result = run_cli(
                    "analyze", "--input", src, "--method", "fixed", "--experiment-name", blank
                )
                invoke_fails(result, 1, "Error", "--experiment-name must be a non-empty string")

    def test_experiment_name_is_stripped(self):
        src = self.write("in.csv", CSV_BASIC)
        result = run_cli(
            "analyze", "--input", src, "--method", "fixed", "--experiment-name", " checkout "
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(json.loads(result.stdout)["experiment_name"], "checkout")

    def test_json_array_instead_of_object(self):
        # Regression (was a bug): abwise/cli.py _deep_merge(input_payload, defaults) raises an uncaught
        # TypeError for a top-level JSON array; expected a clean "Input must be a JSON
        # object." error with exit code 1 and no traceback.
        src = self.write("arr.json", "[1, 2, 3]")
        result = run_cli("analyze", "--input", src)
        invoke_fails(result, 1, "Error")


class DurationCliTests(TmpDirCase):
    def test_more_variants_take_longer(self):
        seq = ["duration", "--method", "sequential", *DURATION_ARGS]
        two = json.loads(run_cli(*seq).stdout)
        four = json.loads(run_cli(*seq, "--n-variants", 4).stdout)
        self.assertGreater(four["estimated_days"], two["estimated_days"])

    def test_invalid_values(self):
        cases = [
            {"--baseline-rate": "1.5"},
            {"--relative-mde": "0"},
            {"--alpha": "0"},
        ]
        for override in cases:
            args = {"--baseline-rate": "0.04", "--relative-mde": "0.05", "--daily-traffic": "50000"}
            args.update(override)
            argv = ["duration", "--method", "sequential"]
            for key, value in args.items():
                argv += [key, value]
            with self.subTest(override=override):
                invoke_fails(run_cli(*argv), 1, "Error")


class MetaCommandTests(TmpDirCase):
    def test_doctor_strict_exits_1_on_failure_in_both_formats(self):
        failing = {
            "ok": False,
            "checks": [
                {
                    "name": "python_version",
                    "passed": False,
                    "detail": "3.10.0",
                    "required": ">=3.11",
                }
            ],
        }
        with patch("abwise.cli.run_doctor", return_value=failing):
            as_json = run_cli("doctor", "--strict")
            as_text = run_cli("doctor", "--strict", "--text")
            lenient = run_cli("doctor")
        self.assertEqual(as_json.exit_code, 1)
        self.assertFalse(json.loads(as_json.stdout)["ok"])
        self.assertEqual(as_text.exit_code, 1)
        self.assertIn("FAIL python_version", as_text.output)
        self.assertEqual(lenient.exit_code, 0)

    def test_example_input_round_trips_through_analyze(self):
        example = run_cli("example-input")
        self.assertEqual(example.exit_code, 0, example.output)
        payload = json.loads(example.stdout)
        self.assertNotIn("decision_policy", payload)  # recommendations are opt-in
        src = self.write("example.json", example.output)
        result = run_cli("analyze", "--input", src)
        self.assertEqual(result.exit_code, 0, result.output)
        data = json.loads(result.stdout)
        self.assertEqual(data["experiment_name"], payload["experiment_name"])
        self.assertIsNone(data["recommendation"])


if __name__ == "__main__":
    unittest.main()

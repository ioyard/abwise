import json
import tempfile
import unittest
from pathlib import Path

from conftest import EXAMPLES, chdir, conversion_variants, invoke_fails, invoke_ok, run_cli


def _tmp_dir(case: unittest.TestCase) -> Path:
    tmp = tempfile.TemporaryDirectory()
    case.addCleanup(tmp.cleanup)
    return Path(tmp.name)


class AnalyzeCliTests(unittest.TestCase):
    def test_analyze_accepts_csv_without_mapping(self):
        input_path = _tmp_dir(self) / "input.csv"
        input_path.write_text(
            "variant_name,sessions,orders\ncontrol,1000,40\nv1,1000,45\n",
            encoding="utf-8",
        )
        payload = invoke_ok("analyze", "--method", "bayesian", "--input", input_path)
        self.assertEqual(payload["control_variant"], "control")
        self.assertIsNone(payload["recommendation"])
        self.assertEqual(
            payload["analysis_settings"]["input_interpretation"]["source_type"], "aggregated"
        )

    def test_analyze_surfaces_actionable_column_error(self):
        input_path = _tmp_dir(self) / "input.csv"
        input_path.write_text(
            "group_name,sessions\ncontrol,1000\nv1,1000\n",
            encoding="utf-8",
        )
        result = run_cli("analyze", "--method", "bayesian", "--input", input_path)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("at least 3 columns", result.output)

    def test_bundled_examples_analyze(self):
        cases = [
            ("conversion_multivariant.csv", "conversion_rate", []),
            ("arpu_bayesian.csv", "arpu", []),
            ("arpu_bayesian.xlsx", "arpu", ["--sheet", "Sheet1"]),
            ("arpu_sequential.csv", "arpu", ["--method", "sequential"]),
        ]
        for name, metric, extra in cases:
            sampling = [] if "sequential" in extra else ["--samples", "2000"]
            payload = invoke_ok(
                "analyze", "--method", "bayesian", "--input", EXAMPLES / name, *sampling, *extra
            )
            self.assertEqual(payload["analysis_settings"]["primary_metric"], metric, name)


class DurationCliTests(unittest.TestCase):
    def test_missing_assumptions_error_instead_of_prompt(self):
        result = run_cli("duration", "--baseline-rate", "0.04", stdin="")
        invoke_fails(result, 2, "--relative-mde", "--daily-traffic")

    def test_sequential_is_longer_than_fixed(self):
        args = ["--baseline-rate", "0.04", "--relative-mde", "0.05", "--daily-traffic", "50000"]
        seq_plan = invoke_ok("duration", "--method", "sequential", *args)
        fixed_plan = invoke_ok("duration", "--method", "fixed", *args)
        self.assertEqual(seq_plan["method"], "sequential")
        self.assertGreater(seq_plan["n_per_variant"], fixed_plan["n_per_variant"])

    def test_bundled_duration_examples(self):
        for args in (
            ["--input", EXAMPLES / "duration_inputs.csv"],
            ["--input", EXAMPLES / "duration_inputs.xlsx", "--sheet", "Sheet1"],
            ["--input", EXAMPLES / "duration_arpu.csv"],
        ):
            self.assertIsNotNone(invoke_ok("duration", *args)["n_per_variant"])


class AnalyzeExpectedSplitCliTests(unittest.TestCase):
    def test_csv_with_positional_expected_split_passes_and_normalizes(self):
        input_path = _tmp_dir(self) / "rollout.csv"
        input_path.write_text(
            "variant,visitors,conversions\ncontrol,90000,3600\nv1,10000,500\n",
            encoding="utf-8",
        )
        for split_arg in ("0.9,0.1", "90,10", " 90 , 10 "):
            with self.subTest(split_arg=split_arg):
                data = invoke_ok(
                    "analyze",
                    "--input",
                    input_path,
                    "--method",
                    "sequential",
                    "--expected-split",
                    split_arg,
                    "--recommend",
                )
                self.assertTrue(data["srm"]["passed"])
                self.assertEqual(data["srm"]["expected_proportions"], [0.9, 0.1])
                self.assertEqual(data["srm"]["expected"], [90000.0, 10000.0])
                self.assertEqual(data["recommendation"]["action"], "ship_v1")

    def test_row_level_csv_with_expected_split(self):
        rows = ["variant,converted"] + ["control,0"] * 75 + ["control,1"] * 5
        rows += ["v1,0"] * 18 + ["v1,1"] * 2
        input_path = _tmp_dir(self) / "rows.csv"
        input_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        data = invoke_ok(
            "analyze",
            "--method",
            "bayesian",
            "--input",
            input_path,
            "--samples",
            "1000",
            "--expected-split",
            "control=80,v1=20",
        )
        self.assertTrue(data["srm"]["passed"])
        self.assertEqual(data["srm"]["expected_proportions"], [0.8, 0.2])
        self.assertEqual(data["srm"]["observed"], [80, 20])

    def test_cli_expected_split_overrides_json_split_share_and_pyproject(self):
        tmp = _tmp_dir(self)
        (tmp / "pyproject.toml").write_text(
            "[tool.abwise]\n"
            'method = "sequential"\n'
            "[tool.abwise.expected_split]\n"
            "control = 0.5\n"
            "v1 = 0.5\n",
            encoding="utf-8",
        )
        # JSON with per-variant expected_share=0.5/0.5 (would fail SRM for 90k/10k)
        (tmp / "share.json").write_text(
            json.dumps(
                {
                    "experiment_name": "override_share",
                    "variants": [
                        {
                            "name": "control",
                            "visitors": 90000,
                            "conversions": 3600,
                            "is_control": True,
                            "expected_share": 0.5,
                        },
                        {
                            "name": "v1",
                            "visitors": 10000,
                            "conversions": 500,
                            "is_control": False,
                            "expected_share": 0.5,
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        # JSON with dict expected_split (would fail SRM for 90k/10k)
        (tmp / "dict.json").write_text(
            json.dumps(
                {
                    "experiment_name": "override_dict",
                    "expected_split": {"control": 0.5, "v1": 0.5},
                    "variants": conversion_variants(
                        (90000, 3600), (10000, 500), treatment_name="v1"
                    ),
                }
            ),
            encoding="utf-8",
        )
        # JSON with per-variant expected_share=90/10 overrides pyproject expected_split=50/50
        (tmp / "share_beats_pyproject.json").write_text(
            json.dumps(
                {
                    "experiment_name": "share_beats_pyproject",
                    "variants": [
                        {
                            "name": "control",
                            "visitors": 90000,
                            "conversions": 3600,
                            "is_control": True,
                            "expected_share": 0.9,
                        },
                        {
                            "name": "v1",
                            "visitors": 10000,
                            "conversions": 500,
                            "is_control": False,
                            "expected_share": 0.1,
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )

        with chdir(tmp):
            results = [
                invoke_ok("analyze", "--input", "share.json", "--expected-split", "0.9,0.1"),
                invoke_ok(
                    "analyze", "--input", "dict.json", "--expected-split", "control=0.9,v1=0.1"
                ),
                invoke_ok("analyze", "--input", "share_beats_pyproject.json"),
            ]

        for data in results:
            self.assertTrue(data["srm"]["passed"])
            self.assertEqual(data["srm"]["expected_proportions"], [0.9, 0.1])

    def test_cli_rejects_malformed_and_invalid_expected_split_cleanly(self):
        input_path = _tmp_dir(self) / "in.csv"
        input_path.write_text(
            "variant,visitors,conversions\ncontrol,1000,40\nv1,1000,45\n",
            encoding="utf-8",
        )
        for flag in (
            "",
            "control=0.8,0.2",
            "0,1",
            "-0.5,1.5",
            "0.5,0.25,0.25",
            "control=0.8,unknown=0.2",
        ):
            with self.subTest(flag=flag):
                result = run_cli(
                    "analyze",
                    "--method",
                    "bayesian",
                    "--input",
                    input_path,
                    "--expected-split",
                    flag,
                )
                invoke_fails(result, 1, "Error:")

    def test_cli_rejects_json_with_both_expected_split_and_expected_share(self):
        payload = {
            "experiment_name": "both",
            "expected_split": [0.9, 0.1],
            "variants": [
                {
                    "name": "control",
                    "visitors": 9000,
                    "conversions": 360,
                    "is_control": True,
                    "expected_share": 0.9,
                },
                {
                    "name": "v1",
                    "visitors": 1000,
                    "conversions": 50,
                    "is_control": False,
                    "expected_share": 0.1,
                },
            ],
        }
        path = _tmp_dir(self) / "both.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        result = run_cli("analyze", "--method", "bayesian", "--input", path)
        invoke_fails(result, 1, "Cannot specify both")


if __name__ == "__main__":
    unittest.main()

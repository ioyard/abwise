"""Method-scoped settings: samples, random_seed and sequential_tau only where they apply.

The CLI rejects --samples/--random-seed/--sequential-tau for methods that ignore them;
JSON input must be held to the same rule, output must not report unused values, and
[tool.abwise] project defaults must never trip the rejection.
"""

import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

from click.testing import CliRunner

from abwise.cli import cli
from abwise.engine import analyze, parse_payload

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = [
    {"name": "control", "visitors": 1000, "conversions": 40, "is_control": True},
    {"name": "v1", "visitors": 1000, "conversions": 52, "is_control": False},
]
CSV_BASIC = "variant,visitors,conversions\ncontrol,1000,40\nv1,1000,52\n"
ROW_ARPU_CSV = "variant,revenue\n" + "".join(
    f"{arm},{value}\n" for arm in ("control", "v1") for value in (0, 0, 5, 10, 12, 3, 0, 8) * 15
)


@contextmanager
def chdir(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def run_payload(**fields):
    return analyze(parse_payload({"experiment_name": "t", "variants": VARIANTS, **fields}))


class EngineRejectsUnusedSettingsTests(unittest.TestCase):
    def test_samples_rejected_for_non_bayesian(self):
        for method in ("sequential", "fixed"):
            with (
                self.subTest(method=method),
                self.assertRaisesRegex(ValueError, "samples only applies.*bayesian"),
            ):
                run_payload(method=method, samples=1000)

    def test_sequential_tau_rejected_for_bayesian(self):
        with self.assertRaisesRegex(ValueError, "sequential_tau only applies.*sequential"):
            run_payload(method="bayesian", sequential_tau=0.01)
        with self.assertRaisesRegex(ValueError, "sequential_tau only applies.*sequential"):
            run_payload(sequential_tau=0.01)  # method defaults to bayesian


class CliMethodScopedSettingsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def invoke(self, args, cwd):
        with chdir(cwd):
            return CliRunner().invoke(cli, ["analyze", *map(str, args)])

    def test_bayesian_pyproject_defaults_do_not_block_sequential(self):
        (self.dir / "pyproject.toml").write_text(
            '[tool.abwise]\nmethod = "bayesian"\nsamples = 50000\nrandom_seed = 7\n',
            encoding="utf-8",
        )
        (self.dir / "in.csv").write_text(CSV_BASIC, encoding="utf-8")
        res = self.invoke(["--input", "in.csv", "--method", "sequential"], self.dir)
        self.assertEqual(res.exit_code, 0, res.output)
        settings = json.loads(res.stdout)["analysis_settings"]
        self.assertIsNone(settings["samples"])
        self.assertIsNone(settings["random_seed"])
        self.assertEqual(settings["config_source"], str((self.dir / "pyproject.toml").resolve()))

    def test_method_scope_errors_agree_with_the_number_of_flags(self):
        (self.dir / "in.csv").write_text(CSV_BASIC, encoding="utf-8")
        cases = [
            (["--samples", "2000"], "--samples only applies to --method bayesian"),
            (
                ["--samples", "2000", "--prior-beta", "2,3"],
                "--samples, --prior-beta only apply to --method bayesian",
            ),
            (["--spending", "pocock"], "--spending only applies to --method group-sequential"),
            (
                ["--max-n-total", "100", "--spending", "pocock"],
                "--max-n-total, --spending only apply to --method group-sequential",
            ),
        ]
        for flags, message in cases:
            with self.subTest(flags=flags):
                args = ["--input", "in.csv", "--no-config", "--method", "fixed", *flags]
                res = self.invoke(args, self.dir)
                self.assertEqual(res.exit_code, 2, res.output)
                self.assertIn(f"{message}, not --method fixed.", res.stderr)

    def test_repo_root_has_no_tool_abwise_config(self):
        # Running from the repo checkout must behave like a run anywhere else (#319).
        args = ["--input", "examples/checkout_test.csv", "--samples", "2000"]
        res = self.invoke([*args, "--method", "bayesian"], ROOT)
        self.assertEqual(res.exit_code, 0, res.output)
        settings = json.loads(res.stdout)["analysis_settings"]
        self.assertIsNone(settings["config_source"])
        unset = self.invoke(args, ROOT)  # the repo sets no method either
        self.assertEqual(unset.exit_code, 2, unset.output)
        self.assertIn("analyze needs a method", unset.stderr)

    def test_pyproject_method_scoped_defaults_never_trigger_rejection(self):
        (self.dir / "pyproject.toml").write_text(
            '[tool.abwise]\nmethod = "sequential"\nsamples = 2000\nrandom_seed = 9\n'
            "sequential_tau = 0.01\n",
            encoding="utf-8",
        )
        (self.dir / "in.csv").write_text(CSV_BASIC, encoding="utf-8")
        (self.dir / "in.json").write_text(json.dumps({"variants": VARIANTS}), encoding="utf-8")
        cases = {
            "sequential": (None, None, 0.01),
            "fixed": (None, None, None),
            "bayesian": (2000, 9, None),
        }
        for src in ("in.csv", "in.json"):
            for method, (samples, seed, tau) in cases.items():
                with self.subTest(src=src, method=method):
                    res = self.invoke(["--input", src, "--method", method], self.dir)
                    self.assertEqual(res.exit_code, 0, res.output)
                    settings = json.loads(res.stdout)["analysis_settings"]
                    self.assertEqual(
                        (settings["samples"], settings["random_seed"], settings["sequential_tau"]),
                        (samples, seed, tau),
                    )

    def test_pyproject_bootstrap_keeps_pyproject_seed(self):
        # #545: a configured bootstrap must draw with the configured seed, not the default 7.
        (self.dir / "pyproject.toml").write_text(
            "[tool.abwise]\nbootstrap_samples = 100\nrandom_seed = 123\n", encoding="utf-8"
        )
        (self.dir / "rows.csv").write_text(ROW_ARPU_CSV, encoding="utf-8")
        base = ["rows.csv", "--method", "fixed"]
        configured = self.invoke(base, self.dir)
        flagged = self.invoke([*base, "--bootstrap-samples", "100"], self.dir)
        for res in (configured, flagged):
            self.assertEqual(res.exit_code, 0, res.output)
        configured_settings = json.loads(configured.stdout)["analysis_settings"]
        flagged_settings = json.loads(flagged.stdout)["analysis_settings"]
        self.assertEqual(configured_settings["random_seed"], 123)
        self.assertEqual(
            configured_settings["input_interpretation"]["bootstrap_ci"],
            flagged_settings["input_interpretation"]["bootstrap_ci"],
        )

    def test_method_flag_overriding_file_method_drops_file_bayesian_settings(self):
        # Like `duration`: the file's settings were written for its own method.
        src = self.dir / "bayes.json"
        src.write_text(
            json.dumps(
                {"method": "bayesian", "samples": 1000, "random_seed": 3, "variants": VARIANTS}
            ),
            encoding="utf-8",
        )
        res = self.invoke(["--input", src, "--no-config", "--method", "sequential"], self.dir)
        self.assertEqual(res.exit_code, 0, res.output)
        settings = json.loads(res.stdout)["analysis_settings"]
        self.assertEqual((settings["samples"], settings["random_seed"]), (None, None))

    def test_method_flag_overrides_non_string_file_method(self):
        for file_method in ([], {}, ["fixed"]):
            with self.subTest(file_method=file_method):
                src = self.dir / "in.json"
                src.write_text(
                    json.dumps({"method": file_method, "variants": VARIANTS}), encoding="utf-8"
                )
                res = self.invoke(["--input", src, "--no-config", "--method", "fixed"], self.dir)
                self.assertEqual(res.exit_code, 0, res.output)
                self.assertEqual(json.loads(res.stdout)["method"], "fixed")

    def test_overridden_file_with_array_correction_fails_cleanly(self):
        src = self.dir / "in.json"
        src.write_text(
            json.dumps({"method": "fixed", "correction": ["holm"], "variants": VARIANTS}),
            encoding="utf-8",
        )
        args = ["--input", src, "--no-config", "--method", "group-sequential"]
        state = ["--state", self.dir / "looks.json", "--max-n-total", 4000]
        res = self.invoke([*args, *state], self.dir)
        self.assertIsInstance(res.exception, SystemExit, res.output)
        self.assertNotEqual(res.exit_code, 0)
        self.assertIn("correction must be one of", res.stderr)

    def test_bootstrap_keeps_random_seed_for_non_bayesian(self):
        src = self.dir / "rows.csv"
        src.write_text(ROW_ARPU_CSV, encoding="utf-8")
        res = self.invoke(
            [
                "--input",
                src,
                "--no-config",
                "--primary-metric",
                "arpu",
                "--method",
                "sequential",
                "--bootstrap-samples",
                200,
                "--random-seed",
                3,
            ],
            self.dir,
        )
        self.assertEqual(res.exit_code, 0, res.output)
        settings = json.loads(res.stdout)["analysis_settings"]
        self.assertIsNone(settings["samples"])
        self.assertEqual(settings["random_seed"], 3)

    def test_random_seed_flag_accepted_when_config_draws_with_it(self):
        with_covariate = "variant,revenue,pre\n" + "".join(
            f"{arm},{value + lift},{value}\n"
            for arm, lift in (("control", 0), ("v1", 1))
            for value in (0, 0, 5, 10, 12, 3, 0, 8) * 5
        )
        configs = {
            "bootstrap": ("bootstrap_samples = 100\n", ROW_ARPU_CSV),
            "cuped_folds": ('cuped_folds = 2\ncovariate_column = "pre"\n', with_covariate),
        }
        for name, (config, rows) in configs.items():
            (self.dir / "rows.csv").write_text(rows, encoding="utf-8")
            for method_line, method_args in (
                ("", ["--method", "fixed"]),
                ('method = "fixed"\n', []),
            ):
                with self.subTest(config=name, method_from_config=bool(method_line)):
                    (self.dir / "pyproject.toml").write_text(
                        f"[tool.abwise]\n{method_line}{config}", encoding="utf-8"
                    )
                    res = self.invoke(
                        [
                            "rows.csv",
                            "--primary-metric",
                            "arpu",
                            *method_args,
                            "--random-seed",
                            123,
                        ],
                        self.dir,
                    )
                    self.assertEqual(res.exit_code, 0, res.output)
                    settings = json.loads(res.stdout)["analysis_settings"]
                    self.assertEqual(settings["random_seed"], 123)


if __name__ == "__main__":
    unittest.main()

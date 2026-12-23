"""`abwise srm`: the standalone sample ratio mismatch check from visitor counts."""

import json
import tempfile
import unittest
from pathlib import Path

from conftest import EXAMPLES, invoke_fails, invoke_ok, run_cli
from scipy.stats import chisquare

# (visitors, expected weights or None for an equal split)
CASES = [
    ([50000, 48500], None),
    ([1000, 1000], None),
    ([90400, 9600], [90, 10]),
    ([8000, 1050, 950], [0.8, 0.1, 0.1]),
    ([10000, 10100, 9800, 10050], None),
    ([5000, 5600, 4900], [1, 1, 1]),
]


def _fmt(values) -> str:
    return ",".join(str(v) for v in values)


class SrmCommandTests(unittest.TestCase):
    def test_p_values_match_scipy_chisquare(self):
        for visitors, weights in CASES:
            with self.subTest(visitors=visitors, weights=weights):
                args = ["--visitors", _fmt(visitors)]
                if weights is not None:
                    args += ["--expected-split", _fmt(weights)]
                out = invoke_ok("srm", *args)
                total = sum(visitors)
                w = weights or [1] * len(visitors)
                f_exp = [total * x / sum(w) for x in w]
                ref = chisquare(visitors, f_exp=f_exp)
                self.assertAlmostEqual(out["p_value"], float(ref.pvalue), delta=1e-12)
                self.assertEqual(out["passed"], float(ref.pvalue) >= 0.001)
                self.assertEqual(out["observed"], visitors)
                for got, want in zip(out["expected"], f_exp, strict=True):
                    self.assertAlmostEqual(got, want, places=6)

    def test_matches_the_srm_block_of_analyze(self):
        for visitors, weights in (([50000, 48500], None), ([8000, 1050, 950], [0.8, 0.1, 0.1])):
            with self.subTest(visitors=visitors, weights=weights):
                rows = "\n".join(f"arm{i},{n},{n // 20}" for i, n in enumerate(visitors, 1))
                split = [] if weights is None else ["--expected-split", _fmt(weights)]
                srm_block = invoke_ok(
                    "analyze",
                    "-",
                    "--method",
                    "fixed",
                    "--no-config",
                    *split,
                    stdin=f"variant,visitors,conversions\n{rows}\n",
                )["srm"]
                named = ",".join(f"arm{i}={n}" for i, n in enumerate(visitors, 1))
                out = invoke_ok("srm", "--visitors", named, *split)
                versions = {k: out.pop(k) for k in ("schema_version", "abwise_version")}
                self.assertEqual(versions["schema_version"], "1")
                self.assertEqual(out, srm_block)
                unnamed = invoke_ok("srm", "--visitors", _fmt(visitors), *split)
                self.assertEqual(unnamed, {**versions, **out, "variants": None})

    def test_json_counts_written_as_integral_floats_issue_569(self):
        out = invoke_ok("srm", "-", stdin='{"visitors": [50000.0, 48500]}')
        self.assertEqual(out, invoke_ok("srm", "--visitors", "50000,48500"))
        self.assertEqual(json.dumps(out["observed"]), "[50000, 48500]")
        named = invoke_ok("srm", "-", stdin='{"visitors": {"c": 50000.0, "t": 48500}}')
        self.assertEqual(json.dumps(named["observed"]), "[50000, 48500]")

        payload = {
            "variants": [
                {"name": "c", "visitors": 50000.0, "conversions": 100.0, "is_control": True},
                {"name": "t", "visitors": 48500, "conversions": 100},
            ]
        }
        srm_block = invoke_ok(
            "analyze", "-", "--method", "fixed", "--no-config", stdin=json.dumps(payload)
        )["srm"]
        self.assertEqual(json.dumps(srm_block["observed"]), "[50000, 48500]")
        del named["schema_version"], named["abwise_version"]
        self.assertEqual(named, srm_block)

        for raw in ('{"visitors": [50000.5, 48500]}', '{"visitors": [true, 48500]}'):
            with self.subTest(raw=raw):
                invoke_fails(run_cli("srm", "-", stdin=raw), 1, "Invalid visitor count")

    def test_bad_flag_values_exit_1_and_invocation_errors_exit_2(self):
        exit_1_cases = [
            ("--visitors", "50000"),
            ("--visitors", "0,0"),
            ("--visitors", "100,100,100", "--expected-split", "90,10"),
        ]
        for args in exit_1_cases:
            with self.subTest(args=args):
                invoke_fails(run_cli("srm", *args), 1)
        invoke_fails(run_cli("srm"), 2)
        invoke_fails(
            run_cli("srm", "--visitors", "1,2", "--input", "-", stdin='{"visitors": [1, 2]}'), 2
        )

    def test_duplicate_arm_name_exits_1(self):
        invoke_fails(run_cli("srm", "--visitors", "a=100,b=100,a=500"), 1)

    def test_positional_input_reads_stdin_and_files(self):
        payload = {"visitors": [50000, 48500]}
        expected = invoke_ok("srm", "--visitors", "50000,48500")
        self.assertEqual(invoke_ok("srm", "-", stdin=json.dumps(payload)), expected)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "visits.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(invoke_ok("srm", path), expected)
            self.assertEqual(invoke_ok("srm", "--input", path), expected)
            invoke_fails(run_cli("srm", path, "--visitors", "1,2"), 2)
            invoke_fails(run_cli("srm", path, "--input", path), 2)

    def test_bad_json_input_exits_1(self):
        for raw in ("", "[1, 2]"):
            with self.subTest(raw=raw):
                invoke_fails(run_cli("srm", "--input", "-", stdin=raw), 1)

    def test_csv_or_workbook_input_names_the_json_shape_and_alternatives_issue_466(self):
        csv_path = EXAMPLES / "checkout_test.csv"
        workbook = EXAMPLES / "arpu_bayesian.xlsx"
        for path in (csv_path, workbook):
            with self.subTest(path=path.name):
                res = invoke_fails(run_cli("srm", path), 1)
                self.assertNotIn("Expecting value", res.output)
                self.assertNotIn("Extra data", res.output)


if __name__ == "__main__":
    unittest.main()

import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from packaging.version import Version

from abwise.cli import _version_meets_minimum, run_doctor


class DoctorTests(unittest.TestCase):
    def test_version_meets_minimum(self):
        self.assertTrue(_version_meets_minimum("1.22", ">=1.22"))
        self.assertTrue(_version_meets_minimum("1.22.0", ">=1.22"))
        self.assertTrue(_version_meets_minimum("2.4.3", ">=1.22"))
        self.assertTrue(_version_meets_minimum("3.1.0.post1", ">=3.1.0"))
        self.assertFalse(_version_meets_minimum("1.21.9", ">=1.22"))
        self.assertFalse(_version_meets_minimum("3.0.10", ">=3.1.0"))
        self.assertFalse(_version_meets_minimum("1.22.0a1", ">=1.22"))
        self.assertFalse(_version_meets_minimum("3.1.0rc1", ">=3.1.0"))
        self.assertFalse(_version_meets_minimum("not-a-version", ">=1.0"))

    def test_version_meets_minimum_matches_pep440(self):
        # packaging (a pytest dependency) is the PEP 440 reference.
        cases = [
            "1.25.2preview1",
            "1.25.2c1",
            "1.25.2-alpha1",
            "1.25.2_beta.2",
            "1.25.2pre",
            "1.25.2.RC1",
            "1.25.2a",
            "1.25.2.dev0",
            "1.25.2-dev",
            "1.25.2.post1.dev0",
            "1.25.2rc1.post1",
            "1.25.2-1",
            "1.25.2rev1",
            "1.25.2r1",
            "1.25.2+local",
            "1.25.2a1+local",
            "v1.25.2",
            "V1.25.2",
            " 1.25.2 ",
            "1!1.0",
            "1.25.2.0",
            "1.25.3a1",
            "1.25.1.post9",
            "1.25",
            "1.25.2.0.0rc1",
            "1.25.2.",
            "1.25.2x1",
            "1.25.2..1",
            "",
        ]
        for installed in cases:
            try:
                expected = Version(installed) >= Version("1.25.2")
            except ValueError:
                expected = False
            with self.subTest(installed=installed):
                self.assertEqual(_version_meets_minimum(installed, ">=1.25.2"), expected)

    def test_doctor_fails_on_prerelease_aliases_of_the_minimum(self):
        fake_versions = {"click": "8.2c1", "numpy": "1.25.2preview1", "openpyxl": "3.1.0-alpha1"}
        with patch("importlib.metadata.version", side_effect=fake_versions.__getitem__):
            result = run_doctor()
        self.assertFalse(result["ok"])
        self.assertFalse(any(c["passed"] for c in result["checks"][1:]))

    def test_doctor_fails_when_dependency_is_below_minimum(self):
        fake_versions = {"click": "8.1.7", "numpy": "1.21.5", "openpyxl": "3.1.5"}
        with patch("importlib.metadata.version", side_effect=fake_versions.__getitem__):
            result = run_doctor()
        self.assertFalse(result["ok"])
        by_name = {c["name"]: c for c in result["checks"]}
        self.assertFalse(by_name["dependency_numpy"]["passed"])
        self.assertFalse(by_name["dependency_click"]["passed"])
        self.assertTrue(by_name["dependency_openpyxl"]["passed"])

    def test_doctor_floors_match_pyproject(self):
        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["dependencies"]
        checked = [
            c["name"].removeprefix("dependency_") + c["required"]
            for c in run_doctor()["checks"][1:]
        ]
        self.assertEqual(checked, declared)


if __name__ == "__main__":
    unittest.main()

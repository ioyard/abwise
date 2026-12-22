"""Bayesian draw counts below the documented minimum are rejected wherever they enter (#253)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from conftest import conversion_payload, invoke_fails, run_cli

CSV = "variant,visitors,conversions\ncontrol,100000,5000\ntreatment,100000,5000\n"


def _payload(**extra: Any) -> dict[str, Any]:
    return conversion_payload("bayesian", (100000, 5000), (100000, 5000), **extra)


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "in.csv").write_text(CSV, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path


class TestMinimumSamples:
    def test_flag_below_minimum_exits_1(self, workdir: Path) -> None:
        for n in ("1", "999"):
            result = run_cli(
                "analyze", "in.csv", "--method", "bayesian", "--samples", n, "--recommend"
            )
            invoke_fails(result, 1, "1,000")

    def test_flag_at_minimum_runs(self, workdir: Path) -> None:
        result = run_cli("analyze", "in.csv", "--method", "bayesian", "--samples", "1000")
        assert result.exit_code == 0, result.output

    def test_json_payload_below_minimum_exits_1(self, workdir: Path) -> None:
        (workdir / "in.json").write_text(json.dumps(_payload(samples=2)), encoding="utf-8")
        invoke_fails(run_cli("analyze", "--input", "in.json"), 1, "1,000")

    def test_pyproject_below_minimum_exits_1(self, workdir: Path) -> None:
        (workdir / "pyproject.toml").write_text("[tool.abwise]\nsamples = 10\n", encoding="utf-8")
        invoke_fails(run_cli("analyze", "in.csv", "--method", "bayesian"), 1, "1,000")

    def test_zero_and_negative_counts_name_the_minimum(self, workdir: Path) -> None:
        # n=0 via CLI --validate-only
        res_zero = run_cli(
            "analyze",
            "in.csv",
            "--method",
            "bayesian",
            "--samples",
            "0",
            "--no-config",
            "--validate-only",
        )
        invoke_fails(res_zero, 1, "1,000")

        # n=-1 via stratified JSON payload
        variants = _payload()["variants"]
        strata = {
            "method": "bayesian",
            "samples": -1,
            "strata": [{"name": name, "variants": variants} for name in ("a", "b")],
        }
        (workdir / "strata.json").write_text(json.dumps(strata), encoding="utf-8")
        invoke_fails(run_cli("analyze", "--input", "strata.json", "--no-config"), 1, "1,000")

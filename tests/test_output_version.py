"""#470: outputs and ``--state`` looks record the abwise version that produced them."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import EXAMPLES, conversion_payload, invoke_ok, run_cli

import abwise


def test_every_output_names_the_version_that_produced_it(tmp_path: Path) -> None:
    version = run_cli("--version").stdout.split()[-1]
    analyze = ("analyze", EXAMPLES / "checkout_test.csv", "--method", "fixed", "--no-config")
    panel = "unit=region,period=week,outcome=sales,treated=live"
    did = ("did", EXAMPLES / "geo_panel.csv", "--columns", panel)
    plan = ("--baseline-rate", "0.05", "--method", "fixed", "--no-config")
    for command in (
        (*analyze, "--validate-only"),
        did,
        (*did, "--validate-only"),
        ("duration", *plan, "--relative-mde", "0.1", "--daily-traffic", "1000"),
        ("power", *plan, "--n-per-variant", "10000", "--relative-mde", "0.1"),
        ("srm", "--visitors", "1000,1000"),
        ("doctor",),
    ):
        assert invoke_ok(*command)["abwise_version"] == version, command

    report = tmp_path / "report.md"
    settings = invoke_ok(*analyze, "--report", report)["analysis_settings"]
    assert settings["abwise_version"] == version
    footer = report.read_text(encoding="utf-8").rstrip().splitlines()[-1]
    assert all(value in footer for value in (version, settings["input_hash"], settings["run_at"]))


@pytest.mark.parametrize("method", ["sequential", "group-sequential", "bayesian"])
def test_a_state_file_replays_and_continues_across_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    state = tmp_path / "state.json"

    def look(version: str, n: int) -> dict:
        monkeypatch.setattr(abwise, "__version__", version)
        payload = conversion_payload(method, (n, n // 25), (n, n // 22), experiment_name="checkout")
        plan = ["--max-n-total", "80000"] if method == "group-sequential" else []
        args = ("analyze", "-", "--no-config", "--state", state, *plan)
        return invoke_ok(*args, stdin=json.dumps(payload))

    look("old", 10000)
    before = state.read_bytes()

    retry = look("new", 10000)
    assert retry["analysis_settings"]["replayed_look"] is True
    assert retry["analysis_settings"]["abwise_version"] == "new"
    assert state.read_bytes() == before

    assert "state_mismatch" not in look("new", 20000)["risk_flags"]
    recorded = json.loads(state.read_text(encoding="utf-8"))
    assert [entry.pop("abwise_version") for entry in recorded["looks"]] == ["old", "new"]

    # Looks written before the version was recorded.
    state.write_text(json.dumps(recorded), encoding="utf-8")
    assert look("new", 20000)["analysis_settings"]["replayed_look"] is True
    assert "state_mismatch" not in look("new", 30000)["risk_flags"]

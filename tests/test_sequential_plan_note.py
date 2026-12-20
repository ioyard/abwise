"""The sequential plan says what its sample size is: the ``--power`` point at the MDE (#478)."""

import json

import pytest
from click.testing import CliRunner

from abwise.cli import cli

CONVERSION = ["--baseline-rate", "0.04", "--relative-mde", "0.05"]
ARPU = ["--metric", "arpu", "--baseline-mean", "12.5", "--baseline-sd", "25"]
ZERO_BASELINE = [
    "--metric",
    "arpu",
    "--baseline-mean",
    "0",
    "--baseline-sd",
    "5",
    "--absolute-mde",
    "0.25",
    "--sequential-tau",
    "0.25",
]


def _run(*args: str) -> dict:
    result = CliRunner().invoke(cli, list(args))
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def _plan(*args: str) -> dict:
    return _run("duration", "--method", "sequential", "--daily-traffic", "50000", *args)


def test_note_says_what_the_sample_size_is():
    plan = _plan(*CONVERSION)
    note = plan["diagnostics"]["note"]

    assert "upper bound" not in note.lower()
    assert "At least 80% (--power) of tests whose true effect is the MDE" in note
    assert "sequential_tau 0.0041" in note
    assert "by n_per_variant (day 13)" in note
    assert "at least half by n_per_variant_at_50_power (day 8)" in note
    assert "with no effect the test usually never crosses" in note
    assert "--recommend --relative-rope 0.05" in note
    assert "estimate of at least 0.05" in note


@pytest.mark.parametrize(
    "inputs",
    [CONVERSION, [*ARPU, "--relative-mde", "0.05"]],
    ids=["conversion", "arpu"],
)
def test_half_power_point_matches_the_power_command(inputs):
    diagnostics = _plan(*inputs)["diagnostics"]
    n = diagnostics["n_per_variant_at_50_power"]

    def power_at(size: int) -> float:
        return _run("power", "--method", "sequential", "--n-per-variant", str(size), *inputs)[
            "power"
        ]

    assert power_at(n) == pytest.approx(0.5, abs=1e-4)
    assert power_at(n - 1) < 0.5 <= power_at(n)
    assert diagnostics["estimated_days_at_50_power"] == pytest.approx(n / 25_000)


def test_half_power_point_with_an_unequal_split():
    split = ["--expected-split", "0.9,0.1"]
    plan = _plan(*CONVERSION, *split)
    half = _plan(*CONVERSION, *split, "--power", "0.5")

    diagnostics = plan["diagnostics"]
    assert diagnostics["n_per_variant_at_50_power"] == half["n_per_variant"]
    assert diagnostics["estimated_days_at_50_power"] == half["estimated_days"]


def test_note_uses_the_requested_power():
    note = _plan(*CONVERSION, "--power", "0.9")["diagnostics"]["note"]

    assert "At least 90% (--power)" in note
    assert "80%" not in note


@pytest.mark.parametrize("power", ["0.5", "0.3"])
def test_no_half_power_point_at_or_below_half_power(power):
    diagnostics = _plan(*CONVERSION, "--power", power)["diagnostics"]

    assert "n_per_variant_at_50_power" not in diagnostics
    assert "estimated_days_at_50_power" not in diagnostics
    assert "half" not in diagnostics["note"]


def test_absolute_mde_points_to_the_absolute_rope():
    note = _plan(*ZERO_BASELINE)["diagnostics"]["note"]

    assert "--recommend --rope 0.25" in note
    assert "--relative-rope" not in note

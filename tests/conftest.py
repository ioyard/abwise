"""Shared pytest configuration and test helpers."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from click.testing import CliRunner, Result
from hypothesis import settings

from abwise.cli import cli

# Property tests run the same examples on every machine and in CI: derandomize fixes the
# examples, and no example database means a local failure cannot change what CI runs.
# Use HYPOTHESIS_PROFILE=thorough to search far more random examples locally.
settings.register_profile(
    "ci", derandomize=True, database=None, deadline=None, max_examples=60, print_blob=True
)
settings.register_profile("thorough", deadline=None, max_examples=2_000, print_blob=True)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))

EXAMPLES: Path = Path(__file__).resolve().parents[1] / "examples"


@contextmanager
def chdir(path: Path) -> Iterator[None]:
    """Temporarily change the working directory to ``path``."""
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def run_cli(*args: object, stdin: str | bytes | None = None, cwd: Path | None = None) -> Result:
    """Invoke the ``abwise`` CLI via Click's ``CliRunner``."""
    argv = [str(a) for a in args]
    if cwd is None:
        return CliRunner().invoke(cli, argv, input=stdin)
    with chdir(cwd):
        return CliRunner().invoke(cli, argv, input=stdin)


def invoke_ok(
    *args: object, stdin: str | bytes | None = None, cwd: Path | None = None
) -> dict[str, Any]:
    """Invoke the CLI, assert exit 0, and return parsed JSON stdout."""
    result = run_cli(*args, stdin=stdin, cwd=cwd)
    assert result.exit_code == 0, result.output
    out = json.loads(result.stdout)
    if out.get("recommendation") and "next_steps" in out:
        held = out["recommendation"]["action"] == "investigate_data_quality"
        assert held == bool(out["next_steps"]), "GATING_STEPS must list exactly the gating flags"
    return out


def invoke_fails(result: Result, code: int = 1, *needles: str, stderr_only: bool = False) -> Result:
    """Assert a clean CLI failure (``SystemExit(code)``, no traceback) matching ``needles``."""
    assert result.exit_code == code, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "Traceback" not in result.output, result.output
    if stderr_only:
        assert result.stdout == "", result.stdout
        text = result.stderr
    else:
        text = result.output
    for needle in needles:
        assert needle in text, text
    return result


def conversion_variants(
    control: tuple[int, int] = (1000, 40),
    treatment: tuple[int, int] = (1000, 60),
    *,
    treatment_name: str = "treatment",
) -> list[dict[str, Any]]:
    """Build a two-arm conversion ``variants`` list from ``(visitors, conversions)`` pairs."""
    return [
        {"name": "control", "visitors": control[0], "conversions": control[1], "is_control": True},
        {
            "name": treatment_name,
            "visitors": treatment[0],
            "conversions": treatment[1],
            "is_control": False,
        },
    ]


def conversion_payload(
    method: str = "fixed",
    control: tuple[int, int] = (1000, 40),
    treatment: tuple[int, int] = (1000, 60),
    *,
    experiment_name: str = "test",
    treatment_name: str = "treatment",
    **extra: Any,
) -> dict[str, Any]:
    """Build a two-arm conversion analysis JSON payload."""
    return {
        "experiment_name": experiment_name,
        "method": method,
        "primary_metric": "conversion_rate",
        "variants": conversion_variants(control, treatment, treatment_name=treatment_name),
        **extra,
    }


def arpu_variant(
    name: str,
    visitors: int,
    mean: float,
    sd: float,
    *,
    is_control: bool = False,
    scale: float = 1.0,
    **extra: Any,
) -> dict[str, Any]:
    """Build an aggregated ARPU variant dict from ``(visitors, mean, sd)``."""
    return {
        "name": name,
        "is_control": is_control,
        "visitors": visitors,
        "revenue_sum": visitors * mean * scale,
        "revenue_sum_squares": ((visitors - 1) * sd**2 + visitors * mean**2) * scale**2,
        **extra,
    }


def arpu_payload(
    method: str,
    arms: Mapping[str, tuple[int, float, float]],
    *,
    experiment_name: str = "test",
    scale: float = 1.0,
    **extra: Any,
) -> dict[str, Any]:
    """Build an aggregated ARPU analysis JSON payload; the first arm is control."""
    variants = [
        arpu_variant(name, n, mean, sd, is_control=(i == 0), scale=scale)
        for i, (name, (n, mean, sd)) in enumerate(arms.items())
    ]
    return {
        "experiment_name": experiment_name,
        "method": method,
        "primary_metric": "arpu",
        "variants": variants,
        **extra,
    }

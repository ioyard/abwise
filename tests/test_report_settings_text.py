"""The Markdown report states its settings in words, never as Python reprs (#189)."""

import re
from typing import Any

import numpy as np
import pytest
from conftest import arpu_variant, conversion_variants

from abwise.engine import analyze, parse_payload
from abwise.reporting import build_markdown_report

# A Python dict or list repr: `{'key': ...}`, `[{...`, `['a', ...`, `{}`, or a quoted key.
_REPR = re.compile(r"\{'|\[\{|\['|\{\}|'\w+': ")


def _arpu() -> list[dict[str, Any]]:
    return [
        arpu_variant("control", 1000, 5.0, 19.0, is_control=True, conversions=100),
        arpu_variant("v1", 1000, 5.6, 20.0, conversions=110),
    ]


def _cuped_arpu() -> list[dict[str, Any]]:
    rng = np.random.default_rng(11)
    arms = []
    for name, shift in (("control", 0.0), ("v1", 0.3)):
        x = rng.normal(10.0, 2.0, size=500)
        y = 1.2 * x + shift + rng.normal(0.0, 1.0, size=500)
        arms.append(
            arpu_variant(
                name,
                500,
                float(y.mean()),
                float(y.std(ddof=1)),
                is_control=(name == "control"),
                conversions=500,
                covariate_sum=float(x.sum()),
                covariate_sum_squares=float((x * x).sum()),
                outcome_covariate_sum=float((y * x).sum()),
            )
        )
    return arms


_CONV = conversion_variants((10000, 400), (10000, 460), treatment_name="v1")
_CONV3 = [
    *_CONV,
    {"name": "v2", "visitors": 10000, "conversions": 410, "is_control": False},
]
_GUARDRAILS = [
    {
        "name": "p95_latency_ms",
        "control": 420.0,
        "treatment": 430.0,
        "direction": "decrease",
        "max_relative_change": 0.05,
    }
]
_SECONDARY = [{"name": "rpv", "metric": "arpu", "variants": _arpu()}]

CASES: dict[str, dict[str, Any]] = {
    "bayesian_recommend": {"variants": _CONV, "decision_policy": {"enabled": True}},
    "bayesian_relative_loss": {
        "variants": _CONV,
        "decision_policy": {"enabled": True, "max_relative_expected_loss": 0.05},
    },
    "bayesian_custom_beta_rope": {
        "variants": _CONV,
        "priors": {"beta": {"alpha_prior": 2.0, "beta_prior": 48.0}},
        "rope": [-0.001, 0.001],
        "guardrails": _GUARDRAILS,
        "secondary_metrics": _SECONDARY,
    },
    "bayesian_arpu_cuped": {
        "primary_metric": "arpu",
        "variants": _cuped_arpu(),
        "decision_policy": {"enabled": True},
    },
    "fixed": {"method": "fixed", "variants": _CONV3, "decision_policy": {"enabled": True}},
}


def _report(case: dict[str, Any]) -> str:
    payload: dict[str, Any] = {"experiment_name": "settings_text", "method": "bayesian", **case}
    if payload["method"] == "bayesian":
        payload.setdefault("samples", 4000)
        payload.setdefault("random_seed", 3)
    return build_markdown_report(analyze(parse_payload(payload)))


@pytest.mark.parametrize("name", ["bayesian_custom_beta_rope", "bayesian_arpu_cuped", "fixed"])
def test_report_has_no_python_reprs(name: str) -> None:
    report = _report(CASES[name])
    dumps = [line for line in report.splitlines() if _REPR.search(line)]
    assert dumps == [], f"{name}: Python repr in report: {dumps}"


def _line(report: str, prefix: str) -> str:
    matches = [line for line in report.splitlines() if line.startswith(prefix)]
    assert len(matches) == 1, f"expected one line starting {prefix!r}, got {matches}"
    return matches[0]


def test_policy_absolute_sentence() -> None:
    report = _report(CASES["bayesian_recommend"])
    assert _line(report, "- Decision policy:") == (
        "- Decision policy: ship when P(beats control) >= 0.95 "
        "and expected loss <= 0.001 (absolute, metric units)"
    )
    assert "Expected-loss threshold" not in report


def test_policy_relative_sentence() -> None:
    report = _report(CASES["bayesian_relative_loss"])
    line = _line(report, "- Decision policy:")
    assert line.startswith("- Decision policy: ship when P(beats control) >= 0.95 ")
    assert line.endswith("(5% of |control value|)")

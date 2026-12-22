"""Regressions from fuzzing the CLI: each input once crashed or returned a silently wrong answer.

Every case must now fail cleanly: a non-zero exit through Click (``SystemExit``), never an
uncaught exception, and never exit 0 with numbers computed from a misread input.
"""

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from conftest import conversion_variants, invoke_fails, run_cli

BASE: dict[str, Any] = {"variants": conversion_variants((1000, 50), (1000, 60), treatment_name="t")}


def _analyze(payload: object, *extra: str):
    raw = payload if isinstance(payload, str) else json.dumps(payload)
    method = [] if "--method" in extra else ["--method", "bayesian"]  # as these tests were written
    return run_cli("analyze", "-", *method, *extra, stdin=raw)


# --- analyze: inputs the published schema rejects but the parser used to accept ---


def test_analyze_rejects_duplicate_variant_names_in_json_file_issue_155(tmp_path: Path):
    # Repro from issue #155: two variants both named "control" in a JSON file.
    dup_file = tmp_path / "dup.json"
    dup_file.write_text(
        json.dumps(
            {
                "variants": [
                    {"name": "control", "visitors": 100, "conversions": 3, "is_control": True},
                    {"name": "control", "visitors": 100, "conversions": 5},
                ]
            }
        ),
        encoding="utf-8",
    )
    result = run_cli("analyze", str(dup_file), "--method", "bayesian")
    invoke_fails(result, 1, "control")


def test_analyze_rejects_impossible_arpu_sum_of_squares():
    # Sum 100 over 100 users needs a sum of squares of at least 100; 1 means negative variance.
    payload = {
        "primary_metric": "arpu",
        "variants": [
            {
                "name": "control",
                "visitors": 100,
                "revenue_sum": 100.0,
                "revenue_sum_squares": 1.0,
                "is_control": True,
            },
            {"name": "t", "visitors": 100, "revenue_sum": 110.0, "revenue_sum_squares": 200.0},
        ],
    }
    invoke_fails(_analyze(payload, "--method", "fixed"), 1, "revenue_sum_squares")


# --- PR #158 review follow-ups ---


def test_analyze_accepts_integral_float_samples():
    # JSON Schema "integer" admits 5000.0; numpy needs a real int, so it used to crash.
    as_float = _analyze({**BASE, "samples": 5000.0})
    as_int = _analyze({**BASE, "samples": 5000})
    assert as_float.exit_code == 0, as_float.output
    a, b = json.loads(as_float.stdout), json.loads(as_int.stdout)
    for d in (a, b):
        for key in ("run_at", "input_hash"):
            d["analysis_settings"].pop(key)
    assert a == b


def test_python_api_accepts_numpy_counts_and_flags():
    np = pytest.importorskip("numpy")
    from abwise.engine import analyze, validate_analysis_input
    from abwise.models import AnalysisInput, VariantInput
    from abwise.parsing import validate_input

    def build(count, flag):
        return AnalysisInput(
            experiment_name="np",
            method="fixed",
            variants=[
                VariantInput("control", count(1000), count(50), is_control=flag(True)),
                VariantInput("t", count(1000), count(60), is_control=flag(False)),
            ],
        )

    numpy_input = build(np.int64, np.bool_)
    validate_input(numpy_input)
    as_json = json.dumps(analyze(numpy_input).to_dict(), sort_keys=True)
    assert as_json == json.dumps(analyze(build(int, bool)).to_dict(), sort_keys=True)
    assert validate_analysis_input(numpy_input) == validate_analysis_input(build(int, bool))


# --- #233: a repeated JSON key used to resolve silently to its last value ---


def test_analyze_rejects_duplicate_top_level_key():
    raw = json.dumps(BASE)[:-1] + ', "variants": []}'
    invoke_fails(_analyze(raw), 1, "Duplicate JSON key 'variants'")


# --- issue #235: variant names normalised the same way on every input path ---


def _two_arms(control: str, treatment: str) -> dict[str, Any]:
    payload = copy.deepcopy(BASE)
    payload["variants"][0]["name"] = control
    payload["variants"][1]["name"] = treatment
    return payload


def test_analyze_strips_json_variant_names_issue_235():
    result = _analyze(_two_arms("  control ", "t\t"), "--method", "fixed")
    assert result.exit_code == 0, result.output
    row = json.loads(result.stdout)["comparisons"][0]
    assert (row["control"], row["treatment"]) == ("control", "t")


def test_analyze_rejects_names_equal_after_stripping_issue_235():
    invoke_fails(
        _analyze(_two_arms(" control", "control"), "--method", "fixed"),
        1,
        "Duplicate variant name",
    )


@pytest.mark.parametrize(
    ("control", "treatment"),
    [("New_Checkout", "new_checkout"), ("café", "café")],
)
def test_analyze_rejects_names_differing_only_by_case_or_unicode_form_issue_235(control, treatment):
    result = _analyze(_two_arms(control, treatment), "--method", "fixed")
    invoke_fails(result, 1, "differ only by case or Unicode form", "rename")


def test_analyze_rejects_control_characters_in_names_issue_235():
    invoke_fails(
        _analyze(_two_arms("control", "t\u0000x"), "--method", "fixed"),
        1,
        "control character",
    )


def test_expected_split_keys_are_stripped_like_variant_names_issue_235():
    payload = _two_arms(" control", "t")
    payload["expected_split"] = {" control": 1, "t ": 1}
    result = _analyze(payload, "--method", "fixed")
    assert result.exit_code == 0, result.output


def test_expected_split_keys_equal_after_stripping_are_rejected_issue_235():
    payload = _two_arms("control", "t")
    payload["expected_split"] = {"control": 1, " control": 9, "t": 1}
    invoke_fails(_analyze(payload, "--method", "fixed"), 1, "Duplicate variant name")


def test_srm_strips_json_names_to_match_expected_split_issue_235():
    request = {"visitors": {" control": 500, "t": 600}, "expected_split": {"control ": 1, "t": 1}}
    result = run_cli("srm", "--input", "-", stdin=json.dumps(request))
    assert result.exit_code == 0, result.output


# --- issue #599: variant and stratum names differing only by Unicode Cf characters ---


def test_json_variant_names_differing_only_by_cf_are_rejected_issue_599():
    payload = {
        "variants": [
            {"name": "control", "visitors": 1000, "conversions": 50, "is_control": True},
            {"name": "treatment", "visitors": 1000, "conversions": 60},
            {"name": "treatment\u200b", "visitors": 1000, "conversions": 55},
        ]
    }
    result = _analyze(payload, "--method", "fixed")
    invoke_fails(result, 1, "Variant names differ only by case or Unicode form")


_ARPU_ARMS: list[dict[str, Any]] = [
    {"name": "control", "revenue_sum": 1000, "revenue_sum_squares": 20000},
    {"name": "treatment", "revenue_sum": 1100, "revenue_sum_squares": 23000},
]
_PRIMARY: list[dict[str, Any]] = [
    {"name": "control", "visitors": 1000, "conversions": 50, "is_control": True},
    {"name": "treatment", "visitors": 1000, "conversions": 60},
]


def _bad_conversions_payload(where: str, bad: object) -> dict[str, Any]:
    arms = copy.deepcopy(_ARPU_ARMS)
    arms[0]["conversions"] = bad
    if where == "secondary":
        return {
            "variants": _PRIMARY,
            "secondary_metrics": [{"name": "revenue", "metric": "arpu", "variants": arms}],
        }
    if where == "guardrail":
        return {
            "variants": _PRIMARY,
            "guardrails": [
                {"name": "revenue", "metric": "arpu", "direction": "decrease", "variants": arms}
            ],
        }
    for arm, primary in zip(arms, _PRIMARY, strict=True):
        arm["visitors"] = primary["visitors"] // 2
    other = copy.deepcopy(_ARPU_ARMS)
    for arm, primary in zip(other, _PRIMARY, strict=True):
        arm["visitors"] = primary["visitors"] // 2
    totals = [
        {
            **p,
            "revenue_sum": 2 * a["revenue_sum"],
            "revenue_sum_squares": 2 * a["revenue_sum_squares"],
        }
        for p, a in zip(_PRIMARY, _ARPU_ARMS, strict=True)
    ]
    return {
        "primary_metric": "arpu",
        "variants": totals,
        "strata": [{"name": "a", "variants": arms}, {"name": "b", "variants": other}],
    }


@pytest.mark.parametrize(
    ("where", "bad", "validate_only"),
    [
        ("secondary", "5", False),
        ("stratum", None, True),
    ],
)
def test_analyze_rejects_mistyped_conversions_on_non_conversion_arm_issue_517(
    where, bad, validate_only
):
    extra = ["--method", "fixed", *(["--validate-only"] if validate_only else [])]
    result = _analyze(_bad_conversions_payload(where, bad), *extra)
    invoke_fails(result, 1, "conversions must be a non-negative integer for control")

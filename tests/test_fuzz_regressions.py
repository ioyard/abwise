"""Regressions from fuzzing the CLI: each input once crashed or returned a silently wrong answer.

Every case must now fail cleanly: a non-zero exit through Click (``SystemExit``), never an
uncaught exception, and never exit 0 with numbers computed from a misread input.
"""

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from abwise.cli import cli

BASE: dict[str, Any] = {
    "variants": [
        {"name": "control", "visitors": 1000, "conversions": 50, "is_control": True},
        {"name": "t", "visitors": 1000, "conversions": 60},
    ]
}


def _run(args: list[str], stdin: str | None = None):
    return CliRunner().invoke(cli, args, input=stdin)


def _assert_clean_failure(result, match: str) -> None:
    assert result.exit_code != 0, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert match in result.output, result.output


def _analyze(payload: object, *extra: str):
    raw = payload if isinstance(payload, str) else json.dumps(payload)
    method = [] if "--method" in extra else ["--method", "bayesian"]  # as these tests were written
    return _run(["analyze", "-", *method, *extra], stdin=raw)


def _with_control(**fields: Any) -> dict[str, Any]:
    payload = copy.deepcopy(BASE)
    payload["variants"][0].update(fields)
    return payload


# --- analyze: inputs the published schema rejects but the parser used to accept ---


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"visitors": 100.5}, "visitors must be a positive integer"),
        ({"conversions": "5"}, "conversions must be a non-negative integer"),
        ({"is_control": "false"}, "is_control must be true or false"),
    ],
)
def test_analyze_rejects_mistyped_variant_fields(fields, match):
    _assert_clean_failure(_analyze(_with_control(**fields)), match)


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
    result = _run(["analyze", str(dup_file), "--method", "bayesian"])
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "control" in result.output, result.output


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("alpha", "0.05", "alpha must be a number"),
        ("samples", 100.5, "samples must be a positive integer"),
    ],
)
def test_analyze_rejects_mistyped_settings(field, value, match):
    _assert_clean_failure(_analyze({**BASE, field: value}), match)


def test_analyze_rejects_unknown_decision_policy_key():
    # A typo used to enable recommendations at the default 0.95 threshold, silently.
    payload = {**BASE, "decision_policy": {"prob_treshold": 0.5}}
    _assert_clean_failure(_analyze(payload), "prob_treshold")


def test_analyze_rejects_string_decision_policy_enabled():
    payload = {**BASE, "decision_policy": {"enabled": "false"}}
    _assert_clean_failure(_analyze(payload), "decision_policy.enabled must be true or false")


def test_analyze_rejects_output_shaped_decision_policy_with_a_hint():
    # analysis_settings.decision_policy nests thresholds; copied back as input it used to be
    # ignored, so a relative 1% threshold silently became the absolute 0.001 default.
    policy = {"enabled": True, "thresholds": {"max_relative_expected_loss": 0.01}}
    result = _analyze({**BASE, "decision_policy": policy})
    _assert_clean_failure(result, "not under 'thresholds'")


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
    _assert_clean_failure(_analyze(payload, "--method", "fixed"), "revenue_sum_squares")


def test_analyze_rejects_deeply_nested_json():
    _assert_clean_failure(_analyze("[" * 100_000 + "]" * 100_000), "nested too deeply")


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


def test_analyze_rejects_json_nested_under_the_parse_limit():
    # Depth 990 parses, then used to hit RecursionError in dataclasses.asdict. Built as text:
    # json.dumps of it recurses too deeply itself on Python 3.11.
    deep = '{"k": ' * 990 + "{}" + "}" * 990
    raw = json.dumps(BASE)[:-1] + f', "look_id": {deep}}}'
    _assert_clean_failure(_analyze(raw), "nested too deeply")


def test_state_file_nested_too_deeply_fails_cleanly(tmp_path: Path):
    state = tmp_path / "s.json"
    state.write_text("[" * 100_000 + "]" * 100_000)
    result = _run(
        ["analyze", "-", "--method", "sequential", "--state", str(state)], stdin=json.dumps(BASE)
    )
    _assert_clean_failure(result, "nested too deeply")


def test_analyze_rejects_string_probability_threshold():
    payload = {**BASE, "decision_policy": {"bayes_prob_beats_control": "0.9"}}
    _assert_clean_failure(_analyze(payload), "bayes_prob_beats_control must be")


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
    _assert_clean_failure(_analyze(raw), "Duplicate JSON key 'variants'")


def test_analyze_rejects_duplicate_nested_key():
    raw = json.dumps(BASE).replace('"conversions": 50', '"conversions": 50, "conversions": 1')
    _assert_clean_failure(_analyze(raw), "Duplicate JSON key 'conversions'")


def test_srm_rejects_duplicate_key():
    raw = '{"observed": [500, 500], "observed": [1, 999]}'
    _assert_clean_failure(_run(["srm", "--input", "-"], stdin=raw), "Duplicate JSON key 'observed'")


def test_state_file_with_duplicate_key_fails_cleanly(tmp_path: Path):
    state = tmp_path / "s.json"
    state.write_text('{"a": 1, "a": 2}')
    result = _run(
        ["analyze", "-", "--method", "sequential", "--state", str(state)], stdin=json.dumps(BASE)
    )
    _assert_clean_failure(result, "Duplicate JSON key 'a'")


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
    _assert_clean_failure(
        _analyze(_two_arms(" control", "control"), "--method", "fixed"),
        "Duplicate variant name",
    )


@pytest.mark.parametrize(
    ("control", "treatment"),
    [("New_Checkout", "new_checkout"), ("café", "café")],
)
def test_analyze_rejects_names_differing_only_by_case_or_unicode_form_issue_235(control, treatment):
    result = _analyze(_two_arms(control, treatment), "--method", "fixed")
    _assert_clean_failure(result, "differ only by case or Unicode form")
    assert "rename" in result.output


def test_analyze_rejects_control_characters_in_names_issue_235():
    _assert_clean_failure(
        _analyze(_two_arms("control", "t\u0000x"), "--method", "fixed"),
        "control character",
    )


def test_csv_names_differing_only_by_case_are_rejected_issue_235(tmp_path: Path):
    csv_file = tmp_path / "arms.csv"
    csv_file.write_text(
        "variant,visitors,conversions\ncontrol,1000,50\nNew_Checkout,1000,60\nnew_checkout,1000,55\n",
        encoding="utf-8",
    )
    result = _run(["analyze", str(csv_file), "--method", "fixed"])
    _assert_clean_failure(result, "differ only by case or Unicode form")


@pytest.mark.parametrize("key", [" control", "control"])
def test_expected_split_keys_are_stripped_like_variant_names_issue_235(key):
    payload = _two_arms(" control", "t")
    payload["expected_split"] = {key: 1, "t ": 1}
    result = _analyze(payload, "--method", "fixed")
    assert result.exit_code == 0, result.output


def test_expected_split_keys_equal_after_stripping_are_rejected_issue_235():
    payload = _two_arms("control", "t")
    payload["expected_split"] = {"control": 1, " control": 9, "t": 1}
    _assert_clean_failure(_analyze(payload, "--method", "fixed"), "Duplicate variant name")


@pytest.mark.parametrize(
    ("visitors", "message"),
    [
        ({"control": 500, " control": 600}, "Duplicate variant name"),
        ({"control": 500, "Control": 600}, "differ only by case or Unicode form"),
        ({"control": 500, "t\u0000x": 600}, "control character"),
        ({"control": 500, " ": 600}, "non-empty"),
    ],
)
def test_srm_applies_the_variant_name_rules_issue_235(visitors, message):
    result = _run(["srm", "--input", "-"], stdin=json.dumps({"visitors": visitors}))
    _assert_clean_failure(result, message)


def test_srm_visitors_flag_rejects_names_differing_only_by_case_issue_235():
    result = _run(["srm", "--visitors", "control=500,Control=600"])
    assert result.exit_code == 1, result.output
    assert "differ only by case or Unicode form" in result.output


def test_srm_strips_json_names_to_match_expected_split_issue_235():
    request = {"visitors": {" control": 500, "t": 600}, "expected_split": {"control ": 1, "t": 1}}
    result = _run(["srm", "--input", "-"], stdin=json.dumps(request))
    assert result.exit_code == 0, result.output


# --- issue #599: variant and stratum names differing only by Unicode Cf characters ---


@pytest.mark.parametrize(
    "invisible_twin",
    ["treatment\u200b", "treatment\u2060", "\ufefftreatment", "\ufeff treatment"],
)
def test_csv_variant_names_differing_only_by_cf_are_rejected_issue_599(
    tmp_path: Path, invisible_twin: str
):
    csv_file = tmp_path / "zwsp.csv"
    csv_file.write_text(
        "variant,visitors,conversions\n"
        "control,24000,960\n"
        "treatment,24150,1062\n"
        f"{invisible_twin},23890,1001\n",
        encoding="utf-8",
    )
    result = _run(["analyze", str(csv_file), "--method", "fixed"])
    assert result.exit_code == 1, result.output
    _assert_clean_failure(result, "Variant names differ only by case or Unicode form")


def test_row_level_csv_variant_names_differing_only_by_cf_are_rejected_issue_599(tmp_path: Path):
    csv_file = tmp_path / "rows_zwsp.csv"
    rows = (
        ["variant,converted"]
        + ["control,0"] * 20
        + ["control,1"] * 5
        + ["treatment,0"] * 20
        + ["treatment,1"] * 5
        + ["treatment\u200b,1"] * 2
    )
    csv_file.write_text("\n".join(rows) + "\n", encoding="utf-8")
    result = _run(["analyze", str(csv_file), "--method", "fixed"])
    assert result.exit_code == 1, result.output
    _assert_clean_failure(result, "Variant names differ only by case or Unicode form")


def test_row_level_ratio_csv_variant_and_stratum_cf_clashes_are_rejected_issue_599(tmp_path: Path):
    variant_csv = tmp_path / "ratio_variant.csv"
    variant_csv.write_text(
        "variant,clicks,impressions\n"
        "control,1,10\ncontrol,2,10\n"
        "treatment,1,10\ntreatment,2,10\n"
        "treatment\u200b,1,10\n",
        encoding="utf-8",
    )
    result = _run(["analyze", str(variant_csv), "--method", "fixed", "--primary-metric", "ratio"])
    assert result.exit_code == 1, result.output
    _assert_clean_failure(result, "Variant names differ only by case or Unicode form")

    stratum_csv = tmp_path / "ratio_stratum.csv"
    stratum_csv.write_text(
        "variant,clicks,impressions,segment\n"
        "control,1,10,mobile\ncontrol,2,10,mobile\n"
        "treatment,1,10,mobile\ntreatment,2,10,mobile\n"
        "control,1,10,mobile\u200b\n",
        encoding="utf-8",
    )
    result = _run(
        [
            "analyze",
            str(stratum_csv),
            "--method",
            "fixed",
            "--primary-metric",
            "ratio",
            "--stratum-column",
            "segment",
        ]
    )
    assert result.exit_code == 1, result.output
    _assert_clean_failure(result, "Stratum names differ only by case or Unicode form")


def test_xlsx_variant_and_stratum_cf_clashes_are_rejected_issue_599(tmp_path: Path):
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.append(["variant", "visitors", "conversions"])
    ws.append(["control", 1000, 50])
    ws.append(["treatment", 1000, 60])
    ws.append(["treatment\u200b", 1000, 55])
    xlsx_path = tmp_path / "zwsp.xlsx"
    wb.save(xlsx_path)

    result = _run(["analyze", str(xlsx_path), "--method", "fixed"])
    assert result.exit_code == 1, result.output
    _assert_clean_failure(result, "Variant names differ only by case or Unicode form")

    wb2 = openpyxl.Workbook()
    ws2 = wb2.active
    assert ws2 is not None
    ws2.append(["variant", "segment", "visitors", "conversions"])
    ws2.append(["control", "mobile", 1000, 50])
    ws2.append(["treatment", "mobile", 1000, 60])
    ws2.append(["control", "mobile\u200b", 1000, 50])
    ws2.append(["treatment", "mobile\u200b", 1000, 60])
    strata_xlsx = tmp_path / "strata_zwsp.xlsx"
    wb2.save(strata_xlsx)

    result = _run(["analyze", str(strata_xlsx), "--method", "fixed", "--stratum-column", "segment"])
    assert result.exit_code == 1, result.output
    _assert_clean_failure(result, "Stratum names differ only by case or Unicode form")


@pytest.mark.parametrize(
    "invisible_twin",
    ["treatment\u200b", "treatment\u2060", "\ufefftreatment"],
)
def test_json_variant_names_differing_only_by_cf_are_rejected_issue_599(invisible_twin: str):
    payload = {
        "variants": [
            {"name": "control", "visitors": 1000, "conversions": 50, "is_control": True},
            {"name": "treatment", "visitors": 1000, "conversions": 60},
            {"name": invisible_twin, "visitors": 1000, "conversions": 55},
        ]
    }
    result = _analyze(payload, "--method", "fixed")
    assert result.exit_code == 1, result.output
    _assert_clean_failure(result, "Variant names differ only by case or Unicode form")


@pytest.mark.parametrize(
    ("s1", "s2"),
    [
        ("mobile", "mobile\u200b"),
        ("mobile", "mobile\u2060"),
        ("mobile", "\ufeffmobile"),
        ("mobile", "Mobile"),
        ("café", "cafe\u0301"),
    ],
)
def test_csv_and_json_stratum_names_differing_only_by_case_unicode_or_cf_rejected_issue_599(
    tmp_path: Path, s1: str, s2: str
):
    csv_file = tmp_path / "strata.csv"
    csv_file.write_text(
        "variant,segment,visitors,conversions\n"
        f"control,{s1},1000,50\n"
        f"treatment,{s1},1000,60\n"
        f"control,{s2},1000,50\n"
        f"treatment,{s2},1000,60\n",
        encoding="utf-8",
    )
    csv_res = _run(["analyze", str(csv_file), "--method", "fixed", "--stratum-column", "segment"])
    assert csv_res.exit_code == 1, csv_res.output
    _assert_clean_failure(csv_res, "Stratum names differ only by case or Unicode form")

    # JSON strata without top-level variants
    strata_only = {
        "strata": [
            {
                "name": s1,
                "variants": [
                    {"name": "control", "visitors": 1000, "conversions": 50, "is_control": True},
                    {"name": "treatment", "visitors": 1000, "conversions": 60},
                ],
            },
            {
                "name": s2,
                "variants": [
                    {"name": "control", "visitors": 1000, "conversions": 50, "is_control": True},
                    {"name": "treatment", "visitors": 1000, "conversions": 60},
                ],
            },
        ]
    }
    res_only = _analyze(strata_only, "--method", "fixed")
    assert res_only.exit_code == 1, res_only.output
    _assert_clean_failure(res_only, "Stratum names differ only by case or Unicode form")

    # JSON strata with top-level variants
    with_variants = {
        **strata_only,
        "variants": [
            {"name": "control", "visitors": 2000, "conversions": 100, "is_control": True},
            {"name": "treatment", "visitors": 2000, "conversions": 120},
        ],
    }
    res_both = _analyze(with_variants, "--method", "fixed")
    assert res_both.exit_code == 1, res_both.output
    _assert_clean_failure(res_both, "Stratum names differ only by case or Unicode form")


def test_row_level_csv_stratum_cf_clash_even_with_one_arm_rejected_issue_599(tmp_path: Path):
    csv_file = tmp_path / "rows_strata.csv"
    rows = (
        ["variant,converted,segment"]
        + ["control,0,mobile"] * 10
        + ["treatment,1,mobile"] * 10
        + ["control,0,desktop"] * 10
        + ["treatment,1,desktop"] * 10
        + ["treatment,1,mobile\u200b"]
    )
    csv_file.write_text("\n".join(rows) + "\n", encoding="utf-8")
    result = _run(["analyze", str(csv_file), "--method", "fixed", "--stratum-column", "segment"])
    assert result.exit_code == 1, result.output
    _assert_clean_failure(result, "Stratum names differ only by case or Unicode form")


def test_json_strata_and_submetrics_variant_cf_clashes_rejected_issue_599():
    # Stratum 2 uses treatment\u200b while stratum 1 uses treatment (no top-level variants)
    strata_payload = {
        "strata": [
            {
                "name": "mobile",
                "variants": [
                    {"name": "control", "visitors": 1000, "conversions": 50, "is_control": True},
                    {"name": "treatment", "visitors": 1000, "conversions": 60},
                ],
            },
            {
                "name": "desktop",
                "variants": [
                    {"name": "control", "visitors": 1000, "conversions": 50, "is_control": True},
                    {"name": "treatment\u200b", "visitors": 1000, "conversions": 60},
                ],
            },
        ]
    }
    res = _analyze(strata_payload, "--method", "fixed")
    assert res.exit_code == 1, res.output
    _assert_clean_failure(res, "Variant names differ only by case or Unicode form")

    # Guardrail variant differs from primary by Cf
    guardrail_payload = {
        "variants": [
            {"name": "control", "visitors": 1000, "conversions": 50, "is_control": True},
            {"name": "treatment", "visitors": 1000, "conversions": 60},
        ],
        "guardrails": [
            {
                "name": "bounce",
                "metric": "conversion_rate",
                "direction": "decrease",
                "variants": [
                    {"name": "control", "conversions": 100},
                    {"name": "treatment\u200b", "conversions": 105},
                ],
            }
        ],
    }
    res = _analyze(guardrail_payload, "--method", "fixed")
    assert res.exit_code == 1, res.output
    _assert_clean_failure(res, "Variant names differ only by case or Unicode form")

    # Secondary metric variant differs from primary by Cf
    secondary_payload = {
        "variants": [
            {"name": "control", "visitors": 1000, "conversions": 50, "is_control": True},
            {"name": "treatment", "visitors": 1000, "conversions": 60},
        ],
        "secondary_metrics": [
            {
                "name": "clicks",
                "metric": "conversion_rate",
                "variants": [
                    {"name": "control", "conversions": 100},
                    {"name": "treatment\u2060", "conversions": 105},
                ],
            }
        ],
    }
    res = _analyze(secondary_payload, "--method", "fixed")
    assert res.exit_code == 1, res.output
    _assert_clean_failure(res, "Variant names differ only by case or Unicode form")


def test_srm_and_expected_split_cf_clashes_rejected_issue_599():
    res = _run(["srm", "--visitors", "control=500,treatment=500,treatment\u200b=500"])
    assert res.exit_code == 1, res.output
    _assert_clean_failure(res, "Variant names differ only by case or Unicode form")

    res = _run(
        ["srm", "--input", "-"],
        stdin=json.dumps({"visitors": {"control": 500, "treatment": 500, "\ufefftreatment": 500}}),
    )
    assert res.exit_code == 1, res.output
    _assert_clean_failure(res, "Variant names differ only by case or Unicode form")

    res = _run(
        [
            "srm",
            "--visitors",
            "control=500,treatment=500",
            "--expected-split",
            "control=0.5,treatment\u200b=0.5",
        ]
    )
    assert res.exit_code == 1, res.output
    _assert_clean_failure(res, "Variant names differ only by case or Unicode form")


@pytest.mark.parametrize("name", ["\U0001f468\u200d\U0001f4bb", "\ufefftreatment"])
def test_non_colliding_cf_names_keep_working_issue_599(tmp_path: Path, name: str):
    # Variant name with Cf and no plain twin (CSV and JSON)
    csv_file = tmp_path / "solo_variant.csv"
    csv_file.write_text(
        f"variant,visitors,conversions\ncontrol,24000,960\n{name},24150,1062\n",
        encoding="utf-8",
    )
    csv_res = _run(["analyze", str(csv_file), "--method", "fixed"])
    assert csv_res.exit_code == 0, csv_res.output
    assert json.loads(csv_res.stdout)["comparisons"][0]["treatment"] == name

    json_res = _analyze(_two_arms("control", name), "--method", "fixed")
    assert json_res.exit_code == 0, json_res.output
    assert json.loads(json_res.stdout)["comparisons"][0]["treatment"] == name

    # Stratum name with Cf and no plain twin (CSV and JSON)
    strata_csv = tmp_path / "solo_stratum.csv"
    strata_csv.write_text(
        "variant,segment,visitors,conversions\n"
        "control,desktop,1000,50\n"
        "treatment,desktop,1000,60\n"
        f"control,{name},1000,50\n"
        f"treatment,{name},1000,60\n",
        encoding="utf-8",
    )
    strata_res = _run(
        ["analyze", str(strata_csv), "--method", "fixed", "--stratum-column", "segment"]
    )
    assert strata_res.exit_code == 0, strata_res.output
    strata_names = [s["name"] for s in json.loads(strata_res.stdout)["stratified"]["strata"]]
    assert strata_names == ["desktop", name]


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


@pytest.mark.parametrize("where", ["secondary", "guardrail", "stratum"])
@pytest.mark.parametrize("bad", [None, "5", [1], {"n": 1}])
@pytest.mark.parametrize("validate_only", [False, True])
def test_analyze_rejects_mistyped_conversions_on_non_conversion_arm_issue_517(
    where, bad, validate_only
):
    extra = ["--method", "fixed", *(["--validate-only"] if validate_only else [])]
    result = _analyze(_bad_conversions_payload(where, bad), *extra)
    _assert_clean_failure(result, "conversions must be a non-negative integer for control")

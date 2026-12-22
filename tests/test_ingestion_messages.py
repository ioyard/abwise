"""CSV and JSON ingestion errors name the real cause and the fix (#261)."""

import json
from pathlib import Path

from conftest import invoke_fails, run_cli

AGG = "variant,visitors,conversions\ncontrol,100,10\ntreatment,100,20\n"


def run(tmp_path: Path, content: str | bytes, *args: str, name: str = "in.csv") -> tuple[int, str]:
    """Run ``abwise analyze`` on ``content`` (text or bytes) and return (exit code, stderr)."""
    path = tmp_path / name
    if isinstance(content, str):
        content = content.encode()
    path.write_bytes(content)
    result = run_cli("analyze", str(path), "--method", "fixed", *args)
    return result.exit_code, result.stderr


def test_delimiter_inside_a_quoted_multiline_header_is_not_the_separator(tmp_path):
    code, err = run(tmp_path, '"variant; label\nname",visitors,conversions\nA,100,40\nB,100,50\n')
    assert code == 0, err


def test_utf16_input_is_named(tmp_path):
    code, err = run(tmp_path, AGG.encode("utf-16"))
    assert code == 1
    assert "Input is UTF-16 text (Excel's 'Unicode Text'), not UTF-8" in err
    assert "codec" not in err


JSON = '{"variants": [{"name": "control", "visitors": 100, "conversions": 10}]}'


def test_json_read_as_csv_is_named(tmp_path):
    code, err = run(tmp_path, JSON)
    assert code == 1
    assert "Input is JSON, not CSV" in err


def test_csv_read_as_json_is_named(tmp_path):
    code, err = run(tmp_path, AGG, name="in.json")
    assert code == 1
    assert (
        "Input is not JSON: it starts with 'variant,visitors,conversions', which looks like CSV"
        in err
    )


def test_json_input_encoding_is_named(tmp_path):
    text = (
        '{"variants":[{"name":"control","visitors":100,"conversions":10,"is_control":true},'
        '{"name":"treatment","visitors":100,"conversions":20}]}'
    )
    path = tmp_path / "in.json"
    path.write_bytes(text.replace("}", ',"x":"é"}', 1).encode("cp1252"))
    result = run_cli("analyze", str(path), "--method", "fixed")
    invoke_fails(result, 1, "Input is not UTF-8: byte 0xe9", stderr_only=True)
    assert "codec" not in result.stderr
    assert "CSV UTF-8" not in result.stderr


def test_total_variant_row_is_rejected(tmp_path):
    csv_text = (
        "variant,visitors,conversions\ncontrol,24000,960\ntreatment,24150,1062\nTotal,48150,2022\n"
    )
    code, err = run(tmp_path, csv_text, "--method", "fixed", name="total.csv")
    assert code == 1
    assert "Variant 'Total' equals the sum of the other variants" in err
    assert "delete total and subtotal rows" in err


def test_total_variant_arpu_rollup_is_rejected(tmp_path):
    csv_text = (
        "variant,visitors,revenue_sum,revenue_sum_squares\n"
        "control,1000,5000.5,30000.25\n"
        "treatment,1200,6600.25,42000.75\n"
        "Grand Total,2200,11600.75,72001.0\n"
    )
    code, err = run(
        tmp_path, csv_text, "--method", "fixed", "--primary-metric", "arpu", name="arpu_total.csv"
    )
    assert code == 1
    assert "Variant 'Grand Total' equals the sum of the other variants" in err


def test_total_variant_ratio_rollup_is_rejected(tmp_path):
    csv_text = (
        "variant,visitors,numerator_sum,numerator_sum_squares,"
        "denominator_sum,denominator_sum_squares,numerator_denominator_sum\n"
        "control,100,250.0,900.0,150.0,320.0,410.0\n"
        "treatment,120,310.0,1150.0,180.0,390.0,520.0\n"
        "Overall,220,560.0,2050.0,330.0,710.0,930.0\n"
    )
    code, err = run(
        tmp_path, csv_text, "--method", "fixed", "--primary-metric", "ratio", name="ratio_total.csv"
    )
    assert code == 1
    assert "Variant 'Overall' equals the sum of the other variants" in err


def test_three_arm_25_25_50_experiment_is_not_falsely_rejected(tmp_path):
    csv_text = "variant,visitors,conversions\ncontrol,1000,100\nv1,1000,110\nv2,2000,210\n"
    code, err = run(
        tmp_path,
        csv_text,
        "--method",
        "fixed",
        "--expected-split",
        "0.25,0.25,0.5",
        name="split.csv",
    )
    assert code == 0, err


def test_variant_named_total_that_does_not_sum_to_others_is_allowed(tmp_path):
    csv_text = (
        "variant,visitors,conversions\ncontrol,1000,100\ntreatment,1000,110\nTotal,1000,120\n"
    )
    code, err = run(tmp_path, csv_text, "--method", "fixed", name="named_total.csv")
    assert code == 0, err


def test_hyphenated_all_in_arm_is_not_falsely_rejected(tmp_path):
    csv_text = "variant,visitors,conversions\ncontrol,1000,100\nbasic,1000,110\nAll-in,2000,210\n"
    code, err = run(
        tmp_path,
        csv_text,
        "--method",
        "fixed",
        "--expected-split",
        "0.25,0.25,0.5",
        name="all_in.csv",
    )
    assert code == 0, err


def test_total_row_error_beats_expected_split_length_mismatch(tmp_path):
    csv_text = (
        "variant,visitors,conversions\ncontrol,24000,960\ntreatment,24150,1062\nTotal,48150,2022\n"
    )
    code, err = run(
        tmp_path,
        csv_text,
        "--method",
        "fixed",
        "--expected-split",
        "0.5,0.5",
        name="total_split.csv",
    )
    assert code == 1
    assert "Variant 'Total' equals the sum of the other variants" in err


def test_non_list_values_on_total_variant_returns_validation_error_not_type_error(tmp_path):
    payload = {
        "method": "fixed",
        "variants": [
            {"name": "control", "visitors": 100, "conversions": 10, "is_control": True},
            {"name": "treatment", "visitors": 100, "conversions": 12, "is_control": False},
            {
                "name": "Total",
                "visitors": 200,
                "conversions": 22,
                "is_control": False,
                "values": 1,
            },
        ],
    }
    p = tmp_path / "bad_values.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    result = run_cli("analyze", str(p), "--no-config")
    invoke_fails(result, 1, "'values' only applies to primary_metric 'quantile'")


def test_multivariate_cuped_arm_named_all_with_distinct_covariates_is_not_rejected(tmp_path):
    payload = {
        "method": "fixed",
        "expected_split": [0.25, 0.25, 0.5],
        "covariate_names": ["x1", "x2"],
        "variants": [
            {
                "name": "control",
                "visitors": 100,
                "conversions": 10,
                "is_control": True,
                "covariate_sums": [50.0, 20.0],
                "covariate_gram": [[100.0, 10.0], [10.0, 40.0]],
                "outcome_covariate_sums": [6.0, 2.0],
            },
            {
                "name": "v1",
                "visitors": 100,
                "conversions": 12,
                "is_control": False,
                "covariate_sums": [50.0, 20.0],
                "covariate_gram": [[100.0, 10.0], [10.0, 40.0]],
                "outcome_covariate_sums": [7.0, 3.0],
            },
            {
                "name": "All",
                "visitors": 200,
                "conversions": 22,
                "is_control": False,
                "covariate_sums": [120.0, 40.0],
                "covariate_gram": [[240.0, 20.0], [20.0, 80.0]],
                "outcome_covariate_sums": [15.0, 5.0],
            },
        ],
    }
    p = tmp_path / "cuped_all.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    result = run_cli("analyze", str(p), "--no-config")
    assert result.exit_code == 0, result.output


def test_quantile_arm_with_same_sum_but_different_values_is_not_rejected(tmp_path):
    payload = {
        "method": "fixed",
        "primary_metric": "quantile",
        "quantile": 0.5,
        "expected_split": [0.25, 0.25, 0.5],
        "variants": [
            {"name": "control", "values": list(range(1, 11)), "is_control": True},
            {"name": "basic", "values": list(range(11, 21)), "is_control": False},
            {"name": "All features", "values": [*range(19), 39], "is_control": False},
        ],
    }
    p = tmp_path / "quantile_all_features.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    result = run_cli("analyze", str(p), "--no-config")
    assert result.exit_code == 0, result.output


def test_arm_named_all_with_distinct_secondary_metric_is_not_rejected(tmp_path):
    payload = {
        "method": "fixed",
        "expected_split": [0.25, 0.25, 0.5],
        "variants": [
            {"name": "control", "visitors": 1000, "conversions": 100, "is_control": True},
            {"name": "basic", "visitors": 1000, "conversions": 110, "is_control": False},
            {"name": "All", "visitors": 2000, "conversions": 210, "is_control": False},
        ],
        "secondary_metrics": [
            {
                "name": "rev",
                "metric": "arpu",
                "variants": [
                    {
                        "name": "control",
                        "revenue_sum": 5000.0,
                        "revenue_sum_squares": 30000.0,
                    },
                    {
                        "name": "basic",
                        "revenue_sum": 6000.0,
                        "revenue_sum_squares": 40000.0,
                    },
                    {
                        "name": "All",
                        "revenue_sum": 14000.0,
                        "revenue_sum_squares": 120000.0,
                    },
                ],
            }
        ],
    }
    p = tmp_path / "secondary_all.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    result = run_cli("analyze", str(p), "--no-config")
    assert result.exit_code == 0, result.output

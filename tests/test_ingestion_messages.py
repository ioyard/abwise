"""CSV and JSON ingestion errors name the real cause and the fix (#261)."""

import json

import pytest
from click.testing import CliRunner

from abwise.cli import cli

AGG = "variant,visitors,conversions\ncontrol,100,10\ntreatment,100,20\n"


def run(tmp_path, content, *args, name="in.csv", stdin=None):
    """Run ``abwise analyze`` on ``content`` (text or bytes) and return (exit code, stderr)."""
    path = tmp_path / name
    if isinstance(content, str):
        content = content.encode()
    path.write_bytes(content)
    target = "-" if stdin is not None else str(path)
    result = CliRunner().invoke(cli, ["analyze", target, "--method", "fixed", *args], input=stdin)
    return result.exit_code, result.stderr


@pytest.mark.parametrize(
    ("csv", "phrase"),
    [
        (
            "variant,visitors,conversions\ncontrol,100,150\ntreatment,100,20\n",
            "Row 2: column 'conversions' holds 150 conversions but column 'visitors' only 100 "
            "visitors, and conversions cannot exceed visitors",
        ),
        (
            "variant,visitors,conversions\ncontrol,100,1.5\ntreatment,100,20\n",
            "Row 2: column 'conversions' holds '1.5', but conversions are whole counts",
        ),
        (
            "variant,visitors,conversions\ncontrol,-5,1\ntreatment,100,20\n",
            "visitors must be positive for control",
        ),
    ],
)
def test_three_column_counts_name_the_row_and_the_cause(tmp_path, csv, phrase):
    code, err = run(tmp_path, csv)
    assert code == 1
    assert phrase in err


@pytest.mark.parametrize(
    ("csv", "phrase"),
    [
        (AGG.replace(",", ";"), "separated by semicolons, not commas"),
        (AGG.replace(",", "\t"), "separated by tabs, not commas"),
    ],
)
def test_other_delimiters_are_named(tmp_path, csv, phrase):
    code, err = run(tmp_path, csv)
    assert code == 1
    assert phrase in err
    assert "'CSV UTF-8 (Comma delimited)'" in err
    # --columns cannot rescue the file, so the mapped read says the same.
    code, err = run(
        tmp_path, csv, "--columns", "variant=variant,visitors=visitors,conversions=conversions"
    )
    assert phrase in err


def test_delimiter_inside_a_quoted_multiline_header_is_not_the_separator(tmp_path):
    code, err = run(tmp_path, '"variant; label\nname",visitors,conversions\nA,100,40\nB,100,50\n')
    assert code == 0, err


def test_comma_inside_a_quoted_multiline_header_does_not_hide_semicolons(tmp_path):
    code, err = run(tmp_path, '"plan, zone\nname";visitors;orders\nA;12;3\nB;16;4\n')
    assert code == 1
    assert "separated by semicolons, not commas" in err


def test_unclosed_quote_in_a_semicolon_header_still_names_semicolons(tmp_path):
    code, err = run(tmp_path, '"variant;visitors;conversions\nA;12;3\nB;16;4\n')
    assert code == 1
    assert "separated by semicolons, not commas" in err


def test_comment_lines_are_named(tmp_path):
    code, err = run(tmp_path, "# exported 2026-01-01\n# source: warehouse\n" + AGG)
    assert code == 1
    assert "line 3 has 3 cells but the header has 1" in err
    assert "Lines starting with '#' look like comments" in err


@pytest.mark.parametrize(
    ("preamble", "header_cells"),
    [("Checkout test export 2026-12-01\n", 1), ("sep=,\n", 2), ("Export\n\n", 1)],
)
def test_line_above_the_header_is_named(tmp_path, preamble, header_cells):
    code, err = run(tmp_path, preamble + AGG)
    assert code == 1
    assert f"has 3 cells but the header has {header_cells}" in err
    assert "Line 1 looks like a title or sep= line above the header" in err
    assert "Quote any cell" not in err


@pytest.mark.parametrize(
    "csv",
    [
        "variant,visitors,conversions\ncontrol, A,100,10\ntreatment,100,20\n",
        "variant,visitors,conversions\ncontrol,100,10,5\n",
        "variant,visitors\ncontrol,100,10\ntreatment,100,20\n",
    ],
)
def test_one_wide_row_is_not_called_a_title(tmp_path, csv):
    code, err = run(tmp_path, csv)
    assert code == 1
    assert "Quote any cell that contains a comma." in err
    assert "title" not in err


def test_blank_first_line_is_an_error_not_a_crash(tmp_path):
    code, err = run(tmp_path, "\n" + AGG)
    assert code == 1
    assert "line 2 has 3 cells but the header has 0" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le"])
@pytest.mark.parametrize("via_stdin", [False, True])
def test_utf16_input_is_named(tmp_path, via_stdin, encoding):
    data = AGG.encode(encoding)
    code, err = run(tmp_path, data, stdin=data if via_stdin else None)
    assert code == 1
    assert "Input is UTF-16 text (Excel's 'Unicode Text'), not UTF-8" in err
    assert "codec" not in err


@pytest.mark.parametrize("args", [(), ("--input-format", "csv")])
def test_cp1252_input_names_the_byte_and_line(tmp_path, args):
    code, err = run(tmp_path, AGG.replace("control", "contrôle").encode("cp1252"), *args)
    assert code == 1
    assert "Input is not UTF-8: byte 0xf4 on line 2" in err
    assert "iconv -f CP1252 -t UTF-8" in err


def test_blank_arpu_cell_names_the_row(tmp_path):
    code, err = run(tmp_path, "arm,n,x,y\ncontrol,100,10,5\ntreatment,100,20,\n")
    assert code == 1
    assert "Row 3 has a blank 'y' cell (revenue_sum_squares)" in err


def test_empty_fourth_column_suggests_deleting_it(tmp_path):
    code, err = run(tmp_path, "a,b,c,d\ncontrol,100,10,\ntreatment,100,20,\n")
    assert code == 1
    assert "Column 'd' (revenue_sum_squares) is blank in every row" in err
    assert "delete the empty column so it is read as name, visitors, conversions" in err


def test_blank_conversions_cell_names_the_row(tmp_path):
    code, err = run(tmp_path, "variant,visitors,conversions\ncontrol,100,\ntreatment,100,20\n")
    assert code == 1
    assert "Row 2 has a blank 'conversions' cell" in err


@pytest.mark.parametrize(
    ("header", "where"),
    [("variant,outcome,note", "column 3 ('note')"), ("variant,outcome,", "column 3 (no header)")],
)
def test_row_level_text_column_is_named(tmp_path, header, where):
    rows = "control,1,a\ncontrol,0,b\ntreatment,1,c\ntreatment,0,d\n"
    code, err = run(tmp_path, f"{header}\n{rows}")
    assert code == 1
    assert f"{where} holds text such as 'a', which is neither an outcome nor is_control" in err


@pytest.mark.parametrize(
    ("csv", "phrase"),
    [
        (
            "variant,visitors,conversions\ncontrol,100,10\ntreatment,100\n",
            "line 3 has 2 cells but the header has 3. Fill in the missing cells, or delete the row.",
        ),
        (
            "variant,outcome\ncontrol,1\ncontrol,0\ntreatment,1\ntreatment\n",
            "line 5 has 1 cell but the header has 2.",
        ),
        (
            "variant,visitors,conversions\ncontrol,100,10,\ntreatment,100,20,\n",
            "line 2 has 4 cells but the header has 3. The extra cells are blank: delete the "
            "trailing comma(s)",
        ),
    ],
)
def test_ragged_rows_name_the_line_and_the_fix(tmp_path, csv, phrase):
    code, err = run(tmp_path, csv)
    assert code == 1
    assert phrase in err


JSON = '{"variants": [{"name": "control", "visitors": 100, "conversions": 10}]}'


@pytest.mark.parametrize(
    ("args", "stdin"),
    [((), None), (("--input-format", "csv"), None), (("--input-format", "csv"), JSON)],
)
def test_json_read_as_csv_is_named(tmp_path, args, stdin):
    code, err = run(tmp_path, JSON, *args, stdin=stdin)
    assert code == 1
    assert "Input is JSON, not CSV" in err


@pytest.mark.parametrize(("args", "stdin"), [((), None), (("--input-format", "json"), AGG)])
def test_csv_read_as_json_is_named(tmp_path, args, stdin):
    code, err = run(tmp_path, AGG, *args, name="in.json", stdin=stdin)
    assert code == 1
    assert (
        "Input is not JSON: it starts with 'variant,visitors,conversions', which looks like CSV"
        in err
    )


def test_quoted_header_csv_read_as_json_is_named(tmp_path):
    quoted = '"variant","visitors","conversions"\n"control",100,10\n'
    code, err = run(tmp_path, quoted, name="in.json")
    assert code == 1
    assert "which looks like CSV" in err
    assert "Extra data" not in err


def test_invalid_json_that_is_not_csv_keeps_the_parser_error(tmp_path):
    code, err = run(tmp_path, '{"variants": [', name="in.json")
    assert code == 1
    assert "Expecting value" in err
    assert "looks like CSV" not in err


JSON_INPUTS = {
    "analyze": (
        '{"variants":[{"name":"control","visitors":100,"conversions":10,"is_control":true},'
        '{"name":"treatment","visitors":100,"conversions":20}]}',
        ["--method", "fixed"],
    ),
    "duration": (
        '{"method":"fixed","baseline_rate":0.04,"relative_mde":0.05,"daily_traffic":50000}',
        [],
    ),
    "srm": ('{"visitors":[5000,4850]}', []),
}


@pytest.mark.parametrize("command", sorted(JSON_INPUTS))
@pytest.mark.parametrize("via_stdin", [False, True])
def test_json_input_encoding_is_named(tmp_path, command, via_stdin):
    text, args = JSON_INPUTS[command]
    path = tmp_path / "in.json"
    for data, phrase in [
        (text.encode("utf-16"), "Input is UTF-16 text (Windows PowerShell's default"),
        (text.replace("}", ',"x":"é"}', 1).encode("cp1252"), "Input is not UTF-8: byte 0xe9"),
    ]:
        path.write_bytes(data)
        target = "-" if via_stdin else str(path)
        result = CliRunner().invoke(
            cli, [command, target, *args], input=data if via_stdin else None
        )
        assert result.exit_code == 1
        assert phrase in result.stderr
        assert "codec" not in result.stderr
        assert "CSV UTF-8" not in result.stderr


def test_workbook_read_as_json_is_named(tmp_path):
    book = tmp_path / "book.xlsx"
    book.write_bytes(b"PK\x03\x04" + b"\0" * 64)
    for fmt in ["json", "csv"]:
        code, err = run(tmp_path, book.read_bytes(), "--input-format", fmt, name="book.xlsx")
        assert code == 1
        assert "Input is an Excel workbook, not CSV or JSON text" in err
        assert "codec" not in err


def test_total_variant_row_is_rejected(tmp_path):
    csv_text = (
        "variant,visitors,conversions\ncontrol,24000,960\ntreatment,24150,1062\nTotal,48150,2022\n"
    )
    code, err = run(tmp_path, csv_text, "--method", "fixed", name="total.csv")
    assert code == 1
    assert "Variant 'Total' equals the sum of the other variants" in err
    assert "delete total and subtotal rows" in err


def test_total_variant_first_row_with_ab_arms_is_rejected(tmp_path):
    csv_text = "variant,visitors,conversions\nTotal,48150,2022\nA,24000,960\nB,24150,1062\n"
    code, err = run(tmp_path, csv_text, "--method", "fixed", name="total_first.csv")
    assert code == 1
    assert "Variant 'Total' equals the sum of the other variants" in err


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
    result = CliRunner().invoke(cli, ["analyze", str(p), "--no-config"])
    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "'values' only applies to primary_metric 'quantile'" in result.output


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
    result = CliRunner().invoke(cli, ["analyze", str(p), "--no-config"])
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
    result = CliRunner().invoke(cli, ["analyze", str(p), "--no-config"])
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
    result = CliRunner().invoke(cli, ["analyze", str(p), "--no-config"])
    assert result.exit_code == 0, result.output

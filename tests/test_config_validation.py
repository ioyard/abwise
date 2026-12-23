"""Every command loads `[tool.abwise]` from ./pyproject.toml through one validator (#256)."""

import json
import re
from pathlib import Path

import pytest
from click.testing import Result
from conftest import conversion_variants, invoke_fails, run_cli

from abwise.cli_config import _CONFIG_KEY_TYPES

CSV = "variant,visitors,conversions\ncontrol,1000,40\nv1,1000,52\n"
JSON = {"variants": conversion_variants((1000, 40), (1000, 52), treatment_name="v1")}
COMMANDS = {
    "analyze-csv": ["analyze", "in.csv", "--method", "fixed"],
    "analyze-json": ["analyze", "in.json", "--method", "fixed"],
    "duration": [
        "duration",
        "--method",
        "fixed",
        "--baseline-rate",
        "0.04",
        "--relative-mde",
        "0.05",
        "--daily-traffic",
        "50000",
    ],
    "power": [
        "power",
        "--method",
        "fixed",
        "--baseline-rate",
        "0.04",
        "--relative-mde",
        "0.05",
        "--n-per-variant",
        "20000",
    ],
}

# The documented `[tool.abwise]` keys and the TOML types each accepts.
NUMBER = ("int", "float")
DOCUMENTED_KEYS = {
    "experiment_name": ("str",),
    "method": ("str",),
    "primary_metric": ("str",),
    "primary_direction": ("str",),
    "quantile": NUMBER,
    "alpha": NUMBER,
    "correction": ("str",),
    "secondary_correction": ("str",),
    "sequential_tau": NUMBER,
    "samples": ("int",),
    "random_seed": ("int",),
    "priors": ("table",),
    "rope": ("array", "table"),
    "relative_rope": ("array",),
    "non_inferiority_margin": NUMBER,
    "expected_split": ("array", "table"),
    "guardrails": ("array",),
    "secondary_metrics": ("array",),
    "decision_policy": ("table",),
    "columns": ("str", "table"),
    "cuped_r_squared": NUMBER,
    "cuped_folds": ("int",),
    "cuped_missing": ("str",),
    "winsorize": NUMBER,
    "winsorize_covariates": ("bool",),
    "bootstrap_samples": ("int",),
    "covariate_column": ("str",),
    "stratum_column": ("str",),
}
TOML_VALUES = {
    "str": '"x"',
    "int": "3",
    "float": "0.5",
    "bool": "true",
    "array": "[1, 2]",
    "table": "{ a = 1 }",
    "datetime": "1979-05-27T07:32:00Z",
}


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "in.csv").write_text(CSV, encoding="utf-8")
    (tmp_path / "in.json").write_text(json.dumps(JSON), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run(project: Path, body: str, args: list[str]) -> tuple[Result, str]:
    path = project / "pyproject.toml"
    path.write_text(body, encoding="utf-8")
    result = run_cli(*args)
    if result.exception is not None and not isinstance(result.exception, SystemExit):
        raise AssertionError(f"traceback for {body!r}: {result.exception!r}")
    return result, str(path)


def assert_config_error(result: Result, path: str, key: str) -> None:
    invoke_fails(result, 1, path, key, "--no-config")


@pytest.mark.parametrize(
    ("command", "body", "key"),
    [
        (
            "analyze-csv",
            "[tool.abwise]\ncuped_r_squared = 0.4\n[tool.abwise.decision_policy\n",
            "pyproject",
        ),
        ("analyze-json", "tool = 5\n", "tool"),
        ("duration", '[tool]\nabwise = "x"\n', "tool.abwise"),
        ("power", "[tool.abwise]\nexperiment_name = [1, 2]\n", "experiment_name"),
    ],
)
def test_bad_config_exits_1_naming_file_key_and_no_config(
    project: Path, command: str, body: str, key: str
) -> None:
    result, path = run(project, body, COMMANDS[command])
    assert_config_error(result, path, key)
    bypassed = run_cli(*COMMANDS[command], "--no-config")
    assert bypassed.exit_code == 0, bypassed.output


@pytest.mark.parametrize(
    ("body", "flags"),
    [
        ('[tool.abwise]\ncuped_missing = "error"\n', []),
        ("", ["--cuped-missing", "error"]),
    ],
)
def test_json_input_ignores_row_level_options_at_their_defaults(
    project: Path, body: str, flags: list[str]
) -> None:
    plain = run_cli(*COMMANDS["analyze-json"], "--no-config")
    assert plain.exit_code == 0, plain.output
    result, _ = run(project, body, [*COMMANDS["analyze-json"], *flags])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["comparisons"] == json.loads(plain.stdout)["comparisons"]


def test_fuzz_value_types_for_every_documented_key(project: Path) -> None:
    # One representative key per distinct type signature in _CONFIG_KEY_TYPES on analyze-csv,
    # plus one key on duration.
    representative_keys = (
        "experiment_name",
        "samples",
        "alpha",
        "winsorize_covariates",
        "guardrails",
        "priors",
        "rope",
        "columns",
    )
    checks = [("analyze-csv", key) for key in representative_keys] + [("duration", "alpha")]
    failures: list[str] = []
    for command, key in checks:
        for kind, literal in TOML_VALUES.items():
            result, path = run(project, f"[tool.abwise]\n{key} = {literal}\n", COMMANDS[command])
            if kind in DOCUMENTED_KEYS[key]:
                if result.exit_code not in (0, 1, 2) or "has unknown key" in result.output:
                    failures.append(
                        f"{command} {key}={literal}: {result.exit_code} {result.output}"
                    )
            elif (
                result.exit_code != 1
                or path not in result.output
                or key not in result.output
                or "--no-config" not in result.output
            ):
                failures.append(
                    f"{command} {key}={literal}: expected config error, got {result.output}"
                )
    assert failures == [], "\n".join(failures)


def test_non_utf8_config_is_a_clean_error(project: Path) -> None:
    path = project / "pyproject.toml"
    path.write_bytes(b"# caf\xe9\n[tool.abwise]\n")
    result = run_cli(*COMMANDS["analyze-csv"])
    assert_config_error(result, str(path), "could not read it")


def test_no_config_lets_output_replace_the_unread_pyproject(project: Path) -> None:
    args = [*COMMANDS["duration"], "--no-config", "--output", "pyproject.toml"]
    result, path = run(project, "[tool.abwise]\n", args)
    assert result.exit_code == 0, result.output
    assert json.loads(Path(path).read_text(encoding="utf-8"))["schema_version"]


def test_unknown_key_suggests_the_close_match(project):
    body = '[tool.abwise]\nmethd = "fixed"\nbogus_zzz = 1\n'
    result, path = run(project, body, COMMANDS["analyze-csv"])
    assert_config_error(result, path, "'methd' (did you mean 'method'?)")
    assert "'bogus_zzz'" in result.output
    assert "'bogus_zzz' (did you mean" not in result.output


def test_docs_list_exactly_the_accepted_keys():
    assert DOCUMENTED_KEYS == _CONFIG_KEY_TYPES
    docs = (Path(__file__).parents[1] / "docs" / "inputs.md").read_text(encoding="utf-8")
    paragraph = docs.split("The keys and the value types they take are ")[1].split(". Each value")[
        0
    ]
    assert set(re.findall(r"`(\w+)`", paragraph)) == set(_CONFIG_KEY_TYPES)

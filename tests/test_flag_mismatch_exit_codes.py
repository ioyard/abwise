"""Exit codes for method and metric mismatches, and settings that would do nothing (#438).

A flag that does not apply to the method is an invocation error (exit 2); a setting from
the input file or ``[tool.abwise]`` that does not apply is an input error (exit 1). Either
way the run fails naming what to change, rather than ignoring the request.
"""

import json
from pathlib import Path

import pytest
from click.testing import Result
from conftest import EXAMPLES, conversion_variants, invoke_fails, run_cli

VARIANTS = conversion_variants(treatment_name="v1")
BAYESIAN_KEYS = {
    "bayes_prob_beats_control": 0.95,
    "max_expected_loss": 0.001,
    "max_relative_expected_loss": 0.01,
}


def analyze(*args: str, cwd: Path | None = None, stdin: str | None = None) -> Result:
    if cwd is None:
        return run_cli("analyze", *args, "--no-config", stdin=stdin)
    return run_cli("analyze", *args, stdin=stdin, cwd=cwd)


def fails(result: Result, code: int, *needles: str) -> None:
    invoke_fails(result, code, *needles, stderr_only=True)


def group_sequential(tmp_path: Path, *extra: str) -> Result:
    state = str(tmp_path / "gs.json")
    return analyze(
        str(EXAMPLES / "checkout_test.csv"),
        *("--method", "group-sequential", "--state", state, "--max-n-total", "50000"),
        *extra,
    )


# --- CLI flags that do not apply to the method: exit 2 ----------------------------------------


@pytest.mark.parametrize(
    ("flag", "needle"),
    [
        (("--recommend",), "--recommend"),
        (("--relative-rope", "0.05"), "--relative-rope"),
    ],
)
def test_group_sequential_rejects_flags_it_does_not_support(
    tmp_path: Path, flag: tuple[str, ...], needle: str
) -> None:
    fails(group_sequential(tmp_path, *flag), 2, needle, "group-sequential")
    assert not (tmp_path / "gs.json").exists()


def test_group_sequential_runs_without_those_flags(tmp_path: Path) -> None:
    for extra in ((), ("--no-recommend",), ("--rope", "0.005")):
        (tmp_path / "gs.json").unlink(missing_ok=True)
        result = group_sequential(tmp_path, *extra)
        assert result.exit_code == 0, result.output


def test_quantile_flag_needs_method_fixed(tmp_path: Path) -> None:
    state = ("--state", str(tmp_path / "s.json"))
    result = analyze(
        str(EXAMPLES / "latency_rows.csv"),
        *("--method", "group-sequential", "--primary-metric", "quantile", "--quantile", "0.95"),
        *("--columns", "variant=variant,outcome=latency_ms", *state),
    )
    fails(result, 2, "--primary-metric quantile", "--method fixed")
    assert not (tmp_path / "s.json").exists()


def test_quantile_flag_conflict_wins_over_an_aggregated_table() -> None:
    # The flag conflict is in the invocation, so it exits 2 whatever shape the input has.
    result = analyze(
        str(EXAMPLES / "checkout_test.csv"),
        *("--method", "sequential", "--primary-metric", "quantile"),
    )
    fails(result, 2, "--primary-metric quantile", "--method fixed")


def test_method_flag_conflicts_win_over_unreadable_input(tmp_path: Path) -> None:
    broken = tmp_path / "broken.csv"
    broken.write_text("not,a\nvalid\n", encoding="utf-8")
    result = analyze(str(broken), "--method", "fixed", "--sequential-tau", "0.5")
    fails(result, 2, "--sequential-tau", "--method fixed")


@pytest.mark.parametrize(
    ("extra", "needle"),
    [
        (("--method", "sequential"), "--method sequential"),
        (("--method", "fixed", "--stratum-column", "plat"), "--stratum-column"),
    ],
)
def test_non_inferiority_flag_conflicts_win_over_unreadable_input(
    tmp_path: Path, extra: tuple[str, ...], needle: str
) -> None:
    broken = tmp_path / "broken.csv"
    broken.write_text("not,a\nvalid\n", encoding="utf-8")
    result = analyze(str(broken), *extra, "--non-inferiority-margin", "0.02")
    fails(result, 2, "--non-inferiority-margin", needle)


STRAT_CSV = "variant,plat,visitors,conversions\n" + "".join(
    f"{v},{s},1000,{c}\n" for s in ("ios", "web") for v, c in (("control", 40), ("v1", 60))
)
STRATUM_FLAGS = {
    "--stratum-column": ("--stratum-column", "plat"),
    "--columns": (
        "--columns",
        "variant=variant,visitors=visitors,conversions=conversions,stratum=plat",
    ),
}


@pytest.mark.parametrize(
    ("stratum_flag", "method"),
    [("--stratum-column", "fixed"), ("--columns", "sequential")],
)
def test_relative_rope_flag_with_stratum_flag_needs_bayesian(
    tmp_path: Path, method: str, stratum_flag: str
) -> None:
    (tmp_path / "strat.csv").write_text(STRAT_CSV, encoding="utf-8")
    result = analyze(
        str(tmp_path / "strat.csv"),
        *("--method", method, "--relative-rope", "0.02", *STRATUM_FLAGS[stratum_flag]),
    )
    fails(result, 2, "--relative-rope", stratum_flag, "--method bayesian", "--rope")


def test_relative_rope_flag_with_stratum_flag_runs_under_bayesian(tmp_path: Path) -> None:
    (tmp_path / "strat.csv").write_text(STRAT_CSV, encoding="utf-8")
    result = analyze(
        str(tmp_path / "strat.csv"),
        *("--method", "bayesian", "--relative-rope", "0.02", *STRATUM_FLAGS["--stratum-column"]),
    )
    assert result.exit_code == 0, result.output


STRATA_JSON = json.dumps(
    {"strata": [{"name": s, "variants": VARIANTS} for s in ("ios", "web")]},
)


@pytest.mark.parametrize(
    ("flags", "flag"),
    [
        (("--method", "fixed", "--non-inferiority-margin", "0.02"), "--non-inferiority-margin"),
        (("--method", "sequential", "--relative-rope", "0.02"), "--relative-rope"),
    ],
)
def test_flag_conflicting_with_json_strata_names_the_strata(
    tmp_path: Path, flags: tuple[str, ...], flag: str
) -> None:
    (tmp_path / "strata.json").write_text(STRATA_JSON, encoding="utf-8")
    result = analyze(str(tmp_path / "strata.json"), *flags)
    fails(result, 2, flag, "JSON 'strata'")
    assert "--stratum-column" not in result.stderr


def test_relative_rope_flag_with_json_strata_and_json_method_exits_2() -> None:
    payload = json.loads(STRATA_JSON) | {"method": "fixed"}
    result = analyze("-", "--relative-rope", "0.02", stdin=json.dumps(payload))
    fails(result, 2, "--relative-rope", "JSON 'strata'", "--method bayesian")


def test_json_relative_rope_with_json_strata_stays_an_input_error() -> None:
    payload = json.loads(STRATA_JSON) | {"method": "sequential", "relative_rope": [-0.02, 0.02]}
    result = analyze("-", stdin=json.dumps(payload))
    fails(result, 1, "relative_rope")


# --- Input settings that do not apply to the method: exit 1 -----------------------------------


def stdin_payload(**fields: object) -> str:
    return json.dumps({"experiment_name": "t", "variants": VARIANTS, **fields})


@pytest.mark.parametrize(
    ("key", "method"),
    [("bayes_prob_beats_control", "sequential"), ("max_expected_loss", "fixed")],
)
def test_json_bayesian_threshold_under_another_method_fails(key: str, method: str) -> None:
    policy = {"enabled": True, key: BAYESIAN_KEYS[key]}
    result = analyze("-", stdin=stdin_payload(method=method, decision_policy=policy))
    fails(result, 1, f"decision_policy.{key}", "bayesian", method)


def test_json_bayesian_threshold_is_rejected_even_when_disabled() -> None:
    policy = {"enabled": False, "max_expected_loss": 0.001}
    result = analyze("-", stdin=stdin_payload(method="sequential", decision_policy=policy))
    fails(result, 1, "decision_policy.max_expected_loss")


def test_json_null_thresholds_still_mean_unset() -> None:
    policy = {"enabled": True, **dict.fromkeys(BAYESIAN_KEYS)}
    result = analyze("-", stdin=stdin_payload(method="sequential", decision_policy=policy))
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["recommendation"] is not None


def test_method_flag_overriding_a_bayesian_files_method_drops_its_thresholds() -> None:
    # Like samples and priors: the file's settings were written for its own method.
    policy = {"enabled": True, "bayes_prob_beats_control": 0.9}
    payload = stdin_payload(method="bayesian", decision_policy=policy)
    result = analyze("-", "--method", "sequential", stdin=payload)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["analysis_settings"]["decision_policy"]["thresholds"] is None


# --- [tool.abwise] -----------------------------------------------------------------------------


def project(tmp_path: Path, toml: str) -> Path:
    (tmp_path / "pyproject.toml").write_text(toml, encoding="utf-8")
    (tmp_path / "in.csv").write_text(
        "variant,visitors,conversions\ncontrol,1000,40\nv1,1000,60\n", encoding="utf-8"
    )
    return tmp_path


@pytest.mark.parametrize(
    ("key", "method"),
    [("bayes_prob_beats_control", "sequential"), ("max_expected_loss", "fixed")],
)
def test_config_bayesian_threshold_next_to_another_method_is_dropped_not_rejected(
    tmp_path: Path, key: str, method: str
) -> None:
    # Like samples and priors, config thresholds are method-scoped: the config's own
    # non-Bayesian runs drop them, and an explicit --method bayesian still applies them.
    cwd = project(
        tmp_path,
        f'[tool.abwise]\nmethod = "{method}"\n\n'
        f"[tool.abwise.decision_policy]\nenabled = true\n{key} = {BAYESIAN_KEYS[key]}\n",
    )
    own = analyze("in.csv", cwd=cwd)
    assert own.exit_code == 0, own.output
    assert json.loads(own.stdout)["analysis_settings"]["decision_policy"]["thresholds"] is None
    bayes = analyze("in.csv", "--method", "bayesian", cwd=cwd)
    assert bayes.exit_code == 0, bayes.output
    thresholds = json.loads(bayes.stdout)["analysis_settings"]["decision_policy"]["thresholds"]
    assert thresholds[key] == BAYESIAN_KEYS[key]


def config_recommends(tmp_path: Path, policy: str = "enabled = true\n") -> Path:
    return project(tmp_path, f"[tool.abwise.decision_policy]\n{policy}")


def test_config_recommendation_with_group_sequential_names_the_config(tmp_path: Path) -> None:
    cwd = config_recommends(tmp_path, "enabled = true\n")
    state = str(tmp_path / "gs.json")
    result = analyze(
        "in.csv",
        *("--method", "group-sequential", "--state", state, "--max-n-total", "50000"),
        cwd=cwd,
    )
    fails(
        result,
        1,
        str(cwd / "pyproject.toml"),
        "[tool.abwise.decision_policy]",
        "group-sequential",
        "--no-recommend",
        "--no-config",
    )
    assert "analyze them" not in result.stderr
    assert not (tmp_path / "gs.json").exists()


def test_config_recommendation_with_group_sequential_opt_outs_run(tmp_path: Path) -> None:
    cwd = config_recommends(tmp_path)
    state = str(tmp_path / "gs.json")
    result = analyze(
        "in.csv",
        *("--method", "group-sequential", "--state", state, "--max-n-total", "50000"),
        "--no-recommend",
        cwd=cwd,
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["recommendation"] is None


def test_json_recommendation_with_group_sequential_names_the_field(tmp_path: Path) -> None:
    payload = stdin_payload(method="group-sequential", decision_policy={"enabled": True})
    state = str(tmp_path / "gs.json")
    result = analyze("-", "--state", state, "--max-n-total", "50000", stdin=payload)
    fails(result, 1, "decision_policy.enabled", "group-sequential")
    assert "analyze them" not in result.stderr
    assert "pyproject.toml" not in result.stderr


# --- Flags with strata from [tool.abwise] -------------------------------------------------------


def test_config_stratum_column_with_relative_rope_flag_stays_an_input_error(
    tmp_path: Path,
) -> None:
    cwd = project(tmp_path, '[tool.abwise]\nstratum_column = "plat"\n')
    (cwd / "in.csv").write_text(STRAT_CSV, encoding="utf-8")
    result = analyze("in.csv", "--method", "fixed", "--relative-rope", "0.02", cwd=cwd)
    fails(result, 1, "relative_rope", "stratified")


def test_config_stratum_column_with_non_inferiority_flag_exits_2(tmp_path: Path) -> None:
    cwd = project(tmp_path, '[tool.abwise]\nstratum_column = "plat"\n')
    (cwd / "in.csv").write_text(STRAT_CSV, encoding="utf-8")
    result = analyze("in.csv", "--method", "fixed", "--non-inferiority-margin", "0.02", cwd=cwd)
    fails(result, 2, "--non-inferiority-margin", "strata from [tool.abwise]")
    assert "--stratum-column" not in result.stderr

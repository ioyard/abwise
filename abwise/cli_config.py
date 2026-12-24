"""CLI inputs: help sections, option parsers, ``[tool.abwise]`` config, and payload loading."""

from __future__ import annotations

import json
import math
import re
import sys
import tomllib
from collections.abc import Callable, Sequence
from difflib import get_close_matches
from pathlib import Path
from typing import Any, NoReturn

import click

from .jsonio import WorkbookInputError, decode_utf8, loads_json
from .models import BAYESIAN_POLICY_KEYS, NamedControl, names_metric_column

Rows = Sequence[dict[str, Any]]
TableSource = tuple[Rows, Callable[..., dict[str, Any]]]

IO = "Input/Output"
METHOD = "Method"
ASSUMPTIONS = "Planning assumptions"
FIXED_SEQ = "Fixed and sequential"
BAYES = "Bayesian"
SEQ = "Sequential"
GROUP_SEQ = "Group-sequential"
VR = "Variance reduction"
ROBUST = "Robustness"
RECS = "Recommendations"
HELP_SECTIONS: tuple[str, ...] = (
    IO,
    METHOD,
    ASSUMPTIONS,
    FIXED_SEQ,
    SEQ,
    GROUP_SEQ,
    BAYES,
    VR,
    ROBUST,
    RECS,
)


class SectionedOption(click.Option):
    """A Click option that names the ``--help`` section it is listed under."""

    def __init__(self, *args: Any, help_section: str, **kwargs: Any) -> None:
        if help_section not in HELP_SECTIONS:
            raise ValueError(f"Unknown help section {help_section!r}; add it to HELP_SECTIONS.")
        super().__init__(*args, **kwargs)
        self.help_section = help_section


def _option(section: str, *param_decls: str, **attrs: Any):
    return click.option(*param_decls, cls=SectionedOption, help_section=section, **attrs)


_METRIC_FLAG_HINTS = {
    ("analyze", "--metric"): "--primary-metric",
    ("duration", "--primary-metric"): "--metric",
    ("power", "--primary-metric"): "--metric",
}


def _metric_flag_hint(command: str, flag: str) -> str | None:
    canonical = _METRIC_FLAG_HINTS.get((command, flag))
    if canonical is None:
        return None
    owners = " and ".join(f"'{name}'" for (name, _), k in _METRIC_FLAG_HINTS.items() if k == flag)
    return (
        f"No such option: {flag}. 'abwise {command}' sets its metric with {canonical}; "
        f"{flag} is the flag for {owners}."
    )


class HintedCommand(click.Command):
    """A command that points at the right metric flag when given another command's."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        try:
            return super().parse_args(ctx, args)
        except click.NoSuchOption as exc:
            message = _metric_flag_hint(self.name or "", exc.option_name)
            if message is None:
                raise
            raise click.NoSuchOption(exc.option_name, message=message, ctx=ctx) from None


class SectionedCommand(HintedCommand):
    """A command whose ``--help`` lists options under ``HELP_SECTIONS`` headings."""

    def format_options(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        rows: dict[str, list[tuple[str, str]]] = {}
        for param in self.get_params(ctx):
            record = param.get_help_record(ctx)
            if record is not None:
                section = getattr(param, "help_section", "Options")
                rows.setdefault(section, []).append(record)
        for title in (*HELP_SECTIONS, "Options"):
            if title in rows:
                with formatter.section(title):
                    formatter.write_dl(rows[title])


_ATOMIC_MERGE_KEYS = {"expected_split", "priors", "rope", "relative_rope"}

_EXCLUSIVE_PAIRS = {
    "max_expected_loss": "max_relative_expected_loss",
    "max_relative_expected_loss": "max_expected_loss",
    "rope": "relative_rope",
    "relative_rope": "rope",
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if (
            key not in _ATOMIC_MERGE_KEYS
            and isinstance(value, dict)
            and isinstance(merged.get(key), dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        elif value is not None:
            merged[key] = value
            other = _EXCLUSIVE_PAIRS.get(key)
            if other is not None and override.get(other) is None:
                merged.pop(other, None)
    return merged


def _parse_finite_cli_float(raw: str, label: str, *, positive: bool = False) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"Invalid {label} {raw!r}: must be numeric.") from None
    if not math.isfinite(value) or (positive and value <= 0.0):
        qual = "positive finite" if positive else "finite"
        raise ValueError(f"Invalid {label} {raw!r}: must be a {qual} number.")
    return value


def _parse_prior_beta_option(raw: str) -> dict[str, dict[str, float]]:
    text = raw.strip()
    if not text:
        raise ValueError("--prior-beta cannot be empty; expected 'ALPHA,BETA' (e.g. '2,18').")
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != 2 or any(not part for part in parts):
        raise ValueError(
            f"Malformed --prior-beta {raw!r}: expected 'ALPHA,BETA' with 2 positive numbers."
        )
    alpha_prior = _parse_finite_cli_float(parts[0], "alpha_prior in --prior-beta", positive=True)
    beta_prior = _parse_finite_cli_float(parts[1], "beta_prior in --prior-beta", positive=True)
    return {"beta": {"alpha_prior": alpha_prior, "beta_prior": beta_prior}}


def _parse_prior_nig_option(raw: str) -> dict[str, dict[str, float]]:
    text = raw.strip()
    if not text:
        raise ValueError(
            "--prior-nig cannot be empty; expected 'MU0,KAPPA0,ALPHA0,BETA0' (e.g. '10,1,2,50')."
        )
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != 4 or any(not part for part in parts):
        raise ValueError(
            f"Malformed --prior-nig {raw!r}: expected 'MU0,KAPPA0,ALPHA0,BETA0' with 4 numbers."
        )
    mu0 = _parse_finite_cli_float(parts[0], "mu0 in --prior-nig")
    kappa0 = _parse_finite_cli_float(parts[1], "kappa0 in --prior-nig", positive=True)
    alpha0 = _parse_finite_cli_float(parts[2], "alpha0 in --prior-nig", positive=True)
    beta0 = _parse_finite_cli_float(parts[3], "beta0 in --prior-nig", positive=True)
    return {"nig": {"mu0": mu0, "kappa0": kappa0, "alpha0": alpha0, "beta0": beta0}}


def _parse_rope_option(raw: str, *, flag: str = "--rope") -> list[float]:
    text = raw.strip()
    example = "0.02" if flag == "--relative-rope" else "0.005"
    if not text:
        raise ValueError(
            f"{flag} cannot be empty; expected 'HALF' (e.g. '{example}') or "
            f"'LOW,HIGH' (e.g. '-{example},{example}')."
        )
    parts = [part.strip() for part in text.split(",")]
    if any(not part for part in parts):
        raise ValueError(
            f"Malformed {flag} {raw!r}: expected 'HALF' or 'LOW,HIGH' with finite numbers."
        )
    if len(parts) == 1:
        half = _parse_finite_cli_float(parts[0], f"{flag} half-width", positive=True)
        return [-half, half]
    if len(parts) == 2:
        low = _parse_finite_cli_float(parts[0], f"low bound in {flag}")
        high = _parse_finite_cli_float(parts[1], f"high bound in {flag}")
        return [low, high]
    raise ValueError(f"Malformed {flag} {raw!r}: expected 'HALF' or 'LOW,HIGH'.")


def _parse_planned_split_option(raw: str) -> dict[str, float]:
    split = _parse_expected_split_option(raw, "--planned-split")
    if isinstance(split, list):
        raise ValueError(
            f"--planned-split {raw!r} must name each arm, as in 'control=0.5,treatment=0.5'."
        )
    return split


def _parse_expected_split_option(
    raw: str, flag: str = "--expected-split"
) -> list[float] | dict[str, float]:
    text = raw.strip()
    if not text:
        raise ValueError(f"{flag} cannot be empty.")

    parts = [part.strip() for part in text.split(",")]
    if any(not part for part in parts):
        raise ValueError(f"Malformed {flag} {raw!r}: empty entry between commas.")

    has_eq = ["=" in part for part in parts]
    if any(has_eq) and not all(has_eq):
        raise ValueError(
            f"Malformed {flag} {raw!r}: cannot mix positional weights and name=weight pairs."
        )

    if all(has_eq):
        mapping: dict[str, float] = {}
        for part in parts:
            pieces = part.split("=")
            if len(pieces) != 2:
                raise ValueError(f"Malformed {flag} entry {part!r}: expected 'name=weight'.")
            name, weight_str = pieces[0].strip(), pieces[1].strip()
            if not name or not weight_str:
                raise ValueError(f"Malformed {flag} entry {part!r}: expected 'name=weight'.")
            if name in mapping:
                raise ValueError(f"Duplicate variant name {name!r} in {flag}.")
            try:
                weight = float(weight_str)
            except ValueError:
                raise ValueError(
                    f"Invalid weight {weight_str!r} for variant {name!r} in {flag}: "
                    "must be numeric."
                ) from None
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError(
                    f"Invalid weight {weight_str!r} for variant {name!r} in {flag}: "
                    "must be a finite positive number."
                )
            mapping[name] = weight
        return mapping

    weights: list[float] = []
    for part in parts:
        try:
            weight = float(part)
        except ValueError:
            raise ValueError(f"Invalid weight {part!r} in {flag}: must be numeric.") from None
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(
                f"Invalid weight {part!r} in {flag}: must be a finite positive number."
            )
        weights.append(weight)
    return weights


METRIC_LIST_KEYS = ("guardrails", "secondary_metrics")
_NUMBER = ("int", "float")
_CONFIG_KEY_TYPES: dict[str, tuple[str, ...]] = {
    "experiment_name": ("str",),
    "method": ("str",),
    "primary_metric": ("str",),
    "primary_direction": ("str",),
    "control": ("str",),
    "quantile": _NUMBER,
    "alpha": _NUMBER,
    "correction": ("str",),
    "secondary_correction": ("str",),
    "sequential_tau": _NUMBER,
    "samples": ("int",),
    "random_seed": ("int",),
    "priors": ("table",),
    "rope": ("array", "table"),
    "relative_rope": ("array",),
    "non_inferiority_margin": _NUMBER,
    "expected_split": ("array", "table"),
    "guardrails": ("array",),
    "secondary_metrics": ("array",),
    "decision_policy": ("table",),
    "columns": ("str", "table"),
    "cuped_r_squared": _NUMBER,
    "cuped_folds": ("int",),
    "cuped_missing": ("str",),
    "winsorize": _NUMBER,
    "winsorize_covariates": ("bool",),
    "bootstrap_samples": ("int",),
    "covariate_column": ("str",),
    "stratum_column": ("str",),
}


_ANALYZE_FLAG_KEYS = (
    "primary_direction",
    "alpha",
    "quantile",
    "correction",
    "sequential_tau",
    "samples",
    "random_seed",
    "rope",
    "relative_rope",
    "non_inferiority_margin",
    "expected_split",
    "cuped_folds",
    "cuped_missing",
    "winsorize",
    "winsorize_covariates",
    "bootstrap_samples",
    "covariate_column",
    "stratum_column",
)


_CONFIG_ONLY_ANALYZE_KEYS = frozenset({"secondary_correction", *METRIC_LIST_KEYS})
_ANALYZE_CONFIG_KEYS = (*_ANALYZE_FLAG_KEYS, "secondary_correction", *METRIC_LIST_KEYS)


def config_error_message(
    message: str,
    *,
    config: dict[str, Any],
    flags: dict[str, Any],
    config_source: str | None,
    merged_input: dict[str, Any] | None = None,
    keys: Sequence[str] = _ANALYZE_CONFIG_KEYS,
) -> str | None:
    blamed = []
    for key in keys:
        if key not in config or flags.get(key) is not None:
            continue
        if merged_input is not None and merged_input.get(key) != config[key]:
            continue
        if key in _CONFIG_ONLY_ANALYZE_KEYS:
            named = message
        else:
            flag = re.escape("--" + key.replace("_", "-"))
            named = re.sub(rf"(?<![\w-]){flag}(?![\w-])", key, message)
        if re.search(rf"(?<![\w-]){key}(?![\w-])", named):
            message = named
            blamed.append(key)
    if not blamed:
        return None
    keys_named = " and ".join(blamed)
    flag_keys = [key for key in blamed if key not in _CONFIG_ONLY_ANALYZE_KEYS]
    verb, pronoun = ("is", "it") if len(blamed) == 1 else ("are", "them")
    if flag_keys:
        flags_hint = " or ".join("--" + key.replace("_", "-") for key in flag_keys)
        return (
            f"{message} This {keys_named} {verb} set in [tool.abwise] in {config_source}: fix "
            f"{pronoun} there, override {pronoun} with {flags_hint}, or pass --no-config."
        )
    return (
        f"{message} This {keys_named} {verb} set in [tool.abwise] in {config_source}: fix "
        f"{pronoun} there, or pass --no-config."
    )


def _toml_type(value: Any) -> str:
    if isinstance(value, bool):
        return "bool"
    for py_type, name in ((int, "int"), (float, "float"), (str, "str"), (list, "array")):
        if isinstance(value, py_type):
            return name
    return "table" if isinstance(value, dict) else "datetime"


def _load_project_config(use_config: bool = True) -> tuple[dict[str, Any], str | None]:
    if not use_config:
        return {}, None
    pyproject_path = Path.cwd() / "pyproject.toml"
    if not pyproject_path.is_file():
        return {}, None

    def fail(problem: str) -> click.ClickException:
        return click.ClickException(f"{pyproject_path}: {problem}. Fix it or pass --no-config.")

    try:
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise fail(f"could not parse it: {exc}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise fail(f"could not read it: {exc}") from exc
    tool = data.get("tool", {})
    if not isinstance(tool, dict):
        raise fail(f"'tool' must be a table, got {_toml_type(tool)}")
    if "abwise" not in tool:
        return {}, None
    config = tool["abwise"]
    if not isinstance(config, dict):
        raise fail(f"'tool.abwise' must be a table, got {_toml_type(config)}")
    if "decision_thresholds" in config:
        raise fail(
            "[tool.abwise.decision_thresholds] was removed: use [tool.abwise.decision_policy], "
            "which takes the same threshold fields and turns recommendations on"
        )
    unknown = sorted(set(config) - set(_CONFIG_KEY_TYPES))
    if unknown:
        named = []
        for key in unknown:
            close = get_close_matches(key, _CONFIG_KEY_TYPES, n=1)
            named.append(f"{key!r} (did you mean {close[0]!r}?)" if close else repr(key))
        raise fail(
            f"[tool.abwise] has unknown key(s) {', '.join(named)} "
            f"(expected any of: {', '.join(_CONFIG_KEY_TYPES)})"
        )
    for key, value in config.items():
        allowed = _CONFIG_KEY_TYPES[key]
        if _toml_type(value) not in allowed:
            raise fail(
                f"[tool.abwise] {key} must be {' or '.join(allowed)}, "
                f"got {_toml_type(value)} {value!r}"
            )
        if isinstance(value, int) and abs(value) > sys.float_info.max:
            raise fail(f"[tool.abwise] {key} is too large a number")
    block = config.get("decision_policy")
    if block is not None and all(
        block.get(k) is not None for k in ("max_expected_loss", "max_relative_expected_loss")
    ):
        raise fail(
            "[tool.abwise.decision_policy] sets both max_expected_loss and "
            "max_relative_expected_loss; specify one, not both"
        )
    return config, str(pyproject_path.resolve())


def _read_stdin() -> str:
    raw = decode_utf8(click.get_binary_stream("stdin").read(), piped=True).lstrip("\ufeff")
    if not raw.strip():
        raise ValueError("Stdin input is empty.")
    return raw


def _read_text_file(path: str) -> str:
    return decode_utf8(Path(path).read_bytes())


def _first_line_if_not_json_at_all(raw: str) -> str | None:
    head = raw.lstrip()
    if head.startswith(("{", "[")):
        return None
    return head.partition("\n")[0]


def _read_reason(exc: Exception) -> object:
    return exc.strerror if isinstance(exc, OSError) and exc.strerror else exc


def loads_json_input(raw: str) -> Any:
    """``loads_json`` for an input table, naming CSV that was read as JSON as such."""
    try:
        return loads_json(raw)
    except json.JSONDecodeError as exc:
        first_line = _first_line_if_not_json_at_all(raw)
        if first_line is not None and "," in first_line:
            raise ValueError(
                f"Input is not JSON: it starts with {first_line[:60]!r}, which looks like CSV. "
                "Pass --input-format csv, or give the file a .csv extension."
            ) from exc
        raise


def _srm_reads_json(got: str) -> str:
    return (
        f'srm reads JSON ({{"visitors": [...], "expected_split": ...}}); got {got}. Pass '
        "--visitors name=count,... (e.g. control=30000,treatment=30000), or run 'abwise analyze "
        "FILE --method <method> --validate-only', which runs the same SRM check on CSV/XLSX."
    )


def load_srm_json(input_path: str) -> Any:
    try:
        raw = _read_stdin() if input_path == "-" else _read_text_file(input_path)
    except WorkbookInputError as exc:
        raise ValueError(_srm_reads_json("an Excel workbook")) from exc
    try:
        return loads_json(raw)
    except json.JSONDecodeError as exc:
        first_line = _first_line_if_not_json_at_all(raw)
        if first_line is None:
            raise
        got = "CSV" if "," in first_line else "text that is not JSON"
        raise ValueError(_srm_reads_json(got)) from exc


def _validate_sheet_option(
    input_path: str | None, input_format: str | None, sheet: str | None
) -> None:
    if sheet is None:
        return
    if input_path is None:
        raise click.UsageError("--sheet requires --input with an .xlsx/.xlsm file.")
    if input_path == "-":
        raise click.UsageError("--sheet cannot be used when reading from stdin.")
    if input_format is not None or Path(input_path).suffix.lower() not in {".xlsx", ".xlsm"}:
        raise click.UsageError("--sheet is only supported for .xlsx/.xlsm input.")


def load_metrics_file(path: str) -> dict[str, list[Any]]:
    """The ``guardrails`` and ``secondary_metrics`` lists of an ``--metrics`` file."""
    try:
        data = loads_json(_read_text_file(path))
    except (OSError, ValueError) as exc:
        raise click.ClickException(f"Could not read {path}: {_read_reason(exc)}") from exc
    if (
        not isinstance(data, dict)
        or not data
        or not set(data) <= set(METRIC_LIST_KEYS)
        or not all(isinstance(entries, list) for entries in data.values())
    ):
        raise click.ClickException(
            f"{path}: --metrics takes a JSON object with a 'guardrails' list, a "
            "'secondary_metrics' list or both, and nothing else."
        )
    return data


def _merge_json_payload(
    input_payload: Any, config_payload: dict[str, Any], defaults: dict[str, Any]
) -> dict[str, Any]:
    if not isinstance(input_payload, dict):
        raise ValueError("JSON input must be an object with a 'variants' or 'strata' list.")
    from .connectors import UsageOptionError

    input_variants = input_payload.get("variants")
    input_strata = input_payload.get("strata")
    input_has_shares = (
        isinstance(input_variants, list)
        and any(
            isinstance(row, dict) and row.get("expected_share") is not None
            for row in input_variants
        )
    ) or (
        isinstance(input_strata, list)
        and any(
            isinstance(st, dict)
            and (
                st.get("expected_split") is not None
                or isinstance(st.get("variants"), list)
                and any(
                    isinstance(row, dict) and row.get("expected_share") is not None
                    for row in st["variants"]
                )
            )
            for st in input_strata
        )
    )
    effective_config = config_payload
    if (
        input_has_shares
        and input_payload.get("expected_split") is None
        and "expected_split" in config_payload
    ):
        effective_config = {k: v for k, v in config_payload.items() if k != "expected_split"}

    payload = _deep_merge(effective_config, _deep_merge(input_payload, defaults))
    if defaults.get("expected_split") is not None:
        if isinstance(input_strata, list) and any(
            isinstance(st, dict) and st.get("expected_split") is not None for st in input_strata
        ):
            raise UsageOptionError(
                "--expected-split cannot be combined with strata[].expected_split, which gives "
                "each stratum its own split. Pass only one of them."
            )
        if isinstance(payload.get("variants"), list):
            payload["variants"] = [
                {k: v for k, v in row.items() if k != "expected_share"}
                if isinstance(row, dict)
                else row
                for row in payload["variants"]
            ]
        if isinstance(payload.get("strata"), list):
            payload["strata"] = [
                {
                    **st,
                    "variants": [
                        {k: v for k, v in row.items() if k != "expected_share"}
                        if isinstance(row, dict)
                        else row
                        for row in st["variants"]
                    ],
                }
                if isinstance(st, dict) and isinstance(st.get("variants"), list)
                else st
                for st in payload["strata"]
            ]
    payload.setdefault("input_interpretation", {"source_type": "json"})
    return payload


_ROW_ONLY_KEYS_AT_DEFAULT_FOR_JSON = frozenset({"cuped_missing", "winsorize_covariates"})


def _reject_row_only_options_for_json(merged_defaults: dict[str, Any]) -> None:
    from .connectors import UsageOptionError

    if merged_defaults.get("winsorize") is not None:
        raise UsageOptionError(
            "--winsorize requires row-level ARPU CSV/XLSX input; aggregated JSON inputs have no rows to cap."
        )
    if merged_defaults.get("winsorize_covariates") is not None and (
        merged_defaults.get("winsorize_covariates") is not False
    ):
        raise UsageOptionError(
            "--winsorize-covariates requires row-level ARPU CSV/XLSX input with --covariate-column."
        )
    if merged_defaults.get("bootstrap_samples") is not None:
        raise UsageOptionError(
            "--bootstrap-samples requires row-level ARPU CSV/XLSX input; aggregated JSON inputs have no rows to resample."
        )
    if merged_defaults.get("columns") is not None:
        raise UsageOptionError(
            "--columns only applies to CSV/XLSX input; JSON input names its fields already."
        )
    if merged_defaults.get("covariate_column") is not None:
        raise UsageOptionError(
            "--covariate-column requires row-level CSV/XLSX input; for JSON inputs, supply "
            "covariate_sum, covariate_sum_squares, and outcome_covariate_sum (or covariate_sums, "
            "covariate_gram, and outcome_covariate_sums for multiple covariates) per variant."
        )
    if merged_defaults.get("cuped_folds") is not None:
        raise UsageOptionError(
            "--cuped-folds requires row-level CSV/XLSX input with --covariate-column; "
            "aggregated JSON inputs have no rows to cross-fit."
        )
    if merged_defaults.get("cuped_missing") not in (None, "error"):
        raise UsageOptionError(
            "--cuped-missing applies only to row-level CSV/XLSX input with --covariate-column."
        )
    if merged_defaults.get("stratum_column") is not None:
        raise UsageOptionError(
            "--stratum-column applies to CSV/XLSX input; for JSON inputs, supply top-level 'strata'."
        )


def _drop_unused_method_settings(
    settings: dict[str, Any], method: str, *, bootstrap: bool, cuped_cross_fit: bool = False
) -> dict[str, Any]:
    unused: set[str] = set()
    if method != "bayesian":
        unused.update({"samples", "priors"})
        if not bootstrap and not cuped_cross_fit:
            unused.add("random_seed")
    if method != "sequential":
        unused.add("sequential_tau")
        if method == "bayesian" or settings.get("correction") == "ebh":
            unused.add("correction")
        if method in ("bayesian", "group-sequential"):
            unused.add("secondary_correction")
        if method == "group-sequential" and settings.get("correction") in ("holm", "bh"):
            unused.add("correction")
    kept = {k: v for k, v in settings.items() if k not in unused}
    policy = kept.get("decision_policy")
    if method != "bayesian" and isinstance(policy, dict):
        kept["decision_policy"] = {k: v for k, v in policy.items() if k not in BAYESIAN_POLICY_KEYS}
    if method != "sequential":
        for key in ("guardrails", "secondary_metrics"):
            if isinstance(kept.get(key), list):
                kept[key] = [_drop_submetric_tau(entry) for entry in kept[key]]
    return kept


def _payload_has_cuped(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    variants = payload.get("variants")
    if not isinstance(variants, list):
        return False
    return any(
        isinstance(v, dict)
        and (
            v.get("covariate_sum") is not None
            or v.get("covariate_sum_squares") is not None
            or v.get("outcome_covariate_sum") is not None
            or v.get("covariate_sums") is not None
            or v.get("covariate_gram") is not None
            or v.get("outcome_covariate_sums") is not None
        )
        for v in variants
    )


_VALID_METRICS = frozenset({"conversion_rate", "arpu", "ratio"})


def _filter_config_priors(priors: Any, *, primary_metric: str, has_cuped: bool) -> Any:
    if not isinstance(priors, dict) or not priors or not set(priors).issubset({"beta", "nig"}):
        return priors
    if primary_metric == "arpu":
        key = "nig"
    elif primary_metric == "conversion_rate" and not has_cuped:
        key = "beta"
    else:
        return None
    return {key: priors[key]} if key in priors else None


def _filter_config_rope(
    rope: Any, *, effective_metric: str, config_primary_metric: str | None
) -> Any:
    if isinstance(rope, dict):
        if not rope:
            raise ValueError(
                "[tool.abwise.rope] cannot be empty; specify at least one metric "
                "('conversion_rate', 'arpu', or 'ratio')."
            )
        unknown = sorted(str(k) for k in set(rope) - _VALID_METRICS)
        if unknown:
            raise ValueError(
                f"[tool.abwise.rope] contains unknown metric key(s): {', '.join(unknown)}. "
                "Expected 'conversion_rate', 'arpu', or 'ratio'."
            )
        return rope.get(effective_metric)
    if isinstance(rope, (list, tuple)):
        target_metric = config_primary_metric or "conversion_rate"
        return rope if effective_metric == target_metric else None
    return rope


def _drop_submetric_tau(entry: Any) -> Any:
    if isinstance(entry, dict) and (
        entry.get("variants") is not None or names_metric_column(entry)
    ):
        return {k: v for k, v in entry.items() if k != "sequential_tau"}
    return entry


def _resolve_input(input_arg: str | None, input_opt: str | None) -> str | None:
    if input_arg is not None and input_opt is not None:
        raise click.UsageError("Specify input as a positional INPUT or --input, not both.")
    return input_arg if input_arg is not None else input_opt


MISSING_METHOD_ERROR = (
    "analyze needs a method: pass --method bayesian, sequential, group-sequential or fixed, "
    'or set "method" in the input JSON or method in [tool.abwise] (pyproject.toml). When '
    "unsure, use sequential, which stays valid at any look cadence."
)


def _require_method(*sources: Any) -> str:
    method = next((m for m in sources if m is not None), None)
    if method is None:
        raise click.UsageError(MISSING_METHOD_ERROR)
    return str(method)


def _require_input(input_arg: str | None, input_opt: str | None, example: str) -> str:
    """Stdin is read only for ``-``: an open pipe that never closes would hang the caller."""
    path = _resolve_input(input_arg, input_opt)
    if path is None:
        raise click.UsageError(
            "Missing input. Pass an INPUT path or --input FILE, "
            f"or '-' to read stdin (e.g. {example})."
        )
    return path


def _stdin_format(raw: str, input_format: str | None) -> str:
    return input_format or ("json" if raw.lstrip().startswith(("{", "[")) else "csv")


def _named_control(
    flag: str | None, config: dict[str, Any], config_source: str | None
) -> NamedControl | None:
    if flag is not None:
        return NamedControl(flag, "cli", f"--control {flag!r}")
    if config.get("control") is None:
        return None
    name = config["control"].strip()
    where = f"set in [tool.abwise] in {config_source}"
    label = f"control {name!r} ({where}; override it with --control or pass --no-config)"
    return NamedControl(name, "config", label)


def _name_json_control(payload: dict[str, Any], chosen: NamedControl) -> None:
    from .connectors import resolve_control
    from .table import variant_name

    strata = payload.get("strata")
    holders = [payload, *(strata if isinstance(strata, list) else [])]
    groups = [
        [row for row in holder["variants"] if isinstance(row, dict) and row.get("name")]
        for holder in holders
        if isinstance(holder, dict) and isinstance(holder.get("variants"), list)
    ]
    names = list(dict.fromkeys(variant_name(row["name"]) for rows in groups for row in rows))
    if not names:
        return
    for rows in groups:
        declared = {
            variant_name(row["name"]): row["is_control"]
            for row in rows
            if isinstance(row.get("is_control"), bool)
        }
        flags = resolve_control(names, declared, chosen)
        for row in rows:
            if row.get("is_control") is None:
                row["is_control"] = flags[variant_name(row["name"])]
    interpretation = payload.get("input_interpretation") or {"source_type": "json"}
    if isinstance(interpretation, dict):
        payload["input_interpretation"] = {**interpretation, "control_source": chosen.source}


def _load_analysis_payload(
    *,
    input_path: str,
    input_format: str | None,
    sheet: str | None,
    defaults: dict[str, Any],
    config_payload: dict[str, Any],
    config_source: str | None = None,
    control: str | None = None,
    winsorize_cap: Callable[[str, float], tuple[float | None, int | None]] | None = None,
    metrics_path: str | None = None,
) -> tuple[dict[str, Any], TableSource | None]:
    from .connectors import (
        ColumnMapping,
        RepeatedVariantRows,
        UsageOptionError,
        build_payload_from_rows,
        read_csv_text,
        read_headers,
        read_table,
        resolve_column_mapping,
        row_level_mapping_hint,
    )
    from .metric_columns import fill_metric_columns, parse_metric_columns, with_metric_columns
    from .table import HeadersNotFound, Table

    bootstrap = (
        defaults.get("bootstrap_samples") is not None
        or config_payload.get("bootstrap_samples") is not None
    )
    cuped_cross_fit = (
        defaults.get("cuped_folds") is not None or config_payload.get("cuped_folds") is not None
    )
    config_columns = config_payload.get("columns")
    chosen_control = _named_control(control, config_payload, config_source)
    config_payload = {
        k: v
        for k, v in config_payload.items()
        if k not in {"columns", "control", "cuped_r_squared"}
    }
    config_method = config_payload.get("method")
    config_primary_metric = (
        str(config_payload["primary_metric"])
        if config_payload.get("primary_metric") is not None
        else None
    )

    def reject_config_recommendation(method: str, input_policy: Any = None) -> None:
        """Name the config when only its decision_policy turns on what the method lacks."""
        if (
            method != "group-sequential"
            or defaults.get("decision_policy") is not None
            or input_policy is not None
        ):
            return
        policy = config_payload.get("decision_policy")
        if isinstance(policy, dict) and policy.get("enabled", True) is True:
            raise click.ClickException(
                f"{config_source or 'pyproject.toml'}: [tool.abwise.decision_policy] turns on "
                "recommendations, which method 'group-sequential' does not support yet. Pass "
                "--no-recommend to run without one, or --no-config to skip the project config."
            )

    def load_json(raw: str) -> dict[str, Any]:
        if metrics_path is not None:
            raise UsageOptionError(
                "--metrics only applies to row-level CSV/XLSX input; JSON input holds its own "
                "'guardrails' and 'secondary_metrics'."
            )
        _reject_row_only_options_for_json(_deep_merge(config_payload, defaults))
        input_payload = loads_json_input(raw)
        if not isinstance(input_payload, dict):
            raise ValueError("Input must be a JSON object.")
        if chosen_control is not None:
            _name_json_control(input_payload, chosen_control)
        input_method = input_payload.get("method")
        method = _require_method(defaults.get("method"), input_method, config_method)
        reject_config_recommendation(method, input_payload.get("decision_policy"))
        if defaults.get("method") is not None and input_method not in (None, method):
            input_payload = _drop_unused_method_settings(
                input_payload, method, bootstrap=bootstrap, cuped_cross_fit=cuped_cross_fit
            )
        scoped = _drop_unused_method_settings(
            config_payload, method, bootstrap=bootstrap, cuped_cross_fit=cuped_cross_fit
        )
        input_metric = input_payload.get("primary_metric")
        effective_metric = str(
            defaults.get("primary_metric")
            or input_metric
            or config_primary_metric
            or "conversion_rate"
        )
        if method == "bayesian" and "priors" in scoped:
            filtered_priors = _filter_config_priors(
                scoped["priors"],
                primary_metric=effective_metric,
                has_cuped=_payload_has_cuped(input_payload),
            )
            if filtered_priors is None:
                scoped = {k: v for k, v in scoped.items() if k != "priors"}
            else:
                scoped = {**scoped, "priors": filtered_priors}
        if "rope" in scoped:
            filtered_rope = _filter_config_rope(
                scoped["rope"],
                effective_metric=effective_metric,
                config_primary_metric=config_primary_metric,
            )
            if filtered_rope is None:
                scoped = {k: v for k, v in scoped.items() if k != "rope"}
            else:
                scoped = {**scoped, "rope": filtered_rope}
        return _merge_json_payload(
            input_payload,
            {k: v for k, v in scoped.items() if k not in _ROW_ONLY_KEYS_AT_DEFAULT_FOR_JSON},
            {k: v for k, v in defaults.items() if k not in _ROW_ONLY_KEYS_AT_DEFAULT_FOR_JSON},
        )

    suffix = "" if input_path == "-" else Path(input_path).suffix.lower()
    raw: str | None = None
    if input_path == "-":
        raw = _read_stdin()
        if _stdin_format(raw, input_format) == "json":
            return load_json(raw), None
    elif input_format == "json" or (input_format is None and suffix == ".json"):
        return load_json(_read_text_file(input_path)), None

    method = _require_method(defaults.get("method"), config_method)
    reject_config_recommendation(method)
    merged_defaults = _deep_merge(
        _drop_unused_method_settings(
            config_payload, method, bootstrap=bootstrap, cuped_cross_fit=cuped_cross_fit
        ),
        defaults,
    )
    merged_defaults["control"] = chosen_control
    if winsorize_cap is not None and merged_defaults.get("winsorize") is not None:
        merged_defaults["_winsorize_cap"] = winsorize_cap(method, merged_defaults["winsorize"])

    metric_columns = []
    primary_defaults = dict(merged_defaults)
    for key in METRIC_LIST_KEYS:
        try:
            metric_columns += parse_metric_columns(key, merged_defaults.get(key))
        except ValueError as exc:
            from_file = defaults.get(key) is not None
            source = metrics_path if from_file else f"{config_source}: [tool.abwise]"
            raise click.ClickException(f"{source}: {exc}") from exc
        if isinstance(merged_defaults.get(key), list):
            primary_defaults[key] = [
                entry for entry in merged_defaults[key] if not names_metric_column(entry)
            ]

    def _scope_tabular_config_settings(payload: dict[str, Any]) -> dict[str, Any]:
        effective_metric = str(payload.get("primary_metric") or "conversion_rate")
        if (
            method == "bayesian"
            and defaults.get("priors") is None
            and payload.get("priors") is not None
        ):
            filtered_priors = _filter_config_priors(
                payload["priors"],
                primary_metric=effective_metric,
                has_cuped=_payload_has_cuped(payload),
            )
            if filtered_priors is None:
                payload.pop("priors", None)
            else:
                payload["priors"] = filtered_priors
        if defaults.get("rope") is None and payload.get("rope") is not None:
            filtered_rope = _filter_config_rope(
                payload["rope"],
                effective_metric=effective_metric,
                config_primary_metric=config_primary_metric,
            )
            if filtered_rope is None:
                payload.pop("rope", None)
            else:
                payload["rope"] = filtered_rope
        return payload

    def column_mapping() -> ColumnMapping | None:
        """The table's column mapping: --columns, else the [tool.abwise] one, if any."""
        if defaults.get("columns") is None and config_columns is not None:
            config = {**merged_defaults, "columns": config_columns}
            return resolve_column_mapping(config, source="[tool.abwise] columns")
        return resolve_column_mapping(merged_defaults)

    def mapping_hint() -> str:
        text = raw
        try:
            if text is None and (input_format == "csv" or suffix == ".csv"):
                text = _read_text_file(input_path)
            headers = read_headers(input_path, text, sheet)
        except (OSError, ValueError):
            return ""
        columns = defaults.get("columns")
        columns = config_columns if columns is None else columns
        return row_level_mapping_hint(headers, {**merged_defaults, "columns": columns})

    def tabular(
        rows: Rows, mapping: ColumnMapping | None, default_name: str
    ) -> tuple[dict[str, Any], TableSource]:
        def build(table: Rows, *, tail_diagnostics: bool = True) -> dict[str, Any]:
            payload = _scope_tabular_config_settings(
                build_payload_from_rows(
                    table,
                    defaults=primary_defaults,
                    mapping=primary_mapping,
                    tail_diagnostics=tail_diagnostics,
                )
            )
            if payload.get("experiment_name") in {None, "", "table_input_experiment"}:
                payload["experiment_name"] = default_name
            return payload

        if primary_mapping is None or not metric_columns or not isinstance(rows, Table):
            return build(rows), (rows, build)
        primary_rows = rows.select(primary_mapping.roles)
        payload = build(primary_rows)
        fill_metric_columns(payload, rows, primary_mapping, metric_columns, merged_defaults)
        return payload, (primary_rows, build)

    def _validate_tabular_cuped_folds(mapping: ColumnMapping | None) -> None:
        folds = merged_defaults.get("cuped_folds")
        if folds is None:
            return
        if isinstance(folds, bool) or not isinstance(folds, int) or folds < 2:
            raise ValueError(f"--cuped-folds must be an integer >= 2, got {folds!r}.")
        has_cov_in_mapping = mapping is not None and any(
            role == "covariate" or role.startswith("covariate_") for role in mapping.roles
        )
        if merged_defaults.get("covariate_column") is None and not has_cov_in_mapping:
            raise UsageOptionError(
                "--cuped-folds requires --covariate-column (or covariate= in --columns)."
            )

    try:
        mapping = column_mapping()
    except UsageOptionError as exc:
        raise UsageOptionError(f"{exc}{mapping_hint()}") from exc
    if mapping is not None and "expected_share" in mapping.roles:
        if defaults.get("expected_split") is not None:
            raise UsageOptionError(
                "--expected-split cannot be combined with expected_share= in --columns, which "
                "gives each stratum its own split. Pass only one of them."
            )
        merged_defaults["expected_split"] = primary_defaults["expected_split"] = None
    _validate_tabular_cuped_folds(mapping)
    if metrics_path is not None and (mapping is None or mapping.shape != "row_level"):
        raise UsageOptionError(
            "--metrics needs a row-level table (one row per unit) mapped by header: pass "
            "--columns variant=...,outcome=... (or numerator= and denominator=)."
        )
    primary_mapping = mapping
    if metric_columns:
        mapping = with_metric_columns(mapping, metric_columns)
    check_variants = mapping is not None or merged_defaults.get("stratum_column") is None
    default_name = "stdin" if raw is not None else Path(input_path).stem
    try:
        if raw is not None:
            rows = read_csv_text(raw, mapping, variants=check_variants)
        elif input_format == "csv":
            rows = read_csv_text(_read_text_file(input_path), mapping, variants=check_variants)
        elif suffix in {".csv", ".xlsx", ".xlsm"}:
            rows = read_table(input_path, sheet=sheet, mapping=mapping, variants=check_variants)
        else:
            raise click.ClickException(
                "Unsupported analysis input. Use .json, .csv, .xlsx, or .xlsm."
            )
        return tabular(rows, mapping, default_name)
    except HeadersNotFound as exc:
        in_columns = primary_mapping is None or exc.header_by_role.keys() & primary_mapping.roles
        raise UsageOptionError(f"{exc}{mapping_hint() if in_columns else ''}") from exc
    except RepeatedVariantRows as exc:
        raise ValueError(f"{exc}{mapping_hint()}") from exc


def _load_duration_request(
    *,
    input_path: str,
    input_format: str | None,
    sheet: str | None,
) -> dict[str, Any]:
    from .connectors import (
        build_duration_request_from_dict,
        build_duration_request_from_rows,
        read_csv_text,
        read_table,
    )

    if input_path == "-":
        raw = _read_stdin()
        if _stdin_format(raw, input_format) == "json":
            return build_duration_request_from_dict(loads_json_input(raw))
        return build_duration_request_from_rows(read_csv_text(raw))

    suffix = Path(input_path).suffix.lower()
    if input_format == "json" or (input_format is None and suffix == ".json"):
        raw = _read_text_file(input_path)
        if not raw.strip():
            raise ValueError("Duration input file is empty.")
        return build_duration_request_from_dict(loads_json_input(raw))
    if input_format == "csv":
        return build_duration_request_from_rows(read_csv_text(_read_text_file(input_path)))
    return build_duration_request_from_rows(read_table(input_path, sheet=sheet))


def example_payload() -> dict:
    return {
        "experiment_name": "checkout_button_color",
        "method": "sequential",
        "primary_metric": "conversion_rate",
        "alpha": 0.05,
        "variants": [
            {
                "name": "control",
                "visitors": 100000,
                "conversions": 4000,
                "is_control": True,
            },
            {
                "name": "treatment_a",
                "visitors": 100000,
                "conversions": 4200,
                "is_control": False,
            },
        ],
        "guardrails": [
            {
                "name": "bounce_rate",
                "metric": "conversion_rate",
                "direction": "decrease",
                "max_relative_change": 0.03,
                "variants": [
                    {"name": "control", "visitors": 100000, "conversions": 36000},
                    {"name": "treatment_a", "visitors": 100000, "conversions": 36500},
                ],
            },
            {
                "name": "p95_latency_ms",
                "control": 420.0,
                "treatment": 430.0,
                "direction": "decrease",
                "max_relative_change": 0.05,
            },
        ],
        "secondary_metrics": [
            {
                "name": "revenue_per_visitor",
                "metric": "arpu",
                "variants": [
                    {
                        "name": "control",
                        "visitors": 100000,
                        "revenue_sum": 480000.0,
                        "revenue_sum_squares": 28800000.0,
                    },
                    {
                        "name": "treatment_a",
                        "visitors": 100000,
                        "revenue_sum": 505000.0,
                        "revenue_sum_squares": 30500000.0,
                    },
                ],
            }
        ],
    }


_DID_EXAMPLE_PANEL = "\n".join(
    ["unit,period,outcome,treated"]
    + [
        f"{unit},{period},{outcome},{int(treated and period >= 4)}"
        for unit, treated, outcomes in (
            ("leeds", True, (165.86, 155.97, 160.41, 168.70, 170.55, 169.58)),
            ("bristol", True, (129.14, 128.40, 131.43, 136.38, 138.45, 135.04)),
            ("york", True, (120.70, 117.38, 118.95, 131.13, 130.91, 132.07)),
            ("bath", True, (128.29, 123.83, 128.48, 131.11, 134.87, 134.13)),
            ("derby", True, (144.54, 140.00, 144.03, 151.94, 154.09, 154.80)),
            ("crewe", False, (92.36, 81.18, 87.34, 82.23, 93.25, 88.06)),
            ("dover", False, (111.42, 115.72, 118.17, 116.66, 113.38, 113.34)),
            ("exeter", False, (120.21, 113.99, 116.48, 117.43, 121.64, 117.00)),
            ("luton", False, (102.44, 98.29, 102.58, 101.75, 104.91, 101.08)),
            ("poole", False, (165.44, 157.90, 160.75, 159.59, 166.18, 162.44)),
        )
        for period, outcome in enumerate(outcomes, 1)
    ]
)

EXAMPLE_INPUTS: dict[str, str] = {
    "analyze": json.dumps(example_payload(), indent=2),
    "duration": json.dumps(
        {
            "method": "sequential",
            "metric": "conversion_rate",
            "baseline_rate": 0.04,
            "relative_mde": 0.05,
            "daily_traffic": 50000,
            "n_variants": 2,
            "alpha": 0.05,
            "power": 0.8,
        },
        indent=2,
    ),
    "srm": json.dumps(
        {
            "visitors": {"control": 50120, "treatment_a": 49880},
            "expected_split": {"control": 0.5, "treatment_a": 0.5},
        },
        indent=2,
    ),
    "did": _DID_EXAMPLE_PANEL,
}


def _cli_stratum_flag(stratum_column: str | None, columns: str | None) -> str | None:
    if stratum_column is not None:
        return "--stratum-column"
    for part in (columns or "").split(","):
        role, _, header = part.partition("=")
        if role.strip() == "stratum":
            return f"--columns stratum={header.strip()}"
    return None


def _reject_aa_under_group_sequential(method_source: str) -> NoReturn:
    raise click.UsageError(
        f"--aa does not apply to group-sequential (set by {method_source}): its looks need "
        "--state, which --aa cannot use. Run the A/A check with --method fixed or sequential."
    )


def _quantile_decision_error(names: Sequence[str], primary_direction: object = None) -> str:
    joined = ", ".join(names)
    verb = "does not" if len(names) == 1 else "do not"
    omit = f"Omit {names[0]}" if len(names) == 1 else "Omit them"
    reason = (
        "abwise has no recommendation for a quantile."
        if primary_direction == "decrease"
        else "quantile metrics have no direction (e.g. lower-is-better latency vs "
        "higher-is-better value), so directional decision rules would invert lower-is-better "
        "metrics."
    )
    return (
        f"{joined} {verb} apply to primary_metric 'quantile': {reason} {omit} to get the quantile "
        "estimate and interval, or use a statistical quantile guardrail with direction "
        "'decrease'."
    )


def _validate_analyze_method_flags(
    *,
    effective_method: str,
    sequential_tau: float | None,
    prob_threshold: float | None,
    max_expected_loss: float | None,
    samples: int | None,
    random_seed: int | None,
    bootstrap_samples: int | None = None,
    cuped_folds: int | None = None,
    max_relative_expected_loss: float | None = None,
    correction: str | None = None,
    state_path: str | None = None,
    prior_beta: str | None = None,
    prior_nig: str | None = None,
    aa_resamples: int | None = None,
    max_n_total: int | None = None,
    spending: str | None = None,
    planned_split: str | None = None,
    validate_only: bool = False,
    force: bool = False,
    recommend: bool | None = None,
    rope: str | None = None,
    relative_rope: str | None = None,
    non_inferiority_margin: float | None = None,
    planned_n_total: int | None = None,
    primary_metric: str | None = None,
    primary_direction: str | None = None,
    strata_source: str | None = None,
    method_source: str,
    aa: bool,
) -> None:
    if aa and effective_method == "group-sequential":
        _reject_aa_under_group_sequential(method_source)
    if sequential_tau is not None and effective_method != "sequential":
        raise click.UsageError(
            f"--sequential-tau only applies to --method sequential, not --method {effective_method}."
        )
    if planned_n_total is not None and effective_method not in {"fixed", "bayesian"}:
        instead = (
            "whose planned maximum is --max-n-total"
            if effective_method == "group-sequential"
            else "which is valid at any look"
        )
        raise click.UsageError(
            "--planned-n-total only applies to --method fixed or bayesian, not --method "
            f"{effective_method}, {instead}."
        )
    if state_path is not None and effective_method == "fixed":
        raise click.UsageError(
            "--state records the looks of one experiment, so it only applies to --method "
            "sequential, group-sequential or bayesian, not --method fixed (valid for a single "
            "planned look)."
        )
    if effective_method == "group-sequential":
        if state_path is None and not validate_only:
            raise click.UsageError(
                "--method group-sequential needs --state PATH: each look's boundary depends on "
                "the looks before it."
            )
        if force:
            raise click.UsageError(
                "--force does not apply to --method group-sequential: its boundaries assume "
                "every look continues the same test."
            )
        if correction not in (None, "none", "bonferroni"):
            raise click.UsageError(
                f"--correction {correction} does not apply to --method group-sequential, whose "
                "boundaries take a per-comparison alpha; use bonferroni or none."
            )
        if recommend:
            raise click.UsageError(
                "--recommend does not apply to --method group-sequential, which has no "
                "recommendation yet; use --method sequential for one, whose always-valid tests "
                "allow any number of looks."
            )
        if relative_rope is not None:
            raise click.UsageError(
                "--relative-rope does not apply to --method group-sequential, which computes no "
                "relative confidence intervals yet; use --rope (absolute lift)."
            )
    else:
        plan_flags = [
            flag
            for flag, value in (
                ("--max-n-total", max_n_total),
                ("--planned-split", planned_split),
                ("--spending", spending),
            )
            if value is not None
        ]
        if plan_flags:
            verb = "applies" if len(plan_flags) == 1 else "apply"
            raise click.UsageError(
                f"{', '.join(plan_flags)} only {verb} to --method group-sequential, not --method "
                f"{effective_method}."
            )
    if (
        relative_rope is not None
        and strata_source is not None
        and effective_method not in {"bayesian", "group-sequential"}
    ):
        raise click.UsageError(
            f"--relative-rope with {strata_source} needs --method bayesian: stratified "
            f"{effective_method} analysis computes no relative confidence intervals yet; use "
            "--rope (absolute lift)."
        )
    if primary_metric == "quantile" and effective_method != "fixed":
        raise click.UsageError(
            f"--primary-metric quantile only applies to --method fixed, not --method "
            f"{effective_method}: analyze the data once, at the planned end."
        )
    if primary_metric == "quantile":
        quantile_decision_flags = [
            flag
            for flag, active in (
                ("--non-inferiority-margin", non_inferiority_margin is not None),
                ("--rope", rope is not None),
                ("--relative-rope", relative_rope is not None),
                ("--recommend", recommend is True),
            )
            if active
        ]
        if quantile_decision_flags:
            raise click.UsageError(
                _quantile_decision_error(quantile_decision_flags, primary_direction)
            )
    if correction not in (None, "none") and effective_method == "bayesian":
        raise click.UsageError(
            f"--correction {correction} only applies to --method sequential or fixed, not "
            "--method bayesian (which reports joint probability_best instead); only "
            "--correction none is accepted there."
        )
    if correction == "ebh" and effective_method != "sequential":
        raise click.UsageError(
            "--correction ebh needs mSPRT e-values, so it only applies to --method sequential; "
            "use --correction bh for false discovery rate control with --method fixed."
        )
    if effective_method != "bayesian":
        bayesian_flags: list[str] = []
        if prob_threshold is not None:
            bayesian_flags.append("--prob-threshold")
        if max_expected_loss is not None:
            bayesian_flags.append("--max-expected-loss")
        if max_relative_expected_loss is not None:
            bayesian_flags.append("--max-relative-expected-loss")
        if samples is not None:
            bayesian_flags.append("--samples")
        seed_used = any(opt is not None for opt in (bootstrap_samples, cuped_folds, aa_resamples))
        if random_seed is not None and not seed_used:
            bayesian_flags.append("--random-seed")
        if prior_beta is not None:
            bayesian_flags.append("--prior-beta")
        if prior_nig is not None:
            bayesian_flags.append("--prior-nig")
        if bayesian_flags:
            joined = ", ".join(bayesian_flags)
            verb = "applies" if len(bayesian_flags) == 1 else "apply"
            raise click.UsageError(
                f"{joined} only {verb} to --method bayesian, not --method {effective_method}."
            )


_OUT_OF_MEMORY = (
    "Ran out of memory. Lower --samples or --bootstrap-samples, or pass aggregated "
    "per-variant sums instead of row-level data."
)

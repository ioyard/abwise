"""Payload parsing and input validation for ``abwise analyze``."""

from __future__ import annotations

import hashlib
import json
import math
import numbers
from collections.abc import Callable
from dataclasses import MISSING, asdict, fields, is_dataclass, replace
from typing import Any, TypeGuard, cast

import numpy as np

from .models import (
    BAYESIAN_POLICY_KEYS,
    DEFAULT_MAX_EXPECTED_LOSS,
    DEFAULT_MAX_RELATIVE_EXPECTED_LOSS,
    DIRECTIONS,
    GUARDRAIL_TESTS,
    AnalysisInput,
    BayesianPriors,
    BetaPrior,
    CrossFitCupedPayload,
    DecisionPolicy,
    DecisionThresholds,
    GuardrailInput,
    NigPrior,
    RowArpuMomentsPayload,
    RowBootstrapCI,
    RowCupedMomentsPayload,
    RowMetricMomentsPayload,
    RowRatioMomentsPayload,
    RowWinsorization,
    SecondaryMetricInput,
    StratumInput,
    VariantInput,
    names_metric_column,
)
from .stats import (
    CORRECTIONS,
    check_aggregate_magnitude,
    check_alpha_floor,
    check_arpu_precision,
    check_count_magnitude,
    check_ratio_precision,
    quantile_and_variance,
    sum_of_squares_is_feasible,
    validate_ratio_aggregates,
)
from .table import (
    check_arm_name,
    check_distinct_arms,
    check_distinct_strata,
    parse_number,
    strip_name_keys,
    variant_name,
)

SUPPORTED_METRICS = {"conversion_rate", "arpu", "ratio", "quantile"}
_METRICS_TEXT = "'conversion_rate', 'arpu', 'ratio', or 'quantile'"
_METHODS = {"bayesian", "sequential", "fixed", "group-sequential"}


# Samples x arms held in memory at once: 20M float64 draws is about 160 MB per array.
MAX_POSTERIOR_DRAWS = 20_000_000
# Output and run time grow with the number of strata squared.
MAX_INTERACTION_CONTRASTS = 50_000
# Largest prior pseudo-count: a symmetric Beta(1e29, 1e29) ties 4% of its posterior draws.
MAX_PRIOR_PSEUDO_COUNT = 1e15
MIN_POSTERIOR_SAMPLES = 1_000


_RATIO_FIELDS = (
    "numerator_sum",
    "numerator_sum_squares",
    "denominator_sum",
    "denominator_sum_squares",
    "numerator_denominator_sum",
)


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and parse_number(value) is not None


def _check_revenue_sums(variant: VariantInput, label: str) -> None:
    for field_name in ("revenue_sum", "revenue_sum_squares"):
        value = getattr(variant, field_name)
        if not _is_finite_number(value):
            raise ValueError(f"{label}{field_name} must be a finite number for {variant.name}.")
        check_aggregate_magnitude(value, f"{label}{field_name} for {variant.name}")
    total = float(cast(float, variant.revenue_sum))
    total_sq = float(cast(float, variant.revenue_sum_squares))
    if not sum_of_squares_is_feasible(variant.visitors, total, total_sq):
        floor = total * total / variant.visitors
        cause = (
            "If every user spent about the same, export the sums with more significant digits."
            if floor - total_sq <= 1e-3 * floor
            else "It must be the sum of each user's squared revenue, not a variance or a "
            "centred sum of squares."
        )
        raise ValueError(
            f"{label}revenue_sum_squares for {variant.name} ({total_sq:g}) is below "
            f"revenue_sum**2 / visitors ({floor:g}), which no {int(variant.visitors)} users "
            f"can produce. {cause}"
        )


def _check_arpu_comparisons(variants: list[VariantInput], label: str) -> None:
    control = next(v for v in variants if v.is_control)
    for treatment in variants:
        if treatment is not control:
            check_arpu_precision(control, treatment, label)


def _check_ratio_comparisons(variants: list[VariantInput], label: str) -> None:
    control = next(v for v in variants if v.is_control)
    for treatment in variants:
        if treatment is not control:
            check_ratio_precision(control, treatment, label)


_FIELDS_VALIDATED_AS_PYTHON_NUMBERS = ("values",)


def python_scalars(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value) and not isinstance(value, type):
        changes = {
            f.name: python_scalars(getattr(value, f.name))
            for f in fields(value)
            if f.name not in _FIELDS_VALIDATED_AS_PYTHON_NUMBERS
        }
        return replace(value, **changes)
    if isinstance(value, (list, tuple)):
        return type(value)(python_scalars(item) for item in value)
    if isinstance(value, dict):
        return {key: python_scalars(item) for key, item in value.items()}
    return value


def _is_bool(value: object) -> bool:
    return isinstance(value, bool) or (
        type(value).__module__ == "numpy" and type(value).__name__ in {"bool", "bool_"}
    )


def _is_integer(value: object) -> bool:
    return isinstance(value, numbers.Integral) and not _is_bool(value)


def _is_count(value: object) -> bool:
    return _is_integer(value) or (
        isinstance(value, float) and not _is_bool(value) and value.is_integer()
    )


def _parse_thresholds(raw: dict[str, Any]) -> DecisionThresholds:
    prob_raw = raw.get("bayes_prob_beats_control")
    return DecisionThresholds(
        bayes_prob_beats_control=0.95 if prob_raw is None else prob_raw,
        max_expected_loss=raw.get("max_expected_loss"),
        max_relative_expected_loss=raw.get("max_relative_expected_loss"),
    )


def _check_optional_flag(value: object, where: str) -> None:
    if value is not None and not _is_bool(value):
        raise ValueError(f"{where}: is_control must be true, false or null, got {value!r}.")


def _as_int_if_integral(value: Any) -> Any:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _with_variant_name(row: Any) -> Any:
    if isinstance(row, dict) and isinstance(row.get("name"), str):
        return {**row, "name": variant_name(row["name"])}
    return row


def _check_variant_fields(variant: VariantInput, label: str) -> None:
    if not isinstance(variant.name, str) or not variant.name.strip():
        raise ValueError(f"{label}variant name must be a non-empty string, got {variant.name!r}.")
    check_arm_name(variant.name, label)
    if not _is_count(variant.visitors):
        raise ValueError(
            f"{label}visitors must be a positive integer for {variant.name}, "
            f"got {variant.visitors!r}."
        )
    if not _is_count(variant.conversions):
        raise ValueError(
            f"{label}conversions must be a non-negative integer for {variant.name}, "
            f"got {variant.conversions!r}."
        )
    if not _is_bool(variant.is_control):
        raise ValueError(
            f"{label}is_control must be true or false for {variant.name}, "
            f"got {variant.is_control!r}."
        )


def _check_counts(variant: VariantInput, label: str) -> None:
    for field_name in ("visitors", "conversions"):
        check_count_magnitude(
            getattr(variant, field_name), f"{label}{field_name} for {variant.name}"
        )


def _split_arms(variants: list[VariantInput]) -> tuple[VariantInput, list[VariantInput]]:
    return next(v for v in variants if v.is_control), [v for v in variants if not v.is_control]


def _has_single_cuped(variants: list[VariantInput]) -> bool:
    return any(
        v.covariate_sum is not None
        or v.covariate_sum_squares is not None
        or v.outcome_covariate_sum is not None
        for v in variants
    )


def _has_multi_cuped(variants: list[VariantInput]) -> bool:
    return any(
        v.covariate_sums is not None
        or v.covariate_gram is not None
        or v.outcome_covariate_sums is not None
        for v in variants
    )


def _has_cuped(variants: list[VariantInput]) -> bool:
    return _has_single_cuped(variants) or _has_multi_cuped(variants)


def parse_payload(payload: dict) -> AnalysisInput:
    try:
        return _parse_payload(payload)
    except KeyError as exc:
        raise ValueError(f"Input is missing required field {exc}.") from exc
    except TypeError as exc:
        raise ValueError(f"Invalid input structure: {exc}") from exc


_ROW_ONLY_FIELDS = ("revenue_centred_ss", "ratio_centred_sums")

_CUPED_FIELDS = (
    "covariate_sum",
    "covariate_sum_squares",
    "outcome_covariate_sum",
    "covariate_sums",
    "covariate_gram",
    "outcome_covariate_sums",
)


def _reject_submetric_cuped_fields(fields_present: list[str], label: str, v_name: str) -> None:
    if not fields_present:
        return
    joined = ", ".join(repr(k) for k in fields_present)
    raise ValueError(
        f"{label} ({v_name!r}): CUPED covariate fields are not supported on "
        f"secondary metrics or guardrails ({joined})."
    )


def _where(path: str, row: Any) -> str:
    name = row.get("name") if isinstance(row, dict) else None
    return f"{path} ({name!r})" if isinstance(name, str) and name else path


def _reject_metric_column(row: dict[str, Any], where: str) -> None:
    if names_metric_column(row):
        raise ValueError(
            f"{where} names a column to read, which needs a row-level CSV, XLSX or stdin table. "
            "For this input, give each arm's totals in 'variants'."
        )


def _check_fields(row: dict[str, Any], cls: type, where: str) -> None:
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(str(k) for k in row if k not in known)
    if unknown:
        plural = "s" if len(unknown) > 1 else ""
        raise ValueError(f"{where}: unknown field{plural} {', '.join(repr(k) for k in unknown)}.")
    for name, f in known.items():
        if name not in row and f.default is MISSING and f.default_factory is MISSING:
            raise ValueError(f"{where}: missing required field {name!r}.")


def _variant(row: Any, path: str) -> VariantInput:
    if not isinstance(row, dict):
        raise ValueError(f"{path} must be a JSON object.")
    for key in _ROW_ONLY_FIELDS:
        if key in row:
            raise ValueError(
                f"'{key}' is internal: it is computed from row-level data and cannot be "
                "supplied in JSON."
            )
    _check_fields(row, VariantInput, _where(path, row))
    counts = {
        key: _as_int_if_integral(row[key]) for key in ("visitors", "conversions") if key in row
    }
    return VariantInput(**{**row, **counts})


def _parse_submetric_variants(
    raw_variants: Any,
    *,
    metric: str | None,
    primary_by_name: dict[str, VariantInput],
    label: str,
    path: str,
) -> list[VariantInput]:
    if not isinstance(raw_variants, list) or not raw_variants:
        raise ValueError(f"{label} must provide a non-empty 'variants' list.")

    parsed: list[VariantInput] = []
    for idx, row in enumerate(raw_variants):
        if not isinstance(row, dict):
            raise ValueError(f"{label} variants entries must be JSON objects.")
        row_copy: dict[str, Any] = _with_variant_name(row)
        name = row_copy.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{label} variant entry requires a non-empty string 'name'.")
        primary = primary_by_name.get(name)
        if primary is None:
            check_distinct_arms(list(dict.fromkeys([*primary_by_name, name])))
            raise ValueError(
                f"{label} contains unknown variant(s): {name}. "
                f"Expected: {', '.join(primary_by_name)}."
            )
        _reject_submetric_cuped_fields([k for k in _CUPED_FIELDS if k in row_copy], label, name)
        if row_copy.get("visitors") is None:
            count = _quantile_count(row_copy) if metric == "quantile" else None
            row_copy["visitors"] = primary.visitors if count is None else count
        _check_optional_flag(row_copy.get("is_control"), f"{label} variant {name!r}")
        if "is_control" not in row_copy or row_copy["is_control"] is None:
            row_copy["is_control"] = primary.is_control
        elif bool(row_copy["is_control"]) != primary.is_control:
            raise ValueError(
                f"{label} variant {name!r} has is_control={bool(row_copy['is_control'])}, "
                f"which contradicts primary variant is_control={primary.is_control}."
            )
        if metric == "conversion_rate" and row_copy.get("conversions") is None:
            raise ValueError(
                f"{label}: conversion_rate requires 'conversions' for variant {name!r}."
            )
        parsed.append(_variant(row_copy, f"{path}.variants[{idx}]"))
    return parsed


DECISION_THRESHOLDS_REMOVED = (
    "'decision_thresholds' was removed: use 'decision_policy', which takes the same threshold "
    "fields and turns recommendations on."
)

_DECISION_POLICY_KEYS = frozenset({"enabled", "must_not_break_strata", *BAYESIAN_POLICY_KEYS})


def _parse_must_not_break_strata(raw: Any, strata: list[StratumInput]) -> tuple[str, ...]:
    if raw is None:
        return ()
    field = "decision_policy.must_not_break_strata"
    if (
        not isinstance(raw, list)
        or not all(isinstance(name, str) and name.strip() for name in raw)
        or len(set(raw)) != len(raw)
    ):
        raise ValueError(
            f"{field} must be a list of distinct non-empty stratum names, got {raw!r}."
        )
    if not strata:
        raise ValueError(
            f"{field} needs stratified input: pass --stratum-column, a stratum= column in "
            "--columns, or JSON 'strata'."
        )
    known = [s.name for s in strata]
    unknown = [name for name in raw if name not in known]
    if unknown:
        raise ValueError(
            f"{field} names stratum(s) not in the input: {', '.join(map(repr, unknown))}. "
            f"The input's strata are {', '.join(map(repr, known))}."
        )
    return tuple(raw)


_ALLOWED_PAYLOAD_KEYS = frozenset(
    {
        "experiment_name",
        "method",
        "primary_metric",
        "primary_direction",
        "alpha",
        "correction",
        "sequential_tau",
        "variants",
        "strata",
        "expected_split",
        "guardrails",
        "secondary_metrics",
        "secondary_correction",
        "decision_policy",
        "samples",
        "random_seed",
        "priors",
        "rope",
        "relative_rope",
        "non_inferiority_margin",
        "planned_n_total",
        "stopped_arms",
        "input_interpretation",
        "look_id",
        "covariate_names",
        "quantile",
    }
)


def _quantile_count(row: Any) -> int | None:
    values = row.get("values") if isinstance(row, dict) else None
    return len(values) if isinstance(values, list) and values else None


def _with_quantile_visitors(rows: list[Any]) -> list[Any]:
    return [
        {**row, "visitors": _quantile_count(row)}
        if isinstance(row, dict) and row.get("visitors") is None and _quantile_count(row)
        else row
        for row in rows
    ]


def _validate_look_id(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("look_id must be a non-empty string.")
    return value.strip()


_BETA_PRIOR_KEYS = frozenset({"alpha_prior", "beta_prior"})
_NIG_PRIOR_KEYS = frozenset({"mu0", "kappa0", "alpha0", "beta0"})


def _require_finite_float(value: object, label: str, *, positive: bool = False) -> float:
    if not _is_finite_number(value):
        qual = "positive finite" if positive else "finite"
        raise ValueError(f"{label} must be a {qual} number, got {value!r}.")
    out = float(value)
    if positive and out <= 0.0:
        raise ValueError(f"{label} must be a positive finite number, got {value!r}.")
    return out


def _require_pseudo_count(value: object, label: str) -> None:
    if _require_finite_float(value, label, positive=True) > MAX_PRIOR_PSEUDO_COUNT:
        raise ValueError(
            f"{label} {value!r} exceeds the supported pseudo-count limit of 1e15: a prior that "
            "strong swamps realistic data and can collapse the posterior draws in floating "
            "point. Use a pseudo-count of at most 1e15 (--prior-beta, --prior-nig)."
        )


def _parse_priors(raw: Any) -> BayesianPriors | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("'priors' must be a JSON object.")
    if not raw:
        raise ValueError("'priors' cannot be empty; specify 'beta' or 'nig'.")
    unknown = sorted(str(k) for k in set(raw) - {"beta", "nig"})
    if unknown:
        raise ValueError(
            f"'priors' contains unknown key(s): {', '.join(unknown)}. Expected 'beta' or 'nig'."
        )

    beta: BetaPrior | None = None
    if "beta" in raw:
        raw_beta = raw["beta"]
        if not isinstance(raw_beta, dict):
            raise ValueError("'priors.beta' must be a JSON object.")
        beta_keys = set(raw_beta)
        if beta_keys != _BETA_PRIOR_KEYS:
            missing = sorted(_BETA_PRIOR_KEYS - beta_keys)
            extra = sorted(str(k) for k in beta_keys - _BETA_PRIOR_KEYS)
            parts: list[str] = []
            if missing:
                parts.append(f"missing {', '.join(missing)}")
            if extra:
                parts.append(f"unexpected {', '.join(extra)}")
            raise ValueError(
                f"'priors.beta' must have exact keys alpha_prior and beta_prior ({'; '.join(parts)})."
            )
        beta = BetaPrior(
            alpha_prior=_require_finite_float(
                raw_beta["alpha_prior"], "priors.beta.alpha_prior", positive=True
            ),
            beta_prior=_require_finite_float(
                raw_beta["beta_prior"], "priors.beta.beta_prior", positive=True
            ),
        )

    nig: NigPrior | None = None
    if "nig" in raw:
        raw_nig = raw["nig"]
        if not isinstance(raw_nig, dict):
            raise ValueError("'priors.nig' must be a JSON object.")
        nig_keys = set(raw_nig)
        if nig_keys != _NIG_PRIOR_KEYS:
            missing = sorted(_NIG_PRIOR_KEYS - nig_keys)
            extra = sorted(str(k) for k in nig_keys - _NIG_PRIOR_KEYS)
            parts = []
            if missing:
                parts.append(f"missing {', '.join(missing)}")
            if extra:
                parts.append(f"unexpected {', '.join(extra)}")
            raise ValueError(
                "'priors.nig' must have exact keys mu0, kappa0, alpha0, and beta0 "
                f"({'; '.join(parts)})."
            )
        nig = NigPrior(
            mu0=_require_finite_float(raw_nig["mu0"], "priors.nig.mu0"),
            kappa0=_require_finite_float(raw_nig["kappa0"], "priors.nig.kappa0", positive=True),
            alpha0=_require_finite_float(raw_nig["alpha0"], "priors.nig.alpha0", positive=True),
            beta0=_require_finite_float(raw_nig["beta0"], "priors.nig.beta0", positive=True),
        )

    return BayesianPriors(beta=beta, nig=nig)


def rope_bounds_error(low: float, high: float, *, name: str, lower_is_better: bool) -> str | None:
    """Why ``[low, high]`` is no ROPE in this direction, or None when it is one."""
    if low < 0.0 <= high if lower_is_better else low <= 0.0 < high:
        return None
    rule, sign, move = (
        ("low < 0 <= high", "negative", "drop, because a lower metric is better")
        if lower_is_better
        else ("low <= 0 < high", "positive", "lift")
    )
    if name.startswith("--"):
        rule = rule.replace("low", "LOW").replace("high", "HIGH")
    else:
        name = f"'{name}'"
    return (
        f"{name} requires {rule} (practical equivalence around 0 with a {sign} minimum meaningful "
        f"{move}), got [{low}, {high}]."
    )


def _parse_rope(
    raw: object, *, field_name: str = "rope", lower_is_better: bool = False
) -> tuple[float, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        rule = "low < 0 <= high" if lower_is_better else "low <= 0 < high"
        raise ValueError(f"'{field_name}' must be a 2-element list [low, high] with {rule}.")
    low = _require_finite_float(raw[0], f"{field_name}[0]")
    high = _require_finite_float(raw[1], f"{field_name}[1]")
    error = rope_bounds_error(low, high, name=field_name, lower_is_better=lower_is_better)
    if error is not None:
        raise ValueError(error)
    return (low, high)


DEFAULT_SAMPLES = 50000
DEFAULT_RANDOM_SEED = 7


def _uses_random_seed(
    method: str,
    input_interpretation: dict[str, Any],
    *,
    cross_fit_cuped: CrossFitCupedPayload | None = None,
) -> bool:
    return (
        method == "bayesian"
        or bool(input_interpretation.get("bootstrap_ci"))
        or cross_fit_cuped is not None
    )


def _reject_unused_sampling_settings(
    payload: dict,
    method: str,
    input_interpretation: dict[str, Any],
    *,
    cross_fit_cuped: CrossFitCupedPayload | None = None,
) -> None:
    if method == "bayesian":
        return
    if payload.get("samples") is not None:
        raise ValueError(
            f"samples only applies when method is 'bayesian' (posterior sampling); "
            f"remove it for method '{method}'."
        )
    if payload.get("random_seed") is not None and not _uses_random_seed(
        method, input_interpretation, cross_fit_cuped=cross_fit_cuped
    ):
        raise ValueError(
            f"random_seed only applies when method is 'bayesian', a bootstrap CI is "
            f"requested, or cross-fitted CUPED is used; remove it for method '{method}'."
        )


_STRATUM_ADDITIVE_FLOAT_FIELDS = (
    "revenue_sum",
    "revenue_sum_squares",
    *_RATIO_FIELDS,
    "covariate_sum",
    "covariate_sum_squares",
    "outcome_covariate_sum",
)

_ROLLUP_EXACT_NAMES = frozenset(
    {
        "all",
        "total",
        "totals",
        "grand total",
        "grand_total",
        "subtotal",
        "sub-total",
        "sub total",
        "sub_total",
        "overall",
        "summary",
        "combined",
        "sum",
    }
)
_ROLLUP_PREFIXES = (
    "total ",
    "total:",
    "total_",
    "total-",
    "grand total",
    "grand_total",
    "subtotal ",
    "subtotal:",
    "subtotal_",
    "sub-total ",
    "sub total ",
    "all ",
    "all_",
)


def _looks_like_rollup_name(name: str) -> bool:
    normalized = " ".join(name.strip().lower().split())
    return normalized in _ROLLUP_EXACT_NAMES or normalized.startswith(_ROLLUP_PREFIXES)


def _vector_equals_sum(candidate: Any, others: list[Any]) -> bool:
    if candidate is None and all(v is None for v in others):
        return True
    if not isinstance(candidate, list) or any(not isinstance(v, list) for v in others):
        return False
    if any(len(v) != len(candidate) for v in others):
        return False
    for idx, cand_val in enumerate(candidate):
        other_vals = [v[idx] for v in others]
        if not _is_finite_number(cand_val) or any(not _is_finite_number(v) for v in other_vals):
            return False
        if not math.isclose(
            float(cand_val), sum(float(v) for v in other_vals), rel_tol=1e-6, abs_tol=1e-9
        ):
            return False
    return True


def _matrix_equals_sum(candidate: Any, others: list[Any]) -> bool:
    if candidate is None and all(v is None for v in others):
        return True
    if not isinstance(candidate, list) or any(not isinstance(v, list) for v in others):
        return False
    if any(len(v) != len(candidate) for v in others):
        return False
    return all(
        _vector_equals_sum(candidate[row_idx], [v[row_idx] for v in others])
        for row_idx in range(len(candidate))
    )


def _variant_equals_sum(candidate: VariantInput, others: list[VariantInput]) -> bool:
    if not _is_integer(candidate.visitors) or any(not _is_integer(v.visitors) for v in others):
        return False
    if not _is_integer(candidate.conversions) or any(
        not _is_integer(v.conversions) for v in others
    ):
        return False
    if candidate.visitors != sum(v.visitors for v in others):
        return False
    if candidate.conversions != sum(v.conversions for v in others):
        return False
    for field_name in _STRATUM_ADDITIVE_FLOAT_FIELDS:
        cand_val = getattr(candidate, field_name)
        other_vals = [getattr(v, field_name) for v in others]
        if cand_val is None and all(v is None for v in other_vals):
            continue
        if cand_val is None or any(v is None for v in other_vals):
            return False
        if not _is_finite_number(cand_val) or any(not _is_finite_number(v) for v in other_vals):
            return False
        if not math.isclose(
            float(cand_val), sum(float(v) for v in other_vals), rel_tol=1e-6, abs_tol=1e-9
        ):
            return False
    for vec_field in ("covariate_sums", "outcome_covariate_sums"):
        if not _vector_equals_sum(
            getattr(candidate, vec_field), [getattr(v, vec_field) for v in others]
        ):
            return False
    if not _matrix_equals_sum(candidate.covariate_gram, [v.covariate_gram for v in others]):
        return False
    if candidate.values is not None or any(v.values is not None for v in others):
        if not isinstance(candidate.values, list) or any(
            not isinstance(v.values, list) for v in others
        ):
            return False
        if not all(_is_finite_number(x) for x in candidate.values) or any(
            not all(_is_finite_number(x) for x in v.values) for v in others if v.values is not None
        ):
            return False
        cand_sorted = sorted(float(x) for x in candidate.values)
        other_sorted = sorted(float(x) for v in others if v.values is not None for x in v.values)
        if len(cand_sorted) != len(other_sorted) or not all(
            math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)
            for a, b in zip(cand_sorted, other_sorted, strict=True)
        ):
            return False
    return True


def _reject_rollup_variants(inp: AnalysisInput) -> None:
    variants = inp.variants
    if len(variants) < 3:
        return
    extra_variant_groups: list[dict[str, VariantInput]] = []
    if inp.strata:
        for stratum in inp.strata:
            if not isinstance(stratum.variants, list) or any(
                not isinstance(v, VariantInput) for v in stratum.variants
            ):
                return
            extra_variant_groups.append({v.name: v for v in stratum.variants})
    for sub in (*inp.secondary_metrics, *inp.guardrails):
        if sub.variants is None:
            continue
        if not isinstance(sub.variants, list) or any(
            not isinstance(v, VariantInput) for v in sub.variants
        ):
            return
        extra_variant_groups.append({v.name: v for v in sub.variants})
    for idx, candidate in enumerate(variants):
        if not _looks_like_rollup_name(candidate.name):
            continue
        others = [v for j, v in enumerate(variants) if j != idx]
        if not _variant_equals_sum(candidate, others):
            continue
        if extra_variant_groups:
            names = [candidate.name, *(v.name for v in others)]
            if not all(
                all(n in group for n in names)
                and _variant_equals_sum(group[candidate.name], [group[v.name] for v in others])
                for group in extra_variant_groups
            ):
                continue
        raise ValueError(
            f"Variant {candidate.name!r} equals the sum of the other variants; "
            "delete total and subtotal rows before analyzing."
        )


def _reject_rollup_strata(
    strata: list[StratumInput],
    per_stratum_maps: list[dict[str, VariantInput]],
    primary_variants: list[VariantInput],
) -> None:
    if len(strata) < 2:
        return
    for idx, stratum in enumerate(strata):
        if not _looks_like_rollup_name(stratum.name):
            continue
        other_maps = [m for j, m in enumerate(per_stratum_maps) if j != idx]
        if all(
            _variant_equals_sum(per_stratum_maps[idx][p.name], [m[p.name] for m in other_maps])
            for p in primary_variants
        ):
            raise ValueError(
                f"Stratum {stratum.name!r} equals the sum of the other strata in every arm; "
                "delete total and subtotal rows before analyzing."
            )


_STRATUM_SPLIT_HINT = (
    "If the split changed between strata, give each stratum its own 'expected_split' instead."
)


def _parse_strata(
    raw_strata: Any,
    *,
    primary_metric: str,
    primary_by_name: dict[str, VariantInput] | None,
) -> list[StratumInput]:
    if raw_strata is None:
        return []
    if not isinstance(raw_strata, list):
        raise ValueError("'strata' must be a list.")
    parsed: list[StratumInput] = []
    for idx, entry in enumerate(raw_strata):
        if not isinstance(entry, dict):
            raise ValueError(f"Stratum entry at index {idx} must be a JSON object.")
        entry_dict = cast(dict[str, Any], entry)
        unknown_keys = sorted(
            str(k) for k in set(entry_dict) - {"name", "variants", "expected_split"}
        )
        if unknown_keys:
            raise ValueError(
                f"Stratum entry has unknown field(s): {', '.join(unknown_keys)}. "
                "Expected 'name', 'variants' and optionally 'expected_split'."
            )
        name = entry_dict.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Stratum entry at index {idx} requires a non-empty string 'name'.")
        s_name = name.strip()
        raw_variants = entry_dict.get("variants")
        if not isinstance(raw_variants, list) or not raw_variants:
            raise ValueError(f"Stratum {s_name!r} must provide a non-empty 'variants' list.")
        s_variants: list[VariantInput] = []
        for v_idx, row in enumerate(raw_variants):
            if not isinstance(row, dict):
                raise ValueError(f"Stratum {s_name!r} variants entries must be JSON objects.")
            row_copy: dict[str, Any] = _with_variant_name(row)
            v_name = row_copy.get("name")
            if not isinstance(v_name, str) or not v_name.strip():
                raise ValueError(
                    f"Stratum {s_name!r} variant entry requires a non-empty string 'name'."
                )
            _check_optional_flag(
                row_copy.get("is_control"), f"Stratum {s_name!r} variant {v_name!r}"
            )
            if primary_by_name is not None and v_name in primary_by_name:
                primary = primary_by_name[v_name]
                if "is_control" not in row_copy or row_copy["is_control"] is None:
                    row_copy["is_control"] = primary.is_control
                elif bool(row_copy["is_control"]) != primary.is_control:
                    raise ValueError(
                        f"Stratum {s_name!r} variant {v_name!r} has "
                        f"is_control={bool(row_copy['is_control'])}, which contradicts top-level "
                        f"variant is_control={primary.is_control}."
                    )
            if primary_metric == "conversion_rate" and row_copy.get("conversions") is None:
                raise ValueError(
                    f"Stratum {s_name!r}: conversion_rate requires 'conversions' for variant "
                    f"{v_name!r}."
                )
            s_variants.append(
                _variant(row_copy, f"{_where(f'strata[{idx}]', entry_dict)}.variants[{v_idx}]")
            )
        split = _parse_stratum_split(entry_dict.get("expected_split"), s_name, s_variants)
        parsed.append(StratumInput(name=s_name, variants=s_variants, expected_split=split))
    return parsed


def _parse_stratum_split(
    raw: Any, stratum: str, variants: list[VariantInput]
) -> dict[str, float] | None:
    if raw is None:
        return None
    if any(v.expected_share is not None for v in variants):
        raise ValueError(
            f"Stratum {stratum!r} has both 'expected_split' and per-variant 'expected_share'. "
            "Use only one."
        )
    split = strip_name_keys(raw) if isinstance(raw, dict) else raw
    try:
        resolve_expected_proportions(variants, split)
    except ValueError as exc:
        raise ValueError(f"Stratum {stratum!r}: {exc}") from None
    if isinstance(split, dict):
        return split
    return {v.name: weight for v, weight in zip(variants, split, strict=True)}


def _aggregate_variants_from_strata(strata: list[StratumInput]) -> list[VariantInput]:
    check_distinct_strata([s.name for s in strata])
    first = strata[0]
    first_names = [v.name for v in first.variants]
    if len(set(first_names)) != len(first_names):
        raise ValueError(f"Stratum {first.name!r} contains duplicate variant names.")
    check_distinct_arms(first_names)
    expected_set = set(first_names)
    first_by_name = {v.name: v for v in first.variants}

    per_stratum_maps: list[dict[str, VariantInput]] = [first_by_name]
    for stratum in strata[1:]:
        s_names = [v.name for v in stratum.variants]
        if len(set(s_names)) != len(s_names):
            raise ValueError(f"Stratum {stratum.name!r} contains duplicate variant names.")
        check_distinct_arms(s_names)
        s_set = set(s_names)
        if s_set != expected_set:
            check_distinct_arms(list(dict.fromkeys([*first_names, *s_names])))
        unknown = sorted(s_set - expected_set)
        if unknown:
            raise ValueError(
                f"Stratum {stratum.name!r} contains unknown variant(s): {', '.join(unknown)}. "
                f"Expected: {', '.join(first_names)}."
            )
        missing = [n for n in first_names if n not in s_set]
        if missing:
            raise ValueError(
                f"Stratum {stratum.name!r} is missing variant(s): {', '.join(missing)}."
            )
        s_map = {v.name: v for v in stratum.variants}
        for v_name in first_names:
            if s_map[v_name].is_control != first_by_name[v_name].is_control:
                raise ValueError(
                    f"Stratum {stratum.name!r} variant {v_name!r} has "
                    f"is_control={s_map[v_name].is_control}, which disagrees with stratum "
                    f"{first.name!r} (is_control={first_by_name[v_name].is_control})."
                )
            if s_map[v_name].expected_share != first_by_name[v_name].expected_share:
                raise ValueError(
                    f"Stratum {stratum.name!r} variant {v_name!r} has "
                    f"expected_share={s_map[v_name].expected_share}, which disagrees with "
                    f"stratum {first.name!r} (expected_share={first_by_name[v_name].expected_share}). "
                    + _STRATUM_SPLIT_HINT
                )
        per_stratum_maps.append(s_map)

    if any(_has_cuped(stratum.variants) for stratum in strata):
        raise ValueError("Stratified analysis cannot be combined with CUPED covariates.")

    aggregated: list[VariantInput] = []
    for v_name in first_names:
        matching = [m[v_name] for m in per_stratum_maps]
        kwargs: dict[str, Any] = {
            "name": v_name,
            "visitors": sum(v.visitors for v in matching),
            "conversions": sum(v.conversions for v in matching),
            "is_control": first_by_name[v_name].is_control,
            "expected_share": first_by_name[v_name].expected_share,
        }
        for field_name in _STRATUM_ADDITIVE_FLOAT_FIELDS:
            vals = [getattr(v, field_name) for v in matching]
            if all(val is None for val in vals):
                kwargs[field_name] = None
            elif any(val is None for val in vals):
                raise ValueError(
                    f"Variant {v_name!r}: field '{field_name}' must be provided in all strata "
                    "or omitted in all strata."
                )
            else:
                if any(not _is_finite_number(val) for val in vals):
                    raise ValueError(
                        f"Variant {v_name!r}: field '{field_name}' must be a finite number in "
                        "every stratum."
                    )
                kwargs[field_name] = float(sum(vals))
        aggregated.append(VariantInput(**kwargs))
    return aggregated


_INTERNAL_CARRIERS: dict[str, tuple[type, str]] = {
    "_cuped_cross_fit": (CrossFitCupedPayload, "cross-fitting"),
    "_cuped_row_moments": (RowCupedMomentsPayload, "CUPED moments"),
    "_arpu_row_moments": (RowArpuMomentsPayload, "ARPU moments"),
    "_ratio_row_moments": (RowRatioMomentsPayload, "ratio moments"),
    "_metric_row_moments": (RowMetricMomentsPayload, "metric moments"),
    "_winsorization": (RowWinsorization, "winsorization"),
}


def _attach_centred_sums(
    variants: list[VariantInput],
    moments: RowArpuMomentsPayload | RowRatioMomentsPayload,
    by_arm: dict[str, Any],
) -> None:
    is_arpu = isinstance(moments, RowArpuMomentsPayload)
    field = "revenue_centred_ss" if is_arpu else "ratio_centred_sums"
    for variant in variants:
        setattr(variant, field, by_arm.get(variant.name))


def _reserved_key_error(key: str) -> ValueError:
    return ValueError(
        f"'{key}' is reserved for internal row-level {_INTERNAL_CARRIERS[key][1]} and "
        "cannot be supplied in JSON."
    )


def _unit_risk_flags(interpretation: dict[str, Any]) -> list[str]:
    checks = interpretation.get("unit_checks")
    if not isinstance(checks, dict):
        return []
    flags = []
    if checks.get("duplicate_rows"):
        flags.append("duplicate_units")
    if checks.get("cross_arm_units"):
        flags.append("cross_arm_units")
    return flags


def metric_blank_flags(interpretation: dict[str, Any], kind: str, index: int) -> list[str]:
    """The blank-outcome flags of the ``kind`` metric at ``index`` of its input list."""
    for entry in interpretation.get("metric_columns") or []:
        if (entry.get("kind"), entry.get("index")) == (kind, index):
            return _blank_flags(entry)
    return []


def _blank_flags(entry: dict[str, Any]) -> list[str]:
    flags = ["blank_outcomes"] if entry.get("blank_outcomes") else []
    check = entry.get("blank_outcome_check")
    if isinstance(check, dict) and check.get("passed") is False:
        flags.append("blank_outcome_imbalance")
    return flags


def _blank_outcome_imbalances(
    interpretation: dict[str, Any],
) -> list[tuple[str | None, dict[str, Any]]]:
    """The failed blank-outcome checks: the primary metric's, named None, then the guardrails'."""
    sources = [(None, interpretation)] + [
        (entry.get("name"), entry)
        for entry in interpretation.get("metric_columns") or []
        if entry.get("kind") == "guardrail"
    ]
    return [
        (name, entry["blank_outcome_check"])
        for name, entry in sources
        if "blank_outcome_imbalance" in _blank_flags(entry)
    ]


def _control_is_inferred(interpretation: dict[str, Any]) -> bool:
    return interpretation.get("control_source") == "first_variant"


def _input_risk_flags(interpretation: dict[str, Any]) -> list[str]:
    flags = _unit_risk_flags(interpretation)
    checks = interpretation.get("unit_checks")
    if isinstance(checks, dict) and checks.get("blank_units"):
        flags.append("blank_unit_ids")
    if interpretation.get("blank_outcomes"):
        flags.append("blank_outcomes")
    if _blank_outcome_imbalances(interpretation):
        flags.append("blank_outcome_imbalance")
    if _control_is_inferred(interpretation):
        flags.append("control_inferred")
    return flags


def _public_interpretation(interpretation: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in interpretation.items() if k not in _INTERNAL_CARRIERS}


_Shape = Callable[[Any, str], None]


def _shape_error(path: str, expected: str, value: Any) -> ValueError:
    return ValueError(f"input_interpretation.{path} must be {expected}; got {value!r}.")


def _number(*, nullable: bool = True) -> _Shape:
    expected = "a number or null" if nullable else "a number"

    def check(value: Any, path: str) -> None:
        if value is None and nullable:
            return
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise _shape_error(path, expected, value)

    return check


def _count(value: Any, path: str) -> None:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 0:
        raise _shape_error(path, "a non-negative integer", value)


def _text(*, nullable: bool = False) -> _Shape:
    def check(value: Any, path: str) -> None:
        if not (isinstance(value, str) or (value is None and nullable)):
            raise _shape_error(path, "a string or null" if nullable else "a string", value)

    return check


def _nullable_shape(item: _Shape) -> _Shape:
    def check(value: Any, path: str) -> None:
        if value is not None:
            item(value, path)

    return check


def _map_of(item: _Shape) -> _Shape:
    def check(value: Any, path: str) -> None:
        if not isinstance(value, dict):
            raise _shape_error(path, "an object", value)
        for key, entry in value.items():
            item(entry, f"{path}.{key}")

    return check


def _object(fields: dict[str, _Shape]) -> _Shape:
    def check(value: Any, path: str) -> None:
        if not isinstance(value, dict):
            raise _shape_error(path, "an object", value)
        for key, shape in fields.items():
            if key in value:
                shape(value[key], f"{path}.{key}")

    return check


def _list_of(item: _Shape) -> _Shape:
    def check(value: Any, path: str) -> None:
        if not isinstance(value, list):
            raise _shape_error(path, "a list", value)
        for i, entry in enumerate(value):
            item(entry, f"{path}[{i}]")

    return check


def _number_or_numbers(value: Any, path: str) -> None:
    (_list_of(_number()) if isinstance(value, list) else _number())(value, path)


_BLANK_SHAPES: dict[str, _Shape] = {
    "blank_outcomes": _nullable_shape(_map_of(_count)),
    "blank_outcome_check": _nullable_shape(
        _object(
            {
                "p_value": _number(),
                "threshold": _number(nullable=False),
                "blank_rates": _map_of(_number(nullable=False)),
            }
        )
    ),
}

_INTERPRETATION_SHAPES: dict[str, _Shape] = {
    **_BLANK_SHAPES,
    "metric_columns": _list_of(_object({"kind": _text(), "name": _text(), **_BLANK_SHAPES})),
    "winsorization": _object(
        {
            "quantile": _number(),
            "cap_look": _number(),
            "cap_value": _number(),
            "capped_rate": _number(nullable=False),
            "variance_reduction_ratio": _number(nullable=False),
        }
    ),
    "arpu_tail_diagnostics": _object(
        {
            "per_variant_mean": _map_of(_number()),
            **{
                key: _number()
                for key in ("max_arm_skewness", "max_to_mean_ratio", "kohavi_min_n", "max_cv")
            },
        }
    ),
    "cuped": _object(
        {
            "theta": _number_or_numbers,
            **{
                key: _number()
                for key in (
                    "r_squared",
                    "adjusted_r_squared",
                    "variance_reduction_pct",
                    "covariate_balance_p_value",
                )
            },
            "covariates": _list_of(
                _object(
                    {
                        key: _number()
                        for key in ("theta", "pooled_mean", "marginal_r_squared", "balance_p_value")
                    }
                )
            ),
        }
    ),
    "column_roles": _map_of(_text()),
    "cuped_missing": _object({"covariates": _map_of(_object({"indicator": _text(nullable=True)}))}),
}


def _check_interpretation(interpretation: dict[str, Any]) -> None:
    for key, shape in _INTERPRETATION_SHAPES.items():
        if interpretation.get(key) is not None:
            shape(interpretation[key], key)


def _parse_payload(payload: dict) -> AnalysisInput:
    if not isinstance(payload, dict):
        raise ValueError("Input must be a JSON object.")
    for key in _INTERNAL_CARRIERS:
        if key in payload:
            raise _reserved_key_error(key)
    if "decision_thresholds" in payload:
        raise ValueError(DECISION_THRESHOLDS_REMOVED)
    unknown_top = sorted(set(payload) - _ALLOWED_PAYLOAD_KEYS)
    if unknown_top:
        raise ValueError(
            f"Unknown top-level field(s): {', '.join(str(k) for k in unknown_top)}. "
            f"Expected any of: {', '.join(sorted(_ALLOWED_PAYLOAD_KEYS))}."
        )
    for key, allowed in (("method", _METHODS), ("primary_metric", SUPPORTED_METRICS)):
        value = payload.get(key)
        if value is not None and (not isinstance(value, str) or value not in allowed):
            raise ValueError(f"{key} must be one of: {', '.join(sorted(allowed))}; got {value!r}.")
    primary_metric = payload.get("primary_metric") or "conversion_rate"
    raw_variants = payload.get("variants")
    raw_strata = payload.get("strata")
    if raw_variants == [] and raw_strata:
        raise ValueError(
            "'variants' is empty: omit it (or set it to null) to aggregate the arms from "
            "'strata', or list at least 2 arms."
        )
    if payload.get("input_interpretation") is not None:
        if not isinstance(payload["input_interpretation"], dict):
            raise ValueError("'input_interpretation' must be a JSON object or null.")
        _check_interpretation(payload["input_interpretation"])

    if raw_variants is not None and raw_variants != []:
        if not isinstance(raw_variants, list):
            raise ValueError("'variants' must be a list.")
        if primary_metric == "quantile":
            raw_variants = _with_quantile_visitors(raw_variants)
        raw_variants = [_with_variant_name(row) for row in raw_variants]
        variants = [_variant(row, f"variants[{i}]") for i, row in enumerate(raw_variants)]
        if primary_metric == "conversion_rate":
            for row in raw_variants:
                if isinstance(row, dict) and row.get("conversions") is None:
                    raise ValueError(
                        f"conversion_rate requires 'conversions' for variant {row.get('name')!r}."
                    )
        primary_by_name = {v.name: v for v in variants}
        strata = _parse_strata(
            raw_strata, primary_metric=primary_metric, primary_by_name=primary_by_name
        )
    elif raw_strata is not None and raw_strata != []:
        strata = _parse_strata(raw_strata, primary_metric=primary_metric, primary_by_name=None)
        variants = _aggregate_variants_from_strata(strata)
        primary_by_name = {v.name: v for v in variants}
    else:
        variants = [_variant(row, f"variants[{i}]") for i, row in enumerate(payload["variants"])]
        primary_by_name = {v.name: v for v in variants}
        strata = _parse_strata(
            raw_strata, primary_metric=primary_metric, primary_by_name=primary_by_name
        )

    raw_guardrails = payload.get("guardrails")
    if raw_guardrails is not None and not isinstance(raw_guardrails, list):
        raise ValueError("'guardrails' must be a list.")

    guardrails: list[GuardrailInput] = []
    for g_idx, row in enumerate(raw_guardrails or []):
        if not isinstance(row, dict):
            raise ValueError("Each guardrail entry must be a JSON object.")
        row = dict(row)
        g_where = _where(f"guardrails[{g_idx}]", row)
        _reject_metric_column(row, g_where)
        _check_fields(row, GuardrailInput, g_where)
        if row.get("variants") is not None:
            row["variants"] = _parse_submetric_variants(
                row["variants"],
                metric=row.get("metric"),
                primary_by_name=primary_by_name,
                label=f"Guardrail {row.get('name') or '<unnamed>'!r}",
                path=g_where,
            )
        guardrails.append(GuardrailInput(**row))

    raw_secondary = payload.get("secondary_metrics")
    if raw_secondary is not None and not isinstance(raw_secondary, list):
        raise ValueError("'secondary_metrics' must be a list.")

    secondary_metrics: list[SecondaryMetricInput] = []
    for m_idx, row in enumerate(raw_secondary or []):
        if not isinstance(row, dict):
            raise ValueError("Each secondary_metrics entry must be a JSON object.")
        _reject_metric_column(row, _where(f"secondary_metrics[{m_idx}]", row))
        unknown_keys = sorted(
            set(row) - {"name", "metric", "variants", "sequential_tau", "quantile"}
        )
        if unknown_keys:
            raise ValueError(
                f"Secondary metric entry has unknown field(s): {', '.join(unknown_keys)}."
            )
        s_name, s_metric = row["name"], row["metric"]
        s_variants = _parse_submetric_variants(
            row["variants"],
            metric=s_metric,
            primary_by_name=primary_by_name,
            label=f"Secondary metric {s_name!r}",
            path=_where(f"secondary_metrics[{m_idx}]", row),
        )
        secondary_metrics.append(
            SecondaryMetricInput(
                s_name, s_metric, s_variants, row.get("sequential_tau"), row.get("quantile")
            )
        )

    expected_split = payload.get("expected_split")
    if isinstance(expected_split, dict):
        expected_split = strip_name_keys(expected_split)

    decision_policy_payload = payload.get("decision_policy")
    method = payload.get("method") or "bayesian"
    raw_interpretation = payload.get("input_interpretation") or {}
    carriers: dict[str, Any] = {}
    if isinstance(raw_interpretation, dict):
        if "bootstrap_ci" in raw_interpretation and not isinstance(
            raw_interpretation["bootstrap_ci"], RowBootstrapCI
        ):
            raise ValueError(
                "'input_interpretation.bootstrap_ci' is computed by --bootstrap-samples from "
                "row-level ARPU data and cannot be supplied in JSON; remove it."
            )
        for key, (carrier_type, _) in _INTERNAL_CARRIERS.items():
            if key in raw_interpretation:
                if not isinstance(raw_interpretation[key], carrier_type):
                    raise _reserved_key_error(key)
                carriers[key] = raw_interpretation[key]
        input_interpretation = _public_interpretation(raw_interpretation)
    else:
        input_interpretation = raw_interpretation
    cross_fit_cuped: CrossFitCupedPayload | None = carriers.get("_cuped_cross_fit")
    for key in ("_arpu_row_moments", "_ratio_row_moments"):
        moments = carriers.get(key)
        if moments is not None:
            _attach_centred_sums(variants, moments, moments.arms)
            for stratum in strata:
                _attach_centred_sums(
                    stratum.variants, moments, moments.strata.get(stratum.name, {})
                )
    metric_moments: RowMetricMomentsPayload | None = carriers.get("_metric_row_moments")
    if metric_moments is not None:
        lists = {"guardrails": guardrails, "secondary_metrics": secondary_metrics}
        for (key, index), moments in metric_moments.metrics.items():
            _attach_centred_sums(lists[key][index].variants or [], moments, moments.arms)
    _reject_unused_sampling_settings(
        payload, method, input_interpretation, cross_fit_cuped=cross_fit_cuped
    )

    decision_policy = DecisionPolicy()
    if decision_policy_payload is not None:
        if not isinstance(decision_policy_payload, dict):
            raise ValueError("'decision_policy' must be a JSON object.")
        unknown_policy = sorted(set(decision_policy_payload) - _DECISION_POLICY_KEYS)
        if unknown_policy:
            hint = (
                " Put threshold fields directly in decision_policy, not under 'thresholds' "
                "(that nesting is the output shape, analysis_settings.decision_policy)."
                if "thresholds" in unknown_policy
                else ""
            )
            raise ValueError(
                f"Unknown decision_policy field(s): {', '.join(map(str, unknown_policy))}. "
                f"Expected any of: {', '.join(sorted(_DECISION_POLICY_KEYS))}.{hint}"
            )
        if method != "bayesian":
            unused = [
                f"decision_policy.{k}"
                for k in BAYESIAN_POLICY_KEYS
                if decision_policy_payload.get(k) is not None
            ]
            if unused:
                raise ValueError(
                    f"{', '.join(unused)} only {'applies' if len(unused) == 1 else 'apply'} "
                    f"when method is 'bayesian'; remove {'it' if len(unused) == 1 else 'them'} "
                    f"for method '{method}'."
                )
        enabled = decision_policy_payload.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"decision_policy.enabled must be true or false, got {enabled!r}.")
        if enabled:
            thresholds = (
                _parse_thresholds(decision_policy_payload) if method == "bayesian" else None
            )
            decision_policy = DecisionPolicy(
                enabled=True,
                thresholds=thresholds,
                source="decision_policy",
                must_not_break_strata=_parse_must_not_break_strata(
                    decision_policy_payload.get("must_not_break_strata"), strata
                ),
            )

    samples = _as_int_if_integral(payload.get("samples"))
    random_seed = _as_int_if_integral(payload.get("random_seed"))
    experiment_name = payload.get("experiment_name")
    if experiment_name is not None and not isinstance(experiment_name, str):
        raise ValueError(f"experiment_name must be a string, got {type(experiment_name).__name__}.")
    look_id = _validate_look_id(payload.get("look_id"))
    priors = _parse_priors(payload.get("priors"))
    lower_is_better = payload.get("primary_direction") == "decrease"
    rope = _parse_rope(payload.get("rope"), field_name="rope", lower_is_better=lower_is_better)
    relative_rope = _parse_rope(
        payload.get("relative_rope"),
        field_name="relative_rope",
        lower_is_better=lower_is_better,
    )
    return AnalysisInput(
        experiment_name=experiment_name or "experiment",
        method=method,
        variants=variants,
        primary_metric=primary_metric,
        primary_direction=(
            "increase" if payload.get("primary_direction") is None else payload["primary_direction"]
        ),
        alpha=0.05 if payload.get("alpha") is None else payload["alpha"],
        sequential_tau=payload.get("sequential_tau"),
        quantile=payload.get("quantile"),
        correction=payload.get("correction"),
        guardrails=guardrails,
        secondary_metrics=secondary_metrics,
        secondary_correction=payload.get("secondary_correction"),
        decision_policy=decision_policy,
        random_seed=DEFAULT_RANDOM_SEED if random_seed is None else random_seed,
        samples=DEFAULT_SAMPLES if samples is None else samples,
        input_interpretation=input_interpretation,
        expected_split=expected_split,
        look_id=look_id,
        priors=priors,
        rope=rope,
        relative_rope=relative_rope,
        non_inferiority_margin=payload.get("non_inferiority_margin"),
        planned_n_total=_as_int_if_integral(payload.get("planned_n_total")),
        strata=strata,
        covariate_names=payload.get("covariate_names"),
        cross_fit_cuped=cross_fit_cuped,
        cuped_row_moments=carriers.get("_cuped_row_moments"),
        winsorization=carriers.get("_winsorization"),
        stopped_arms=_parse_stopped_arms(payload.get("stopped_arms")),
    )


def _parse_stopped_arms(raw: Any) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list) or not all(isinstance(n, str) and n.strip() for n in raw):
        raise ValueError(f"stopped_arms must be a list of treatment names, got {raw!r}.")
    return list(dict.fromkeys(variant_name(n) for n in raw))


def _check_quantile_values(variant: VariantInput, label: str) -> None:
    values = variant.values
    what = f"{label}values for {variant.name}"
    if not isinstance(values, list) or not values:
        raise ValueError(
            f"{label}quantile metric requires a non-empty 'values' list for {variant.name}."
        )
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
        raise ValueError(f"{what} must all be numbers.")
    try:
        arr = np.asarray(values, dtype=float)
    except OverflowError:
        raise ValueError(f"{what} include an integer too large for a float.") from None
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f"{what} must all be finite.")
    check_aggregate_magnitude(float(np.max(np.abs(arr))), f"The largest of the {what}")
    if variant.visitors != len(values):
        raise ValueError(
            f"{label}visitors is {variant.visitors} but there are {len(values)} values for "
            f"{variant.name}; omit visitors, which defaults to the number of values."
        )


def _validate_quantile_level(
    metric: str,
    quantile: object,
    method: str,
    variants: list[VariantInput],
    label: str = "",
) -> None:
    prefix = f"{label}: " if label else ""
    if metric != "quantile":
        if quantile is not None:
            raise ValueError(f"{prefix}'quantile' only applies to metric 'quantile'.")
        return
    if quantile is None:
        where = "" if label else " (--quantile on the command line)"
        raise ValueError(
            f"{prefix}metric 'quantile' requires 'quantile'{where}, the level in (0, 1) "
            "(0.95 for a p95, 0.5 for the median)."
        )
    if not _is_finite_number(quantile) or not 0 < quantile < 1:
        raise ValueError(f"{prefix}quantile must be a number in (0, 1), got {quantile!r}.")
    if method != "fixed":
        raise ValueError(
            f"{prefix}quantile metrics support method 'fixed' only, got {method!r}. Pass "
            "--method fixed (or method: 'fixed'), and analyze the data once, at the planned end."
        )
    for variant in variants:
        quantile_and_variance(
            variant.values, float(quantile), label=f"{label or 'Primary metric'} ({variant.name})"
        )


def _validate_variant_metrics(variants: list[VariantInput], metric: str, label: str) -> None:
    if not isinstance(metric, str) or metric not in SUPPORTED_METRICS:
        raise ValueError(f"{label} metric must be {_METRICS_TEXT}, got {metric!r}.")
    for variant in variants:
        if metric != "quantile" and variant.values is not None:
            raise ValueError(
                f"{label}: 'values' only applies to metric 'quantile' ({variant.name})."
            )
        _check_variant_fields(variant, f"{label}: ")
        if variant.visitors <= 0:
            raise ValueError(f"{label}: visitors must be positive for {variant.name}.")
        _check_counts(variant, f"{label}: ")
        if metric == "conversion_rate":
            if isinstance(variant.conversions, bool) or variant.conversions < 0:
                raise ValueError(f"{label}: conversions must be non-negative for {variant.name}.")
            if variant.conversions > variant.visitors:
                raise ValueError(
                    f"{label}: conversions cannot exceed visitors for {variant.name}. "
                    "This usually means the success metric is not binary per denominator unit."
                )
        elif metric == "arpu":
            if variant.revenue_sum is None or variant.revenue_sum_squares is None:
                raise ValueError(
                    f"{label}: ARPU requires revenue_sum and revenue_sum_squares for {variant.name}."
                )
            _check_revenue_sums(variant, f"{label}: ")
        elif metric == "quantile":
            _check_quantile_values(variant, f"{label}: ")
        else:
            values = [getattr(variant, f) for f in _RATIO_FIELDS]
            missing = [f for f, val in zip(_RATIO_FIELDS, values, strict=True) if val is None]
            if missing:
                raise ValueError(
                    f"{label}: ratio metric requires {', '.join(missing)} for {variant.name}."
                )
            validate_ratio_aggregates(variant.visitors, *values, label=f"{label} ({variant.name})")
    if metric == "arpu":
        _check_arpu_comparisons(variants, f"{label}: ")
    elif metric == "ratio":
        _check_ratio_comparisons(variants, f"{label}: ")


def _resolve_submetric_variants(
    primary_variants: list[VariantInput],
    sub_variants: list[VariantInput],
    metric: str,
    label: str,
) -> tuple[list[VariantInput], VariantInput, list[VariantInput]]:
    primary_names = [v.name for v in primary_variants]
    if len(set(primary_names)) != len(primary_names):
        raise ValueError(f"{label} cannot be matched when primary variant names are not unique.")

    sub_names = [v.name for v in sub_variants]
    if len(set(sub_names)) != len(sub_names):
        raise ValueError(f"{label} contains duplicate variant names.")
    check_distinct_arms(sub_names)

    primary_set = set(primary_names)
    sub_set = set(sub_names)
    if sub_set != primary_set:
        check_distinct_arms(list(dict.fromkeys([*primary_names, *sub_names])))
    unknown = sorted(sub_set - primary_set)
    if unknown:
        raise ValueError(
            f"{label} contains unknown variant(s): {', '.join(unknown)}. "
            f"Expected: {', '.join(primary_names)}."
        )
    missing = [name for name in primary_names if name not in sub_set]
    if missing:
        raise ValueError(f"{label} is missing variant(s): {', '.join(missing)}.")

    sub_by_name = {v.name: v for v in sub_variants}
    ordered = [replace(sub_by_name[p.name], is_control=p.is_control) for p in primary_variants]
    for variant in ordered:
        _reject_submetric_cuped_fields(
            [k for k in _CUPED_FIELDS if getattr(variant, k) is not None],
            label,
            variant.name,
        )
    _validate_variant_metrics(ordered, metric, label)
    return ordered, *_split_arms(ordered)


def _validate_sequential_tau(value: object, method: str, label: str = "") -> None:
    if value is None:
        return
    prefix = f"{label}: " if label else ""
    if not _is_finite_number(value) or value <= 0:
        raise ValueError(f"{prefix}sequential_tau must be positive and finite, got {value!r}.")
    if method != "sequential":
        raise ValueError(f"{prefix}sequential_tau only applies when method is 'sequential'.")


def _validate_guardrail_item(inp: AnalysisInput, item: GuardrailInput) -> None:
    if not isinstance(item.name, str) or not item.name.strip():
        raise ValueError("Guardrail 'name' must be a non-empty string.")
    label = f"Guardrail {item.name!r}"
    if not isinstance(item.direction, str):
        raise ValueError(
            f"guardrail direction must be 'increase' or 'decrease' for {item.name}, "
            f"got {item.direction!r}."
        )
    direction = item.direction.lower().strip()
    if direction not in {"increase", "decrease"}:
        raise ValueError(f"guardrail direction must be 'increase' or 'decrease' for {item.name}.")
    if not _is_finite_number(item.max_relative_change) or item.max_relative_change < 0:
        raise ValueError(f"{label}: max_relative_change must be a finite non-negative number.")

    if item.variants is not None:
        if item.control is not None or item.treatment is not None:
            raise ValueError(
                f"{label}: statistical guardrail cannot specify both 'variants' and scalar "
                "'control'/'treatment'."
            )
        if item.metric is None:
            raise ValueError(
                f"{label}: statistical guardrail with 'variants' requires 'metric' "
                f"({_METRICS_TEXT})."
            )
        _validate_sequential_tau(item.sequential_tau, inp.method, label)
        if item.test is not None and item.test not in GUARDRAIL_TESTS:
            raise ValueError(
                f"{label}: 'test' must be 'harm' or 'non_inferiority', got {item.test!r}."
            )
        if (
            item.test == "non_inferiority"
            and item.metric == "conversion_rate"
            and direction == "increase"
            and item.max_relative_change >= 1
        ):
            raise ValueError(
                f"{label}: a non-inferiority conversion guardrail with direction 'increase' "
                "needs max_relative_change below 1; a fall of 100% or more leaves nothing to "
                "rule out."
            )
        ordered, _, _ = _resolve_submetric_variants(inp.variants, item.variants, item.metric, label)
        _validate_quantile_level(item.metric, item.quantile, inp.method, ordered, label)
    else:
        if item.metric is not None:
            raise ValueError(f"{label}: 'metric' requires 'variants' for a statistical guardrail.")
        if item.quantile is not None:
            raise ValueError(
                f"{label}: 'quantile' requires 'variants' for a statistical guardrail."
            )
        if item.sequential_tau is not None:
            raise ValueError(
                f"{label}: 'sequential_tau' requires 'variants' for a statistical guardrail."
            )
        if item.test is not None:
            raise ValueError(f"{label}: 'test' requires 'variants' for a statistical guardrail.")
        if item.control is None or item.treatment is None:
            raise ValueError(
                f"{label}: threshold guardrail requires numeric 'control' and 'treatment'."
            )
        for field_name in ("control", "treatment"):
            if not _is_finite_number(getattr(item, field_name)):
                raise ValueError(f"{label}: {field_name} must be a finite number.")


def _validate_priors(inp: AnalysisInput) -> None:
    if inp.priors is None:
        return
    if inp.method != "bayesian":
        raise ValueError(
            f"priors only apply when method is 'bayesian'; remove them for method '{inp.method}'."
        )
    if not isinstance(inp.priors, BayesianPriors):
        raise ValueError("'priors' must be a BayesianPriors instance.")
    if inp.priors.beta is None and inp.priors.nig is None:
        raise ValueError("'priors' cannot be empty; specify 'beta' or 'nig'.")

    if inp.priors.beta is not None:
        if not isinstance(inp.priors.beta, BetaPrior):
            raise ValueError("'priors.beta' must be a BetaPrior instance.")
        _require_pseudo_count(inp.priors.beta.alpha_prior, "priors.beta.alpha_prior")
        _require_pseudo_count(inp.priors.beta.beta_prior, "priors.beta.beta_prior")

    if inp.priors.nig is not None:
        if not isinstance(inp.priors.nig, NigPrior):
            raise ValueError("'priors.nig' must be a NigPrior instance.")
        _require_finite_float(inp.priors.nig.mu0, "priors.nig.mu0")
        _require_pseudo_count(inp.priors.nig.kappa0, "priors.nig.kappa0")
        _require_pseudo_count(inp.priors.nig.alpha0, "priors.nig.alpha0")
        _require_finite_float(inp.priors.nig.beta0, "priors.nig.beta0", positive=True)

    if _has_cuped(inp.variants):
        if inp.priors.beta is not None:
            raise ValueError(
                "CUPED-adjusted Bayesian analysis uses a Normal-Inverse-Gamma model "
                "('priors.nig'), not a Beta prior ('priors.beta')."
            )
    elif inp.primary_metric == "conversion_rate":
        if inp.priors.nig is not None:
            raise ValueError(
                "Bayesian conversion_rate analysis uses a Beta prior ('priors.beta'), "
                "not a Normal-Inverse-Gamma prior ('priors.nig')."
            )
    elif inp.primary_metric == "arpu":
        if inp.priors.beta is not None:
            raise ValueError(
                "Bayesian ARPU analysis uses a Normal-Inverse-Gamma prior ('priors.nig'), "
                "not a Beta prior ('priors.beta')."
            )
    else:
        raise ValueError(
            "Custom Bayesian priors are not supported for 'ratio' metrics because Bayesian "
            "ratio mode uses an asymptotic Delta-method normal approximation."
        )


def _validate_rope(inp: AnalysisInput) -> None:
    if inp.rope is not None and inp.relative_rope is not None:
        raise ValueError("Specify either 'rope' or 'relative_rope', not both.")
    for field_name, bounds in (("rope", inp.rope), ("relative_rope", inp.relative_rope)):
        _parse_rope(bounds, field_name=field_name, lower_is_better=inp.lower_is_better)
    if inp.relative_rope is not None and inp.method == "group-sequential":
        raise ValueError(
            "relative_rope requires relative confidence intervals, which 'group-sequential' "
            "analysis does not compute yet; use absolute 'rope'."
        )
    if inp.relative_rope is not None and inp.strata and inp.method != "bayesian":
        raise ValueError(
            "relative_rope requires relative confidence intervals, which stratified "
            f"'{inp.method}' analysis does not compute yet; use absolute 'rope' or method 'bayesian'."
        )


def non_inferiority_conflict(
    *, method: str, correction: str, strata: str | None, rope: bool, cli: bool
) -> str | None:
    """Why a non-inferiority margin cannot run with these settings, or None when it can."""
    name = "--non-inferiority-margin" if cli else "non_inferiority_margin"
    if method not in {"fixed", "sequential"}:
        allowed, other = (
            ("--method fixed or sequential", f"--method {method}")
            if cli
            else ("method 'fixed' or 'sequential'", f"method '{method}'")
        )
        return (
            f"{name} only applies to {allowed}, not {other}: the non-inferiority test is built "
            "on their relative confidence intervals only."
        )
    if strata is not None:
        return f"{name} cannot be combined with {strata} (stratified analysis)."
    if correction in {"holm", "bh", "ebh"}:
        what = f"--correction {correction}" if cli else f"correction '{correction}'"
        return (
            f"{name} cannot be combined with {what}: its intervals are Bonferroni, so the "
            "verdict would carry the wrong label. Use bonferroni or none."
        )
    if rope:
        what = "--rope or --relative-rope" if cli else "rope or relative_rope"
        return f"{name} cannot be combined with {what}."
    return None


def _validate_non_inferiority(inp: AnalysisInput) -> None:
    margin = inp.non_inferiority_margin
    if margin is None:
        return
    if not _is_finite_number(margin) or not 0.0 < margin < 1.0:
        raise ValueError(
            "non_inferiority_margin is a relative margin, a fraction of the control strictly "
            f"between 0 and 1 (e.g. 0.02 for 2%), got {margin!r}."
        )
    conflict = non_inferiority_conflict(
        method=inp.method,
        correction=effective_correction(inp),
        strata="strata" if inp.strata else None,
        rope=inp.rope is not None or inp.relative_rope is not None,
        cli=False,
    )
    if conflict is not None:
        raise ValueError(conflict)


def _validate_primary_direction(inp: AnalysisInput) -> None:
    if inp.primary_direction not in DIRECTIONS:
        raise ValueError(
            f"primary_direction must be 'increase' or 'decrease', got {inp.primary_direction!r}."
        )


def stopped_arms_conflict(*, method: str, correction: str, cli: bool) -> str | None:
    """Why no arm can be stopped under these settings, or None when one can."""
    name = "--stopped-arm" if cli else "stopped_arms"
    if method == "bayesian":
        return (
            f"{name} does not apply to method 'bayesian', which carries no evidence between looks "
            "and rejects a changed set of arms: analyze the remaining arms with a new state file."
        )
    if method == "fixed":
        return (
            f"{name} does not apply to method 'fixed', which has one look. Use 'sequential' or "
            "'group-sequential'."
        )
    if correction in {"bh", "ebh"}:
        return (
            f"{name} cannot be combined with correction '{correction}', whose guarantee covers "
            "the rejections of one look only. It needs none, bonferroni or holm."
        )
    return None


def _validate_stopped_arms(inp: AnalysisInput) -> None:
    if inp.stopped_arms:
        conflict = stopped_arms_conflict(
            method=inp.method, correction=effective_correction(inp), cli=False
        )
        if conflict is not None:
            raise ValueError(conflict)


def _validate_planned_n_total(inp: AnalysisInput) -> None:
    planned = inp.planned_n_total
    if planned is None:
        return
    if not _is_integer(planned) or planned < 2:
        raise ValueError(f"planned_n_total must be a whole number >= 2, got {planned!r}.")
    if inp.method not in {"fixed", "bayesian"}:
        raise ValueError(
            "planned_n_total only applies when method is 'fixed' or 'bayesian', which decide "
            f"once at a planned sample size, not method '{inp.method}'. Remove it."
        )


def _ordered_stratum_variants(
    primary_variants: list[VariantInput],
    stratum: StratumInput,
    primary_by_name: dict[str, VariantInput] | None = None,
) -> list[VariantInput]:
    p_map = (
        primary_by_name if primary_by_name is not None else {v.name: v for v in primary_variants}
    )
    s_map = {v.name: v for v in stratum.variants}
    ordered: list[VariantInput] = []
    for p in primary_variants:
        sv = s_map[p.name]
        share = sv.expected_share if sv.expected_share is not None else p_map[p.name].expected_share
        ordered.append(replace(sv, is_control=p.is_control, expected_share=share))
    return ordered


def stratum_expected_split(
    inp: AnalysisInput, stratum: StratumInput
) -> list[float] | dict[str, float] | None:
    return inp.expected_split if stratum.expected_split is None else stratum.expected_split


def pooled_expected_split(inp: AnalysisInput) -> list[float] | dict[str, float] | None:
    """The split the pooled counts should show: with a split per stratum, their mean weighted by
    each stratum's visitors.
    """
    if not inp.strata or inp.strata[0].expected_split is None:
        return inp.expected_split
    mixture = dict.fromkeys((v.name for v in inp.variants), 0.0)
    total = sum(v.visitors for v in inp.variants)
    for stratum in inp.strata:
        weight = sum(v.visitors for v in stratum.variants) / total
        shares = resolve_expected_proportions(stratum.variants, stratum.expected_split)
        for variant, share in zip(stratum.variants, shares, strict=True):
            mixture[variant.name] += weight * share
    return mixture


def split_differs_by_stratum(inp: AnalysisInput) -> bool:
    """Whether the strata ran at different splits, which confounds every pooled estimate."""
    if not inp.strata or inp.strata[0].expected_split is None:
        return False
    first, *rest = (
        dict(
            zip(
                (v.name for v in s.variants),
                resolve_expected_proportions(s.variants, s.expected_split),
                strict=True,
            )
        )
        for s in inp.strata
    )
    return any(
        not math.isclose(share, first[name], rel_tol=1e-9)
        for other in rest
        for name, share in other.items()
    )


def _validate_stratum_splits(inp: AnalysisInput) -> None:
    without = [s.name for s in inp.strata if s.expected_split is None]
    if len(without) == len(inp.strata):
        return
    if without:
        raise ValueError(
            "'expected_split' must be set on every stratum or none; missing for: "
            f"{', '.join(map(repr, without))}."
        )
    if inp.expected_split is not None or any(v.expected_share is not None for v in inp.variants):
        raise ValueError(
            "Strata with their own 'expected_split' cannot be combined with a top-level "
            "'expected_split' or 'expected_share'. Use only one."
        )
    if not split_differs_by_stratum(inp):
        return
    pooled = [
        name
        for name, items in (
            ("guardrails", inp.guardrails),
            ("secondary_metrics", inp.secondary_metrics),
        )
        if items
    ]
    if pooled:
        raise ValueError(
            f"{' and '.join(pooled)} cannot be combined with strata whose 'expected_split' "
            "differs: they hold totals pooled over the strata, which confound the treatment with "
            "the stratum. Run each of those metrics as its own stratified analysis."
        )


def _validate_strata(inp: AnalysisInput) -> None:
    if not inp.strata:
        return
    if len(inp.strata) < 2:
        raise ValueError("Stratified analysis requires at least 2 strata.")
    if _has_cuped(inp.variants) or any(_has_cuped(s.variants) for s in inp.strata):
        raise ValueError("Stratified analysis cannot be combined with CUPED covariates.")

    primary_names = [v.name for v in inp.variants]
    if len(set(primary_names)) != len(primary_names):
        raise ValueError("Stratified analysis requires unique primary variant names.")
    primary_set = set(primary_names)
    primary_by_name = {v.name: v for v in inp.variants}

    for stratum in inp.strata:
        if not isinstance(stratum.name, str) or not stratum.name.strip():
            raise ValueError("Each stratum 'name' must be a non-empty string.")
    check_distinct_strata([stratum.name for stratum in inp.strata])

    per_stratum_maps: list[dict[str, VariantInput]] = []
    for stratum in inp.strata:
        s_names = [v.name for v in stratum.variants]
        if len(set(s_names)) != len(s_names):
            raise ValueError(f"Stratum {stratum.name!r} contains duplicate variant names.")
        check_distinct_arms(s_names)
        s_set = set(s_names)
        if s_set != primary_set:
            check_distinct_arms(list(dict.fromkeys([*primary_names, *s_names])))
        unknown = sorted(s_set - primary_set)
        if unknown:
            raise ValueError(
                f"Stratum {stratum.name!r} contains unknown variant(s): {', '.join(unknown)}. "
                f"Expected: {', '.join(primary_names)}."
            )
        missing = [name for name in primary_names if name not in s_set]
        if missing:
            raise ValueError(
                f"Stratum {stratum.name!r} is missing variant(s): {', '.join(missing)}."
            )

        s_map = {v.name: v for v in stratum.variants}
        for p in inp.variants:
            sv = s_map[p.name]
            if sv.is_control != p.is_control:
                raise ValueError(
                    f"Stratum {stratum.name!r} variant {p.name!r} has "
                    f"is_control={sv.is_control}, which disagrees with primary variant "
                    f"is_control={p.is_control}."
                )
            if (
                sv.expected_share is not None
                and p.expected_share is not None
                and sv.expected_share != p.expected_share
            ):
                raise ValueError(
                    f"Stratum {stratum.name!r} variant {p.name!r} has "
                    f"expected_share={sv.expected_share}, which disagrees with primary variant "
                    f"expected_share={p.expected_share}. " + _STRATUM_SPLIT_HINT
                )

        ordered = _ordered_stratum_variants(inp.variants, stratum, primary_by_name)
        _validate_variant_metrics(ordered, inp.primary_metric, f"Stratum {stratum.name!r}")
        resolve_expected_proportions(ordered, stratum_expected_split(inp, stratum))
        per_stratum_maps.append(s_map)

    _validate_stratum_splits(inp)
    _reject_rollup_strata(inp.strata, per_stratum_maps, inp.variants)

    for p in inp.variants:
        matching = [m[p.name] for m in per_stratum_maps]
        vis_sum = sum(v.visitors for v in matching)
        if vis_sum != p.visitors:
            raise ValueError(
                f"Top-level variant {p.name!r} visitors ({p.visitors}) does not match "
                f"sum across strata ({vis_sum})."
            )
        conv_sum = sum(v.conversions for v in matching)
        if (
            inp.primary_metric == "conversion_rate" or p.conversions != 0 or conv_sum != 0
        ) and conv_sum != p.conversions:
            raise ValueError(
                f"Top-level variant {p.name!r} conversions ({p.conversions}) does not match "
                f"sum across strata ({conv_sum})."
            )
        for field_name in _STRATUM_ADDITIVE_FLOAT_FIELDS:
            top_val = getattr(p, field_name)
            s_vals = [getattr(v, field_name) for v in matching]
            if top_val is None and all(val is None for val in s_vals):
                continue
            if top_val is None or any(val is None for val in s_vals):
                raise ValueError(
                    f"Variant {p.name!r}: field '{field_name}' must be present on both top-level "
                    "variant and all strata, or omitted from all."
                )
            if not _is_finite_number(top_val) or any(not _is_finite_number(val) for val in s_vals):
                raise ValueError(
                    f"Variant {p.name!r}: field '{field_name}' must be finite across top-level "
                    "variant and all strata."
                )
            summed = float(sum(s_vals))
            top_f = float(top_val)
            scale = max(abs(top_f), abs(summed), sum(abs(float(val)) for val in s_vals))
            mismatch = top_f != 0.0 if scale == 0.0 else abs(top_f - summed) > 1e-6 * scale
            if mismatch:
                raise ValueError(
                    f"Top-level variant {p.name!r} {field_name} ({top_f}) does not match "
                    f"sum across strata ({summed})."
                )


def validate_input(inp: AnalysisInput) -> None:
    if len(inp.variants) == 1 and inp.stopped_arms:
        raise ValueError(
            "Stopping every treatment leaves nothing to test: the verdicts are in the state file."
        )
    if not inp.variants or len(inp.variants) < 2:
        raise ValueError("At least 2 variants are required.")

    for variant in inp.variants:
        _check_variant_fields(variant, "")
    names = [v.name for v in inp.variants]
    check_distinct_arms(names)

    controls = [v for v in inp.variants if v.is_control]
    if len(controls) != 1:
        raise ValueError("Exactly one variant must have is_control=true.")

    for variant in inp.variants:
        if variant.visitors <= 0:
            raise ValueError(f"visitors must be positive for {variant.name}.")
        _check_counts(variant, "")
        if variant.conversions < 0:
            raise ValueError(f"conversions must be non-negative for {variant.name}.")
        if variant.conversions > variant.visitors:
            raise ValueError(
                f"conversions cannot exceed visitors for {variant.name}. "
                "This usually means the success metric is not binary per denominator unit "
                "(for example total clicks per visit instead of visits with at least one click)."
            )

    _reject_rollup_variants(inp)
    resolve_expected_proportions(inp.variants, inp.expected_split)

    if not _is_finite_number(inp.alpha):
        raise ValueError(f"alpha must be a number in (0, 1), got {inp.alpha!r}.")
    if inp.alpha <= 0 or inp.alpha >= 1:
        raise ValueError("alpha must be in (0, 1).")
    check_alpha_floor(inp.alpha)

    if not _is_integer(inp.samples):
        raise ValueError(f"samples must be a positive integer, got {inp.samples!r}.")
    if inp.method == "bayesian" and inp.samples < MIN_POSTERIOR_SAMPLES:
        raise ValueError(
            f"samples={inp.samples:,} is below the minimum of {MIN_POSTERIOR_SAMPLES:,} "
            "posterior draws; fewer draws make probabilities and credible intervals too "
            "noisy to decide on."
        )
    if inp.samples <= 0:
        raise ValueError("samples must be positive.")
    if not _is_integer(inp.random_seed) or inp.random_seed < 0:
        raise ValueError(f"random_seed must be a non-negative integer, got {inp.random_seed!r}.")
    if inp.strata:
        n_strata, n_treatments = len(inp.strata), len(inp.variants) - 1
        contrasts = n_strata * (n_strata - 1) // 2 * n_treatments
        if contrasts > MAX_INTERACTION_CONTRASTS:
            raise ValueError(
                f"{n_strata:,} strata and {n_treatments} treatment(s) give {contrasts:,} pairwise "
                f"interaction contrasts, over the limit of {MAX_INTERACTION_CONTRASTS:,}. Merge "
                "strata into fewer, broader segments such as platform or country."
            )
    if inp.method == "bayesian" and inp.samples * len(inp.variants) > MAX_POSTERIOR_DRAWS:
        limit = MAX_POSTERIOR_DRAWS // len(inp.variants)
        raise ValueError(
            f"samples={inp.samples:,} across {len(inp.variants)} variants exceeds the "
            f"{MAX_POSTERIOR_DRAWS:,} posterior-draw memory limit; use at most {limit:,}. "
            "The default of 50,000 already keeps Monte Carlo error well below 1 percentage point."
        )
    if (
        inp.method == "bayesian"
        and inp.strata
        and inp.samples * len(inp.variants) * len(inp.strata) > MAX_POSTERIOR_DRAWS
    ):
        limit = MAX_POSTERIOR_DRAWS // (len(inp.variants) * len(inp.strata))
        raise ValueError(
            f"samples={inp.samples:,} across {len(inp.variants)} variants and "
            f"{len(inp.strata)} strata exceeds the {MAX_POSTERIOR_DRAWS:,} posterior-draw "
            f"memory limit; use at most {limit:,}."
        )

    if inp.method not in _METHODS:
        raise ValueError("method must be 'bayesian', 'sequential', 'fixed', or 'group-sequential'.")
    _validate_sequential_tau(inp.sequential_tau, inp.method)
    _validate_correction(inp.method, inp.correction)
    _validate_secondary_correction(inp.method, inp.secondary_correction)
    if inp.method == "group-sequential":
        _validate_group_sequential_scope(inp)
    if inp.primary_metric not in SUPPORTED_METRICS:
        raise ValueError(f"primary_metric must be {_METRICS_TEXT}.")
    _validate_primary_direction(inp)
    _validate_priors(inp)
    _validate_rope(inp)
    _validate_non_inferiority(inp)
    _validate_planned_n_total(inp)
    _validate_stopped_arms(inp)

    if inp.method == "bayesian" and inp.decision_policy.enabled:
        if inp.decision_policy.thresholds is None:
            raise ValueError(
                "Bayesian decision policy is enabled but thresholds were not provided."
            )
        thresholds = inp.decision_policy.thresholds
        prob = thresholds.bayes_prob_beats_control
        if not _is_finite_number(prob) or not 0 < prob < 1:
            raise ValueError("bayes_prob_beats_control must be in (0, 1).")
        if (
            thresholds.max_expected_loss is not None
            and thresholds.max_relative_expected_loss is not None
        ):
            raise ValueError(
                "Specify either max_expected_loss or max_relative_expected_loss, not both."
            )
        for name in ("max_expected_loss", "max_relative_expected_loss"):
            value = getattr(thresholds, name)
            if value is not None and (not _is_finite_number(value) or value < 0):
                raise ValueError(f"{name} must be non-negative and finite, got {value!r}.")

    if inp.primary_metric == "arpu":
        for variant in inp.variants:
            if variant.revenue_sum is None or variant.revenue_sum_squares is None:
                raise ValueError(
                    f"ARPU requires revenue_sum and revenue_sum_squares for {variant.name}."
                )
            _check_revenue_sums(variant, "")
        _check_arpu_comparisons(inp.variants, "")
    elif inp.primary_metric == "ratio":
        _validate_variant_metrics(inp.variants, "ratio", "Primary metric")
    elif inp.primary_metric == "quantile":
        _validate_variant_metrics(inp.variants, "quantile", "Primary metric")
        if inp.strata:
            raise ValueError("Stratified analysis does not support primary_metric 'quantile'.")
        if _has_cuped(inp.variants):
            raise ValueError("CUPED covariate fields do not apply to primary_metric 'quantile'.")
        quantile_decision_fields = [
            field
            for field, active in (
                ("non_inferiority_margin", inp.non_inferiority_margin is not None),
                ("rope", inp.rope is not None),
                ("relative_rope", inp.relative_rope is not None),
                ("decision_policy.enabled", inp.decision_policy.enabled),
            )
            if active
        ]
        if quantile_decision_fields:
            joined = ", ".join(quantile_decision_fields)
            verb = "does not" if len(quantile_decision_fields) == 1 else "do not"
            omit = (
                f"Omit {quantile_decision_fields[0]}"
                if len(quantile_decision_fields) == 1
                else "Omit them"
            )
            reason = (
                "abwise has no recommendation for a quantile. "
                if inp.lower_is_better
                else "quantile metrics have no direction, so directional decision rules would "
                "invert lower-is-better metrics. "
            )
            raise ValueError(
                f"{joined} {verb} apply to primary_metric 'quantile': {reason}"
                f"{omit} to get the quantile estimate and interval, or use a statistical "
                "quantile guardrail with direction 'decrease'."
            )
    for variant in inp.variants:
        if inp.primary_metric != "quantile" and variant.values is not None:
            raise ValueError(
                f"'values' only applies to primary_metric 'quantile' ({variant.name})."
            )
    _validate_quantile_level(inp.primary_metric, inp.quantile, inp.method, inp.variants)

    _validate_strata(inp)

    if inp.covariate_names is not None and not _has_cuped(inp.variants):
        raise ValueError("covariate_names requires CUPED covariate fields on variants.")
    if inp.cross_fit_cuped is not None:
        if not isinstance(inp.cross_fit_cuped, CrossFitCupedPayload):
            raise ValueError("Invalid cross-fitted CUPED payload.")
        if not _has_cuped(inp.variants):
            raise ValueError("Cross-fitted CUPED requires CUPED covariate fields on variants.")

    if inp.cuped_row_moments is not None:
        if not isinstance(inp.cuped_row_moments, RowCupedMomentsPayload):
            raise ValueError("Invalid row-level CUPED moments.")
        if not _has_cuped(inp.variants):
            raise ValueError("Row-level CUPED moments require CUPED covariate fields on variants.")

    for item in inp.guardrails:
        _validate_guardrail_item(inp, item)

    for sec in inp.secondary_metrics:
        if not isinstance(sec.name, str) or not sec.name.strip():
            raise ValueError("Secondary metric 'name' must be a non-empty string.")
        label = f"Secondary metric {sec.name!r}"
        _validate_sequential_tau(sec.sequential_tau, inp.method, label)
        ordered, _, _ = _resolve_submetric_variants(inp.variants, sec.variants, sec.metric, label)
        _validate_quantile_level(sec.metric, sec.quantile, inp.method, ordered, label)

    _validate_look_id(inp.look_id)


def _hashed(item: Any) -> Any:
    out = asdict(item)
    for key in ("values", "quantile", "test", "expected_split", *_ROW_ONLY_FIELDS):
        if out.get(key) is None:
            out.pop(key, None)
    if isinstance(out.get("variants"), list):
        for row in out["variants"]:
            for key in ("values", *_ROW_ONLY_FIELDS):
                if row.get(key) is None:
                    row.pop(key, None)
    return out


def _hashed_metric(item: GuardrailInput | SecondaryMetricInput) -> Any:
    """``_hashed`` without centred sums, so that a metric read from a column hashes as its JSON form."""
    out = _hashed(item)
    for row in out["variants"] or []:
        for key in _ROW_ONLY_FIELDS:
            row.pop(key, None)
    return out


def compute_input_hash(inp: AnalysisInput) -> str:
    """SHA-256 of the canonical statistical input, without ``look_id``, ``input_interpretation`` and
    ``stopped_arms``.
    """
    priors_canonical: dict[str, Any] | None = None
    if inp.priors is not None:
        priors_canonical = {
            "beta": (
                {
                    "alpha_prior": float(inp.priors.beta.alpha_prior),
                    "beta_prior": float(inp.priors.beta.beta_prior),
                }
                if inp.priors.beta is not None
                else None
            ),
            "nig": (
                {
                    "mu0": float(inp.priors.nig.mu0),
                    "kappa0": float(inp.priors.nig.kappa0),
                    "alpha0": float(inp.priors.nig.alpha0),
                    "beta0": float(inp.priors.nig.beta0),
                }
                if inp.priors.nig is not None
                else None
            ),
        }
    rope_canonical = [float(inp.rope[0]), float(inp.rope[1])] if inp.rope is not None else None
    policy_canonical = asdict(inp.decision_policy)
    if not inp.decision_policy.must_not_break_strata:
        del policy_canonical["must_not_break_strata"]
    if (
        inp.decision_policy.thresholds is not None
        and inp.decision_policy.thresholds.max_expected_loss is None
        and inp.decision_policy.thresholds.max_relative_expected_loss is None
    ):
        if inp.primary_metric in {"arpu", "ratio"}:
            policy_canonical["thresholds"]["max_relative_expected_loss"] = (
                DEFAULT_MAX_RELATIVE_EXPECTED_LOSS
            )
        else:
            policy_canonical["thresholds"]["max_expected_loss"] = DEFAULT_MAX_EXPECTED_LOSS
    canonical_payload: dict[str, Any] = {
        "experiment_name": inp.experiment_name,
        "method": inp.method,
        "primary_metric": inp.primary_metric,
        "alpha": inp.alpha,
        "sequential_tau": inp.sequential_tau,
        "correction": inp.correction,
        "variants": [_hashed(v) for v in inp.variants],
        "guardrails": [_hashed_metric(g) for g in inp.guardrails],
        "secondary_metrics": [_hashed_metric(s) for s in inp.secondary_metrics],
        "expected_split": inp.expected_split,
        "decision_policy": policy_canonical,
        "samples": inp.samples,
        "random_seed": inp.random_seed,
        "priors": priors_canonical,
        "rope": rope_canonical,
    }
    if inp.secondary_correction not in (None, "per_metric"):
        canonical_payload["secondary_correction"] = inp.secondary_correction
    if inp.lower_is_better:
        canonical_payload["primary_direction"] = inp.primary_direction
    if inp.relative_rope is not None:
        canonical_payload["relative_rope"] = [float(v) for v in inp.relative_rope]
    if inp.quantile is not None:
        canonical_payload["quantile"] = inp.quantile
    if inp.non_inferiority_margin is not None:
        canonical_payload["non_inferiority_margin"] = inp.non_inferiority_margin
    if inp.planned_n_total is not None:
        canonical_payload["planned_n_total"] = inp.planned_n_total
    if inp.strata:
        canonical_payload["strata"] = [_hashed(s) for s in inp.strata]
    if inp.covariate_names is not None:
        canonical_payload["covariate_names"] = list(inp.covariate_names)
    if inp.cross_fit_cuped is not None:
        canonical_payload["cuped_cross_fit"] = {
            "folds": inp.cross_fit_cuped.folds,
            "seed": inp.cross_fit_cuped.seed,
            "arms": inp.cross_fit_cuped.arms,
        }
    if inp.cuped_row_moments is not None:
        canonical_payload["cuped_row_moments"] = asdict(inp.cuped_row_moments)
    canonical_json = json.dumps(
        canonical_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return "sha256:" + hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def _validate_correction(method: str, correction: str | None) -> None:
    if correction is None:
        return
    if not isinstance(correction, str) or correction not in CORRECTIONS:
        raise ValueError(f"correction must be one of: {', '.join(CORRECTIONS)}.")
    if method == "bayesian" and correction != "none":
        raise ValueError(
            "correction only applies when method is 'sequential' or 'fixed'; Bayesian mode "
            "reports joint multi-arm probabilities (probability_best) instead. Remove it."
        )
    if correction == "ebh" and method != "sequential":
        raise ValueError(
            "correction 'ebh' needs e-values, which only method 'sequential' produces; use "
            "'bh' for false discovery rate control with method 'fixed'."
        )
    if method == "group-sequential" and correction not in {"none", "bonferroni"}:
        raise ValueError(
            "method 'group-sequential' computes its boundaries at a per-comparison alpha, so it "
            "supports correction 'bonferroni' or 'none' only."
        )


def _validate_group_sequential_scope(inp: AnalysisInput) -> None:
    unsupported = [
        name
        for name, used in (
            ("recommendations (decision_policy.enabled)", inp.decision_policy.enabled),
            ("statistical guardrails", any(g.variants is not None for g in inp.guardrails)),
            ("secondary_metrics", bool(inp.secondary_metrics)),
            ("strata", bool(inp.strata)),
        )
        if used
    ]
    if unsupported:
        raise ValueError(
            f"method 'group-sequential' does not support {', '.join(unsupported)} yet. Remove "
            "them, or use method 'sequential', whose always-valid tests allow any number of looks "
            "(statistical guardrails and secondary_metrics can go in a second 'sequential' run "
            "with its own --state file)."
        )


SECONDARY_CORRECTIONS = ("per_metric", "bh")


def _validate_secondary_correction(method: str, secondary_correction: str | None) -> None:
    if secondary_correction is None:
        return
    if (
        not isinstance(secondary_correction, str)
        or secondary_correction not in SECONDARY_CORRECTIONS
    ):
        raise ValueError(
            f"secondary_correction must be one of: {', '.join(SECONDARY_CORRECTIONS)}."
        )
    if method == "bayesian" and secondary_correction != "per_metric":
        raise ValueError(
            "secondary_correction 'bh' only applies when method is 'sequential' or 'fixed'; "
            "Bayesian mode has no p-values to adjust. Remove it."
        )


def effective_correction(inp: AnalysisInput) -> str:
    """The correction that runs: the input's, else bonferroni (none for bayesian)."""
    if inp.correction is not None:
        return inp.correction
    return "none" if inp.method == "bayesian" else "bonferroni"


def _validate_weight(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a positive number, got {value!r}.")
    weight = float(value)
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError(f"{label} must be a finite positive number, got {value!r}.")
    return weight


def resolve_expected_proportions(
    variants: list[VariantInput],
    expected_split: list[float] | dict[str, float] | None = None,
) -> list[float]:
    """Resolve and normalize expected traffic allocation proportions across variants."""
    if not variants:
        raise ValueError("At least 2 variants are required.")

    has_share = [v.expected_share is not None for v in variants]
    if expected_split is not None and any(has_share):
        raise ValueError(
            "Cannot specify both top-level 'expected_split' and per-variant 'expected_share'. "
            "Use only one."
        )

    weights: list[float]
    if any(has_share):
        if not all(has_share):
            missing = [v.name for v in variants if v.expected_share is None]
            raise ValueError(
                "expected_share must be set on all variants or none; "
                f"missing for: {', '.join(missing)}."
            )
        weights = [
            _validate_weight(v.expected_share, f"expected_share for variant '{v.name}'")
            for v in variants
        ]
    elif expected_split is not None:
        if isinstance(expected_split, list):
            if len(expected_split) != len(variants):
                raise ValueError(
                    f"expected_split length ({len(expected_split)}) must match "
                    f"number of variants ({len(variants)})."
                )
            weights = [
                _validate_weight(w, f"expected_split[{i}]") for i, w in enumerate(expected_split)
            ]
        elif isinstance(expected_split, dict):
            variant_names = [v.name for v in variants]
            if len(set(variant_names)) != len(variant_names):
                raise ValueError(
                    "expected_split mapping cannot be used when variant names are not unique."
                )
            expected_key_names = [str(k) for k in expected_split]
            check_distinct_arms(expected_key_names)
            variant_set = set(variant_names)
            expected_keys = set(expected_split.keys())
            unknown = sorted(str(k) for k in expected_keys - variant_set)
            if unknown:
                check_distinct_arms(list(dict.fromkeys([*variant_names, *expected_key_names])))
                raise ValueError(
                    f"expected_split contains unknown variant name(s): {', '.join(unknown)}. "
                    f"Expected: {', '.join(variant_names)}."
                )
            missing = [name for name in variant_names if name not in expected_split]
            if missing:
                raise ValueError(f"expected_split is missing variant(s): {', '.join(missing)}.")
            weights = [
                _validate_weight(expected_split[v.name], f"expected_split[{v.name!r}]")
                for v in variants
            ]
        else:
            raise ValueError(
                "expected_split must be a list of positive weights or a mapping of "
                "variant names to positive weights."
            )
    else:
        return [1.0 / len(variants)] * len(variants)

    total_weight = sum(weights)
    if not math.isfinite(total_weight) or total_weight <= 0:
        raise ValueError("expected_split weights sum must be finite and positive.")

    proportions = [w / total_weight for w in weights]
    if any(not math.isfinite(p) or p <= 0 for p in proportions):
        raise ValueError("Normalized expected proportions must all be finite and positive.")
    return proportions

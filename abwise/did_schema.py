"""JSON Schema for ``abwise did`` output. Kept free of numpy so ``abwise schema`` stays fast."""

from __future__ import annotations

from typing import Any

from .models import SCHEMA_VERSION

ABWISE_VERSION: dict[str, Any] = {
    "type": "string",
    "minLength": 1,
    "description": "The abwise release that produced this output, such as '1.4.0'.",
}


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def risk_flags_schema(meanings: dict[str, str]) -> dict[str, Any]:
    """An array of the flags in ``meanings``, each described in the schema."""
    described = [{"const": flag, "description": text} for flag, text in meanings.items()]
    return {
        "type": "array",
        "items": {"type": "string", "enum": list(meanings), "oneOf": described},
    }


_VALIDATE_RISK_FLAGS: dict[str, str] = {
    "pre_trend_violation": (
        "Treated and comparison units were not moving in parallel before treatment "
        "(pre_trend.status 'failed'): do not read the estimate as the effect."
    ),
    "pre_trend_untested": (
        "Fewer than 2 pre-treatment periods, so parallel trends are untested (staggered: for the "
        "first cohort at least, whose pre_trend_p_value is null)."
    ),
    "few_clusters": (
        "Under 5 treated or 5 never-treated units (staggered: under 5 in any launch cohort or "
        "the never-treated group), or under 4 degrees of freedom: the test has little power and "
        "its p-value is approximate."
    ),
    "zero_variance": (
        "The residual variance is 0, so there is no p-value or interval. In --validate-only: all "
        "units move identically over time."
    ),
    "negative_weights": (
        "Over 5% of the treated weight is negative (panel.negative_weight_share), so the estimate "
        "can be badly off if the effect varies between units or periods."
    ),
    "treated_cells_not_estimated": (
        "Staggered: no unit was still untreated in some treated unit-periods, so effect.estimate "
        "leaves them out. cohorts[].last_estimated_period shows what it covers."
    ),
}
_RISK_FLAGS: dict[str, str] = {
    **_VALIDATE_RISK_FLAGS,
    "influential_unit": (
        "The result rests on one unit: dropping any of leave_one_out.overturning_units overturns it."
    ),
}


def _optional_number() -> dict[str, Any]:
    return {"type": ["number", "null"]}


def _p_value() -> dict[str, Any]:
    return {"type": ["number", "null"], "minimum": 0, "maximum": 1}


def _shared_properties() -> dict[str, Any]:
    count = {"type": "integer", "minimum": 0}
    text = {"type": "string"}
    panel = _object(
        {
            "n_units": count,
            "n_periods": count,
            "n_observations": count,
            "n_ever_treated_units": count,
            "n_never_treated_units": count,
            "n_treated_observations": count,
            "first_period": text,
            "last_period": text,
            "treatment_start": {
                "type": ["string", "null"],
                "description": "Null unless every treated unit starts together (common_timing).",
            },
            "negative_weight_share": {"type": "number", "minimum": 0},
        }
    )
    pre_trend = _object(
        {
            "status": {
                "type": "string",
                "enum": ["passed", "failed", "not_testable", "not_applicable"],
                "description": (
                    "'passed' does not prove parallel trends: the slope test finds a trend of "
                    "minimum_detectable_slope only 80% of the time, and one that size would bias "
                    "the estimate by effect_bias_at_minimum_detectable_slope."
                ),
            },
            "n_pre_periods": {
                "type": ["integer", "null"],
                "minimum": 0,
                "description": "Periods before the first launch.",
            },
            "p_value": {
                **_p_value(),
                "description": (
                    "The smaller of slope_p_value and joint_p_value, Bonferroni-adjusted for the "
                    "tests run."
                ),
            },
            "slope_difference": {
                **_optional_number(),
                "description": (
                    "Treated minus comparison slope before launch. Staggered: averaged over "
                    "cohorts, weighted by how far a trend would shift effect.estimate."
                ),
            },
            "slope_standard_error": {"type": ["number", "null"], "minimum": 0},
            "slope_p_value": _p_value(),
            "minimum_detectable_slope": {"type": ["number", "null"], "minimum": 0},
            "minimum_detectable_slope_power": {"enum": [0.8, None]},
            "minimum_detectable_slope_alpha": _p_value(),
            "effect_bias_at_minimum_detectable_slope": {
                "type": ["number", "null"],
                "minimum": 0,
            },
            "joint_p_value": {
                **_p_value(),
                "description": (
                    "Test that the gap was constant before launch. Staggered: that no cohort had "
                    "a slope gap (Bonferroni over cohorts)."
                ),
            },
            "reason": {"type": ["string", "null"]},
        }
    )
    return {
        "schema_version": {"type": "string", "const": SCHEMA_VERSION},
        "abwise_version": ABWISE_VERSION,
        "method": {"type": "string", "const": "did"},
        "design": {"type": "string", "enum": ["common_timing", "switchback", "staggered"]},
        "comparison_group": {
            "enum": ["never_treated", "not_yet_treated", None],
            "description": (
                "The units a staggered rollout's cohorts were compared with, from "
                "--comparison-group. The estimate assumes treated units would have moved in "
                "parallel with them, and that no unit reacted before its own launch. Null for "
                "other designs."
            ),
        },
        "alpha": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
        "panel": panel,
        "pre_trend": pre_trend,
        "risk_flags": risk_flags_schema(_VALIDATE_RISK_FLAGS),
    }


def _cohorts() -> dict[str, Any]:
    count = {"type": "integer", "minimum": 0}
    text_or_null = {"type": ["string", "null"]}
    cohort = _object(
        {
            "treatment_start": {"type": "string"},
            "last_estimated_period": {
                **text_or_null,
                "description": "The last period in which some unit was still untreated.",
            },
            "n_units": count,
            "n_treated_observations": {
                **count,
                "description": (
                    "Treated unit-periods behind this estimate, and its weight in effect.estimate."
                ),
            },
            "fewest_comparison_units": {
                **count,
                "description": "Comparison units in the period that had the fewest.",
            },
            "pre_trend_p_value": {
                **_p_value(),
                "description": "This cohort's own pre-launch slope test, not adjusted.",
            },
            "null_reason": text_or_null,
            "estimate": _optional_number(),
            "standard_error": {"type": ["number", "null"], "minimum": 0},
            "df": {"type": ["number", "null"], "exclusiveMinimum": 0},
            "t_statistic": _optional_number(),
            "p_value": {
                **_p_value(),
                "description": "Not adjusted for the number of cohorts.",
            },
            "ci_low": _optional_number(),
            "ci_high": _optional_number(),
            "significant": {"type": "boolean"},
        }
    )
    return {
        "type": ["array", "null"],
        "items": cohort,
        "description": (
            "Staggered rollouts only: one entry per launch cohort. The entries share comparison "
            "units, so never combine their standard errors; effect already does."
        ),
    }


def _leave_one_out() -> dict[str, Any]:
    number = {"type": "number"}
    units = {"type": "array", "items": {"type": "string"}}
    refit = _object(
        {
            "unit": {"type": "string"},
            "estimate": number,
            "standard_error": {"type": "number", "minimum": 0},
            "df": {"type": "number", "exclusiveMinimum": 0},
            "p_value": _p_value(),
            "ci_low": _optional_number(),
            "ci_high": _optional_number(),
            "significant": {"type": "boolean"},
        }
    )
    return _object(
        {
            "n_refits": {"type": "integer", "minimum": 0},
            "skipped_units": units,
            "estimate_min": _optional_number(),
            "estimate_max": _optional_number(),
            "most_influential_unit": {"type": ["string", "null"]},
            "estimate_without_most_influential": _optional_number(),
            "sign_changes": {"type": "boolean"},
            "significance_changes": {"type": "boolean"},
            "overturning_units": {
                **units,
                "description": (
                    "Units whose removal flips a significant estimate's sign or leaves it not "
                    "significant and inside the full panel's margin, or makes an inconclusive "
                    "result significant with an interval that excludes the full-panel estimate."
                ),
            },
            "refits": {"type": "array", "items": refit},
        }
    )


def build_did_output_schema() -> dict[str, Any]:
    """Return the JSON Schema for ``abwise did`` JSON output payloads."""
    number = {"type": "number"}
    shared = _shared_properties()
    effect = _object(
        {
            "estimate": number,
            "standard_error": {"type": "number", "minimum": 0},
            "df": {"type": "number", "exclusiveMinimum": 0},
            "t_statistic": _optional_number(),
            "p_value": _p_value(),
            "ci_low": _optional_number(),
            "ci_high": _optional_number(),
            "significant": {"type": "boolean"},
            "treated_mean": number,
            "counterfactual_mean": number,
            "relative_lift": _optional_number(),
        }
    )
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"https://ioyard.dev/abwise/schemas/v{SCHEMA_VERSION}/did-output.json",
        "title": "abwise did output",
        "description": (
            f"Output JSON contract for 'abwise did' (schema_version {SCHEMA_VERSION}): a "
            "difference-in-differences estimate on a balanced unit x period panel."
        ),
        **_object(
            {
                "schema_version": shared["schema_version"],
                "abwise_version": shared["abwise_version"],
                "method": shared["method"],
                "design": shared["design"],
                "comparison_group": shared["comparison_group"],
                "alpha": shared["alpha"],
                "standard_error_type": {"type": "string", "const": "cluster_robust_cr2"},
                "effect": effect,
                "cohorts": _cohorts(),
                "panel": shared["panel"],
                "pre_trend": shared["pre_trend"],
                "leave_one_out": _leave_one_out(),
                "risk_flags": risk_flags_schema(_RISK_FLAGS),
            }
        ),
    }


def build_did_validate_output_schema() -> dict[str, Any]:
    """Return the JSON Schema for ``abwise did --validate-only`` JSON output payloads."""
    shared = _shared_properties()
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"https://ioyard.dev/abwise/schemas/v{SCHEMA_VERSION}/did-validate-output.json",
        "title": "abwise did --validate-only output",
        "description": (
            f"Output JSON contract for 'abwise did --validate-only' (schema_version "
            f"{SCHEMA_VERSION}): panel checks and pre-flight diagnostics, with no effect "
            "estimate. 'zero_variance' is raised here only when all units move identically "
            "over time; a full run can also raise it."
        ),
        **_object(
            {
                "schema_version": shared["schema_version"],
                "abwise_version": shared["abwise_version"],
                "valid": {"type": "boolean", "const": True},
                "method": shared["method"],
                "design": shared["design"],
                "comparison_group": shared["comparison_group"],
                "alpha": shared["alpha"],
                "panel": shared["panel"],
                "pre_trend": shared["pre_trend"],
                "risk_flags": shared["risk_flags"],
            }
        ),
    }

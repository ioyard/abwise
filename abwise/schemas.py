from __future__ import annotations

from copy import deepcopy
from typing import Any

from .did_schema import (
    ABWISE_VERSION,
    build_did_output_schema,
    build_did_validate_output_schema,
    risk_flags_schema,
)
from .models import MAX_UNMAPPED_COLUMNS, SCHEMA_VERSION
from .next_steps import GATING_STEPS
from .state import STATE_SCHEMA_VERSION

JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"

SCHEMA_NAMES: tuple[str, ...] = (
    "analyze-input",
    "analyze-output",
    "validate-output",
    "duration-input",
    "duration-output",
    "power-output",
    "srm-input",
    "srm-output",
    "did-output",
    "did-validate-output",
    "doctor-output",
    "sequential-state",
    "group-sequential-state",
    "bayesian-state",
)


ANALYZE_RISK_FLAGS: dict[str, str] = {
    "srm_detected": (
        "The visitor split fails the SRM check (p < 0.001), over all users or, once an arm is "
        "stopped, over the users gained since."
    ),
    "stratum_srm_detected": "A stratum fails its SRM check (p < 0.001 / S for S strata).",
    "duplicate_units": "A unit= id is on several rows of one arm.",
    "cross_arm_units": "A unit= id is in more than one arm.",
    "covariate_imbalance": "A CUPED covariate differs across arms (p < 0.001).",
    "covariate_leakage_suspected": (
        "A CUPED covariate copies the outcome, or the covariates explain at least 99% of its "
        "variance, as a value measured after assignment would."
    ),
    "blank_outcome_imbalance": (
        "The share of rows with a blank outcome, or a blank guardrail column, differs across "
        "arms (p < 0.001)."
    ),
    "state_mismatch": (
        "--force recorded a look past a --state mismatch. Sequential: the error bound no "
        "longer holds, at that look or any later one. Bayesian: only that look, and a replay "
        "of it, is flagged."
    ),
    "guardrail_failure": (
        "A guardrail failed and nothing can ship: a threshold guardrail, every treatment's "
        "guardrail, or one treatment's while the rest are ruled out too or a data-quality "
        "flag holds the decision."
    ),
    "some_variants_guardrail_failure": "Some treatments failed a guardrail and cannot ship.",
    "other_variant_guardrail_failure": "One treatment ships while another failed a guardrail.",
    "guardrail_inconclusive": (
        "A non-inferiority guardrail neither showed nor ruled out a regression. Fixed: that "
        "treatment cannot ship. Sequential and Bayesian: holds the ship if it is the leader."
    ),
    "insufficient_arpu_variance": (
        "An ARPU arm, pooled or in a stratum, has fewer than 2 visitors, so its variance "
        "cannot be estimated. A treatment with no pooled variance is left out of the "
        "decision."
    ),
    "expected_loss_undefined": (
        "Bayesian: an expected loss does not exist and is null (an ARPU arm with 2 visitors "
        "under the default prior). On the primary metric, that treatment can neither ship nor "
        "be rejected."
    ),
    "relative_expected_loss_undefined": (
        "Bayesian: the relative expected-loss threshold met a control value of 0, so no "
        "treatment can meet it."
    ),
    "relative_rope_undefined": (
        "relative_rope met a control of 0 or an unbounded relative interval, so nothing can "
        "ship. Use an absolute rope."
    ),
    "expected_loss_scale_mismatch": (
        "Bayesian: the default max_expected_loss of 0.001 is more than half the control rate, "
        "so it is too loose. Set max_relative_expected_loss."
    ),
    "heavy_tailed_revenue": "ARPU has a heavy tail, so a few large values may drive the result.",
    "subgroup_interaction_detected": (
        "The absolute lift differs across strata (stratified.interactions). The same relative "
        "lift on different baselines can raise it."
    ),
    "stratum_regression_detected": (
        "A treatment is significantly worse in a stratum (stratified.regressions). Blocks it "
        "only if must_not_break_strata names the stratum."
    ),
    "prior_outweighs_data": (
        "Bayesian: a custom prior counts for more visitors than an arm has, pooled or in a stratum."
    ),
    "bayesian_repeated_looks": (
        "Bayesian: --state holds more than one distinct look, and the thresholds hold for one "
        "planned read."
    ),
    "alpha_spent_before_final_look": (
        "Group-sequential: a comparison spent all its alpha before max_n_total. If it has not "
        "crossed, no later look can reject: read it as inconclusive, not as no effect."
    ),
    "first_look_near_maximum": (
        "Group-sequential: the first look already had at least 80% of max_n_total. The "
        "verdict stands."
    ),
    "fixed_horizon_peeking": (
        "Fixed: a look_id was given without planned_n_total, or the read is below "
        "planned_n_total. A fixed p-value holds for one planned look."
    ),
    "before_planned_sample": (
        "Fewer visitors than planned_n_total, so an opted-in recommendation cannot ship."
    ),
    "past_planned_sample": (
        "More than 10% past planned_n_total, so this may be a second read of the test."
    ),
    "sparse_conversions": (
        "Too few conversions for the normal approximation (an expected cell below 5), pooled "
        "or over the strata. Fixed uses Fisher's exact test instead."
    ),
    "stale_sequential_tau": (
        "Sequential: the tau pinned by --state is more than 10x off this look's default. "
        "Start a new state file."
    ),
    "running_interval_inconsistent": (
        "With --state: a running interval is empty or excludes this look's lift, by chance or "
        "because the lift changed between looks. Quote this look's interval; the verdict "
        "stands."
    ),
    "one_arm_outcome_collapse": (
        "On some days one arm's outcomes nearly vanish while the other arms' do not "
        "(input_interpretation.outcome_collapse_check.collapses). Broken tracking does this, "
        "and so does a real breakage in that arm. On the most recent days, so does an arm that "
        "converts later, such as after a free trial. abwise cannot tell which, so find the cause "
        "before trusting the lift."
    ),
    "blank_outcomes": "Rows with a blank outcome were skipped.",
    "blank_unit_ids": "Rows with a blank unit= id were left out of the unit checks.",
    "control_inferred": (
        "No is_control column and no arm named control, so the first arm was taken as the "
        "control. Name it with --control."
    ),
    "other_variant_significantly_worse": (
        "Fixed and sequential only: one treatment ships while another is significantly worse."
    ),
    "some_variants_significantly_worse": (
        "Fixed and sequential only: nothing ships and a treatment is significantly worse."
    ),
    "aa_validation_failed": "An --aa check failed (aa_check.reason).",
    "aa_resampling_failed": "--aa-resamples found a false-positive rate above alpha.",
    "few_clusters": (
        "A ratio arm has fewer than 20 effective clusters, pooled or in a stratum, so the "
        "test rejects a true null more often than alpha."
    ),
}
_RISK_FLAGS = {"type": "array", "items": {"type": "string", "enum": list(ANALYZE_RISK_FLAGS)}}

_NEXT_STEPS_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "for": {
                "type": "string",
                "enum": list(GATING_STEPS),
                "description": "The risk_flags value this entry is about.",
            },
            "kind": {
                "type": "string",
                "enum": ["gating"],
                "description": "'gating': do not act on the lifts until this is resolved.",
            },
            "do": {
                "type": "string",
                "minLength": 1,
                "description": "What to do, as text to read. The wording can change in any release.",
            },
            "command": {
                "type": ["string", "null"],
                "description": (
                    "A template of a command that helps: replace each <placeholder> before you run "
                    "it. Null when no one command does. The wording can change in any release."
                ),
            },
        },
        "required": ["for", "kind", "do", "command"],
        "additionalProperties": False,
    },
    "description": (
        "What to do about each gating flag in risk_flags, with or without --recommend. Empty when "
        "none was raised. Covers data quality and validity only, never whether to ship."
    ),
}

_NOT_CHECKED_FLAGS = (
    "duplicate_units",
    "cross_arm_units",
    "stratum_srm_detected",
    "covariate_imbalance",
    "blank_outcome_imbalance",
    "one_arm_outcome_collapse",
)
_COVERAGE_PROPERTIES: dict[str, Any] = {
    "not_checked": {
        "type": "array",
        "items": {"type": "string", "enum": list(_NOT_CHECKED_FLAGS)},
        "description": (
            "Data-quality risk_flags that were not raised and whose check did not run, or ran only "
            "in part, because the input lacks what it reads: unit ids, strata, a covariate, "
            "row-level outcomes, or an exposed_at= date with enough outcomes per day, over all "
            "rows and in every stratum (input_interpretation.outcome_collapse_check.not_covered). "
            "Their absence from risk_flags is not a pass. Changes no verdict."
        ),
    },
    "unmapped_columns": {
        "type": ["array", "null"],
        "items": {"type": "string", "minLength": 1},
        "maxItems": MAX_UNMAPPED_COLUMNS,
        "description": (
            f"Headers in the file that were not read, in file order: the first "
            f"{MAX_UNMAPPED_COLUMNS}. Nothing in this result covers them. Empty when every column "
            "was read; null for JSON input, which has no columns. Changes no verdict."
        ),
    },
    "unmapped_column_count": {
        "type": ["integer", "null"],
        "minimum": 0,
        "description": "How many headers were not read, listed or not; null for JSON input.",
    },
}

COMPARISON_TESTS: tuple[str, ...] = (
    "pooled_z",
    "fisher_exact",
    "welch_t",
    "delta_z",
    "quantile_z",
    "msprt",
    "group_sequential_z",
    "stratified_pooled_z",
    "stratified_fisher_exact",
    "stratified_welch_t",
    "stratified_delta_z",
    "stratified_msprt",
)


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    if {"type": "null"} in schema.get("anyOf", []):
        return schema
    if (
        "type" in schema
        and isinstance(schema["type"], str)
        and set(schema)
        <= {
            "type",
            "description",
            "default",
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "minLength",
            "enum",
        }
    ):
        out = dict(schema)
        out["type"] = [schema["type"], "null"]
        if "enum" in schema:
            out["enum"] = [*schema["enum"], None]
        return out
    return {"anyOf": [schema, {"type": "null"}]}


_E_VALUE_MAP = {
    "type": "object",
    "additionalProperties": {"type": "number", "minimum": 0},
}


_QUANTILE_LEVEL_INPUT: dict[str, Any] = {
    "type": ["number", "null"],
    "exclusiveMinimum": 0,
    "exclusiveMaximum": 1,
    "default": None,
    "description": (
        "Quantile level for metric 'quantile' (0.95 for a p95, 0.5 for the median); required "
        "then and rejected otherwise. Quantile metrics support method 'fixed' only."
    ),
}


_GUARDRAIL_OUTCOME = {"type": "string", "enum": ["regressed", "non_inferior", "inconclusive"]}
_ARM_COUNTS = {
    "type": "object",
    "properties": {
        "visitors": {"type": "integer", "minimum": 0, "description": "Visitors in the arm so far."},
        "conversions": {
            "type": "integer",
            "minimum": 0,
            "description": "Converted visitors so far (conversion_rate).",
        },
        "revenue_sum": {"type": "number", "description": "Total revenue so far (arpu)."},
        "numerator_sum": {
            "type": "number",
            "description": "Total of the ratio's numerator so far.",
        },
        "denominator_sum": {
            "type": "number",
            "description": "Total of the ratio's denominator so far.",
        },
    },
    "required": ["visitors"],
    "additionalProperties": False,
}


def _sequential_look_guardrails_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "description": (
            "Per statistical guardrail: its cumulative totals per arm (visitors, and conversions "
            "for conversion_rate, are checked for decreases like the primary metric's), and per "
            "treatment this look's tau, e-value and estimate, its own verdicts and the outcome "
            "decided across looks. Absent in looks recorded before guardrails were tracked."
        ),
        "additionalProperties": {
            "type": "object",
            "properties": {
                "arms": {
                    "type": "object",
                    "additionalProperties": _ARM_COUNTS,
                    "description": "The guardrail metric's cumulative totals per arm.",
                },
                "comparisons": {
                    "type": "object",
                    "additionalProperties": {
                        "type": "object",
                        "properties": {
                            "sequential_tau": {
                                "type": "number",
                                "minimum": 0,
                                "description": "The mSPRT tau this look used for the guardrail.",
                            },
                            "e_value": {
                                "type": "number",
                                "minimum": 0,
                                "description": "This look's own e-value.",
                            },
                            "absolute_lift": {
                                "type": "number",
                                "description": (
                                    "The guardrail metric's treatment - control at this look."
                                ),
                            },
                            "regressed": {
                                "type": "boolean",
                                "description": "Whether this look's data alone showed a regression.",
                            },
                            "non_inferior": {
                                "type": "boolean",
                                "description": "Whether this look's data alone showed non-inferiority.",
                            },
                            "outcome": {
                                **_GUARDRAIL_OUTCOME,
                                "description": "The guardrail's outcome at this look, across looks.",
                            },
                        },
                        "required": [
                            "sequential_tau",
                            "e_value",
                            "absolute_lift",
                            "regressed",
                            "non_inferior",
                            "outcome",
                        ],
                        "additionalProperties": False,
                    },
                    "description": (
                        "Per treatment, the guardrail's statistics and verdicts at this look."
                    ),
                },
            },
            "required": ["arms", "comparisons"],
            "additionalProperties": False,
        },
    }


_SRM_SINCE_STOP_P: dict[str, Any] = {
    "type": "number",
    "minimum": 0,
    "maximum": 1,
    "description": (
        "The p-value of the look's srm_since_stop check, which srm_passed includes. Absent "
        "without a stopped arm."
    ),
}
_LOOK_IDENTITY: dict[str, Any] = {
    "look_id": {
        "type": ["string", "null"],
        "minLength": 1,
        "description": (
            "The look's --look-id (or JSON look_id), or null without one. Absent in looks "
            "written before abwise recorded it."
        ),
    },
    "input_hash": {
        "type": "string",
        "pattern": "^sha256:[0-9a-f]{64}$",
        "description": (
            "The look's analysis_settings.input_hash. A run with the last look's hash replays "
            "that look and records nothing. Absent in looks written before abwise recorded it, "
            "which are never matched."
        ),
    },
    "abwise_version": {
        **ABWISE_VERSION,
        "description": (
            "The abwise release that computed the look. Looks from different releases continue "
            "one experiment. Absent in looks written before abwise recorded it."
        ),
    },
}


def _sequential_look_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "look_number": {
                "type": "integer",
                "minimum": 1,
                "description": "The look's number, counted from 1.",
            },
            "timestamp": {"type": "string", "description": "UTC time of the look (ISO 8601)."},
            "forced": {
                "type": "boolean",
                "description": "True when --force recorded the look despite mismatches.",
            },
            "mismatches": {
                "type": "array",
                "items": {"type": "string"},
                "description": "What this look broke (empty unless forced).",
            },
            "srm_passed": {
                "type": "boolean",
                "description": (
                    "Whether the look's sample ratio mismatch check passed. A look with "
                    "srm_passed=false is excluded from later looks' running max e-value, "
                    "running intervals, and decision_e_values. Absent in state files written "
                    "before SRM status was recorded."
                ),
            },
            "srm_p_value": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
                "description": (
                    "The p-value of the look's SRM check, from the test that look's "
                    "srm.test names (chi_square, exact_binomial or monte_carlo). Absent in "
                    "state files written before SRM status was recorded."
                ),
            },
            "srm_since_stop_p_value": _SRM_SINCE_STOP_P,
            **_LOOK_IDENTITY,
            "arms": {
                "type": "object",
                "description": (
                    "Cumulative totals per arm: visitors plus conversions (conversion_rate), "
                    "revenue_sum (arpu), or numerator_sum and denominator_sum (ratio). "
                    "Monotonicity is checked on visitors (and conversions)."
                ),
                "additionalProperties": _ARM_COUNTS,
            },
            "guardrails": _sequential_look_guardrails_schema(),
            "comparisons": {
                "type": "object",
                "description": "Per treatment: this look's statistics and verdict.",
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "e_value": {
                            "type": "number",
                            "minimum": 0,
                            "description": "This look's own e-value.",
                        },
                        "running_max_e_value": {
                            "type": "number",
                            "minimum": 0,
                            "description": (
                                "The largest e-value over this look and the earlier looks it built "
                                "on (see running_max_e_values)."
                            ),
                        },
                        "p_value": {
                            "type": ["number", "null"],
                            "minimum": 0,
                            "maximum": 1,
                            "description": (
                                "Null, with significant, for an ARPU arm with fewer than 2 "
                                "visitors: no variance estimate, so no test."
                            ),
                        },
                        "significant": {
                            "type": ["boolean", "null"],
                            "description": (
                                "This look's verdict, as in comparisons[].significant; null when "
                                "not tested."
                            ),
                        },
                        "absolute_lift": {
                            "type": "number",
                            "description": "Treatment - control at this look, in metric units.",
                        },
                        "sequential_tau": {
                            "type": "number",
                            "minimum": 0,
                            "description": (
                                "The mSPRT tau this look used; 0 only for an ARPU or ratio "
                                "look whose means and standard error were all 0."
                            ),
                        },
                        "ci_low": {
                            "type": ["number", "null"],
                            "description": (
                                "Lower bound of this look's always-valid interval (absolute lift)."
                            ),
                        },
                        "ci_high": {
                            "type": ["number", "null"],
                            "description": "This look's always-valid interval (absolute lift).",
                        },
                        "running_ci_low": {
                            "type": ["number", "null"],
                            "description": (
                                "Lower bound of the running interval; see running_ci_high."
                            ),
                        },
                        "running_ci_high": {
                            "type": ["number", "null"],
                            "description": (
                                "The intersection of the always-valid intervals of this look "
                                "and the earlier unforced looks with the same tau; null when "
                                "there is none or they do not overlap."
                            ),
                        },
                        "relative_ci_low": {
                            "type": ["number", "null"],
                            "description": (
                                "This look's relative_ci_low, which a later look's "
                                "non_inferiority verdict can stand on. Absent in looks "
                                "written before abwise recorded it."
                            ),
                        },
                        "relative_ci_high": {
                            "type": ["number", "null"],
                            "description": (
                                "This look's relative_ci_high. Below -margin, it ends the "
                                "non_inferiority verdicts of earlier looks. When "
                                "primary_direction is 'decrease' the two bounds swap roles: a "
                                "later verdict can stand on this one, and relative_ci_low above "
                                "margin ends earlier ones. Absent in looks "
                                "written before abwise recorded it."
                            ),
                        },
                    },
                    "required": [
                        "e_value",
                        "running_max_e_value",
                        "p_value",
                        "significant",
                        "absolute_lift",
                        "sequential_tau",
                        "ci_low",
                        "ci_high",
                        "running_ci_low",
                        "running_ci_high",
                    ],
                    "additionalProperties": False,
                },
            },
            "recommendation_action": {
                "type": ["string", "null"],
                "description": "recommendation.action of the look, or null without --recommend.",
            },
        },
        "required": [
            "look_number",
            "timestamp",
            "forced",
            "mismatches",
            "arms",
            "comparisons",
            "recommendation_action",
        ],
        "additionalProperties": False,
    }


def _sequential_state_settings_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "description": (
            "Set with --state (sequential only), null otherwise. The look's place in the "
            "experiment's recorded history."
        ),
        "properties": {
            "look_number": {
                "type": "integer",
                "minimum": 1,
                "description": "This look's number in the state file, counted from 1.",
            },
            "previous_looks": {
                "type": "array",
                "items": _sequential_look_schema(),
                "description": "Every earlier look, as recorded in the state file.",
            },
            "stopping_rule": {
                "type": "string",
                "enum": ["running_max", "current_look"],
                "description": (
                    "running_max: significant, p_value and raw_p_value come from each "
                    "treatment's running maximum e-value, so a crossed threshold stays crossed "
                    "(none, bonferroni, holm, and bh or ebh with one treatment, where they are "
                    "the same test as bonferroni). current_look: from this look's e-values (bh, "
                    "ebh with two or more treatments)."
                ),
            },
            "sequential_tau": {
                "type": "object",
                "additionalProperties": {"type": "number", "minimum": 0},
                "description": (
                    "The mSPRT tau each treatment used at this look: the pinned one, or this "
                    "look's default while it is not pinned yet (see sequential_tau_pinned; 0 "
                    "only for an ARPU or ratio look whose means and standard error were all 0)."
                ),
            },
            "sequential_tau_pinned": {
                "type": "object",
                "additionalProperties": {"type": "boolean"},
                "description": (
                    "Per treatment, whether its tau is fixed for later looks. A default tau "
                    "from data with no signal (both means 0, a conversion tau at its 1e-6 "
                    "floor, or sparse conversions: an expected 2x2 cell count below 5) is not: "
                    "later looks recompute it until it can be pinned."
                ),
            },
            "default_sequential_tau": {
                "type": "object",
                "additionalProperties": {"type": ["number", "null"], "minimum": 0},
                "description": (
                    "Per treatment, the default tau this look's own data gives (whatever tau "
                    "was used); null when the data is too sparse to set one from."
                ),
            },
            "stale_sequential_tau": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Treatments whose tau is a default pinned at an earlier look (not an "
                    "explicit --sequential-tau, at that look or this one) and more than 10x "
                    "off default_sequential_tau either way; risk_flags then holds "
                    "stale_sequential_tau."
                ),
            },
            "running_max_e_values": {
                **_E_VALUE_MAP,
                "description": (
                    "Each treatment's largest e-value over this look and the earlier looks it "
                    "builds on: not forced, SRM passed, run with the same tau, and not before "
                    "the look that set the --winsorize cap."
                ),
            },
            "running_max_look_numbers": {
                "type": "object",
                "additionalProperties": {"type": "integer", "minimum": 1},
                "description": "Per treatment, the look its running max e-value came from.",
            },
            "decision_e_values": {
                **_E_VALUE_MAP,
                "description": (
                    "The e-value each treatment's verdict was decided on: the running max "
                    "under running_max, unless the estimate changed sign since its first "
                    "significant look or since the look the running max came from; this "
                    "look's e_value otherwise."
                ),
            },
            "running_intervals": {
                "type": "object",
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "ci_low": {
                            "type": ["number", "null"],
                            "description": "Lower bound of the intersection, in metric units.",
                        },
                        "ci_high": {
                            "type": ["number", "null"],
                            "description": "Upper bound of the intersection, in metric units.",
                        },
                        "null_reason": {
                            "type": ["string", "null"],
                            "description": "Why the bounds are null; null when they are not.",
                        },
                    },
                    "required": ["ci_low", "ci_high", "null_reason"],
                    "additionalProperties": False,
                },
                "description": (
                    "Per treatment, the intersection of the always-valid intervals (absolute "
                    "lift) of this look and the earlier looks the running max uses. With tau "
                    "and alpha fixed it has the same coverage as one look's interval. Null "
                    "bounds when no look has an interval or the intervals do not overlap."
                ),
            },
            "srm_failed_looks": {
                "type": "array",
                "items": {"type": "integer", "minimum": 1},
                "description": (
                    "1-indexed look numbers whose SRM check failed (srm_passed=false), "
                    "including this look if it failed; empty when none. Earlier SRM-failed "
                    "looks are excluded from running_max_e_values, running_intervals, and "
                    "decision_e_values."
                ),
            },
            "guardrails": {
                "type": "object",
                "description": (
                    "Per statistical guardrail and treatment, how --state decided it (issue "
                    "#484): its tau is pinned as the primary metric's is, a regression shown "
                    "at an earlier look (not forced, SRM passed, same guardrail and tau) stands, "
                    "and non-inferiority shown at one stands while the estimate stays within "
                    "the margin. Empty without statistical guardrails."
                ),
                "additionalProperties": {
                    "type": "object",
                    "additionalProperties": {
                        "type": "object",
                        "properties": {
                            "sequential_tau": {
                                "type": "number",
                                "minimum": 0,
                                "description": "The mSPRT tau this look used.",
                            },
                            "sequential_tau_pinned": {
                                "type": "boolean",
                                "description": (
                                    "Whether the tau is fixed for later looks; not for a "
                                    "default from data with no signal, as for the primary."
                                ),
                            },
                            "default_sequential_tau": {
                                "type": ["number", "null"],
                                "minimum": 0,
                                "description": (
                                    "The default tau this look's own data gives; null when "
                                    "too sparse to set one from."
                                ),
                            },
                            "look_outcome": {
                                **_GUARDRAIL_OUTCOME,
                                "description": "What this look's data alone shows.",
                            },
                            "outcome": {
                                **_GUARDRAIL_OUTCOME,
                                "description": "The guardrail's outcome, as in guardrails[].",
                            },
                            "regressed_look": {
                                "type": ["integer", "null"],
                                "minimum": 1,
                                "description": "The first look the regression was shown at.",
                            },
                            "non_inferior_look": {
                                "type": ["integer", "null"],
                                "minimum": 1,
                                "description": (
                                    "The first look non-inferiority was shown at, if it "
                                    "stands; null when regressed."
                                ),
                            },
                        },
                        "required": [
                            "sequential_tau",
                            "sequential_tau_pinned",
                            "default_sequential_tau",
                            "look_outcome",
                            "outcome",
                            "regressed_look",
                            "non_inferior_look",
                        ],
                        "additionalProperties": False,
                    },
                },
            },
            "forced": {
                "type": "boolean",
                "description": "True when --force took this look past the entries of 'mismatches'.",
            },
            "mismatches": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "What this look broke in the recorded history (empty unless forced)."
                ),
            },
        },
        "required": [
            "look_number",
            "previous_looks",
            "stopping_rule",
            "sequential_tau",
            "sequential_tau_pinned",
            "default_sequential_tau",
            "stale_sequential_tau",
            "running_max_e_values",
            "running_max_look_numbers",
            "decision_e_values",
            "running_intervals",
            "srm_failed_looks",
            "guardrails",
            "forced",
            "mismatches",
        ],
        "additionalProperties": False,
    }


def _group_sequential_look_schema() -> dict[str, Any]:
    interval = {"type": ["number", "null"]}
    return {
        "type": "object",
        "properties": {
            "look_number": {
                "type": "integer",
                "minimum": 1,
                "description": "The look's number, counted from 1.",
            },
            "timestamp": {"type": "string", "description": "UTC time of the look (ISO 8601)."},
            "srm_passed": {
                "type": "boolean",
                "description": (
                    "Whether the look's sample ratio mismatch check passed. A look with "
                    "srm_passed=false is excluded from later looks' repeated p-value minimum, "
                    "first_crossing_look, and running_intervals. Absent in state files written "
                    "before SRM status was recorded."
                ),
            },
            "srm_p_value": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
                "description": (
                    "The p-value of the look's SRM check, from the test that look's "
                    "srm.test names (chi_square, exact_binomial or monte_carlo). Absent in "
                    "state files written before SRM status was recorded."
                ),
            },
            "srm_since_stop_p_value": _SRM_SINCE_STOP_P,
            **_LOOK_IDENTITY,
            "arms": {
                "type": "object",
                "description": (
                    "Each arm's cumulative totals at this look (monotonicity is checked on "
                    "visitors, and conversions for conversion_rate)."
                ),
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "visitors": {
                            "type": "integer",
                            "minimum": 0,
                            "description": "Visitors in the arm so far.",
                        },
                        "conversions": {
                            "type": "integer",
                            "minimum": 0,
                            "description": "Converted visitors so far (conversion_rate).",
                        },
                        "revenue_sum": {
                            "type": "number",
                            "description": "Total revenue so far (arpu).",
                        },
                        "numerator_sum": {
                            "type": "number",
                            "description": "Total of the ratio's numerator so far.",
                        },
                        "denominator_sum": {
                            "type": "number",
                            "description": "Total of the ratio's denominator so far.",
                        },
                    },
                    "required": ["visitors"],
                    "additionalProperties": False,
                },
            },
            "n_total": {
                "type": "integer",
                "minimum": 1,
                "description": "Visitors across all arms at this look.",
            },
            "final_look": {
                "type": "boolean",
                "description": "n_total reached max_n_total: the look spent what was left.",
            },
            "comparisons": {
                "type": "object",
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "information_fraction": {
                            "type": "number",
                            "exclusiveMinimum": 0,
                            "description": (
                                "The comparison's information, 1 / (1/n_c + 1/n_t), over what "
                                "it would have at max_n_total with the planned_split (without "
                                "one, the first look's split)."
                            ),
                        },
                        "alpha_spent": {
                            "type": "number",
                            "minimum": 0,
                            "exclusiveMaximum": 1,
                            "description": "Cumulative alpha spent by this look.",
                        },
                        "critical_value": {
                            "type": ["number", "null"],
                            "minimum": 0,
                            "description": (
                                "The look's two-sided boundary on |z|, or null when it had no "
                                "alpha to spend (it could not reject)."
                            ),
                        },
                        "z": {
                            "type": "number",
                            "description": (
                                "This look's z-statistic; 0 for an ARPU arm with fewer than 2 "
                                "visitors, which has none."
                            ),
                        },
                        "repeated_p_value": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                            "description": "This look's own repeated p-value, unadjusted.",
                        },
                        "p_value": {
                            "type": ["number", "null"],
                            "minimum": 0,
                            "maximum": 1,
                            "description": (
                                "Null, with significant, for an ARPU arm with fewer than 2 "
                                "visitors: no variance estimate, so no test."
                            ),
                        },
                        "significant": {
                            "type": ["boolean", "null"],
                            "description": (
                                "The verdict at this look, which an earlier crossing keeps true; "
                                "null when not tested."
                            ),
                        },
                        "absolute_lift": {
                            "type": "number",
                            "description": "Treatment - control at this look, in metric units.",
                        },
                        "ci_low": {
                            **interval,
                            "description": (
                                "Lower bound of this look's repeated confidence interval (absolute "
                                "lift)."
                            ),
                        },
                        "ci_high": {
                            **interval,
                            "description": (
                                "Upper bound of this look's repeated confidence interval (absolute "
                                "lift)."
                            ),
                        },
                        "running_ci_low": {
                            **interval,
                            "description": "Lower bound of running_intervals as of this look.",
                        },
                        "running_ci_high": {
                            **interval,
                            "description": "Upper bound of running_intervals as of this look.",
                        },
                    },
                    "required": [
                        "information_fraction",
                        "alpha_spent",
                        "critical_value",
                        "z",
                        "repeated_p_value",
                        "p_value",
                        "significant",
                        "absolute_lift",
                        "ci_low",
                        "ci_high",
                        "running_ci_low",
                        "running_ci_high",
                    ],
                    "additionalProperties": False,
                },
                "description": "Per treatment: this look's boundary, statistics and verdict.",
            },
        },
        "required": [
            "look_number",
            "timestamp",
            "arms",
            "n_total",
            "final_look",
            "comparisons",
        ],
        "additionalProperties": False,
    }


def _stopped_arms_schema() -> dict[str, Any]:

    def recorded(look: dict[str, Any], method: str) -> dict[str, Any]:
        comparison = look["properties"]["comparisons"]["additionalProperties"]
        return {**comparison, "description": f"As a {method} state file records it."}

    return {
        "type": "array",
        "minItems": 1,
        "description": (
            "Only once --stopped-arm has stopped an arm: each stopped arm with its result at its "
            "last look. Nothing here is computed at this look, and later results of the other "
            "arms do not change it. The arm is in no other part of the output but "
            "previous_looks."
        ),
        "items": {
            "type": "object",
            "properties": {
                "treatment": {"type": "string", "description": "The stopped arm."},
                "control": {"type": "string", "description": "The arm it was compared with."},
                "last_look": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "The number of the last look with data for the arm.",
                },
                "timestamp": {
                    "type": "string",
                    "description": "UTC time of that look (ISO 8601).",
                },
                "srm_passed": {
                    "type": ["boolean", "null"],
                    "description": (
                        "Whether that look's SRM check passed; null when the state file is from "
                        "before it was recorded."
                    ),
                },
                "arms": {
                    "type": "object",
                    "additionalProperties": _ARM_COUNTS,
                    "description": "The totals of the control and the arm at that look.",
                },
                "comparison": {
                    "anyOf": [
                        recorded(_sequential_look_schema(), "sequential"),
                        recorded(_group_sequential_look_schema(), "group-sequential"),
                    ],
                    "description": (
                        "The arm's statistics and verdict at that look, as in "
                        "previous_looks[].comparisons. The sign of absolute_lift says whether "
                        "the arm was ahead or behind."
                    ),
                },
                "guardrails": {
                    "type": "object",
                    "additionalProperties": {
                        "type": "string",
                        "enum": ["regressed", "non_inferior", "inconclusive"],
                    },
                    "description": (
                        "The outcome of each statistical guardrail for the arm at that look; "
                        "empty when there was none."
                    ),
                },
            },
            "required": [
                "treatment",
                "control",
                "last_look",
                "timestamp",
                "srm_passed",
                "arms",
                "comparison",
                "guardrails",
            ],
            "additionalProperties": False,
        },
    }


def _srm_since_stop_schema() -> dict[str, Any]:
    return {
        "$ref": "#/$defs/SrmResult",
        "description": (
            "Only once an arm is stopped: the SRM check of the users the remaining arms gained "
            "since the last look before the latest stop, against the same expected split. A "
            "failure adds srm_detected as one of 'srm' does."
        ),
    }


def _planned_split_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "minProperties": 2,
        "additionalProperties": {"type": "number", "exclusiveMinimum": 0},
        "description": (
            "Only with --planned-split: each arm's weight in the traffic split max_n_total was "
            "planned at, fixed at the first look. Without it, the plan is the first look's split."
        ),
    }


def _group_sequential_settings_schema() -> dict[str, Any]:
    treatment_map = {"type": "object"}
    return {
        "type": "object",
        "description": (
            "Set with --method group-sequential, null otherwise. A treatment is significant "
            "once |z| reached the boundary at this or an earlier look; raw_p_value is its "
            "smallest repeated p-value across looks."
        ),
        "properties": {
            "spending": {
                "type": "string",
                "enum": ["obrien-fleming", "pocock"],
                "description": "The alpha-spending function, fixed at the first look.",
            },
            "max_n_total": {
                "type": "integer",
                "minimum": 2,
                "description": "Planned maximum visitors across all arms, fixed at the first look.",
            },
            "planned_split": _planned_split_schema(),
            "max_n_total_remaining": {
                "type": "integer",
                "minimum": 1,
                "description": (
                    "Only once an arm is stopped: the planned maximum visitors across the arms "
                    "still running, their share of max_n_total at the planned_split (without one, "
                    "the first look's traffic split)."
                ),
            },
            "look_number": {
                "type": "integer",
                "minimum": 1,
                "description": "This look's number in the state file, counted from 1.",
            },
            "n_total": {
                "type": "integer",
                "minimum": 1,
                "description": "Visitors across all arms at this look, without stopped ones.",
            },
            "final_look": {
                "type": "boolean",
                "description": (
                    "n_total reached max_n_total (max_n_total_remaining once an arm is stopped): "
                    "this look spent what was left of alpha, and no "
                    "further looks are allowed."
                ),
            },
            "alpha_per_comparison": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": (
                    "Two-sided alpha each treatment spends over the whole test: alpha / the number "
                    "of treatments, or alpha for correction 'none'."
                ),
            },
            "information_fractions": {
                **treatment_map,
                "additionalProperties": {"type": "number", "exclusiveMinimum": 0},
                "description": (
                    "Per treatment, its information 1 / (1/n_c + 1/n_t) over what it would have "
                    "at max_n_total with the planned_split (without one, the first look's traffic "
                    "split)."
                ),
            },
            "alpha_spent": {
                **treatment_map,
                "additionalProperties": {"type": "number", "minimum": 0},
                "description": "Per treatment, the cumulative alpha spent by this look.",
            },
            "critical_values": {
                **treatment_map,
                "additionalProperties": {"type": ["number", "null"], "minimum": 0},
                "description": (
                    "Per treatment, this look's two-sided boundary on |z| at "
                    "alpha_per_comparison, or null when the look has no alpha to spend."
                ),
            },
            "previous_looks": {
                "type": "array",
                "items": _group_sequential_look_schema(),
                "description": "Every earlier look, as recorded in the state file.",
            },
            "repeated_p_values": {
                **treatment_map,
                "additionalProperties": {"type": "number", "minimum": 0, "maximum": 1},
                "description": "This look's own repeated p-value per treatment, unadjusted.",
            },
            "first_crossing_look": {
                **treatment_map,
                "additionalProperties": {"type": ["integer", "null"], "minimum": 1},
                "description": (
                    "The look at which each treatment first crossed, or null. Earlier looks that "
                    "failed SRM or came before the look that set the --winsorize cap are left out."
                ),
            },
            "running_intervals": {
                **treatment_map,
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "ci_low": {
                            "type": ["number", "null"],
                            "description": "Lower bound of the intersection, in metric units.",
                        },
                        "ci_high": {
                            "type": ["number", "null"],
                            "description": "Upper bound of the intersection, in metric units.",
                        },
                        "null_reason": {
                            "type": ["string", "null"],
                            "description": "Why the bounds are null; null when they are not.",
                        },
                    },
                    "required": ["ci_low", "ci_high", "null_reason"],
                    "additionalProperties": False,
                },
                "description": (
                    "The intersection of the repeated confidence intervals of this look and "
                    "the earlier looks first_crossing_look counts, per treatment (null when "
                    "they do not overlap)."
                ),
            },
            "srm_failed_looks": {
                "type": "array",
                "items": {"type": "integer", "minimum": 1},
                "description": (
                    "1-indexed look numbers whose SRM check failed (srm_passed=false), "
                    "including this look if it failed; empty when none. Earlier SRM-failed "
                    "looks are excluded from repeated p-value aggregation, "
                    "first_crossing_look, and running_intervals."
                ),
            },
        },
        "required": [
            "spending",
            "max_n_total",
            "look_number",
            "n_total",
            "final_look",
            "alpha_per_comparison",
            "information_fractions",
            "alpha_spent",
            "critical_values",
            "previous_looks",
            "repeated_p_values",
            "first_crossing_look",
            "running_intervals",
            "srm_failed_looks",
        ],
        "additionalProperties": False,
    }


def _variant_input_schema(*, submetric: bool = False) -> dict[str, Any]:
    properties: dict[str, Any] = {
        "name": {
            "type": "string",
            "minLength": 1,
            "description": (
                "Variant identifier, unique across variants. Surrounding whitespace is "
                "stripped; names differing only by case, Unicode form, or invisible format "
                "characters (Cf), or containing control characters, are rejected."
            ),
        },
        "visitors": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": (
                "Denominator units exposed to this variant. "
                + (
                    "Optional for statistical guardrails and secondary metrics; defaults to the "
                    "matching primary variant's visitors."
                    if submetric
                    else "Required positive integer, except for a quantile arm, where omitting "
                    "it or null means the number of values."
                )
            ),
        },
        "conversions": {
            "type": "integer",
            "minimum": 0,
            "description": (
                "Binary success count (0 <= conversions <= visitors). "
                "Required when metric is 'conversion_rate'."
            ),
        },
        "revenue_sum": {
            "type": ["number", "null"],
            "description": "Sum of per-visitor revenue. Required when metric is 'arpu'.",
        },
        "revenue_sum_squares": {
            "type": ["number", "null"],
            "description": (
                "Sum of squared per-visitor revenue (for variance estimation). "
                "Required when metric is 'arpu'. Rejected when float64 rounding of this sum "
                "could hide enough variance to matter: revenue far from zero with a small "
                "spread (1e7 + {0, 1}), or both arms at the same nonzero constant. Pass "
                "row-level data or subtract a constant from every value before aggregating."
            ),
        },
        "numerator_sum": {
            "type": ["number", "null"],
            "description": "Sum of per-unit numerators. Required when metric is 'ratio'.",
        },
        "numerator_sum_squares": {
            "type": ["number", "null"],
            "description": "Sum of squared per-unit numerators. Required when metric is 'ratio'.",
        },
        "denominator_sum": {
            "type": ["number", "null"],
            "description": (
                "Sum of per-unit denominators (must be positive). Required when metric is 'ratio'."
            ),
        },
        "denominator_sum_squares": {
            "type": ["number", "null"],
            "description": "Sum of squared per-unit denominators. Required when metric is 'ratio'.",
        },
        "numerator_denominator_sum": {
            "type": ["number", "null"],
            "description": (
                "Sum of per-unit numerator * denominator cross-products. "
                "Required when metric is 'ratio'."
            ),
        },
        "values": _nullable(
            {
                "type": "array",
                "minItems": 1,
                "items": {"type": "number"},
                "description": (
                    "Row-level observations, one per randomization unit (for example each "
                    "user's latency in ms). Required when metric is 'quantile', and only "
                    "allowed then; visitors defaults to their count."
                ),
            }
        ),
        "is_control": {
            "type": ["boolean", "null"] if submetric else "boolean",
            "description": (
                "Whether this variant is the control arm. "
                + (
                    "Inherited from primary variants if omitted; must not contradict primary."
                    if submetric
                    else "Exactly one variant must set is_control=true."
                )
            ),
        },
    }
    if not submetric:
        properties["expected_share"] = {
            "type": ["number", "null"],
            "exclusiveMinimum": 0,
            "description": (
                "Optional positive traffic-split weight for SRM checks. If used, must be set "
                "on every variant and cannot be combined with top-level expected_split."
            ),
        }
        properties["covariate_sum"] = {
            "type": ["number", "null"],
            "description": (
                "Optional sum of pre-experiment covariate X for CUPED variance reduction. "
                "Must be provided alongside covariate_sum_squares and outcome_covariate_sum on every variant."
            ),
        }
        properties["covariate_sum_squares"] = {
            "type": ["number", "null"],
            "description": (
                "Optional sum of squared pre-experiment covariate X^2 for CUPED variance reduction."
            ),
        }
        properties["outcome_covariate_sum"] = {
            "type": ["number", "null"],
            "description": (
                "Optional sum of outcome * pre-experiment covariate (Y * X) for single-covariate "
                "CUPED variance reduction."
            ),
        }
        properties["covariate_sums"] = _nullable(
            {
                "type": "array",
                "minItems": 1,
                "items": {"type": "number"},
                "description": (
                    "Optional length-p vector of pre-experiment covariate sums (sum_i X_{i,j}) for "
                    "multivariate CUPED. Must be provided alongside covariate_gram and "
                    "outcome_covariate_sums on every variant, and cannot be mixed with "
                    "single-covariate fields."
                ),
            }
        )
        properties["covariate_gram"] = _nullable(
            {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": "number"},
                },
                "description": (
                    "Optional symmetric p x p Gram matrix (sum_i X_i X_i^T) for multivariate "
                    "CUPED variance reduction."
                ),
            }
        )
        properties["outcome_covariate_sums"] = _nullable(
            {
                "type": "array",
                "minItems": 1,
                "items": {"type": "number"},
                "description": (
                    "Optional length-p vector of outcome-covariate cross-products "
                    "(sum_i Y_i X_{i,j}) for multivariate CUPED variance reduction."
                ),
            }
        )

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "required": ["name"],
        "additionalProperties": False,
    }
    if not submetric:
        schema["anyOf"] = [
            {"required": ["visitors"], "properties": {"visitors": {"type": "integer"}}},
            {"required": ["values"], "properties": {"values": {"type": "array"}}},
        ]
    return schema


def _ratio_denominator_schema() -> dict[str, Any]:
    schema = _ratio_component_schema("denominator")
    for arm in ("control", "treatment"):
        name = f"{arm}_effective_clusters"
        schema["properties"][name] = {
            "type": "number",
            "minimum": 0,
            "description": (
                f"The {arm} arm's effective number of rows (clusters), (sum d)^2 / sum d^2 over "
                "its row denominators d (Kish): the row count when rows are the same size, "
                "fewer when they vary, and at most 1 / p^2 when one row holds a share p of the "
                "arm. Below 20 in any arm, risk_flags holds few_clusters."
            ),
        }
        schema["required"].append(name)
    return schema


def _ratio_component_schema(side: str) -> dict[str, Any]:
    return {
        "type": "object",
        "description": f"Per-unit {side} mean (sum / visitors) in each arm and its lift.",
        "properties": {
            "control_mean": {"type": "number", "description": "The control's sum / visitors."},
            "treatment_mean": {"type": "number", "description": "The treatment's sum / visitors."},
            "absolute_lift": {"type": "number", "description": "treatment_mean - control_mean."},
            "relative_lift": {
                "type": ["number", "null"],
                "description": "absolute_lift / |control_mean|; null when control_mean is 0.",
            },
            "standard_error": {
                "type": "number",
                "minimum": 0,
                "description": (
                    "Unpooled standard error of absolute_lift, sqrt(s_c^2 / n_c + s_t^2 / n_t)."
                ),
            },
        },
        "required": [
            "control_mean",
            "treatment_mean",
            "absolute_lift",
            "relative_lift",
            "standard_error",
        ],
        "additionalProperties": False,
    }


def _ci_level_schema(description: str) -> dict[str, Any]:
    return {
        "type": ["number", "null"],
        "minimum": 0,
        "maximum": 1,
        "description": f"{description} Null exactly when ci_low and ci_high are null.",
    }


def _metric_columns_schema() -> dict[str, Any]:
    return {
        "type": ["array", "null"],
        "description": (
            "Row-level inputs: the guardrails and secondary metrics read from their own columns "
            "(--metrics or [tool.abwise]); absent when none are."
        ),
        "items": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["guardrail", "secondary_metric"],
                    "description": "Which result list holds the metric.",
                },
                "index": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "The metric's position in its input list, from 0.",
                },
                "name": {"type": "string", "description": "The metric's name."},
                "column": {"type": "string", "description": "The header its values came from."},
                "numerator_column": {
                    "type": "string",
                    "description": "A ratio's numerator header.",
                },
                "denominator_column": {
                    "type": "string",
                    "description": "A ratio's denominator header.",
                },
                "blank_outcomes": {
                    "type": ["object", "null"],
                    "additionalProperties": {"type": "integer", "minimum": 0},
                    "description": (
                        "Rows skipped for this metric because its cell was blank, per arm; absent "
                        "when none were. Raises blank_outcomes in the metric's diagnostics."
                    ),
                },
                "blank_outcome_check": {
                    "type": ["object", "null"],
                    "description": (
                        "The balance check of input_interpretation.blank_outcome_check, with the "
                        "same fields, on this metric's blank cells. When it fails, the metric's "
                        "diagnostics hold blank_outcome_imbalance; a guardrail's also goes to "
                        "risk_flags, gates --recommend and fails --aa."
                    ),
                },
            },
            "required": ["kind", "name"],
        },
    }


def _diagnostics_schema(description: str) -> dict[str, Any]:
    return {
        "type": "array",
        "items": {
            "type": "string",
            "enum": [
                "heavy_tailed_revenue",
                "sparse_conversions",
                "insufficient_arpu_variance",
                "few_clusters",
                "blank_outcomes",
                "blank_outcome_imbalance",
            ],
        },
        "description": (
            f"{description}, by the rules that raise the same names in risk_flags for the primary "
            "metric. They are not copied to risk_flags and change no verdict, except that a "
            "guardrail's blank_outcome_imbalance is copied and gates --recommend."
        ),
    }


def _comparison_result_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "treatment": {"type": "string", "description": "Name of the treatment arm."},
            "control": {"type": "string", "description": "Name of the control arm."},
            "metric": {
                "type": "string",
                "enum": ["conversion_rate", "arpu", "ratio", "quantile"],
                "description": "The metric compared.",
            },
            "control_rate": {
                "type": "number",
                "description": (
                    "The control's estimate in metric units: a rate, mean, ratio or sample "
                    "quantile. The CUPED-adjusted mean on the primary metric under CUPED, and the "
                    "stratum-weighted estimate in stratified.overall."
                ),
            },
            "treatment_rate": {
                "type": "number",
                "description": "The treatment's estimate, on the same basis as control_rate.",
            },
            "absolute_lift": {
                "type": "number",
                "description": (
                    "treatment_rate - control_rate, in metric units. A Bayesian prior moves the "
                    "interval but not this estimate."
                ),
            },
            "relative_lift": {
                "type": ["number", "null"],
                "description": (
                    "absolute_lift / |control_rate| (using the unadjusted control mean under "
                    "CUPED); null when the control mean is 0 or within summation rounding of 0."
                ),
            },
            "test": {
                "type": ["string", "null"],
                "enum": [*COMPARISON_TESTS, None],
                "description": (
                    "The two-sided test of no difference behind p_value, raw_p_value and "
                    "significant; stratified.overall rows use the stratified_ names. CUPED runs "
                    "the same test on the adjusted means. A guardrail's margin is tested "
                    "separately: see its own test and reason. Null exactly when p_value is null, "
                    "so always for Bayesian."
                ),
            },
            "p_value": {
                "type": ["number", "null"],
                "description": (
                    "The p-value adjusted for multiple comparisons: across treatments by "
                    "'correction', or across all secondary metrics and treatments with "
                    "secondary_correction 'bh'. A guardrail's is not adjusted. Always-valid for "
                    "sequential, and from the alpha-spending boundary for group-sequential. Null "
                    "for Bayesian and when null_reason is set."
                ),
            },
            "raw_p_value": {
                "type": ["number", "null"],
                "description": (
                    "The p-value before adjustment. Sequential: min(1, 1 / e), with e the e_value "
                    "or, with --state, sequential_state.decision_e_values. Group-sequential: the "
                    "smallest repeated p-value over the looks that count. Null when p_value is."
                ),
            },
            "test_statistic": {
                "type": ["number", "null"],
                "description": (
                    "Fixed: the z or t statistic of 'test', null for Fisher's exact test and when "
                    "arms that differ have no variance. Group-sequential: this look's z. Null for "
                    "sequential, Bayesian and an untested comparison."
                ),
            },
            "degrees_of_freedom": {
                "type": ["number", "null"],
                "description": (
                    "Fixed t-tests only (arpu, and any metric under CUPED): Welch-Satterthwaite "
                    "degrees of freedom. Null otherwise."
                ),
            },
            "e_value": {
                "type": ["number", "null"],
                "description": (
                    "Sequential only: this look's own mSPRT e-value. With --state, significant can "
                    "rest on an earlier look's larger one (sequential_state.decision_e_values). An "
                    "untested comparison has 1, or null in stratified.overall."
                ),
            },
            "e_threshold": {
                "type": ["number", "null"],
                "description": (
                    "Sequential only: the e-value at which the correction calls a comparison "
                    "significant (n_comparisons / alpha for bonferroni)."
                ),
            },
            "significant": {
                "type": ["boolean", "null"],
                "description": (
                    "The verdict of 'test' after correction, two-sided. Fixed: p_value <= alpha. "
                    "Sequential: the e-value behind raw_p_value >= e_threshold. Group-sequential: "
                    "raw_p_value <= alpha_per_comparison. A guardrail's comparison is tested at 2 "
                    "* alpha (alpha capped at 0.5) and does not decide the guardrail: read its "
                    "'passed'. Null for Bayesian and when null_reason is set."
                ),
            },
            "probability_beats_control": {
                "type": ["number", "null"],
                "description": (
                    "Bayesian only: posterior probability that the treatment's value is higher "
                    "than the control's, or lower for the primary metric when primary_direction "
                    "is 'decrease'."
                ),
            },
            "expected_loss": {
                "type": ["number", "null"],
                "description": (
                    "Bayesian only: E[max(control - treatment, 0)], the expected loss in metric "
                    "units from choosing this treatment over the control when higher is better. "
                    "E[max(treatment - control, 0)] for the primary metric when "
                    "primary_direction is 'decrease'. Null when it does not exist (risk flag "
                    "expected_loss_undefined)."
                ),
            },
            "probability_best": {
                "type": ["number", "null"],
                "description": (
                    "Bayesian only: posterior probability that this treatment has the highest "
                    "value of all arms, control included, or the lowest for the primary metric "
                    "when primary_direction is 'decrease'."
                ),
            },
            "multi_arm_expected_loss": {
                "type": ["number", "null"],
                "description": (
                    "Bayesian only: E[max_j(theta_j) - theta_i], the expected loss against the "
                    "best of all arms, in metric units. E[theta_i - min_j(theta_j)] for the "
                    "primary metric when primary_direction is 'decrease'. Null when it does not "
                    "exist (risk flag expected_loss_undefined)."
                ),
            },
            "probability_in_rope": {
                "type": ["number", "null"],
                "minimum": 0,
                "maximum": 1,
                "description": (
                    "Bayesian only, when rope or relative_rope is set: posterior probability "
                    "that the lift (absolute, or relative under relative_rope) falls within "
                    "[low, high]."
                ),
            },
            "probability_above_rope": {
                "type": ["number", "null"],
                "minimum": 0,
                "maximum": 1,
                "description": (
                    "Bayesian only, when rope or relative_rope is set: posterior probability "
                    "that the lift (absolute, or relative under relative_rope) exceeds high."
                ),
            },
            "probability_below_rope": {
                "type": ["number", "null"],
                "minimum": 0,
                "maximum": 1,
                "description": (
                    "Bayesian only, when rope or relative_rope is set: posterior probability "
                    "that the lift (absolute, or relative under relative_rope) is below low."
                ),
            },
            "rope_status": {
                "enum": [
                    "above_rope",
                    "below_rope",
                    "equivalent",
                    "futile",
                    "inconclusive",
                    "undefined",
                    None,
                ],
                "description": (
                    "Where the interval (ci_low/ci_high for rope, relative_ci_low/"
                    "relative_ci_high for relative_rope) lies against the ROPE [low, high]: "
                    "above_rope (all above high), below_rope (all below low), equivalent (all "
                    "inside), futile (below high but reaching under low), inconclusive (reaches "
                    "above high), undefined (no interval, e.g. a relative ROPE with a control "
                    "of 0). When primary_direction is 'decrease', futile is above low but reaching "
                    "over high, and inconclusive reaches below low. null when no ROPE is set. Every method."
                ),
            },
            "non_inferiority": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {
                            "margin": {
                                "type": "number",
                                "exclusiveMinimum": 0,
                                "exclusiveMaximum": 1,
                                "description": "The relative margin, a fraction of the control.",
                            },
                            "deciding_bound": {
                                "type": ["number", "null"],
                                "description": (
                                    "relative_ci_low, the lower bound of the "
                                    "(1 - alpha_per_comparison) relative interval, or "
                                    "relative_ci_high, its upper bound, when "
                                    "primary_direction is 'decrease'; null when "
                                    "there is no finite bound. When the verdict stands from an "
                                    "earlier look (non_inferior_look), that look's bound."
                                ),
                            },
                            "non_inferior": {
                                "type": ["boolean", "null"],
                                "description": (
                                    "true when deciding_bound > -margin (< margin when "
                                    "primary_direction is 'decrease'): a one-sided test at "
                                    "alpha_per_comparison / 2. null with null_reason when "
                                    "deciding_bound is null."
                                ),
                            },
                            "null_reason": {
                                "type": ["string", "null"],
                                "description": "Why there is no verdict; null when there is one.",
                            },
                            "non_inferior_look": {
                                "type": ["integer", "null"],
                                "minimum": 1,
                                "description": (
                                    "With a sequential --state, the first look non-inferiority "
                                    "was shown at, if it stands: unless this look's estimate "
                                    "is beyond the margin, or an earlier look's whole relative "
                                    "interval was. null otherwise."
                                ),
                            },
                        },
                        "required": [
                            "margin",
                            "deciding_bound",
                            "non_inferior",
                            "null_reason",
                            "non_inferior_look",
                        ],
                        "additionalProperties": False,
                    },
                    {"type": "null"},
                ],
                "description": (
                    "Fixed and sequential primary comparisons with non_inferiority_margin only: the "
                    "non-inferiority verdict on the relative lift. null otherwise, including "
                    "for guardrail and secondary-metric comparisons."
                ),
            },
            "ci_low": {
                "type": ["number", "null"],
                "description": (
                    "Lower bound of the interval for the absolute lift, in metric units, at the "
                    "level in ci_level: credible (Bayesian), confidence (fixed), always-valid "
                    "(sequential) or repeated confidence (group-sequential). It uses this look's "
                    "data only, also with --state: see running_intervals for all looks. Null when "
                    "no finite interval exists."
                ),
            },
            "ci_high": {
                "type": ["number", "null"],
                "description": "Upper bound of the interval that ci_low describes.",
            },
            "ci_level": _ci_level_schema(
                "Level of ci_low/ci_high and of the relative interval: 1 - alpha for Bayesian, "
                "1 - alpha_per_comparison for fixed, sequential and group-sequential (over all "
                "looks for the last two), and 1 - 2 * alpha for a fixed or sequential guardrail's "
                "comparison (alpha capped at 0.5)."
            ),
            "relative_ci_low": {
                "type": ["number", "null"],
                "description": (
                    "Interval for relative_lift at ci_level: Bayesian posterior quantiles; fixed "
                    "and sequential (always-valid) Fieller interval (a fixed conversion_rate "
                    "without CUPED uses the Koopman score interval for the rate ratio instead); "
                    "null for group-sequential, and null in stratified.overall unless Bayesian. "
                    "Never below -1 for conversion_rate. Null when the "
                    "control mean is 0 or (Fieller) its own interval contains 0. "
                    "sparse_conversions can come from the pooled or the stratified tables; "
                    "under fixed, where test_statistic is null, significant follows Fisher's "
                    "exact test, and this interval and ci_low/ci_high can disagree with it "
                    "either way."
                ),
            },
            "relative_ci_high": {
                "type": ["number", "null"],
                "description": (
                    "Interval for relative_lift at ci_level: Bayesian posterior quantiles; fixed "
                    "and sequential (always-valid) Fieller interval (a fixed conversion_rate "
                    "without CUPED uses the Koopman score interval for the rate ratio instead); "
                    "null for group-sequential, and null in stratified.overall unless Bayesian. "
                    "Never below -1 for conversion_rate. Null when the "
                    "control mean is 0 or (Fieller) its own interval contains 0. "
                    "sparse_conversions can come from the pooled or the stratified tables; "
                    "under fixed, where test_statistic is null, significant follows Fisher's "
                    "exact test, and this interval and ci_low/ci_high can disagree with it "
                    "either way."
                ),
            },
            "sequential_tau": {
                "type": ["number", "null"],
                "minimum": 0,
                "description": (
                    "Sequential only: the mSPRT mixing scale this comparison used, given or "
                    "default, in the metric's unit; null for other methods. 0 only for an ARPU "
                    "or ratio comparison whose means and standard error are all 0."
                ),
            },
            "ratio_components": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {
                            "numerator": _ratio_component_schema("numerator"),
                            "denominator": _ratio_denominator_schema(),
                        },
                        "required": ["numerator", "denominator"],
                        "additionalProperties": False,
                    },
                    {"type": "null"},
                ],
                "description": (
                    "Ratio metrics only: which side of the ratio moved, as per-unit means of the "
                    "numerator and denominator. Descriptive, with no test or interval. Null for "
                    "other metrics and for stratum-weighted overall rows."
                ),
            },
            "quantile": {
                "type": ["number", "null"],
                "exclusiveMinimum": 0,
                "exclusiveMaximum": 1,
                "description": (
                    "The quantile level compared (0.95 for a p95) when metric is 'quantile'; "
                    "null otherwise. control_rate and treatment_rate are then the arms' sample "
                    "quantiles."
                ),
            },
            "null_reason": {
                "type": ["string", "null"],
                "description": (
                    "Why the comparison is not tested: an ARPU arm (control or treatment) has "
                    "fewer than 2 visitors, so there is no variance estimate. p_value, "
                    "raw_p_value, test_statistic, significant and the interval are then null "
                    "(read as cannot estimate, never as no effect), and risk_flags holds "
                    "insufficient_arpu_variance. Fixed, sequential and group-sequential only; "
                    "null when the comparison is tested, and always null for Bayesian."
                ),
            },
        },
        "required": [
            "treatment",
            "control",
            "metric",
            "control_rate",
            "treatment_rate",
            "absolute_lift",
            "relative_lift",
            "test",
            "p_value",
            "raw_p_value",
            "test_statistic",
            "degrees_of_freedom",
            "e_value",
            "e_threshold",
            "significant",
            "probability_beats_control",
            "expected_loss",
            "probability_best",
            "multi_arm_expected_loss",
            "probability_in_rope",
            "probability_above_rope",
            "probability_below_rope",
            "rope_status",
            "non_inferiority",
            "ci_low",
            "ci_high",
            "ci_level",
            "relative_ci_low",
            "relative_ci_high",
            "sequential_tau",
            "ratio_components",
            "quantile",
            "null_reason",
        ],
        "additionalProperties": False,
    }


def _bayesian_arm_summary_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "variant": {"type": "string", "description": "Name of the arm."},
            "is_control": {"type": "boolean", "description": "Whether the arm is the control."},
            "probability_best": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
                "description": (
                    "Posterior probability that the arm has the highest value of all arms, or the "
                    "lowest for the primary metric when primary_direction is 'decrease'. Sums to 1 "
                    "over the arms."
                ),
            },
            "multi_arm_expected_loss": {
                "type": ["number", "null"],
                "minimum": 0,
                "description": (
                    "E[max_j(theta_j) - theta_i], or E[theta_i - min_j(theta_j)] for the primary "
                    "metric when primary_direction is 'decrease'; null when an arm's posterior "
                    "mean has no expected value (risk flag expected_loss_undefined)."
                ),
            },
        },
        "required": ["variant", "is_control", "probability_best", "multi_arm_expected_loss"],
        "additionalProperties": False,
    }


def build_analyze_input_schema() -> dict[str, Any]:
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ioyard.dev/abwise/schemas/v{SCHEMA_VERSION}/analyze-input.json",
        "title": "abwise analyze input",
        "description": (
            f"Input JSON contract for 'abwise analyze' (schema_version {SCHEMA_VERSION})."
        ),
        "type": "object",
        "$defs": {
            "VariantInput": _variant_input_schema(submetric=False),
            "SubmetricVariantInput": _variant_input_schema(submetric=True),
            "ThresholdGuardrailInput": {
                "type": "object",
                "description": (
                    "Threshold guardrail: a deterministic check comparing two point values "
                    "(control vs treatment) with no uncertainty."
                ),
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "control": {"type": "number"},
                    "treatment": {"type": "number"},
                    "direction": {
                        "type": "string",
                        "enum": ["decrease", "increase"],
                        "default": "decrease",
                        "description": (
                            "'decrease' means lower is better (fails if treatment increases "
                            "beyond max_relative_change); 'increase' means higher is better."
                        ),
                    },
                    "max_relative_change": {
                        "type": "number",
                        "minimum": 0,
                        "default": 0.0,
                        "description": "Maximum tolerated relative regression (e.g. 0.03 for 3%).",
                    },
                },
                "required": ["name", "control", "treatment"],
                "additionalProperties": False,
            },
            "StatisticalGuardrailInput": {
                "type": "object",
                "description": (
                    "Per-variant statistical guardrail evaluated with the active inference method "
                    "(bayesian, sequential, or fixed). Failures exclude only the failing variant(s) "
                    "in A/B/n recommendations."
                ),
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "metric": {
                        "type": "string",
                        "enum": ["conversion_rate", "arpu", "ratio", "quantile"],
                    },
                    "quantile": _QUANTILE_LEVEL_INPUT,
                    "direction": {
                        "type": "string",
                        "enum": ["decrease", "increase"],
                        "default": "decrease",
                    },
                    "max_relative_change": {
                        "type": "number",
                        "minimum": 0,
                        "default": 0.0,
                    },
                    "sequential_tau": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0,
                        "default": None,
                        "description": (
                            "mSPRT mixing parameter for this guardrail (prior std on the "
                            "absolute effect, in its metric's unit). Only applies when "
                            "method='sequential'; defaults to 10% of the average of its two "
                            "arms' rates or means, and for conversion_rate to at least "
                            "0.01 * sqrt(p * (1 - p)) at their average rate p, so it does not "
                            "collapse at rare rates. Never inherited from the primary metric's "
                            "sequential_tau."
                        ),
                    },
                    "test": {
                        "type": ["string", "null"],
                        "enum": ["harm", "non_inferiority", None],
                        "default": None,
                        "description": (
                            "'harm' (default) fails only when the data show a regression "
                            "beyond the margin. 'non_inferiority' passes only when the data "
                            "rule such a regression out; an inconclusive result neither passes "
                            "nor blocks, but holds that variant's ship recommendation. Both "
                            "test each arm one-sided at alpha, uncorrected across arms."
                        ),
                    },
                    "variants": {
                        "type": "array",
                        "minItems": 2,
                        "items": {"$ref": "#/$defs/SubmetricVariantInput"},
                    },
                },
                "required": ["name", "metric", "variants"],
                "additionalProperties": False,
            },
            "SecondaryMetricInput": {
                "type": "object",
                "description": (
                    "Informational metric evaluated alongside the primary metric. "
                    "Does not block recommendations."
                ),
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "metric": {
                        "type": "string",
                        "enum": ["conversion_rate", "arpu", "ratio", "quantile"],
                    },
                    "quantile": _QUANTILE_LEVEL_INPUT,
                    "sequential_tau": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0,
                        "default": None,
                        "description": (
                            "mSPRT mixing parameter for this secondary metric (prior std on the "
                            "absolute effect, in its metric's unit). Only applies when "
                            "method='sequential'; defaults to 10% of the average of its two "
                            "arms' rates or means. Never inherited from the primary metric's "
                            "sequential_tau."
                        ),
                    },
                    "variants": {
                        "type": "array",
                        "minItems": 2,
                        "items": {"$ref": "#/$defs/SubmetricVariantInput"},
                    },
                },
                "required": ["name", "metric", "variants"],
                "additionalProperties": False,
            },
            "DecisionPolicyInput": {
                "type": "object",
                "description": (
                    "Opt-in recommendation policy. Set enabled=true for any method to emit a "
                    "recommendation; threshold fields apply in Bayesian mode only, and other "
                    "methods reject a non-null one. Set at most one "
                    "of max_expected_loss and max_relative_expected_loss; with neither, "
                    "conversion_rate defaults to max_expected_loss=0.001 while arpu and ratio "
                    "default to max_relative_expected_loss=0.01."
                ),
                "properties": {
                    "enabled": {"type": "boolean", "default": True},
                    "must_not_break_strata": {
                        "type": ["array", "null"],
                        "items": {"type": "string", "minLength": 1},
                        "uniqueItems": True,
                        "description": (
                            "Strata of the input that must not regress: a treatment that "
                            "is significantly worse than control in one of them "
                            "(stratified.regressions) is excluded from shipping. Needs "
                            "stratified input; any method."
                        ),
                    },
                    "bayes_prob_beats_control": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0,
                        "exclusiveMaximum": 1,
                        "default": 0.95,
                    },
                    "max_expected_loss": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "description": (
                            "Absolute expected-loss cap, in metric units (defaults to 0.001 for "
                            "conversion_rate when neither expected-loss field is set)."
                        ),
                    },
                    "max_relative_expected_loss": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "description": (
                            "Expected-loss cap as a fraction of |control value| (e.g. 0.01 = "
                            "1% of the observed control rate, mean or ratio; defaults to 0.01 "
                            "for arpu and ratio when neither expected-loss field is set). Never "
                            "met when the control value is 0."
                        ),
                    },
                },
                "additionalProperties": False,
            },
            "BetaPriorInput": {
                "type": "object",
                "description": (
                    "Conjugate Beta(alpha_prior, beta_prior) prior for Bayesian conversion_rate "
                    "(without CUPED)."
                ),
                "properties": {
                    "alpha_prior": {"type": "number", "exclusiveMinimum": 0, "maximum": 1e15},
                    "beta_prior": {"type": "number", "exclusiveMinimum": 0, "maximum": 1e15},
                },
                "required": ["alpha_prior", "beta_prior"],
                "additionalProperties": False,
            },
            "NigPriorInput": {
                "type": "object",
                "description": (
                    "Conjugate Normal-Inverse-Gamma(mu0, kappa0, alpha0, beta0) prior for "
                    "Bayesian ARPU or CUPED-adjusted metrics."
                ),
                "properties": {
                    "mu0": {"type": "number"},
                    "kappa0": {"type": "number", "exclusiveMinimum": 0, "maximum": 1e15},
                    "alpha0": {"type": "number", "exclusiveMinimum": 0, "maximum": 1e15},
                    "beta0": {"type": "number", "exclusiveMinimum": 0},
                },
                "required": ["mu0", "kappa0", "alpha0", "beta0"],
                "additionalProperties": False,
            },
            "BayesianPriorsInput": {
                "type": "object",
                "description": (
                    "Optional custom conjugate priors for Bayesian mode. Use 'beta' for "
                    "unadjusted conversion_rate and 'nig' for ARPU or CUPED-adjusted metrics "
                    "(not supported for ratio)."
                ),
                "properties": {
                    "beta": {"$ref": "#/$defs/BetaPriorInput"},
                    "nig": {"$ref": "#/$defs/NigPriorInput"},
                },
                "minProperties": 1,
                "additionalProperties": False,
            },
            "StratumInput": {
                "type": "object",
                "description": (
                    "One subgroup stratum with per-variant counts or sufficient statistics. "
                    "Every stratum must contain the same variant names and control arm."
                ),
                "properties": {
                    "name": {
                        "type": "string",
                        "minLength": 1,
                        "description": (
                            "Stratum identifier, unique across strata. Names differing only by "
                            "case, Unicode form, or invisible format characters (Cf) are rejected."
                        ),
                    },
                    "variants": {
                        "type": "array",
                        "minItems": 2,
                        "items": {"$ref": "#/$defs/VariantInput"},
                        "description": "Experiment arms observed within this stratum.",
                    },
                },
                "required": ["name", "variants"],
                "additionalProperties": False,
            },
        },
        "properties": {
            "experiment_name": {
                "type": ["string", "null"],
                "default": "experiment",
                "description": "Human-readable experiment identifier.",
            },
            "look_id": {
                "type": ["string", "null"],
                "minLength": 1,
                "default": None,
                "description": (
                    "Optional caller-supplied identifier for this analysis look (e.g. 'day-2'). "
                    "Echoed in analysis_settings.look_id and excluded from input_hash. With "
                    "method='fixed', adds 'fixed_horizon_peeking' to risk_flags unless "
                    "planned_n_total is set."
                ),
            },
            "method": {
                "type": ["string", "null"],
                "enum": ["bayesian", "sequential", "fixed", "group-sequential", None],
                "description": (
                    "Inference method: 'bayesian', 'sequential' (always-valid mSPRT), "
                    "'fixed' (single-look frequentist), or 'group-sequential' (a few planned "
                    "looks with Lan-DeMets alpha-spending boundaries; needs --state and, at the "
                    "first look, --max-n-total). No default: when this is null or absent, "
                    "--method or [tool.abwise] method must set it, or analyze exits 2."
                ),
            },
            "primary_metric": {
                "type": ["string", "null"],
                "enum": ["conversion_rate", "arpu", "ratio", "quantile", None],
                "default": "conversion_rate",
                "description": (
                    "Primary metric model. 'quantile' needs top-level quantile, per-variant "
                    "values, and method 'fixed'."
                ),
            },
            "primary_direction": {
                "type": ["string", "null"],
                "enum": ["increase", "decrease", None],
                "default": "increase",
                "description": (
                    "Which way the primary metric improves; never guessed from its name. "
                    "'decrease' (churn, refund rate, delivery time) makes lower better in the "
                    "recommendation, probability_beats_control, expected_loss, probability_best, "
                    "multi_arm_expected_loss and stratified.regressions. Lifts, intervals, "
                    "p-values and e-values keep their sign, and guardrails and secondary metrics "
                    "are not affected."
                ),
            },
            "quantile": _QUANTILE_LEVEL_INPUT,
            "alpha": {
                "type": ["number", "null"],
                "minimum": 1e-10,
                "exclusiveMaximum": 1,
                "default": 0.05,
                "description": (
                    "Type I error rate for the family of treatment-vs-control comparisons; "
                    "'correction' picks how it is controlled for A/B/n."
                ),
            },
            "correction": {
                "type": ["string", "null"],
                "enum": ["none", "bonferroni", "holm", "bh", "ebh", None],
                "default": None,
                "description": (
                    "Multiple-comparison correction across treatments for method 'sequential' "
                    "or 'fixed': 'bonferroni' (default) or 'holm' control the family-wise error "
                    "rate, 'bh' (Benjamini-Hochberg) and 'ebh' (e-BH on mSPRT e-values, "
                    "sequential only) the false discovery rate, 'none' applies no correction. "
                    "Statistical guardrails ignore it: each arm is tested one-sided at alpha. "
                    "Must be null or 'none' for method 'bayesian'."
                ),
            },
            "sequential_tau": {
                "type": ["number", "null"],
                "exclusiveMinimum": 0,
                "default": None,
                "description": (
                    "mSPRT mixing parameter (prior std on absolute effect) for the primary "
                    "metric only. Only applies when method='sequential'; defaults to 10% of "
                    "the average of the two arms' rates or means. Secondary metrics and "
                    "statistical guardrails set their own."
                ),
            },
            "variants": {
                "type": ["array", "null"],
                "minItems": 2,
                "items": {"$ref": "#/$defs/VariantInput"},
                "description": (
                    "Experiment arms (at least 2; exactly one with is_control=true). "
                    "May be omitted when 'strata' is supplied and will be aggregated across strata."
                ),
            },
            "strata": {
                "type": ["array", "null"],
                "default": [],
                "items": {"$ref": "#/$defs/StratumInput"},
                "description": (
                    "Optional subgroup strata (at least 2 when non-empty) for stratified "
                    "analysis and interaction testing. If both 'variants' and 'strata' are "
                    "provided, top-level variant totals must match the summed strata."
                ),
            },
            "expected_split": {
                "anyOf": [
                    {
                        "type": "array",
                        "minItems": 2,
                        "items": {"type": "number", "exclusiveMinimum": 0},
                    },
                    {
                        "type": "object",
                        "minProperties": 2,
                        "additionalProperties": {"type": "number", "exclusiveMinimum": 0},
                    },
                    {"type": "null"},
                ],
                "default": None,
                "description": (
                    "Expected traffic allocation weights for SRM checks, either in variant order "
                    "or mapped by variant name. Weights are normalized to sum to 1.0."
                ),
            },
            "guardrails": {
                "type": ["array", "null"],
                "default": [],
                "items": {
                    "oneOf": [
                        {"$ref": "#/$defs/StatisticalGuardrailInput"},
                        {"$ref": "#/$defs/ThresholdGuardrailInput"},
                    ]
                },
                "description": "Guardrail checks (per-variant statistical or threshold).",
            },
            "secondary_metrics": {
                "type": ["array", "null"],
                "default": [],
                "items": {"$ref": "#/$defs/SecondaryMetricInput"},
                "description": "Optional secondary metrics evaluated for full-experiment readouts.",
            },
            "secondary_correction": {
                "type": ["string", "null"],
                "enum": ["per_metric", "bh", None],
                "default": None,
                "description": (
                    "How secondary metrics' p-values are adjusted for method 'sequential' or "
                    "'fixed'. 'per_metric' (default): each secondary metric is its own family "
                    "under 'correction'. 'bh': Benjamini-Hochberg false discovery rate control "
                    "at alpha across every (secondary metric, treatment) pair, as e-BH on the "
                    "mSPRT e-values for sequential. Must be null or 'per_metric' for method "
                    "'bayesian'."
                ),
            },
            "decision_policy": _nullable({"$ref": "#/$defs/DecisionPolicyInput"}),
            "samples": {
                "type": ["integer", "null"],
                "minimum": 1000,
                "default": 50000,
                "description": (
                    "Posterior Monte Carlo sample count, at least 1000. Only applies when "
                    "method='bayesian'; "
                    "rejected for sequential and fixed."
                ),
            },
            "random_seed": {
                "type": ["integer", "null"],
                "minimum": 0,
                "default": 7,
                "description": (
                    "Random seed for reproducible Bayesian sampling. Only applies when "
                    "method='bayesian'; rejected for sequential and fixed."
                ),
            },
            "priors": {
                **_nullable({"$ref": "#/$defs/BayesianPriorsInput"}),
                "default": None,
                "description": (
                    "Optional custom conjugate priors for Bayesian mode (beta for unadjusted "
                    "conversion_rate; nig for ARPU or CUPED). Only applies when method='bayesian'."
                ),
            },
            "rope": {
                "anyOf": [
                    {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 2,
                        "items": {"type": "number"},
                    },
                    {"type": "null"},
                ],
                "default": None,
                "description": (
                    "Optional Region of Practical Equivalence [low, high] (low <= 0 < high) on "
                    "absolute lift, in metric units (low < 0 <= high when primary_direction is "
                    "'decrease', where low takes the place of high below). Every method reports rope_status; with "
                    "the recommendation on, a ship also needs the point estimate >= high "
                    "(or P(above ROPE) >= 0.5 for Bayesian, which can fire when rope_status is "
                    "'inconclusive'), and an interval that rules out lifts above high gives "
                    "do_not_ship. Not with relative_rope."
                ),
            },
            "relative_rope": {
                "anyOf": [
                    {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 2,
                        "items": {"type": "number"},
                    },
                    {"type": "null"},
                ],
                "default": None,
                "description": (
                    "Optional ROPE [low, high] (low <= 0 < high) on relative lift, as a fraction "
                    "of the control (e.g. [-0.02, 0.02]); high is the minimum meaningful lift "
                    "(low < 0 <= high, and low is, when primary_direction is 'decrease'). "
                    "Gates the recommendation like rope. Not with rope, method='group-sequential', "
                    "or strata outside method='bayesian'."
                ),
            },
            "non_inferiority_margin": {
                "type": ["number", "null"],
                "exclusiveMinimum": 0,
                "exclusiveMaximum": 1,
                "default": None,
                "description": (
                    "Optional relative non-inferiority margin for the primary metric, a "
                    "fraction of the control (e.g. 0.02 for 2%). method='fixed' or 'sequential' "
                    "only. Each "
                    "comparison reports non_inferiority: non-inferior when relative_ci_low "
                    "> -margin (relative_ci_high < margin when primary_direction is 'decrease'), a "
                    "one-sided test at alpha_per_comparison / 2. With the "
                    "recommendation on, ships the non-inferior treatment with the largest "
                    "relative lift (the smallest under 'decrease'), otherwise do_not_ship (for sequential, stop_and_rollback "
                    "when every treatment is significantly worse, else "
                    "continue_collecting_data). Not with strata, correction 'holm', 'bh' or "
                    "'ebh', rope or relative_rope."
                ),
            },
            "planned_n_total": {
                "type": ["integer", "null"],
                "minimum": 2,
                "default": None,
                "description": (
                    "Optional planned total of 'visitors' across all arms (n_total from "
                    "'abwise duration'). method='fixed' or 'bayesian' only. Below it, adds "
                    "'before_planned_sample' to risk_flags and holds an opted-in "
                    "recommendation at continue_collecting_data; more than 10% past it, adds "
                    "'past_planned_sample'. 'fixed_horizon_peeking' then marks reads below it, "
                    "whatever look_id says. Estimates and intervals never change."
                ),
            },
            "stopped_arms": {
                "type": ["array", "null"],
                "items": {"type": "string", "minLength": 1},
                "default": None,
                "description": (
                    "Optional treatments switched off mid-test, as --stopped-arm. method="
                    "'sequential' or 'group-sequential' with --state only, and not with "
                    "correction 'bh' or 'ebh'. Leave their rows out of variants: the state file "
                    "keeps each one's last look and remembers it at later looks, and the others "
                    "are tested on in a family of the original size."
                ),
            },
            "covariate_names": {
                **_nullable(
                    {
                        "type": "array",
                        "minItems": 1,
                        "uniqueItems": True,
                        "items": {"type": "string", "minLength": 1},
                    }
                ),
                "default": None,
                "description": (
                    "Optional list of distinct non-empty names labeling the CUPED covariate(s) "
                    "for diagnostics (length must match the covariate dimension p)."
                ),
            },
            "input_interpretation": {
                "type": ["object", "null"],
                "not": {"type": "object", "required": ["bootstrap_ci"]},
                "description": (
                    "Optional metadata describing how tabular inputs were parsed. "
                    "bootstrap_ci is computed by --bootstrap-samples and cannot be supplied. "
                    "The fields analyze reads (such as blank_outcomes, blank_outcome_check, "
                    "winsorization and cuped) must have the shape a table run writes."
                ),
            },
        },
        "anyOf": [
            {"required": ["variants"]},
            {"required": ["strata"]},
        ],
        "additionalProperties": False,
    }


def _srm_result_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "passed": {
                "type": "boolean",
                "description": (
                    "Whether p_value is at or above the cutoff: 0.001, or 0.001 / S for each of S "
                    "strata. False means a sample ratio mismatch."
                ),
            },
            "p_value": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
                "description": (
                    "The p-value of the test in 'test'. A monte_carlo p-value has a floor of "
                    "1 / 1,000,001 (about 1e-6), reported when no simulated split was as "
                    "extreme as the observed one; 'reason' then reads 'p <= 1e-06'."
                ),
            },
            "test": {
                "enum": ["chi_square", "exact_binomial", "monte_carlo"],
                "description": (
                    "The test behind p_value: the chi-square goodness-of-fit test when every arm "
                    "expects at least 1000 visitors; otherwise the exact binomial test for two "
                    "arms, or for more a Monte Carlo test of the chi-square statistic (seeded, "
                    "so the same counts give the same p-value)."
                ),
            },
            "variants": {
                "type": ["array", "null"],
                "minItems": 2,
                "items": {"type": "string"},
                "description": (
                    "The arm behind each entry of 'observed', 'expected' and "
                    "'expected_proportions', in the same order. Null only from 'abwise srm' "
                    "given counts without names."
                ),
            },
            "observed": {
                "type": "array",
                "minItems": 2,
                "items": {"type": "integer", "minimum": 0},
                "description": "Visitors counted in each arm.",
            },
            "expected": {
                "type": "array",
                "minItems": 2,
                "items": {"type": "number", "exclusiveMinimum": 0},
                "description": "Visitors each arm would hold under expected_proportions.",
            },
            "expected_proportions": {
                "type": "array",
                "minItems": 2,
                "items": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                "description": (
                    "The planned traffic split as shares that sum to 1; equal shares when no split "
                    "is given."
                ),
            },
            "reason": {"type": "string", "description": "The result and its cutoff in words."},
        },
        "required": [
            "passed",
            "p_value",
            "test",
            "variants",
            "observed",
            "expected",
            "expected_proportions",
            "reason",
        ],
        "additionalProperties": False,
    }


def _reported(kind: str | list[str], description: str, **extra: Any) -> dict[str, Any]:
    kinds = [kind] if isinstance(kind, str) else kind
    return {"type": [*kinds, "null"], "description": description, **extra}


def _reported_map(kind: str, description: str) -> dict[str, Any]:
    return _reported("object", description, additionalProperties={"type": [kind, "null"]})


def _number_or_list(description: str) -> dict[str, Any]:
    return _reported(["number", "array"], description, items={"type": ["number", "null"]})


def _names(description: str) -> dict[str, Any]:
    return _reported("array", description, items={"type": "string"})


def _outcome_collapse_check_schema() -> dict[str, Any]:
    rate = "Share of those rows with a nonzero outcome (for ratio, a nonzero numerator)."
    days = "{} day of the collapse: a date, or the day number given."
    return _reported(
        "object",
        "Present when --columns maps an exposed_at= column. Looks for days on which one arm's "
        "outcomes nearly vanish while the other arms' do not, over all rows and, with strata, "
        "within each stratum. Diagnostic: it never changes a recommendation.",
        properties={
            "date_column": _reported("string", "The column mapped as exposed_at=."),
            "stratum_column": _reported(
                "string",
                "The column mapped as stratum=; null when only all rows together were checked.",
            ),
            "cells_checked": _reported(
                "integer",
                "Arm-days (and arm-days within a stratum) with enough outcomes for a total "
                "collapse to be flagged.",
            ),
            "cells_not_checked": _reported(
                "integer", "Arm-days with too few outcomes to check. Not a pass."
            ),
            "not_covered": _reported(
                "string",
                "What the check could not see, in words: every arm-day, single segments because no "
                "stratum= is mapped, or strata with no checked arm-day. If nothing was flagged, "
                "not_checked then lists one_arm_outcome_collapse. Null when all rows together and "
                "every stratum had checked arm-days; cells_not_checked can still be above 0.",
            ),
            "undated_rows": _reported("integer", "Rows with a blank date, left out of the check."),
            "max_rate_ratio": _reported(
                "number",
                "A flagged arm-day keeps at most this share of the rate that the arm's other days "
                "and the other arms' same day predict, and of the other arms' rate that day.",
            ),
            "p_value_threshold": _reported(
                "number",
                "0.001 over the number of arm-days. A flagged arm-day is below it on both tests: "
                "against the arm's other days, and against the other arms on the same day.",
            ),
            "collapses": _reported(
                "array",
                "One entry per run of flagged days. A collapse over all rows is not repeated for "
                "each stratum.",
                items={
                    "type": "object",
                    "properties": {
                        "variant": _reported("string", "The arm whose outcomes collapsed."),
                        "stratum": _reported("string", "The stratum; null means over all rows."),
                        "first_day": _reported("string", days.format("First")),
                        "last_day": _reported("string", days.format("Last")),
                        "visitors": _reported("integer", "The arm's rows on those days."),
                        "rate": _reported("number", rate),
                        "other_arms_visitors": _reported(
                            "integer", "The other arms' rows on the same days."
                        ),
                        "other_arms_rate": _reported("number", rate),
                        "other_days_visitors": _reported(
                            "integer", "The arm's rows on the days not flagged."
                        ),
                        "other_days_rate": _reported("number", rate),
                    },
                },
            ),
        },
    )


def _cuped_diagnostics_schema() -> dict[str, Any]:
    return _reported(
        "object",
        "CUPED diagnostics; absent (null in validate-output) without covariates. The fields from "
        "'n_covariates' on appear only with several covariates or --cuped-folds.",
        properties={
            "enabled": _reported("boolean", "True when CUPED ran."),
            "theta": _number_or_list(
                "The control arm's regression slope of the outcome on the covariate; a list, in "
                "covariate order, for several covariates. Averaged over the folds when cross-fitted."
            ),
            "theta_by_arm": _reported(
                "object",
                "Each arm's own slope, which adjusts that arm, in the form of 'theta'.",
                additionalProperties=_number_or_list("The arm's slope or slopes."),
            ),
            "r_squared": _reported(
                "number", "Share of the outcome's variance the covariates explain, 0 to 1."
            ),
            "variance_reduction_pct": _reported(
                "number",
                "Percent by which CUPED cut the outcome's variance; negative when it grew.",
            ),
            "pooled_covariate_mean": _number_or_list(
                "The covariate's mean over all arms, which every arm is adjusted to; a list for "
                "several covariates."
            ),
            "covariate_balance_p_value": _reported(
                "number",
                "The smallest p-value over the treatments, Bonferroni-corrected across them, for "
                "equal covariate means in treatment and control.",
            ),
            "covariate_imbalanced": _reported(
                "boolean",
                "covariate_balance_p_value < 0.001: the covariates differ across arms, so they may "
                "not be pre-experiment data or the assignment may be broken.",
            ),
            "covariate_leakage_suspected": _reported(
                "boolean",
                "A covariate copies the outcome, or the covariates explain at least 99% of its "
                "variance.",
            ),
            "covariates_equal_to_outcome": _names(
                "Row-level inputs: covariates whose values copy the outcome; absent when none do."
            ),
            "n_covariates": _reported("integer", "Number of covariates."),
            "effective_rank": _reported(
                "integer", "Number of covariates left after dropping linear combinations of others."
            ),
            "cross_fitted": _reported("boolean", "Whether --cuped-folds fitted the slopes."),
            "folds": _reported("integer", "Number of folds; null when not cross-fitted."),
            "adjusted_r_squared": _reported(
                "number",
                "r_squared adjusted for the number of covariates, or the out-of-fold R-squared "
                "when cross-fitted. Can be negative.",
            ),
            "covariates": _reported(
                "array",
                "One entry per covariate.",
                items={
                    "type": "object",
                    "properties": {
                        "name": _reported("string", "The covariate's name."),
                        "theta": _reported("number", "The control arm's slope for it."),
                        "pooled_mean": _reported("number", "Its mean over all arms."),
                        "marginal_r_squared": _reported(
                            "number", "Share of the outcome's variance it explains on its own."
                        ),
                        "balance_p_value": _reported(
                            "number", "covariate_balance_p_value for this covariate alone."
                        ),
                    },
                },
            ),
        },
    )


def _arpu_tail_diagnostics_schema() -> dict[str, Any]:
    return _reported(
        "object",
        "ARPU only: whether a heavy revenue tail makes the normal approximation doubtful. Computed "
        "after any --winsorize cap.",
        properties={
            "source": _reported(
                "string", "'row_level' or 'aggregated', which decides the fields present."
            ),
            "heavy_tailed": _reported("boolean", "The verdict; true raises a risk flag."),
            "pooled_skewness": _reported("number", "Row-level: skewness over all arms."),
            "pooled_excess_kurtosis": _reported(
                "number", "Row-level: excess kurtosis over all arms."
            ),
            "max_arm_skewness": _reported(
                "number", "Row-level: the largest |skewness| of any arm or of all arms pooled."
            ),
            "max_to_mean_ratio": _reported(
                "number", "Row-level: the largest max(|value|) / mean(|value|) of any arm."
            ),
            "kohavi_min_n": _reported(
                "number",
                "Row-level: visitors per arm the normal approximation needs, "
                "355 * max_arm_skewness^2.",
            ),
            "min_arm_n": _reported("integer", "Row-level: visitors in the smallest arm."),
            "max_cv": _reported("number", "Aggregated: the largest per_variant_cv."),
            "per_variant_cv": _reported_map(
                "number",
                "Each arm's sd / |mean|; 0 when the mean is 0 or the arm has one visitor.",
            ),
            "per_variant_mean": _reported_map("number", "Row-level: each arm's mean."),
        },
    )


def _winsorization_schema() -> dict[str, Any]:
    cap = {
        "cap_value": _reported("number", "Values above this were set to it."),
        "capped_count": _reported("integer", "Number of values capped, over all arms."),
        "capped_rate": _reported("number", "Share of all values capped."),
        "per_variant_capped": _reported_map("integer", "Number of values capped in each arm."),
        "variance_reduction_ratio": _reported(
            "number", "Share of the pooled variance the cap removed, 0 to 1."
        ),
    }
    return _reported(
        "object",
        "Present with --winsorize: the upper cap put on the outcome.",
        properties={
            "quantile": _reported("number", "The --winsorize quantile."),
            **cap,
            "cap_look": _reported(
                "integer",
                "The --state look that set the cap: this look's own number on that look, an "
                "earlier one when the cap is reused. Null when the cap comes from this run's data "
                "and is not kept for later looks, as without --state or for Bayesian.",
            ),
            "covariates": _reported(
                "object",
                "With --winsorize-covariates: the cap put on each covariate, by name. Covariates "
                "with only 0 and 1 are not capped and not listed.",
                additionalProperties={"type": ["object", "null"], "properties": deepcopy(cap)},
            ),
        },
    )


def _cuped_missing_schema() -> dict[str, Any]:
    return _reported(
        "object",
        "Present with --cuped-missing indicator: how blank covariates were filled.",
        properties={
            "policy": _reported("string", "The --cuped-missing policy."),
            "fill_value": _reported("number", "The value put in place of a blank."),
            "covariates": _reported(
                "object",
                "The blanks of each covariate, by name.",
                additionalProperties={
                    "type": ["object", "null"],
                    "properties": {
                        "missing_count": _reported("integer", "Number of blank values."),
                        "missing_rate": _reported("number", "Share of rows that are blank."),
                        "per_variant_missing": _reported_map(
                            "integer", "Number of blank values in each arm."
                        ),
                        "indicator": _reported(
                            "string",
                            "Name of the 0/1 covariate added to mark the blanks; null when none "
                            "was added.",
                        ),
                    },
                },
            ),
        },
    )


def _bootstrap_ci_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "description": (
            "Present with --bootstrap-samples: a percentile bootstrap interval for the absolute "
            "lift, by treatment. It is a cross-check and changes no verdict."
        ),
        "additionalProperties": {
            "type": "object",
            "properties": {
                "ci_low": {"type": "number", "description": "Lower bound, in metric units."},
                "ci_high": {"type": "number", "description": "Upper bound, in metric units."},
                "n_bootstrap": {"type": "integer", "description": "Number of resamples."},
                "confidence_level": {"type": "number", "description": "The interval's level."},
            },
        },
    }


def build_analyze_output_schema() -> dict[str, Any]:
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ioyard.dev/abwise/schemas/v{SCHEMA_VERSION}/analyze-output.json",
        "title": "abwise analyze output",
        "description": (
            f"Output JSON contract for 'abwise analyze' (schema_version {SCHEMA_VERSION})."
        ),
        "type": "object",
        "$defs": {
            "AnalysisSettings": {
                "type": "object",
                "properties": {
                    "primary_metric": {
                        "type": "string",
                        "enum": ["conversion_rate", "arpu", "ratio", "quantile"],
                        "description": "The metric that the top-level comparisons compare.",
                    },
                    "primary_direction": {
                        "type": "string",
                        "enum": ["increase", "decrease"],
                        "description": (
                            "Which way the primary metric improves. Under 'decrease' lower is "
                            "better in the recommendation, the Bayesian probabilities and "
                            "expected losses of the primary comparisons, and "
                            "stratified.regressions; lifts and intervals keep their sign."
                        ),
                    },
                    "alpha": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "exclusiveMaximum": 1,
                        "description": (
                            "The significance level the run was given. Each interval reports its "
                            "own level as ci_level."
                        ),
                    },
                    "multiple_comparisons": {
                        "type": "object",
                        "properties": {
                            "correction": {
                                "type": "string",
                                "enum": ["none", "bonferroni", "holm", "bh", "ebh"],
                                "description": (
                                    "The correction across treatments; always 'none' for Bayesian."
                                ),
                            },
                            "error_rate": {
                                "type": "string",
                                "enum": ["none", "fwer", "fdr"],
                                "description": (
                                    "Error rate controlled at alpha: family-wise (fwer), false "
                                    "discovery rate (fdr) or none. Absent for Bayesian."
                                ),
                            },
                            "n_comparisons": {
                                "type": "integer",
                                "minimum": 1,
                                "description": "Number of treatments compared with the control.",
                            },
                            "alpha_per_comparison": {
                                "type": "number",
                                "exclusiveMinimum": 0,
                                "description": (
                                    "Per-comparison alpha of the confidence intervals: "
                                    "alpha / n_comparisons, or alpha for correction 'none'. "
                                    "Guardrails and stratum interactions use another level: see "
                                    "each ci_level."
                                ),
                            },
                            "secondary_metrics": {
                                "type": "object",
                                "description": (
                                    "Present only with secondary_correction 'bh': the "
                                    "false-discovery family across every (secondary metric, "
                                    "treatment) pair."
                                ),
                                "properties": {
                                    "correction": {
                                        "type": "string",
                                        "enum": ["bh"],
                                        "description": (
                                            "Benjamini-Hochberg, run on the e-values (e-BH) for "
                                            "sequential."
                                        ),
                                    },
                                    "error_rate": {
                                        "type": "string",
                                        "enum": ["fdr"],
                                        "description": (
                                            "The false discovery rate, controlled at alpha."
                                        ),
                                    },
                                    "n_comparisons": {
                                        "type": "integer",
                                        "minimum": 0,
                                        "description": (
                                            "Number of (secondary metric, treatment) pairs in the "
                                            "family."
                                        ),
                                    },
                                },
                                "required": ["correction", "error_rate", "n_comparisons"],
                                "additionalProperties": False,
                            },
                            "credible_level": {
                                "type": "number",
                                "exclusiveMinimum": 0,
                                "maximum": 1,
                                "description": (
                                    "Bayesian only: level of every equal-tailed credible "
                                    "interval, 1 - alpha (Bayesian mode applies no correction; "
                                    "1.0 only when alpha is below float precision)."
                                ),
                            },
                        },
                        "required": ["correction", "n_comparisons"],
                        "description": (
                            "How the comparisons are corrected across treatments, and the level of "
                            "their intervals."
                        ),
                    },
                    "sequential_tau": {
                        "type": ["number", "null"],
                        "description": (
                            "The mSPRT tau the caller set for the primary metric, or null when "
                            "none was set. Each comparison's sequential_tau is the one it used."
                        ),
                    },
                    "samples": {
                        "type": ["integer", "null"],
                        "minimum": 1000,
                        "description": "Posterior sample count; null unless method is bayesian.",
                    },
                    "random_seed": {
                        "type": ["integer", "null"],
                        "description": (
                            "Seed for Bayesian sampling, row-level ARPU bootstrap, or cross-fitted "
                            "CUPED; null when none ran."
                        ),
                    },
                    "priors": {
                        "description": (
                            "Prior family and resolved parameters used for Bayesian inference "
                            "(Beta(alpha_prior, beta_prior) for conversion_rate, "
                            "Normal-Inverse-Gamma for ARPU/CUPED, either the default reference "
                            "prior or a fixed custom one, delta_normal_asymptotic for ratio, or "
                            "not_applicable for non-Bayesian methods)."
                        ),
                        "oneOf": [
                            {
                                "type": "object",
                                "properties": {
                                    "family": {
                                        "type": "string",
                                        "enum": ["not_applicable", "delta_normal_asymptotic"],
                                        "description": (
                                            "delta_normal_asymptotic for a Bayesian ratio (a "
                                            "normal posterior with no prior parameters); "
                                            "not_applicable for the other methods."
                                        ),
                                    }
                                },
                                "required": ["family"],
                                "additionalProperties": False,
                            },
                            {
                                "type": "object",
                                "properties": {
                                    "family": {
                                        "type": "string",
                                        "const": "beta_binomial",
                                        "description": (
                                            "A Beta prior on each arm's conversion rate."
                                        ),
                                    },
                                    "alpha_prior": {
                                        "type": "number",
                                        "exclusiveMinimum": 0,
                                        "description": (
                                            "Prior pseudo-count of conversions (1 by default)."
                                        ),
                                    },
                                    "beta_prior": {
                                        "type": "number",
                                        "exclusiveMinimum": 0,
                                        "description": (
                                            "Prior pseudo-count of non-conversions (1 by default)."
                                        ),
                                    },
                                },
                                "required": ["family", "alpha_prior", "beta_prior"],
                                "additionalProperties": False,
                            },
                            {
                                "type": "object",
                                "properties": {
                                    "family": {
                                        "type": "string",
                                        "enum": [
                                            "normal_inverse_gamma",
                                            "cuped_normal_inverse_gamma",
                                        ],
                                        "description": (
                                            "The default reference prior on each arm's mean and "
                                            "variance; the cuped_ name when the means are "
                                            "CUPED-adjusted."
                                        ),
                                    },
                                    "mu0": {
                                        "type": "null",
                                        "description": (
                                            "The prior mean: null, as the reference prior has none."
                                        ),
                                    },
                                    "kappa0": {
                                        "const": 0.0,
                                        "description": (
                                            "Pseudo-visitors behind the prior mean: none."
                                        ),
                                    },
                                    "alpha0": {
                                        "const": -0.5,
                                        "description": (
                                            "Shape of the inverse-gamma prior on the variance, at "
                                            "its reference value."
                                        ),
                                    },
                                    "beta0": {
                                        "const": 0.0,
                                        "description": (
                                            "Scale of the inverse-gamma prior on the variance, at "
                                            "its reference value."
                                        ),
                                    },
                                    "beta0_scale": {
                                        "const": "reference",
                                        "description": "'reference' marks the default prior.",
                                    },
                                },
                                "required": [
                                    "family",
                                    "mu0",
                                    "kappa0",
                                    "alpha0",
                                    "beta0",
                                    "beta0_scale",
                                ],
                                "additionalProperties": False,
                            },
                            {
                                "type": "object",
                                "properties": {
                                    "family": {
                                        "type": "string",
                                        "enum": [
                                            "normal_inverse_gamma",
                                            "cuped_normal_inverse_gamma",
                                        ],
                                        "description": (
                                            "The custom priors.nig on each arm's mean and "
                                            "variance; the cuped_ name when the means are "
                                            "CUPED-adjusted."
                                        ),
                                    },
                                    "mu0": {
                                        "type": "number",
                                        "description": (
                                            "The prior mean of each arm, in metric units."
                                        ),
                                    },
                                    "kappa0": {
                                        "type": "number",
                                        "exclusiveMinimum": 0,
                                        "description": "Pseudo-visitors behind the prior mean.",
                                    },
                                    "alpha0": {
                                        "type": "number",
                                        "exclusiveMinimum": 0,
                                        "description": (
                                            "Shape of the inverse-gamma prior on the variance."
                                        ),
                                    },
                                    "beta0": {
                                        "type": "number",
                                        "minimum": 0,
                                        "description": (
                                            "Scale of the inverse-gamma prior on the variance, in "
                                            "squared metric units."
                                        ),
                                    },
                                    "beta0_scale": {
                                        "const": "fixed",
                                        "description": (
                                            "'fixed' marks a custom prior, used as given."
                                        ),
                                    },
                                },
                                "required": [
                                    "family",
                                    "mu0",
                                    "kappa0",
                                    "alpha0",
                                    "beta0",
                                    "beta0_scale",
                                ],
                                "additionalProperties": False,
                            },
                        ],
                    },
                    "decision_policy": {
                        "type": "object",
                        "properties": {
                            "enabled": {
                                "type": "boolean",
                                "description": (
                                    "Whether a recommendation was asked for. Always false under "
                                    "--aa."
                                ),
                            },
                            "source": {
                                "type": "string",
                                "enum": ["none", "decision_policy"],
                                "description": (
                                    "'decision_policy' when a recommendation was asked for, by "
                                    "--recommend or the decision_policy settings; 'none' "
                                    "otherwise."
                                ),
                            },
                            "must_not_break_strata": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": (
                                    "Strata whose significant regression excludes a treatment "
                                    "from shipping ([] when none are named)."
                                ),
                            },
                            "thresholds": {
                                "anyOf": [
                                    {
                                        "type": "object",
                                        "properties": {
                                            "bayes_prob_beats_control": {
                                                "type": "number",
                                                "description": (
                                                    "The probability_beats_control a treatment "
                                                    "needs to ship."
                                                ),
                                            },
                                            "expected_loss_threshold": {
                                                "type": "string",
                                                "enum": ["absolute", "relative"],
                                                "description": (
                                                    "Which expected-loss threshold applied."
                                                ),
                                            },
                                            "max_expected_loss": {
                                                "type": ["number", "null"],
                                                "description": (
                                                    "Absolute expected-loss cutoff applied, in "
                                                    "metric units: the given value, or "
                                                    "max_relative_expected_loss times "
                                                    "|control value|. Null when the relative "
                                                    "cutoff is undefined (control value 0)."
                                                ),
                                            },
                                            "max_relative_expected_loss": {
                                                "type": ["number", "null"],
                                                "description": (
                                                    "Relative threshold applied (explicit or "
                                                    "default 0.01 for arpu/ratio), or null when "
                                                    "the absolute threshold applied."
                                                ),
                                            },
                                        },
                                        "required": [
                                            "bayes_prob_beats_control",
                                            "expected_loss_threshold",
                                            "max_expected_loss",
                                            "max_relative_expected_loss",
                                        ],
                                    },
                                    {"type": "null"},
                                ],
                                "description": (
                                    "The Bayesian ship thresholds; null for other methods and when "
                                    "no recommendation was asked for."
                                ),
                            },
                        },
                        "required": [
                            "enabled",
                            "source",
                            "thresholds",
                            "must_not_break_strata",
                        ],
                        "description": "The recommendation settings that applied.",
                    },
                    "input_interpretation": {
                        "type": "object",
                        "properties": {
                            "source_type": _reported(
                                "string",
                                "'row_level' (one row per unit), 'aggregated' (one row per arm) or "
                                "'json'; a JSON input can give its own value.",
                            ),
                            "variant_count": _reported("integer", "Number of arms."),
                            "control_source": _reported(
                                "string",
                                "What chose the control: 'cli' (--control), 'config' (control in "
                                "[tool.abwise]) or, for table inputs, 'is_control_column', "
                                "'variant_name' or 'first_variant' (raises control_inferred).",
                            ),
                            "column_roles": _reported(
                                "object",
                                "Table inputs: the header read for each role.",
                                additionalProperties={"type": "string"},
                            ),
                            "stratum_column": _reported("string", "The header with the strata."),
                            "stratum_count": _reported("integer", "Number of strata in the table."),
                            "covariates_equal_to_outcome": _names(
                                "Row-level inputs: covariates whose values copy the outcome; "
                                "absent when none do."
                            ),
                            "arpu_tail_diagnostics": _arpu_tail_diagnostics_schema(),
                            "winsorization": _winsorization_schema(),
                            "cuped": _cuped_diagnostics_schema(),
                            "cuped_missing": _cuped_missing_schema(),
                            "metric_columns": _metric_columns_schema(),
                            "bootstrap_ci": _bootstrap_ci_schema(),
                            "primary_metric_source": {
                                "type": ["string", "null"],
                                "enum": ["requested", "inferred", None],
                                "description": (
                                    "CSV and XLSX inputs only. 'requested' when --primary-metric "
                                    "or [tool.abwise] primary_metric set the metric; 'inferred' "
                                    "when the table's columns chose it."
                                ),
                            },
                            "unit_checks": {
                                "type": ["object", "null"],
                                "description": (
                                    "Present when --columns maps a unit= column. Counts units, "
                                    "duplicate_rows (rows repeating a unit within an arm), "
                                    "cross_arm_units (units in more than one arm) and "
                                    "blank_units (rows with a blank or NULL-like unit id, "
                                    "not checked). Unit ids are stripped first."
                                ),
                                "properties": {
                                    "unit_column": {
                                        "type": "string",
                                        "description": "The column mapped as unit=.",
                                    },
                                    "units": {
                                        "type": "integer",
                                        "minimum": 0,
                                        "description": "Number of distinct unit ids.",
                                    },
                                    "duplicate_rows": {
                                        "type": "integer",
                                        "minimum": 0,
                                        "description": (
                                            "Rows that repeat a unit within an arm; above 0 raises "
                                            "duplicate_units."
                                        ),
                                    },
                                    "cross_arm_units": {
                                        "type": "integer",
                                        "minimum": 0,
                                        "description": (
                                            "Units seen in more than one arm; above 0 raises "
                                            "cross_arm_units."
                                        ),
                                    },
                                    "blank_units": {
                                        "type": "integer",
                                        "minimum": 0,
                                        "description": (
                                            "Rows with no usable unit id, left out of these "
                                            "checks; above 0 raises blank_unit_ids."
                                        ),
                                    },
                                },
                            },
                            "outcome_collapse_check": _outcome_collapse_check_schema(),
                            "blank_outcomes": {
                                "type": ["object", "null"],
                                "description": (
                                    "Present when row-level rows were skipped because their "
                                    "outcome (or ratio numerator or denominator) was blank: "
                                    "the number skipped per variant. Adds the diagnostic "
                                    "blank_outcomes risk flag; when the blank rate differs "
                                    "across arms (blank_outcome_check.passed is false), "
                                    "blank_outcome_imbalance gates --recommend and fails --aa."
                                ),
                                "additionalProperties": {"type": "integer", "minimum": 0},
                            },
                            "blank_outcome_check": {
                                "type": ["object", "null"],
                                "description": (
                                    "Present alongside blank_outcomes when at least two arms "
                                    "exist: a 2xK Pearson chi-square test (no Yates correction) "
                                    "of whether the blank-outcome rate differs across arms at "
                                    "p < 0.001 (matching SRM). When passed is false, emits "
                                    "blank_outcome_imbalance, gates --recommend to "
                                    "investigate_data_quality, and fails --aa."
                                ),
                                "properties": {
                                    "passed": {
                                        "type": "boolean",
                                        "description": "Whether p_value is at or above threshold.",
                                    },
                                    "p_value": {
                                        "type": "number",
                                        "minimum": 0,
                                        "maximum": 1,
                                        "description": "The chi-square test's p-value.",
                                    },
                                    "chi2_statistic": {
                                        "type": "number",
                                        "minimum": 0,
                                        "description": "The Pearson chi-square statistic.",
                                    },
                                    "degrees_of_freedom": {
                                        "type": "integer",
                                        "minimum": 1,
                                        "description": "Number of arms minus 1.",
                                    },
                                    "threshold": {
                                        "type": "number",
                                        "exclusiveMinimum": 0,
                                        "exclusiveMaximum": 1,
                                        "description": (
                                            "The p-value below which the check fails (0.001)."
                                        ),
                                    },
                                    "blank_counts": {
                                        "type": "object",
                                        "additionalProperties": {"type": "integer", "minimum": 0},
                                        "description": "Rows with a blank outcome, per arm.",
                                    },
                                    "total_rows": {
                                        "type": "object",
                                        "additionalProperties": {"type": "integer", "minimum": 1},
                                        "description": (
                                            "All rows of each arm, blank outcomes included."
                                        ),
                                    },
                                    "blank_rates": {
                                        "type": "object",
                                        "additionalProperties": {
                                            "type": "number",
                                            "minimum": 0,
                                            "maximum": 1,
                                        },
                                        "description": "blank_counts / total_rows, per arm.",
                                    },
                                },
                                "required": [
                                    "passed",
                                    "p_value",
                                    "chi2_statistic",
                                    "degrees_of_freedom",
                                    "threshold",
                                    "blank_counts",
                                    "total_rows",
                                    "blank_rates",
                                ],
                                "additionalProperties": False,
                            },
                        },
                        "description": (
                            "How abwise read and prepared the input. A JSON input's own "
                            "input_interpretation is copied here, so its fields can be null or lack "
                            "keys (but a blank_outcome_check that lacks keys fails this schema)."
                        ),
                    },
                    "input_hash": {
                        "type": "string",
                        "minLength": 1,
                        "description": (
                            "Deterministic SHA-256 hash ('sha256:<hex>') of the canonicalized "
                            "statistical payload, excluding look_id and input_interpretation."
                        ),
                    },
                    "abwise_version": ABWISE_VERSION,
                    "sequential_state": _nullable(_sequential_state_settings_schema()),
                    "group_sequential": _nullable(_group_sequential_settings_schema()),
                    "config_source": {
                        "type": ["string", "null"],
                        "description": (
                            "Absolute path of the pyproject.toml whose [tool.abwise] table was "
                            "applied, or null when none was found or --no-config was given."
                        ),
                    },
                    "look_id": {
                        "type": ["string", "null"],
                        "minLength": 1,
                        "description": (
                            "Caller-supplied identifier for this look (from --look-id or JSON "
                            "look_id), or null when omitted."
                        ),
                    },
                    "replayed_look": {
                        "type": "boolean",
                        "description": (
                            "True when the input and settings are those of the last look in the "
                            "--state file (under bayesian, of any look in it): this is that look "
                            "recomputed, and nothing was recorded, even with --force. False "
                            "otherwise, and without --state."
                        ),
                    },
                    "run_at": {
                        "type": ["string", "null"],
                        "description": (
                            "UTC ISO-8601 timestamp (YYYY-MM-DDTHH:MM:SSZ) set by the CLI; null "
                            "in pure-Python engine.analyze() calls."
                        ),
                    },
                    "rope": {
                        "anyOf": [
                            {
                                "type": "array",
                                "minItems": 2,
                                "maxItems": 2,
                                "items": {"type": "number"},
                            },
                            {"type": "null"},
                        ],
                        "description": (
                            "Configured Region of Practical Equivalence [low, high] on absolute "
                            "lift, or null when unset."
                        ),
                    },
                    "relative_rope": {
                        "anyOf": [
                            {
                                "type": "array",
                                "minItems": 2,
                                "maxItems": 2,
                                "items": {"type": "number"},
                            },
                            {"type": "null"},
                        ],
                        "description": (
                            "Configured ROPE [low, high] on relative lift (a fraction of the "
                            "control), or null when unset."
                        ),
                    },
                    "non_inferiority": {
                        "anyOf": [
                            {
                                "type": "object",
                                "properties": {
                                    "margin": {
                                        "type": "number",
                                        "description": (
                                            "The relative margin, a fraction of the control."
                                        ),
                                    },
                                    "scale": {
                                        "const": "relative",
                                        "description": "The margin is on the relative lift.",
                                    },
                                    "one_sided_alpha": {
                                        "type": "number",
                                        "description": (
                                            "multiple_comparisons.alpha_per_comparison / 2, "
                                            "the level of each non-inferiority test."
                                        ),
                                    },
                                },
                                "required": ["margin", "scale", "one_sided_alpha"],
                                "additionalProperties": False,
                            },
                            {"type": "null"},
                        ],
                        "description": (
                            "The configured non-inferiority test (fixed and sequential), or null when "
                            "no non_inferiority_margin is set."
                        ),
                    },
                    "planned_n_total": {
                        "type": ["integer", "null"],
                        "minimum": 2,
                        "description": (
                            "The configured planned total visitors across arms, or null when unset."
                        ),
                    },
                },
                "required": [
                    "primary_metric",
                    "alpha",
                    "multiple_comparisons",
                    "sequential_tau",
                    "samples",
                    "random_seed",
                    "priors",
                    "decision_policy",
                    "input_interpretation",
                    "input_hash",
                    "abwise_version",
                    "sequential_state",
                    "group_sequential",
                    "config_source",
                    "look_id",
                    "replayed_look",
                    "run_at",
                    "rope",
                    "relative_rope",
                    "non_inferiority",
                    "planned_n_total",
                    "primary_direction",
                ],
                "additionalProperties": False,
            },
            "ComparisonResult": _comparison_result_schema(),
            "BayesianArmSummary": _bayesian_arm_summary_schema(),
            "GuardrailResult": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The guardrail's name."},
                    "direction": {
                        "type": "string",
                        "enum": ["decrease", "increase"],
                        "description": (
                            "'decrease' when lower is better, so a rise is the regression; "
                            "'increase' when higher is better."
                        ),
                    },
                    "control": {
                        "type": "number",
                        "description": (
                            "The control's value: as given for a threshold guardrail, else "
                            "comparison.control_rate."
                        ),
                    },
                    "treatment": {
                        "type": "number",
                        "description": (
                            "The treatment's value: as given for a threshold guardrail, else "
                            "comparison.treatment_rate."
                        ),
                    },
                    "relative_change": {
                        "type": ["number", "null"],
                        "description": "Relative change vs control; null when control is 0.",
                    },
                    "max_relative_change": {
                        "type": "number",
                        "minimum": 0,
                        "description": (
                            "The largest relative move in the bad direction that is allowed, as a "
                            "fraction of the control."
                        ),
                    },
                    "passed": {
                        "type": "boolean",
                        "description": (
                            "Whether the guardrail passed: for a threshold guardrail, the move is "
                            "within max_relative_change; for test 'harm', outcome is not "
                            "'regressed'; for test 'non_inferiority', outcome is 'non_inferior'."
                        ),
                    },
                    "reason": {
                        "type": "string",
                        "description": "Why it passed or failed, in words.",
                    },
                    "variant": {
                        "type": ["string", "null"],
                        "description": (
                            "The treatment this row is about; null for a threshold guardrail, "
                            "which covers the whole experiment."
                        ),
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["threshold", "statistical"],
                        "description": (
                            "'statistical' when tested from per-arm data; 'threshold' when two "
                            "given values are compared without a test."
                        ),
                    },
                    "comparison": _nullable(
                        {
                            "$ref": "#/$defs/ComparisonResult",
                            "description": (
                                "The metric's comparison for this treatment, with no correction "
                                "across treatments; null for a threshold guardrail."
                            ),
                        }
                    ),
                    "test": {
                        "type": ["string", "null"],
                        "enum": ["harm", "non_inferiority", None],
                        "description": (
                            "The test that set 'passed' for a statistical guardrail; null "
                            "for threshold guardrails."
                        ),
                    },
                    "outcome": {
                        "type": ["string", "null"],
                        "enum": ["regressed", "non_inferior", "inconclusive", None],
                        "description": (
                            "What a statistical guardrail's data showed, whatever its test: "
                            "a regression beyond the margin, one ruled out, or neither. "
                            "null for threshold guardrails."
                        ),
                    },
                    "diagnostics": _nullable(
                        _diagnostics_schema(
                            "What weakens this variant's comparison with the control; null for "
                            "threshold guardrails"
                        )
                    ),
                },
                "required": [
                    "name",
                    "direction",
                    "control",
                    "treatment",
                    "relative_change",
                    "max_relative_change",
                    "passed",
                    "reason",
                    "variant",
                    "mode",
                    "comparison",
                    "test",
                    "outcome",
                    "diagnostics",
                ],
                "additionalProperties": False,
            },
            "SecondaryMetricResult": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The secondary metric's name."},
                    "metric": {
                        "type": "string",
                        "enum": ["conversion_rate", "arpu", "ratio", "quantile"],
                        "description": "The metric's type.",
                    },
                    "comparisons": {
                        "type": "array",
                        "items": {"$ref": "#/$defs/ComparisonResult"},
                        "description": (
                            "One comparison per treatment. None of them changes the recommendation."
                        ),
                    },
                    "bayesian_arms": _nullable(
                        {
                            "type": "array",
                            "items": {"$ref": "#/$defs/BayesianArmSummary"},
                            "description": (
                                "Bayesian only: every arm's chance of being best on this metric; "
                                "null otherwise."
                            ),
                        }
                    ),
                    "diagnostics": _diagnostics_schema(
                        "What weakens this metric's comparisons, read over every arm"
                    ),
                },
                "required": ["name", "metric", "comparisons", "bayesian_arms", "diagnostics"],
                "additionalProperties": False,
            },
            "SrmResult": _srm_result_schema(),
            "DecisionEvidence": {
                "type": "object",
                "description": (
                    "The statistic the recommendation was decided on, labelled with what kind "
                    "of number it is. 'probability_beats_control' is a Bayesian posterior "
                    "probability that the treatment beats control. 'p_value' (fixed-horizon), "
                    "'always_valid_p_value' (sequential) and 'repeated_p_value' "
                    "(group-sequential, from the alpha-spending boundary) are adjusted p-values "
                    "from 'comparisons'; 'srm_p_value' is the SRM test's. A p-value is not the "
                    "probability that the effect is real. 'relative_ci_low' (with "
                    "non_inferiority_margin) is the deciding bound of a non-inferiority "
                    "decision: the shipped treatment's relative_ci_low, or the highest one "
                    "when none clears -margin. 'relative_ci_high' takes its place when "
                    "primary_direction is 'decrease': the shipped treatment's, or the lowest one "
                    "when none is below margin. 'rule' means a read below planned_n_total, a "
                    "failed guardrail, unit check, balance check (stratum SRM, covariate "
                    "imbalance/leakage, differential blank outcomes), or compromised --state history decided the action, not one "
                    "statistic; its value is null and the details are in 'rationale', 'guardrails' "
                    "and 'risk_flags'."
                ),
                "oneOf": [
                    {
                        "properties": {
                            "kind": {
                                "type": "string",
                                "enum": [
                                    "probability_beats_control",
                                    "p_value",
                                    "always_valid_p_value",
                                    "repeated_p_value",
                                    "srm_p_value",
                                ],
                                "description": "Which probability or p-value 'value' is.",
                            },
                            "value": {
                                "type": "number",
                                "minimum": 0,
                                "maximum": 1,
                                "description": "The posterior probability or p-value.",
                            },
                        },
                        "required": ["kind", "value"],
                        "additionalProperties": False,
                    },
                    {
                        "properties": {
                            "kind": {
                                "type": "string",
                                "enum": ["relative_ci_low", "relative_ci_high"],
                                "description": (
                                    "'value' is a bound on the relative lift, not a probability."
                                ),
                            },
                            "value": {
                                "type": "number",
                                "description": "The deciding relative interval bound.",
                            },
                        },
                        "required": ["kind", "value"],
                        "additionalProperties": False,
                    },
                    {
                        "properties": {
                            "kind": {
                                "type": "string",
                                "const": "rule",
                                "description": "A rule decided the action, not one statistic.",
                            },
                            "value": {"type": "null", "description": "Always null."},
                        },
                        "required": ["kind", "value"],
                        "additionalProperties": False,
                    },
                ],
            },
            "Recommendation": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": (
                            "'investigate_data_quality': a flag that breaks validity is raised (see the "
                            "top-level risk_flags); it comes before every other action. "
                            "'ship_<variant>': the best treatment that meets the method's rule and "
                            "passes its guardrails. 'stop_and_rollback' (sequential only): every "
                            "eligible treatment is significantly worse. 'do_not_ship': guardrails or "
                            "must_not_break_strata rule out every treatment, or the data does (fixed "
                            "also when nothing is significant at its one look). "
                            "'continue_collecting_data': not decided yet."
                        ),
                    },
                    "rationale": {"type": "string", "description": "Why this action, in words."},
                    "evidence": {
                        "$ref": "#/$defs/DecisionEvidence",
                        "description": "The statistic the action was decided on.",
                    },
                    "next_best_action": {
                        "type": "string",
                        "description": "What to do next, in words.",
                    },
                    "risk_flags": {
                        **deepcopy(_RISK_FLAGS),
                        "description": "The same flags as the top-level risk_flags.",
                    },
                },
                "required": [
                    "action",
                    "rationale",
                    "evidence",
                    "next_best_action",
                    "risk_flags",
                ],
                "additionalProperties": False,
            },
            "AaCheck": {
                "type": "object",
                "description": (
                    "A/A pre-period validation summary emitted when 'abwise analyze --aa' "
                    "(or engine.analyze(..., aa_mode=True)) is used."
                ),
                "properties": {
                    "srm_passed": {
                        "type": "boolean",
                        "description": "Whether the overall SRM check passed (srm.passed).",
                    },
                    "srm_failed_strata": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Strata whose within-stratum SRM check failed, at p < 0.001 / S "
                            "for S strata."
                        ),
                    },
                    "covariate_balanced": {
                        "type": ["boolean", "null"],
                        "description": (
                            "Whether the CUPED covariates are balanced across arms (p >= 0.001); "
                            "null without CUPED."
                        ),
                    },
                    "unit_checks_passed": {
                        "type": ["boolean", "null"],
                        "description": (
                            "Whether --columns unit= checks passed (no duplicate_units or "
                            "cross_arm_units); null when no unit column was provided."
                        ),
                    },
                    "flagged_variants": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Treatments whose primary comparison differs from control, in either "
                            "direction."
                        ),
                    },
                    "null_preserved": {
                        "type": "boolean",
                        "description": "Whether flagged_variants is empty.",
                    },
                    "flagged_metrics": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "kind": {
                                    "enum": ["secondary_metric", "guardrail"],
                                    "description": "Which list the metric is in.",
                                },
                                "name": {
                                    "type": "string",
                                    "description": "The secondary metric's or guardrail's name.",
                                },
                                "treatment": {
                                    "type": "string",
                                    "description": "The treatment that differs from control.",
                                },
                            },
                            "required": ["kind", "name", "treatment"],
                            "additionalProperties": False,
                        },
                        "description": (
                            "Secondary metrics and statistical guardrails that differ from "
                            "control in either direction at alpha / K, for the K such "
                            "comparisons tested. Any entry fails the check. Absent when the "
                            "input has no secondary metrics or guardrails."
                        ),
                    },
                    "passed": {
                        "type": "boolean",
                        "description": (
                            "Whether every check passed: these fields, covariate_leakage_suspected "
                            "and blank_outcome_imbalance. It does not include resampling, which "
                            "has its own 'passed'."
                        ),
                    },
                    "reason": {
                        "type": "string",
                        "description": "The result in words, naming each failed check.",
                    },
                    "resampling": {
                        "$ref": "#/$defs/AaResampling",
                        "description": (
                            "The repeated A/A resampling; absent without --aa-resamples."
                        ),
                    },
                },
                "required": [
                    "srm_passed",
                    "srm_failed_strata",
                    "covariate_balanced",
                    "unit_checks_passed",
                    "flagged_variants",
                    "null_preserved",
                    "passed",
                    "reason",
                ],
                "additionalProperties": False,
            },
            "AaResampling": {
                "type": "object",
                "description": (
                    "Repeated A/A resampling ('analyze --aa --aa-resamples N', row-level input "
                    "only): the rows reassigned to arms at random N times and the configured "
                    "analysis rerun on each. 'passed' is false, and risk_flags gains "
                    "'aa_resampling_failed', when a comparison's calibration is 'inflated'. "
                    "Each resample is one look, so this cannot validate a sequential stopping "
                    "rule."
                ),
                "properties": {
                    "resamples": {
                        "type": "integer",
                        "minimum": 100,
                        "description": "Number of resamples run (--aa-resamples).",
                    },
                    "random_seed": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "The seed of the reassignments.",
                    },
                    "assignment": {
                        "const": "complete_randomization",
                        "description": (
                            "Each resample shuffles all rows into arms of fixed sizes from the "
                            "expected split (equal by default)."
                        ),
                    },
                    "arm_sizes": {
                        "type": "object",
                        "additionalProperties": {"type": "integer", "minimum": 2},
                        "description": "Rows assigned to each variant in every resample.",
                    },
                    "alpha": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "exclusiveMaximum": 1,
                        "description": "The level false positives are counted at.",
                    },
                    "p_value_type": {
                        "enum": ["p_value", "always_valid_p_value", "posterior_two_sided_tail"],
                        "description": (
                            "What each resample's p-value is: the unadjusted p-value (fixed), "
                            "the unadjusted always-valid p-value (sequential), or "
                            "2 * min(P, 1 - P) for P the probability of beating control "
                            "(bayesian): a posterior tail measure, not a frequentist p-value, "
                            "which single-run --aa flags at alpha / m for m treatments."
                        ),
                    },
                    "interval_method": {
                        "const": "wilson",
                        "description": "The method behind each comparison's ci_low and ci_high.",
                    },
                    "interval_level": {
                        "const": 0.95,
                        "description": "The level of each comparison's ci_low and ci_high.",
                    },
                    "flagged_resamples": {
                        "type": "integer",
                        "minimum": 0,
                        "description": (
                            "Number of resamples in which single-run --aa would flag any variant."
                        ),
                    },
                    "flagged_resample_rate": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                        "description": (
                            "Share of resamples in which single-run --aa would flag any variant "
                            "(the configured correction applied)."
                        ),
                    },
                    "comparisons": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"$ref": "#/$defs/AaResamplingComparison"},
                        "description": "One row per treatment.",
                    },
                    "passed": {
                        "type": "boolean",
                        "description": "False when any comparison's calibration is 'inflated'.",
                    },
                    "reason": {"type": "string", "description": "The result in words."},
                },
                "required": [
                    "resamples",
                    "random_seed",
                    "assignment",
                    "arm_sizes",
                    "alpha",
                    "p_value_type",
                    "interval_method",
                    "interval_level",
                    "flagged_resamples",
                    "flagged_resample_rate",
                    "comparisons",
                    "passed",
                    "reason",
                ],
                "additionalProperties": False,
            },
            "AaResamplingComparison": {
                "type": "object",
                "description": (
                    "One treatment's false-positive rate across the resamples (share with "
                    "p-value <= alpha) and the distribution of its p-values."
                ),
                "properties": {
                    "treatment": {"type": "string", "description": "Name of the treatment arm."},
                    "control": {"type": "string", "description": "Name of the control arm."},
                    "false_positives": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Number of resamples with p-value <= alpha.",
                    },
                    "false_positive_rate": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                        "description": (
                            "false_positives / resamples; near alpha for a calibrated test."
                        ),
                    },
                    "ci_low": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                        "description": (
                            "Lower bound of the 95% Wilson interval for false_positive_rate."
                        ),
                    },
                    "ci_high": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                        "description": (
                            "Upper bound of the 95% Wilson interval for false_positive_rate."
                        ),
                    },
                    "inflation_p_value": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                        "description": (
                            "Exact binomial P(X >= false_positives) for X ~ Binomial(resamples, "
                            "alpha): small when the rate is above alpha."
                        ),
                    },
                    "calibration": {
                        "enum": ["consistent", "inflated", "conservative"],
                        "description": (
                            "'inflated' when the exact binomial test rejects a rate of at most "
                            "alpha (one-sided 0.025, Holm across treatments); 'conservative' "
                            "when the exact lower-tail test at 0.025 rejects a rate of at least "
                            "alpha; else 'consistent' (no detected departure from alpha)."
                        ),
                    },
                    "p_value_quantiles": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "quantile": {
                                    "type": "number",
                                    "description": "The quantile level.",
                                },
                                "p_value": {
                                    "type": "number",
                                    "minimum": 0,
                                    "maximum": 1,
                                    "description": (
                                        "The resampled p-values' value at that quantile."
                                    ),
                                },
                            },
                            "required": ["quantile", "p_value"],
                            "additionalProperties": False,
                        },
                        "description": (
                            "Empirical p-value quantiles; a calibrated test has each near its "
                            "quantile (uniform p-values)."
                        ),
                    },
                    "ks_statistic": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                        "description": (
                            "One-sided Kolmogorov-Smirnov D+ = max(r_i / n - p_(i)) over the "
                            "sorted p-values, with tied p-values at their mid-rank."
                        ),
                    },
                    "ks_p_value": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                        "description": (
                            "Approximate p-value of ks_statistic; below 0.01 sets "
                            "p_values_too_small."
                        ),
                    },
                    "p_values_too_small": {
                        "type": "boolean",
                        "description": (
                            "True when the one-sided Kolmogorov-Smirnov test finds the p-values "
                            "smaller than uniform at the 0.01 level (approximate p-value). "
                            "Conservative (always-valid) p-values are not flagged. Tied "
                            "p-values take their mid-rank, so a calibrated conversion test on "
                            "two equal arms is flagged about 1% of the time. Unequal arms or "
                            "three or more arms give clustered conversion p-values that many "
                            "resamples can flag; see p_value_quantiles."
                        ),
                    },
                },
                "required": [
                    "treatment",
                    "control",
                    "false_positives",
                    "false_positive_rate",
                    "ci_low",
                    "ci_high",
                    "inflation_p_value",
                    "calibration",
                    "p_value_quantiles",
                    "ks_statistic",
                    "ks_p_value",
                    "p_values_too_small",
                ],
                "additionalProperties": False,
            },
            "StratumResult": {
                "type": "object",
                "description": (
                    "Within-stratum SRM check and inference summary. 'srm.passed' is false "
                    "when 'srm.p_value' < 0.001 / S for S strata."
                ),
                "properties": {
                    "name": {
                        "type": "string",
                        "minLength": 1,
                        "description": "The stratum's name.",
                    },
                    "weight": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 1,
                        "description": (
                            "The stratum's share of all visitors, its weight in stratified.overall."
                        ),
                    },
                    "visitors": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Visitors in the stratum across all arms.",
                    },
                    "srm": {
                        "$ref": "#/$defs/SrmResult",
                        "description": "The SRM check within the stratum.",
                    },
                    "comparisons": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"$ref": "#/$defs/ComparisonResult"},
                        "description": (
                            "One comparison per treatment on the stratum's data alone, corrected "
                            "across treatments but not across strata."
                        ),
                    },
                    "bayesian_arms": _nullable(
                        {
                            "type": "array",
                            "minItems": 2,
                            "items": {"$ref": "#/$defs/BayesianArmSummary"},
                            "description": (
                                "Bayesian only: every arm's chance of being best in the stratum; "
                                "null otherwise."
                            ),
                        }
                    ),
                },
                "required": [
                    "name",
                    "weight",
                    "visitors",
                    "srm",
                    "comparisons",
                    "bayesian_arms",
                ],
                "additionalProperties": False,
            },
            "InteractionContrast": {
                "type": "object",
                "description": (
                    "Pairwise difference-in-lifts contrast (lift_b - lift_a) between two strata."
                ),
                "properties": {
                    "stratum_a": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Name of the first stratum.",
                    },
                    "stratum_b": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Name of the second stratum.",
                    },
                    "lift_a": {
                        "type": "number",
                        "description": "Observed absolute lift in stratum_a, in metric units.",
                    },
                    "lift_b": {
                        "type": "number",
                        "description": "Observed absolute lift in stratum_b, in metric units.",
                    },
                    "contrast": {"type": "number", "description": "lift_b - lift_a."},
                    "se": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "description": (
                            "Standard error of the contrast (Bayesian: its posterior standard "
                            "deviation); null when not tested."
                        ),
                    },
                    "p_value": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "maximum": 1,
                        "description": (
                            "The p-value adjusted across this treatment's tested contrasts. "
                            "Compare it with multiple_comparisons.alpha_per_comparison, not alpha. "
                            "Null for Bayesian and when not tested."
                        ),
                    },
                    "raw_p_value": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "maximum": 1,
                        "description": (
                            "The p-value before adjustment (always-valid for sequential); null "
                            "when p_value is."
                        ),
                    },
                    "test_statistic": {
                        "type": ["number", "null"],
                        "description": "Fixed only: the z statistic, or Welch t for arpu.",
                    },
                    "degrees_of_freedom": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0,
                        "description": "Fixed arpu only: Welch-Satterthwaite degrees of freedom.",
                    },
                    "e_value": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "description": "Sequential only: the contrast's mSPRT e-value.",
                    },
                    "e_threshold": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "description": (
                            "Sequential only: the e-value at which the correction calls the "
                            "contrast significant."
                        ),
                    },
                    "significant": {
                        "type": ["boolean", "null"],
                        "description": (
                            "Whether the lifts differ: p_value <= alpha_per_comparison for fixed, "
                            "e_value >= e_threshold for sequential. Null for Bayesian and when not "
                            "tested."
                        ),
                    },
                    "probability_positive": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "maximum": 1,
                        "description": "Bayesian only: posterior P(lift_b > lift_a).",
                    },
                    "ci_low": {
                        "type": ["number", "null"],
                        "description": (
                            "Lower bound of the contrast's interval, in metric units, at the level "
                            "in ci_level."
                        ),
                    },
                    "ci_high": {
                        "type": ["number", "null"],
                        "description": (
                            "Upper bound of the contrast's interval, in metric units, at the level "
                            "in ci_level."
                        ),
                    },
                    "ci_level": _ci_level_schema(
                        "Level of ci_low/ci_high: 1 - alpha for Bayesian, otherwise corrected "
                        "across this treatment's tested contrasts as well as across treatments."
                    ),
                    "sequential_tau": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "description": (
                            "Sequential only: the mSPRT mixing scale this interaction contrast "
                            "used, given or default, in the metric's unit; null for other methods."
                        ),
                    },
                    "null_reason": {
                        "type": ["string", "null"],
                        "description": (
                            "Why the contrast is not tested: a stratum's effect variance is zero "
                            "or not estimable, so se, p-values, interval, and significant are "
                            "null, as for omnibus_q. Bayesian ARPU under a custom priors.nig "
                            "and Bayesian or sequential conversion contrasts are always tested, "
                            "since their posterior or smoothed SE never collapses. Null when "
                            "the contrast is tested."
                        ),
                    },
                },
                "required": [
                    "stratum_a",
                    "stratum_b",
                    "lift_a",
                    "lift_b",
                    "contrast",
                    "se",
                    "p_value",
                    "raw_p_value",
                    "test_statistic",
                    "degrees_of_freedom",
                    "e_value",
                    "e_threshold",
                    "significant",
                    "probability_positive",
                    "ci_low",
                    "ci_high",
                    "ci_level",
                    "sequential_tau",
                    "null_reason",
                ],
                "additionalProperties": False,
            },
            "InteractionResult": {
                "type": "object",
                "description": (
                    "Treatment-by-stratum heterogeneity test (Cochran's Q in fixed mode) and "
                    "pairwise interaction contrasts for one treatment arm."
                ),
                "properties": {
                    "treatment": {"type": "string", "description": "Name of the treatment arm."},
                    "control": {"type": "string", "description": "Name of the control arm."},
                    "metric": {
                        "type": "string",
                        "enum": ["conversion_rate", "arpu", "ratio"],
                        "description": "The primary metric.",
                    },
                    "omnibus_q": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "description": (
                            "Fixed only: Cochran's Q over the strata not in "
                            "omnibus_excluded_strata. Null for other methods, or with "
                            "null_reason when fewer than 2 strata are testable."
                        ),
                    },
                    "omnibus_df": {
                        "type": ["integer", "null"],
                        "minimum": 1,
                        "description": "Testable strata minus 1; null when omnibus_q is null.",
                    },
                    "omnibus_p_value": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "maximum": 1,
                        "description": (
                            "Fixed only: the chi-square p-value of omnibus_q; null when omnibus_q "
                            "is."
                        ),
                    },
                    "omnibus_significant": {
                        "type": ["boolean", "null"],
                        "description": (
                            "Fixed only: omnibus_p_value <= "
                            "multiple_comparisons.alpha_per_comparison; null when omnibus_q is."
                        ),
                    },
                    "contrasts": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"$ref": "#/$defs/InteractionContrast"},
                        "description": "One contrast per pair of strata.",
                    },
                    "omnibus_excluded_strata": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Fixed only: strata left out of omnibus_q because their effect "
                            "variance is zero or not estimable (for arpu, an arm under 2 "
                            "units), the rule that leaves a contrast untested. Empty when "
                            "every stratum is testable and for other methods."
                        ),
                    },
                    "null_reason": {
                        "type": ["string", "null"],
                        "description": (
                            "Why omnibus_q is null in fixed mode: fewer than 2 strata are "
                            "testable, and it names the untestable strata. Null when omnibus_q "
                            "is computed and for other methods, where omnibus_q is always null."
                        ),
                    },
                },
                "required": [
                    "treatment",
                    "control",
                    "metric",
                    "omnibus_q",
                    "omnibus_df",
                    "omnibus_p_value",
                    "omnibus_significant",
                    "contrasts",
                    "omnibus_excluded_strata",
                    "null_reason",
                ],
                "additionalProperties": False,
            },
            "StratifiedResult": {
                "type": "object",
                "description": (
                    "Stratified analysis results: per-stratum summaries, stratum-weighted "
                    "overall effect estimates, and treatment-by-stratum interaction tests."
                ),
                "properties": {
                    "strata": {
                        "type": "array",
                        "minItems": 2,
                        "items": {"$ref": "#/$defs/StratumResult"},
                        "description": "One entry per stratum.",
                    },
                    "overall": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"$ref": "#/$defs/ComparisonResult"},
                        "description": (
                            "One stratum-weighted comparison per treatment. The top-level "
                            "comparisons pool the strata without weights."
                        ),
                    },
                    "interactions": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"$ref": "#/$defs/InteractionResult"},
                        "description": "One heterogeneity test per treatment.",
                    },
                    "regression_test_level": {
                        "type": "number",
                        "description": (
                            "Two-sided level of the per-stratum regression check: alpha divided "
                            "by the number of strata (Bonferroni over strata)."
                        ),
                    },
                    "regressions": {
                        "type": "array",
                        "description": (
                            "Per-stratum comparisons with a negative lift (a positive one when "
                            "primary_direction is 'decrease') significant at "
                            "regression_test_level: adjusted p_value <= the level, or, in "
                            "Bayesian mode, probability_beats_control <= regression_test_level / "
                            "(2 * number of treatments). "
                            "Non-empty exactly when risk_flags holds stratum_regression_detected."
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "stratum": {
                                    "type": "string",
                                    "description": "The stratum that regressed.",
                                },
                                "treatment": {
                                    "type": "string",
                                    "description": "The treatment that regressed in it.",
                                },
                            },
                            "required": ["stratum", "treatment"],
                            "additionalProperties": False,
                        },
                    },
                    "bayesian_arms": _nullable(
                        {
                            "type": "array",
                            "minItems": 2,
                            "items": {"$ref": "#/$defs/BayesianArmSummary"},
                            "description": (
                                "Bayesian only: every arm's stratum-weighted chance of being best; "
                                "null otherwise."
                            ),
                        }
                    ),
                    "risk_flags": {
                        **deepcopy(_RISK_FLAGS),
                        "description": (
                            "Flags the stratified analysis raised, also in the top-level "
                            "risk_flags."
                        ),
                    },
                },
                "required": [
                    "strata",
                    "overall",
                    "interactions",
                    "regression_test_level",
                    "regressions",
                    "bayesian_arms",
                    "risk_flags",
                ],
                "additionalProperties": False,
            },
        },
        "properties": {
            "schema_version": {
                "type": "string",
                "const": SCHEMA_VERSION,
                "description": "Version of this output contract.",
            },
            "experiment_name": {
                "type": "string",
                "description": "The experiment's name, as given or a default.",
            },
            "method": {
                "type": "string",
                "enum": ["bayesian", "sequential", "fixed", "group-sequential"],
                "description": "The statistical method, which decides what each number means.",
            },
            "analysis_settings": {
                "$ref": "#/$defs/AnalysisSettings",
                "description": "The settings the run used and how it read the input.",
            },
            "control_variant": {"type": "string", "description": "Name of the control arm."},
            "comparisons": {
                "type": "array",
                "minItems": 1,
                "items": {"$ref": "#/$defs/ComparisonResult"},
                "description": (
                    "One comparison per treatment on the primary metric. Pooled over the strata "
                    "when stratified."
                ),
            },
            "guardrails_passed": {
                "type": "boolean",
                "description": "Whether every guardrail passed; true when there are none.",
            },
            "guardrails": {
                "type": "array",
                "items": {"$ref": "#/$defs/GuardrailResult"},
                "description": (
                    "One entry per threshold guardrail, and one per treatment for each statistical "
                    "guardrail."
                ),
            },
            "srm": {
                "$ref": "#/$defs/SrmResult",
                "description": "The sample ratio mismatch check on all visitors.",
            },
            "stopped_arms": _stopped_arms_schema(),
            "srm_since_stop": _nullable(
                {
                    **_srm_since_stop_schema(),
                    "description": _srm_since_stop_schema()["description"]
                    + " Null when no user was gained.",
                }
            ),
            "risk_flags": {
                **risk_flags_schema(ANALYZE_RISK_FLAGS),
                "description": (
                    "What to check before trusting the result (always present, possibly empty, even "
                    f"when recommendation is null). {', '.join(map(repr, GATING_STEPS))} each mean "
                    "the assignment, data or validity is broken: do not act on the lifts. They "
                    "make an opted-in recommendation 'investigate_data_quality' and, except "
                    "'state_mismatch' (--state cannot combine with --aa) and 'control_inferred' (a "
                    "null holds whichever arm is the control), fail --aa. The other flags "
                    "change a recommendation only where their description says so."
                ),
            },
            "next_steps": deepcopy(_NEXT_STEPS_SCHEMA),
            **deepcopy(_COVERAGE_PROPERTIES),
            "recommendation": _nullable(
                {
                    "$ref": "#/$defs/Recommendation",
                    "description": (
                        "The recommended action; null unless it was asked for with --recommend or "
                        "decision_policy."
                    ),
                }
            ),
            "bayesian_arms": _nullable(
                {
                    "type": "array",
                    "minItems": 2,
                    "items": {"$ref": "#/$defs/BayesianArmSummary"},
                    "description": (
                        "Bayesian only: every arm's chance of being best on the primary metric, "
                        "control included; null otherwise."
                    ),
                }
            ),
            "secondary_metrics": {
                "type": "array",
                "items": {"$ref": "#/$defs/SecondaryMetricResult"},
                "description": "One entry per secondary metric; empty when there are none.",
            },
            "aa_check": _nullable(
                {"$ref": "#/$defs/AaCheck", "description": "The A/A validation; null without --aa."}
            ),
            "stratified": _nullable(
                {
                    "$ref": "#/$defs/StratifiedResult",
                    "description": "The stratified analysis; null without strata.",
                }
            ),
        },
        "required": [
            "schema_version",
            "experiment_name",
            "method",
            "analysis_settings",
            "control_variant",
            "comparisons",
            "guardrails_passed",
            "guardrails",
            "srm",
            "risk_flags",
            "next_steps",
            *_COVERAGE_PROPERTIES,
            "recommendation",
            "bayesian_arms",
            "secondary_metrics",
            "aa_check",
            "stratified",
        ],
        "additionalProperties": False,
    }


def build_validate_output_schema() -> dict[str, Any]:
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ioyard.dev/abwise/schemas/v{SCHEMA_VERSION}/validate-output.json",
        "title": "abwise analyze --validate-only output",
        "description": (
            f"Output JSON contract for 'abwise analyze --validate-only' "
            f"(schema_version {SCHEMA_VERSION}). Runs input validation and data-quality checks "
            "without running statistical inference."
        ),
        "type": "object",
        "$defs": {
            "SrmResult": _srm_result_schema(),
            "ValidatedVariant": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "visitors": {"type": "integer", "minimum": 1},
                    "is_control": {"type": "boolean"},
                },
                "required": ["name", "visitors", "is_control"],
                "additionalProperties": False,
            },
        },
        "properties": {
            "schema_version": {"type": "string", "const": SCHEMA_VERSION},
            "abwise_version": ABWISE_VERSION,
            "valid": {"type": "boolean", "const": True},
            "experiment_name": {"type": "string"},
            "method": {
                "type": "string",
                "enum": ["bayesian", "sequential", "fixed", "group-sequential"],
            },
            "primary_metric": {
                "type": "string",
                "enum": ["conversion_rate", "arpu", "ratio", "quantile"],
            },
            "primary_direction": {
                "type": "string",
                "enum": ["increase", "decrease"],
                "description": "Which way the primary metric improves.",
            },
            "control_variant": {"type": "string"},
            "variants": {
                "type": "array",
                "minItems": 2,
                "items": {"$ref": "#/$defs/ValidatedVariant"},
            },
            "input_hash": {
                "type": "string",
                "minLength": 1,
                "description": (
                    "Deterministic SHA-256 hash ('sha256:<hex>') of the canonicalized "
                    "statistical payload, excluding look_id and input_interpretation."
                ),
            },
            "look_id": {
                "type": ["string", "null"],
                "minLength": 1,
                "description": (
                    "Caller-supplied identifier for this look (from --look-id or JSON look_id), "
                    "or null when omitted."
                ),
            },
            "run_at": {
                "type": ["string", "null"],
                "description": (
                    "UTC ISO-8601 timestamp (YYYY-MM-DDTHH:MM:SSZ) set by the CLI; null in "
                    "pure-Python validate_analysis_input() calls."
                ),
            },
            "config_source": {
                "type": ["string", "null"],
                "description": (
                    "Absolute path of the pyproject.toml whose [tool.abwise] table was applied, "
                    "or null when none was found or --no-config was given."
                ),
            },
            "srm": {"$ref": "#/$defs/SrmResult"},
            "srm_since_stop": _srm_since_stop_schema(),
            "outcome_collapse_check": _outcome_collapse_check_schema(),
            "cuped": _cuped_diagnostics_schema(),
            "arpu_tail_diagnostics": _arpu_tail_diagnostics_schema(),
            "risk_flags": {
                **deepcopy(_RISK_FLAGS),
                "description": (
                    "Data-quality and peeking risk flags detected before inference. 'abwise schema "
                    "analyze-output' says what each means."
                ),
            },
            "next_steps": deepcopy(_NEXT_STEPS_SCHEMA),
            **deepcopy(_COVERAGE_PROPERTIES),
        },
        "required": [
            "schema_version",
            "abwise_version",
            "valid",
            "experiment_name",
            "method",
            "primary_metric",
            "primary_direction",
            "control_variant",
            "variants",
            "input_hash",
            "look_id",
            "run_at",
            "config_source",
            "srm",
            "cuped",
            "arpu_tail_diagnostics",
            "risk_flags",
            "next_steps",
            *_COVERAGE_PROPERTIES,
        ],
        "additionalProperties": False,
    }


def _clustering_output_schema() -> dict[str, Any]:
    return _nullable(
        {
            "type": "object",
            "description": (
                "A cluster-randomized plan (--icc with --cluster-size), or null. Sample sizes "
                "elsewhere count members (users); variance is multiplied by design_effect."
            ),
            "properties": {
                "icc": {"type": "number", "minimum": 0, "maximum": 1},
                "cluster_size": {
                    "type": "number",
                    "minimum": 1,
                    "description": "Mean members per cluster (m).",
                },
                "cluster_size_cv": {
                    "type": "number",
                    "minimum": 0,
                    "description": "Coefficient of variation of cluster sizes (cv); 0 for equal sizes.",
                },
                "design_effect": {"type": "number", "minimum": 1},
                "design_effect_formula": {
                    "type": "string",
                    "enum": ["1 + (m - 1) * icc", "1 + ((1 + cv^2) * m - 1) * icc"],
                    "description": (
                        "Kish's equal-size form when cluster_size_cv is 0, else the unequal-size "
                        "form of Eldridge, Ashby and Kerry (2006)."
                    ),
                },
                "clusters_by_variant": _nullable(
                    {
                        "type": "array",
                        "minItems": 2,
                        "items": {"type": "integer", "minimum": 1},
                        "description": (
                            "Whole clusters per variant at the mean size, ceil(n / cluster_size), "
                            "in variant order (control first); null when the sample size is."
                        ),
                    }
                ),
                "clusters_total": {"type": ["integer", "null"], "minimum": 2},
            },
            "required": [
                "icc",
                "cluster_size",
                "cluster_size_cv",
                "design_effect",
                "design_effect_formula",
                "clusters_by_variant",
                "clusters_total",
            ],
            "additionalProperties": False,
        }
    )


def build_duration_input_schema() -> dict[str, Any]:
    schema: dict[str, Any] = {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ioyard.dev/abwise/schemas/v{SCHEMA_VERSION}/duration-input.json",
        "title": "abwise duration input",
        "description": (
            f"Input contract for 'abwise duration --input' (JSON object or named CSV/XLSX "
            f"columns; schema_version {SCHEMA_VERSION}). CLI flags override input fields."
        ),
        "type": "object",
        "properties": {
            "metric": {
                "type": "string",
                "enum": ["conversion_rate", "arpu"],
                "default": "conversion_rate",
                "description": "Metric model to plan for.",
            },
            "method": {
                "type": "string",
                "enum": ["sequential", "fixed", "bayesian", "group-sequential"],
                "description": (
                    "Duration planning method. No default: set it here or pass --method."
                ),
            },
            "baseline_rate": {
                "type": "number",
                "exclusiveMinimum": 0,
                "exclusiveMaximum": 1,
                "description": "Baseline conversion rate (required for metric='conversion_rate').",
            },
            "baseline_mean": {
                "type": "number",
                "description": (
                    "Baseline ARPU mean (required for metric='arpu'). It may be 0 only with "
                    "absolute_mde and baseline_sd."
                ),
            },
            "baseline_sd": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": (
                    "Baseline ARPU standard deviation (for metric='arpu'; "
                    "mutually exclusive with baseline_cv)."
                ),
            },
            "baseline_cv": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": (
                    "Baseline ARPU coefficient of variation sd / |mean| (for metric='arpu'; "
                    "mutually exclusive with baseline_sd)."
                ),
            },
            "relative_mde": {
                "type": "number",
                "description": (
                    "Non-zero relative minimum detectable effect (e.g. 0.05 for +5%). Give "
                    "exactly one of relative_mde or absolute_mde."
                ),
            },
            "absolute_mde": {
                "type": "number",
                "description": (
                    "Non-zero absolute minimum detectable effect in metric units: a rate "
                    "difference for conversion_rate (0.002 = +0.2 pp), a difference in means "
                    "for arpu. Give exactly one of relative_mde or absolute_mde."
                ),
            },
            "daily_traffic": {
                "type": "integer",
                "minimum": 1,
                "description": "Total daily traffic across all variants.",
            },
            "n_variants": {
                "type": "integer",
                "minimum": 2,
                "default": 2,
                "description": "Number of variants including control.",
            },
            "expected_split": {
                "anyOf": [
                    {
                        "type": "array",
                        "minItems": 2,
                        "items": {"type": "number", "exclusiveMinimum": 0},
                    },
                    {"type": "string", "minLength": 1},
                    {"type": "null"},
                ],
                "default": None,
                "description": (
                    "Expected traffic allocation weights in variant order (control first), "
                    "either as an array of positive numbers (e.g. [0.9, 0.1] or [90, 10]) or "
                    "comma-separated weights (e.g. '0.9,0.1' in CSV/XLSX). Must have length "
                    "n_variants; weights are normalized to sum to 1.0."
                ),
            },
            "cuped_r_squared": {
                "type": "number",
                "minimum": 0,
                "exclusiveMaximum": 1,
                "default": 0.0,
                "description": (
                    "Expected CUPED variance-reduction R^2 in [0, 1) (e.g. 0.3 for 30% variance "
                    "reduction); scales variance by (1 - R^2) when estimating duration."
                ),
            },
            "icc": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
                "description": (
                    "Intraclass correlation of the outcome within a randomized cluster (with "
                    "cluster_size); multiplies variance by the design effect."
                ),
            },
            "cluster_size": {
                "type": "number",
                "minimum": 1,
                "description": "Mean members per randomized cluster (with icc).",
            },
            "cluster_size_cv": {
                "type": "number",
                "minimum": 0,
                "default": 0.0,
                "description": (
                    "Coefficient of variation of cluster sizes (with icc and cluster_size)."
                ),
            },
            "alpha": {
                "type": "number",
                "minimum": 1e-10,
                "exclusiveMaximum": 1,
                "default": 0.05,
                "description": (
                    "Family-wise alpha (sequential, fixed and group-sequential methods only)."
                ),
            },
            "power": {
                "type": "number",
                "exclusiveMinimum": 0,
                "exclusiveMaximum": 1,
                "default": 0.8,
                "description": (
                    "Target statistical power in (alpha_per_comparison, 1), where "
                    "alpha_per_comparison = alpha / (n_variants - 1) "
                    "(sequential, fixed and group-sequential methods only)."
                ),
            },
            "sequential_tau": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": (
                    "mSPRT mixing parameter (sequential method only). Defaults to 10% of the "
                    "average planned rate or mean, the rule analyze uses."
                ),
            },
            "looks": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50,
                "default": 5,
                "description": (
                    "Planned looks at equal fractions of the maximum sample size "
                    "(group-sequential method only)."
                ),
            },
            "spending": {
                "type": "string",
                "enum": ["obrien-fleming", "pocock"],
                "default": "obrien-fleming",
                "description": (
                    "Lan-DeMets alpha-spending function (group-sequential method only)."
                ),
            },
            "prob_threshold": {
                "type": "number",
                "exclusiveMinimum": 0,
                "exclusiveMaximum": 1,
                "default": 0.95,
                "description": "Bayesian P(win) threshold (bayesian method only).",
            },
            "max_expected_loss": {
                "type": "number",
                "minimum": 0,
                "description": (
                    "Bayesian absolute expected-loss threshold in metric units (bayesian "
                    "method only; not with max_relative_expected_loss; defaults to 0.001 for "
                    "unclustered conversion_rate when neither expected-loss field is set)."
                ),
            },
            "max_relative_expected_loss": {
                "type": "number",
                "minimum": 0,
                "description": (
                    "Bayesian expected-loss threshold as a fraction of |baseline| (bayesian "
                    "method only; not with max_expected_loss; defaults to 0.01 for arpu and "
                    "clustered ratio plans when neither expected-loss field is set)."
                ),
            },
            "assurance_target": {
                "type": "number",
                "exclusiveMinimum": 0,
                "maximum": 0.998,
                "default": 0.8,
                "description": (
                    "Bayesian probability of reaching a decision within max_days "
                    "(bayesian method only; at most 0.998, the highest assurance 4,800 "
                    "simulated experiments per day can show)."
                ),
            },
            "max_days": {
                "type": "integer",
                "minimum": 1,
                "maximum": 36500,
                "default": 60,
                "description": "Maximum search horizon in days, at most 36500 (bayesian method only).",
            },
            "primary_direction": {
                "type": "string",
                "enum": ["increase", "decrease"],
                "default": "increase",
                "description": (
                    "Which way the metric improves (bayesian method only). 'decrease' plans to "
                    "ship a drop, so the MDE must be negative."
                ),
            },
        },
        "additionalProperties": False,
    }
    schema["properties"] = {name: _nullable(prop) for name, prop in schema["properties"].items()}
    return schema


_PLANNING_CONFIG_SOURCE = {
    "type": ["string", "null"],
    "description": (
        "Absolute path of the pyproject.toml whose [tool.abwise] table was loaded (it can set "
        "method, cuped_r_squared and, for a Bayesian duration plan, primary_direction), or null when none was found or --no-config was given."
    ),
}

_PLANNING_CONFIG_UNUSED = {
    "type": "array",
    "items": {"enum": ["alpha", "expected_split"]},
    "description": (
        "Keys set in [tool.abwise] whose value would change this plan but which the plan did "
        "not apply (duration and power read method and cuped_r_squared, and a Bayesian duration "
        "plan reads primary_direction; pass the flag to "
        "use alpha or expected_split). Empty when none, or when no config was loaded."
    ),
}


def build_duration_output_schema() -> dict[str, Any]:
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ioyard.dev/abwise/schemas/v{SCHEMA_VERSION}/duration-output.json",
        "title": "abwise duration output",
        "description": (
            f"Output JSON contract for 'abwise duration' (schema_version {SCHEMA_VERSION})."
        ),
        "type": "object",
        "properties": {
            "schema_version": {"type": "string", "const": SCHEMA_VERSION},
            "abwise_version": ABWISE_VERSION,
            "method": {
                "type": "string",
                "enum": ["sequential", "fixed", "bayesian", "group-sequential"],
            },
            "estimated_days": {
                "type": ["number", "null"],
                "exclusiveMinimum": 0,
                "description": (
                    "Estimated runtime in days, or null if Bayesian assurance target was not "
                    "reached within max_days."
                ),
            },
            "recommended_weeks": {
                "type": ["integer", "null"],
                "minimum": 1,
                "description": (
                    "estimated_days rounded up to whole weeks, at least 1, so every day of the "
                    "week is sampled equally often; null when estimated_days is null."
                ),
            },
            "recommended_days": {
                "type": ["integer", "null"],
                "minimum": 7,
                "description": "7 * recommended_weeks; null when estimated_days is null.",
            },
            "n_per_variant": {
                "type": ["integer", "null"],
                "minimum": 1,
                "description": (
                    "Required sample size for the control arm (equal to every arm under an "
                    "equal split), or null if Bayesian assurance target was not reached "
                    "within max_days."
                ),
            },
            "n_by_variant": _nullable(
                {
                    "type": "array",
                    "minItems": 2,
                    "items": {"type": "integer", "minimum": 1},
                    "description": (
                        "Required sample size for each variant in variant order (control first), "
                        "or null if Bayesian assurance target was not reached within max_days."
                    ),
                }
            ),
            "n_total": {
                "type": ["integer", "null"],
                "minimum": 2,
                "description": (
                    "Required total sample size across all variants (sum of n_by_variant), "
                    "or null if Bayesian assurance target was not reached within max_days."
                ),
            },
            "assumptions": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string", "enum": ["conversion_rate", "arpu"]},
                    "relative_mde": {
                        "type": ["number", "null"],
                        "description": (
                            "The relative MDE given, or implied by absolute_mde; null at a "
                            "zero baseline_mean."
                        ),
                    },
                    "absolute_mde": {
                        "type": "number",
                        "description": "The absolute MDE, when given instead of relative_mde.",
                    },
                    "daily_total_traffic": {"type": "integer", "minimum": 1},
                    "n_variants": {"type": "integer", "minimum": 2},
                    "expected_split": {
                        "type": "array",
                        "minItems": 2,
                        "items": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
                    },
                    "cuped_r_squared": {
                        "type": "number",
                        "minimum": 0,
                        "exclusiveMaximum": 1,
                        "description": (
                            "Expected CUPED variance-reduction R^2 used to scale variance by "
                            "(1 - R^2); omitted when 0."
                        ),
                    },
                    "primary_direction": {
                        "const": "decrease",
                        "description": (
                            "A Bayesian plan to ship a drop, for a metric where lower is better; "
                            "omitted when higher is better."
                        ),
                    },
                },
                "required": ["metric", "relative_mde", "daily_total_traffic", "n_variants"],
            },
            "diagnostics": {"type": "object"},
            "clustering": _clustering_output_schema(),
            "config_source": _PLANNING_CONFIG_SOURCE,
            "config_unused": _PLANNING_CONFIG_UNUSED,
        },
        "required": [
            "schema_version",
            "abwise_version",
            "method",
            "estimated_days",
            "recommended_weeks",
            "recommended_days",
            "n_per_variant",
            "n_by_variant",
            "n_total",
            "assumptions",
            "diagnostics",
            "clustering",
            "config_source",
            "config_unused",
        ],
        "additionalProperties": False,
    }


def build_power_output_schema() -> dict[str, Any]:
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ioyard.dev/abwise/schemas/v{SCHEMA_VERSION}/power-output.json",
        "title": "abwise power output",
        "description": f"Output JSON contract for 'abwise power' (schema_version {SCHEMA_VERSION}).",
        "type": "object",
        "properties": {
            "schema_version": {"type": "string", "const": SCHEMA_VERSION},
            "abwise_version": ABWISE_VERSION,
            "solved_for": {
                "type": "string",
                "enum": ["power", "relative_mde", "absolute_mde"],
                "description": (
                    "Which quantity was computed from the others: 'absolute_mde' when the MDE "
                    "is solved at a zero baseline_mean, where no relative lift exists."
                ),
            },
            "method": {"type": "string", "enum": ["fixed", "sequential"]},
            "power": {"type": "number", "minimum": 0, "maximum": 1},
            "relative_mde": {
                "type": ["number", "null"],
                "description": (
                    "The relative lift, given, solved, or implied by absolute_mde (signed, so "
                    "negative for a decrease); null at a zero baseline_mean."
                ),
            },
            "absolute_mde": {
                "type": "number",
                "minimum": 0,
                "description": "Size of the difference in metric units (rate or mean).",
            },
            "n_per_variant": {
                "type": "integer",
                "minimum": 2,
                "description": (
                    "Control arm sample size (equal to every arm under an equal split)."
                ),
            },
            "n_by_variant": {
                "type": "array",
                "minItems": 2,
                "items": {"type": "integer", "minimum": 2},
                "description": "Sample size for each variant in variant order (control first).",
            },
            "n_total": {
                "type": "integer",
                "minimum": 4,
                "description": "Total sample size across all variants (sum of n_by_variant).",
            },
            "assumptions": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string", "enum": ["conversion_rate", "arpu"]},
                    "n_per_variant": {"type": "integer", "minimum": 2},
                    "n_total": {"type": "integer", "minimum": 4},
                    "n_variants": {"type": "integer", "minimum": 2},
                    "expected_split": {
                        "type": "array",
                        "minItems": 2,
                        "items": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
                    },
                    "alpha": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
                    "alpha_per_comparison": {"type": "number"},
                    "cuped_r_squared": {
                        "type": "number",
                        "minimum": 0,
                        "exclusiveMaximum": 1,
                        "description": (
                            "Expected CUPED variance-reduction R^2 used to scale variance by "
                            "(1 - R^2); omitted when 0."
                        ),
                    },
                },
                "required": ["metric", "n_per_variant", "n_total", "n_variants", "alpha"],
            },
            "clustering": _clustering_output_schema(),
            "config_source": _PLANNING_CONFIG_SOURCE,
            "config_unused": _PLANNING_CONFIG_UNUSED,
        },
        "required": [
            "schema_version",
            "abwise_version",
            "solved_for",
            "method",
            "power",
            "relative_mde",
            "absolute_mde",
            "n_per_variant",
            "n_by_variant",
            "n_total",
            "assumptions",
            "clustering",
            "config_source",
            "config_unused",
        ],
        "additionalProperties": False,
    }


def build_srm_input_schema() -> dict[str, Any]:
    count = {"type": "integer", "minimum": 0}
    weight = {"type": "number", "exclusiveMinimum": 0}
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ioyard.dev/abwise/schemas/v{SCHEMA_VERSION}/srm-input.json",
        "title": "abwise srm input",
        "description": (
            "Input JSON contract for 'abwise srm' (INPUT, --input or '-' for stdin). "
            "--visitors and --expected-split on the command line take the same values."
        ),
        "type": "object",
        "properties": {
            "visitors": {
                "anyOf": [
                    {
                        "type": "array",
                        "minItems": 2,
                        "items": count,
                        "contains": {"type": "integer", "minimum": 1},
                    },
                    {
                        "type": "object",
                        "minProperties": 2,
                        "propertyNames": {"minLength": 1},
                        "additionalProperties": count,
                        "not": {"additionalProperties": {"const": 0}},
                    },
                ],
                "description": (
                    "Visitors per arm: counts in assignment order, or an object mapping arm "
                    "names to counts. At least one count must be above 0. Arm names are "
                    "stripped of surrounding whitespace; blank names, names containing control "
                    "characters, and names differing only by case, Unicode form, or invisible "
                    "format characters (Cf) are rejected."
                ),
            },
            "expected_split": {
                "anyOf": [
                    {"type": "array", "minItems": 2, "items": weight},
                    {
                        "type": "object",
                        "minProperties": 2,
                        "additionalProperties": weight,
                    },
                    {"type": "null"},
                ],
                "default": None,
                "description": (
                    "Expected traffic split weights, normalized to sum to 1: in arm order, or "
                    "mapped by arm name (which needs named visitors). Null or omitted means an "
                    "equal split; --expected-split overrides it."
                ),
            },
        },
        "required": ["visitors"],
        "if": {
            "properties": {"expected_split": {"type": "object"}},
            "required": ["expected_split"],
        },
        "then": {"properties": {"visitors": {"type": "object"}}},
        "additionalProperties": False,
    }


def build_srm_output_schema() -> dict[str, Any]:
    srm = _srm_result_schema()
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ioyard.dev/abwise/schemas/v{SCHEMA_VERSION}/srm-output.json",
        "title": "abwise srm output",
        "description": (
            f"Output JSON contract for 'abwise srm' (schema_version {SCHEMA_VERSION}): the same "
            "object as the 'srm' field of 'abwise analyze' output, plus schema_version and abwise_version."
        ),
        "type": "object",
        "properties": {
            "schema_version": {"type": "string", "const": SCHEMA_VERSION},
            "abwise_version": ABWISE_VERSION,
            **srm["properties"],
        },
        "required": ["schema_version", "abwise_version", *srm["required"]],
        "additionalProperties": False,
    }


def build_doctor_output_schema() -> dict[str, Any]:
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ioyard.dev/abwise/schemas/v{SCHEMA_VERSION}/doctor-output.json",
        "title": "abwise doctor output",
        "description": (
            f"Output JSON contract for 'abwise doctor' (schema_version {SCHEMA_VERSION})."
        ),
        "type": "object",
        "properties": {
            "schema_version": {"type": "string", "const": SCHEMA_VERSION},
            "abwise_version": ABWISE_VERSION,
            "ok": {"type": "boolean", "description": "True when every check passed."},
            "checks": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": (
                                "'python_version', or 'dependency_<package>' for each "
                                "runtime dependency."
                            ),
                        },
                        "passed": {"type": "boolean"},
                        "detail": {
                            "type": "string",
                            "description": "The installed version, or 'not installed'.",
                        },
                        "required": {
                            "type": "string",
                            "description": "The minimum version, such as '>=3.11'.",
                        },
                    },
                    "required": ["name", "passed", "detail", "required"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["schema_version", "abwise_version", "ok", "checks"],
        "additionalProperties": False,
    }


def build_sequential_state_schema() -> dict[str, Any]:
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ioyard.dev/abwise/schemas/state/v{STATE_SCHEMA_VERSION}/sequential-state.json",
        "title": "abwise sequential state file",
        "description": (
            "The file 'abwise analyze --method sequential --state PATH' reads and rewrites: the "
            "experiment's configuration from its first look, and every look since. Versioned "
            f"by state_schema_version ({STATE_SCHEMA_VERSION!r}), separately from the output "
            "schema_version. "
            "Writing it leaves a hidden .<name>.lock file beside it."
        ),
        "type": "object",
        "properties": {
            "state_schema_version": {"type": "string", "const": STATE_SCHEMA_VERSION},
            "experiment_name": {"type": "string"},
            "primary_metric": {"type": "string", "enum": ["conversion_rate", "arpu", "ratio"]},
            "primary_direction": {
                "type": "string",
                "enum": ["increase", "decrease"],
                "description": (
                    "Which way the primary metric improves, from the first look; a look with "
                    "the other direction is refused, even with --force. Absent in files written "
                    "before abwise recorded it, which means 'increase'."
                ),
            },
            "alpha": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
            "correction": {
                "type": "string",
                "enum": ["none", "bonferroni", "holm", "bh", "ebh"],
            },
            "control_variant": {"type": "string"},
            "cuped": {
                "type": "boolean",
                "description": (
                    "Whether the first look used CUPED covariates; switching CUPED on or off "
                    "at a later look is a mismatch."
                ),
            },
            "cuped_settings": {
                "type": "object",
                "description": (
                    "The CUPED adjustment of the first look; a later look that changes it is "
                    "a mismatch. Absent without CUPED."
                ),
                "properties": {
                    "covariates": _nullable({"type": "array", "items": {"type": "string"}}),
                    "n_covariates": {"type": "integer", "minimum": 1},
                    "folds": _nullable({"type": "integer", "minimum": 2}),
                    "seed": _nullable({"type": "integer"}),
                },
                "required": ["covariates", "n_covariates", "folds", "seed"],
                "additionalProperties": False,
            },
            "winsorization": {
                "description": (
                    "The first look's --winsorize quantile and whether --winsorize-covariates "
                    "also capped the CUPED covariates; null without --winsorize. A later look "
                    "that changes it is a mismatch. cap is the outcome cap that looks after "
                    "cap_look reuse; both are null until a look has a cap at or above its "
                    "smallest payment. Absent in files written before abwise recorded it, "
                    "which are not checked; in a file without cap, each look's cap comes from "
                    "its own data."
                ),
                **_nullable(
                    {
                        "type": "object",
                        "properties": {
                            "quantile": {
                                "type": "number",
                                "exclusiveMinimum": 0.5,
                                "exclusiveMaximum": 1,
                            },
                            "covariates": {"type": "boolean"},
                            "cap": {"type": ["number", "null"]},
                            "cap_look": {"type": ["integer", "null"], "minimum": 1},
                        },
                        "required": ["quantile", "covariates"],
                        "additionalProperties": False,
                    }
                ),
            },
            "non_inferiority_margin": {
                "type": ["number", "null"],
                "exclusiveMinimum": 0,
                "exclusiveMaximum": 1,
                "description": (
                    "The first look's non-inferiority margin, or null without one. A later look "
                    "that changes, adds or drops it is a mismatch. A file written before abwise "
                    "recorded it gets the next look's."
                ),
            },
            "treatments": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "stopped_arms": {
                "type": "object",
                "minProperties": 1,
                "additionalProperties": {"type": "integer", "minimum": 1},
                "description": (
                    "Each treatment stopped with --stopped-arm and the number of the last look "
                    "that has it; that look holds its totals and verdict. Absent until an arm is "
                    "stopped."
                ),
            },
            "sequential_tau": {
                "type": "object",
                "minProperties": 1,
                "additionalProperties": {
                    "anyOf": [{"type": "number", "exclusiveMinimum": 0}, {"type": "null"}]
                },
                "description": (
                    "The mSPRT tau per treatment, fixed at the treatment's first look; later "
                    "looks reuse it, and an explicit --sequential-tau must match it. null "
                    "while the treatment's looks have had no signal to set the default from "
                    "(both means 0, a conversion tau at its 1e-6 floor, or sparse "
                    "conversions with an expected 2x2 cell count below 5): each look then "
                    "recomputes the default until one can be pinned."
                ),
            },
            "sequential_tau_explicit": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Treatments whose sequential_tau was pinned from, or later passed as, an explicit "
                    "--sequential-tau rather than the data-dependent default; they are never "
                    "flagged stale_sequential_tau."
                ),
            },
            "guardrails": {
                "type": "object",
                "description": (
                    "Each statistical guardrail of the first look (issue #484): what defines "
                    "its test, which a later look must not change (nor add or drop a "
                    "guardrail), and its mSPRT tau per treatment, pinned as the primary "
                    "metric's sequential_tau is (null while unpinned). Absent in files written "
                    "before guardrails were tracked; the first look under a release that "
                    "tracks them records them."
                ),
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "metric": {"type": "string"},
                        "direction": {"type": "string", "enum": ["increase", "decrease"]},
                        "max_relative_change": {"type": "number"},
                        "test": {"type": "string", "enum": ["harm", "non_inferiority"]},
                        "explicit_sequential_tau": {
                            "anyOf": [{"type": "number", "exclusiveMinimum": 0}, {"type": "null"}],
                            "description": "The guardrail's sequential_tau in the input, or null.",
                        },
                        "sequential_tau": {
                            "type": "object",
                            "additionalProperties": {
                                "anyOf": [
                                    {"type": "number", "exclusiveMinimum": 0},
                                    {"type": "null"},
                                ]
                            },
                        },
                    },
                    "required": [
                        "metric",
                        "direction",
                        "max_relative_change",
                        "test",
                        "explicit_sequential_tau",
                        "sequential_tau",
                    ],
                    "additionalProperties": False,
                },
            },
            "created_at": {"type": "string", "description": "UTC time of the first look."},
            "looks": {"type": "array", "minItems": 1, "items": _sequential_look_schema()},
        },
        "required": [
            "state_schema_version",
            "experiment_name",
            "primary_metric",
            "alpha",
            "correction",
            "control_variant",
            "cuped",
            "treatments",
            "sequential_tau",
            "sequential_tau_explicit",
            "created_at",
            "looks",
        ],
        "additionalProperties": False,
    }


def build_group_sequential_state_schema() -> dict[str, Any]:
    sequential = build_sequential_state_schema()["properties"]
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": (
            f"https://ioyard.dev/abwise/schemas/state/v{STATE_SCHEMA_VERSION}/group-sequential-state.json"
        ),
        "title": "abwise group-sequential state file",
        "description": (
            "The file 'abwise analyze --method group-sequential --state PATH' reads and "
            "rewrites: the experiment's configuration and plan from its first look, and every "
            f"look since. Versioned by state_schema_version ({STATE_SCHEMA_VERSION!r}), "
            "separately from the output schema_version. "
            "Writing it leaves a hidden .<name>.lock file beside it."
        ),
        "type": "object",
        "properties": {
            "state_schema_version": sequential["state_schema_version"],
            "method": {"type": "string", "const": "group-sequential"},
            "experiment_name": sequential["experiment_name"],
            "primary_metric": sequential["primary_metric"],
            "primary_direction": sequential["primary_direction"],
            "alpha": sequential["alpha"],
            "correction": {"type": "string", "enum": ["none", "bonferroni"]},
            "control_variant": sequential["control_variant"],
            "cuped": sequential["cuped"],
            "cuped_settings": sequential["cuped_settings"],
            "winsorization": sequential["winsorization"],
            "treatments": sequential["treatments"],
            "stopped_arms": sequential["stopped_arms"],
            "spending": {
                "type": "string",
                "enum": ["obrien-fleming", "pocock"],
                "description": "The Lan-DeMets alpha-spending function, fixed at the first look.",
            },
            "max_n_total": {
                "type": "integer",
                "minimum": 2,
                "description": (
                    "The planned maximum visitors across all arms, fixed at the first look. "
                    "The look that reaches it is the last. Once an arm is stopped, the others "
                    "finish at their share of it."
                ),
            },
            "planned_split": _planned_split_schema(),
            "created_at": sequential["created_at"],
            "looks": {
                "type": "array",
                "minItems": 1,
                "maxItems": 50,
                "items": _group_sequential_look_schema(),
            },
        },
        "required": [
            "state_schema_version",
            "method",
            "experiment_name",
            "primary_metric",
            "alpha",
            "correction",
            "control_variant",
            "cuped",
            "treatments",
            "spending",
            "max_n_total",
            "created_at",
            "looks",
        ],
        "additionalProperties": False,
    }


def build_bayesian_state_schema() -> dict[str, Any]:
    sequential = build_sequential_state_schema()["properties"]
    look = {
        "type": "object",
        "properties": {
            "look_number": {"type": "integer", "minimum": 1},
            "timestamp": {"type": "string", "description": "UTC time the look was recorded."},
            **_LOOK_IDENTITY,
            "visitors": {
                "type": "object",
                "additionalProperties": {"type": "integer", "minimum": 0},
                "description": "Visitors per variant at this look.",
            },
            "recommendation_action": _nullable({"type": "string"}),
            "forced": {
                "type": "boolean",
                "description": (
                    "Whether --force recorded this look past a visitor decrease; that look is "
                    "flagged 'state_mismatch', and later looks are compared with its counts. "
                    "Absent in files written before abwise recorded it (not forced)."
                ),
            },
            "mismatches": {
                "type": "array",
                "items": {"type": "string"},
                "description": "The visitor decreases --force recorded past; empty unless forced.",
            },
        },
        "required": [
            "look_number",
            "timestamp",
            "look_id",
            "input_hash",
            "visitors",
            "recommendation_action",
        ],
        "dependentRequired": {"forced": ["mismatches"], "mismatches": ["forced"]},
        "if": {"properties": {"forced": {"const": True}}, "required": ["forced"]},
        "then": {"properties": {"mismatches": {"minItems": 1}}},
        "else": {"properties": {"mismatches": {"maxItems": 0}}},
        "additionalProperties": False,
    }
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ioyard.dev/abwise/schemas/state/v{STATE_SCHEMA_VERSION}/bayesian-state.json",
        "title": "abwise Bayesian state file",
        "description": (
            "The file 'abwise analyze --method bayesian --state PATH' reads and rewrites: one "
            "entry per distinct look at the experiment. A run is flagged "
            "'bayesian_repeated_looks' once it holds a look with another input_hash. A look "
            "with fewer visitors in an arm than an earlier look (since the last forced look) is "
            "rejected unless it replays a recorded look or passes --force. A run "
            "with a recorded input_hash is never appended again. Versioned "
            f"by state_schema_version ({STATE_SCHEMA_VERSION!r}), separately from the output "
            "schema_version. "
            "Writing it leaves a hidden .<name>.lock file beside it."
        ),
        "type": "object",
        "properties": {
            "state_schema_version": sequential["state_schema_version"],
            "method": {"type": "string", "const": "bayesian"},
            "experiment_name": sequential["experiment_name"],
            "primary_metric": {
                "type": "string",
                "description": (
                    "The experiment's primary_metric; a look with another one is rejected. "
                    "Absent in files written before abwise recorded it, which are not checked."
                ),
            },
            "primary_direction": sequential["primary_direction"],
            "control_variant": {
                "type": "string",
                "description": (
                    "The experiment's control arm; a look with another control is rejected. "
                    "Absent in files written before abwise recorded it, which are not checked."
                ),
            },
            "created_at": sequential["created_at"],
            "looks": {"type": "array", "minItems": 1, "items": look},
        },
        "required": ["state_schema_version", "method", "experiment_name", "created_at", "looks"],
        "additionalProperties": False,
    }


_SCHEMA_BUILDERS = {
    "analyze-input": build_analyze_input_schema,
    "analyze-output": build_analyze_output_schema,
    "validate-output": build_validate_output_schema,
    "duration-input": build_duration_input_schema,
    "duration-output": build_duration_output_schema,
    "power-output": build_power_output_schema,
    "srm-input": build_srm_input_schema,
    "srm-output": build_srm_output_schema,
    "did-output": build_did_output_schema,
    "did-validate-output": build_did_validate_output_schema,
    "doctor-output": build_doctor_output_schema,
    "sequential-state": build_sequential_state_schema,
    "group-sequential-state": build_group_sequential_state_schema,
    "bayesian-state": build_bayesian_state_schema,
}


def get_schema(name: str) -> dict[str, Any]:
    """Return a fresh copy of the named JSON Schema."""
    builder = _SCHEMA_BUILDERS.get(name)
    if builder is None:
        raise ValueError(f"Unknown schema {name!r}. Choose from: {', '.join(SCHEMA_NAMES)}.")
    return deepcopy(builder())


def get_all_schemas() -> dict[str, Any]:
    """Return all schemas bundled under ``schema_version``."""
    return {
        "schema_version": SCHEMA_VERSION,
        "schemas": {name: get_schema(name) for name in SCHEMA_NAMES},
    }

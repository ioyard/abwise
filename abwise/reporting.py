from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, NamedTuple

from .comparison import RopeSide, classify_rope_status, rope_side
from .did import _and_list
from .group_sequential import alpha_spent_early_look
from .models import (
    GUARDRAIL_HOLD_NOTE,
    AnalysisResult,
    ComparisonResult,
    DecisionEvidence,
    GuardrailResult,
    InteractionContrast,
    NonInferiorityResult,
)
from .state import inconsistent_running_intervals

_ROPE_STATUS_TEXT = {
    "above_rope": "above (the whole interval exceeds the upper bound)",
    "below_rope": "below (the whole interval is under the lower bound)",
    "equivalent": "equivalent (the whole interval lies inside the ROPE)",
    "futile": "futile (the interval rules out a lift {beyond} the {bound} bound)",
    "inconclusive": "inconclusive (the interval still reaches {beyond} the {bound} bound)",
    "undefined": "undefined (no interval to compare, e.g. a relative ROPE with a control of 0)",
}


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.3f}%"


def _fmt_pp(value: float | None) -> str:
    """A rate's absolute lift in signed percentage points, as the Executive Summary prints it.

    A difference of proportions is not a proportion, so it gets ``pp`` rather than
    the ``%`` the relative lift uses (#317). Small lifts keep extra decimals instead
    of rounding to ``0.00 pp``.
    """
    if value is None:
        return "n/a"
    return _fmt_exec_delta(value, "conversion_rate")


def _fmt_level(level: float) -> str:
    """Confidence level as a percentage, never rounded up to 100% (0.99995 -> 99.995%, not 100%)."""
    pct = level * 100
    text = f"{pct:.4g}"
    for digits in range(5, 16):
        if pct >= 100 or float(text) < 100:
            break
        text = f"{pct:.{digits}g}"
    return f"{text}%"


def _fmt_float(value: float | None, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _fmt_evidence(evidence: DecisionEvidence) -> str:
    """Name the kind of number, so a p-value is never read as a probability of being right."""
    if evidence.value is None:
        return f"`{evidence.kind}` (decided by a rule, not a statistic; the rationale names it)"
    return f"`{evidence.kind}` = {_fmt_float(evidence.value, 4)}"


def _fmt_tau(value: float | None) -> str:
    """Significant digits, not decimals: a tau can be tiny (a rare rate) or large (dollars)."""
    return "n/a" if value is None else f"{value:.6g}"


def _fmt_exec_rate(value: float, metric: str) -> str:
    if metric == "conversion_rate":
        pct = value * 100.0
        if pct != 0 and abs(pct) < 0.01:
            digits = 3 if abs(pct) >= 0.001 else 4
            return f"{pct:.{digits}f}%"
        return f"{pct:.2f}%"
    mag = abs(value)
    if mag >= 100:
        return f"{value:,.2f}"
    if mag >= 1 or mag == 0:
        return f"{value:.2f}"
    if mag >= 0.01:
        return f"{value:.4f}"
    return f"{value:.6f}"


def _fmt_exec_delta(value: float, metric: str) -> str:
    if metric == "conversion_rate":
        pp = value * 100.0
        sign = "+" if pp > 0 else ""
        if pp != 0 and abs(pp) < 0.01:
            digits = 3 if abs(pp) >= 0.001 else 4
            return f"{sign}{pp:.{digits}f} pp"
        return f"{sign}{pp:.2f} pp"
    sign = "+" if value > 0 else ""
    mag = abs(value)
    if mag >= 100:
        return f"{sign}{value:,.2f}"
    if mag >= 0.05 or mag == 0:
        return f"{sign}{value:.2f}"
    if mag >= 0.0005:
        return f"{sign}{value:.4f}"
    return f"{sign}{value:.6f}"


def _fmt_exec_rel(value: float) -> str:
    pct = value * 100.0
    sign = "+" if pct > 0 else ""
    if pct != 0 and abs(pct) < 0.1:
        return f"{sign}{pct:.2f}%"
    return f"{sign}{pct:.1f}%"


def _fmt_exec_p_expr(label: str, value: float | None) -> str:
    if value is None:
        return f"{label} = n/a"
    if value < 0.0001:
        return f"{label} < 0.0001"
    return f"{label} = {value:.4f}"


def _fmt_exec_e(value: float | None) -> str:
    if value is None:
        return "n/a"
    if math.isinf(value):
        return "inf"
    if value >= 10_000:
        return f"{value:.2e}"
    if value >= 100:
        return f"{value:.1f}"
    return f"{value:.2f}"


def _fmt_exec_loss(value: float | None, metric: str) -> str:
    if value is None:
        return "n/a"
    if metric == "conversion_rate":
        pp = value * 100.0
        if pp == 0:
            return "0.00 pp"
        if abs(pp) >= 0.1:
            return f"{pp:.2f} pp"
        if abs(pp) >= 0.001:
            return f"{pp:.4f} pp"
        return "< 0.001 pp"
    if value == 0:
        return "0.00"
    if abs(value) >= 0.01:
        return f"{value:.4f}"
    if abs(value) >= 0.0001:
        return f"{value:.6f}"
    return "< 0.0001"


def _quantile_label(quantile: float | None) -> str:
    """``p95`` for the 0.95 quantile, ``p99.9`` for 0.999."""
    return "quantile" if quantile is None else f"p{quantile * 100:.10g}"


def _metric_plain_name(metric: str, quantile: float | None = None) -> str:
    if metric == "quantile":
        return _quantile_label(quantile)
    return {
        "conversion_rate": "conversion rate",
        "arpu": "ARPU",
        "ratio": "ratio",
    }.get(metric, metric)


def _blocks(g: GuardrailResult) -> bool:
    """A failed guardrail blocks its variant; an inconclusive one only holds it (issue #172)."""
    return not g.passed and g.outcome != "inconclusive"


class _Crossing(NamedTuple):
    look: int
    z: float
    critical_value: float


def _alpha_spent_early_look(gs: dict[str, Any], treatment: str) -> int | None:
    """The look before the planned final one at which ``treatment`` spent the last of its alpha."""
    fractions = [
        *(look["comparisons"][treatment]["information_fraction"] for look in gs["previous_looks"]),
        gs["information_fractions"][treatment],
    ]
    return alpha_spent_early_look(fractions, final=gs["final_look"])


def _first_crossing(result: AnalysisResult, comp: ComparisonResult) -> _Crossing | None:
    gs = result.analysis_settings.group_sequential
    if gs is None or not comp.significant:
        return None
    first = gs["first_crossing_look"][comp.treatment]
    if first is None:
        return None
    if first == gs["look_number"]:
        return _Crossing(first, comp.test_statistic or 0.0, gs["critical_values"][comp.treatment])
    look = gs["previous_looks"][first - 1]["comparisons"][comp.treatment]
    return _Crossing(first, look["z"], look["critical_value"])


def _lower_is_better(result: AnalysisResult) -> bool:
    return result.analysis_settings.primary_direction == "decrease"


def _gain(result: AnalysisResult, comp: ComparisonResult) -> float:
    """The primary metric's absolute lift, signed so that above 0 is better than control."""
    return -comp.absolute_lift if _lower_is_better(result) else comp.absolute_lift


def _improvement(result: AnalysisResult) -> str:
    return "improvement (a drop)" if _lower_is_better(result) else "positive lift"


def _decided_direction(result: AnalysisResult, comp: ComparisonResult) -> int:
    """1 when ``comp`` is significantly better than control, -1 when worse, 0 when undecided."""
    if not comp.significant:
        return 0
    crossing = _first_crossing(result, comp)
    value = comp.absolute_lift if crossing is None else crossing.z
    sign = (value > 0) - (value < 0)
    return -sign if _lower_is_better(result) else sign


def _rope_side(result: AnalysisResult) -> RopeSide:
    return rope_side(lower_is_better=_lower_is_better(result))


class _RopeReading(NamedTuple):
    ruled_out: bool
    verdict: str
    reason: str


def _at_look_that_spent_alpha(
    result: AnalysisResult, comp: ComparisonResult
) -> tuple[ComparisonResult, int | None]:
    """``comp`` with the interval and ROPE status of the look that spent its alpha, and that look.

    Later group-sequential looks have no interval, but that look's reading still holds.
    """
    settings = result.analysis_settings
    gs = settings.group_sequential
    if gs is None or settings.rope is None or comp.rope_status != "undefined":
        return comp, None
    look = _alpha_spent_early_look(gs, comp.treatment)
    if look is None or look == gs["look_number"] or look in gs["srm_failed_looks"]:
        return comp, None
    row = gs["previous_looks"][look - 1]["comparisons"][comp.treatment]
    comp = replace(comp, ci_low=row["ci_low"], ci_high=row["ci_high"])
    low, high = settings.rope
    comp.rope_status = classify_rope_status(
        comp,
        rope=(low, high),
        relative_rope=None,
        lower_is_better=_lower_is_better(result),
    )
    return comp, look


def _rope_reading(
    result: AnalysisResult, comparisons: list[ComparisonResult]
) -> _RopeReading | None:
    """What the intervals of undecided ``comparisons`` say about the ROPE bound that ships.

    ``None`` without a ROPE, below the planned sample size, or when no comparison has an
    interval to compare with it. One comparison without an interval keeps the whole reading
    from being ruled out.
    """
    if "before_planned_sample" in result.risk_flags:
        return None
    settings = result.analysis_settings
    spent = [_at_look_that_spent_alpha(result, c) for c in comparisons]
    comparisons = [c for c, _ in spent]
    looks = {c.treatment: f" at look {look}" for c, look in spent if look is not None}
    readable = [c for c in comparisons if c.rope_status not in (None, "undefined")]
    if not readable:
        return None
    if settings.rope is not None:
        kind, (low, high) = "lift", settings.rope
        percent = readable[0].metric == "conversion_rate"
        unit = " pp" if percent else ""
    else:
        assert settings.relative_rope is not None
        kind, (low, high) = "relative lift", settings.relative_rope
        percent, unit = True, "%"

    def bound(value: float) -> str:
        return f"{value * 100 if percent else value:+g}{unit}" if value else f"0{unit}"

    def names(comps: list[ComparisonResult]) -> str:
        if len(result.comparisons) == 1:
            return looks.get(comps[0].treatment, "")
        listed = (f"`{c.treatment}`{looks.get(c.treatment, '')}" for c in comps)
        return f" for {', '.join(listed)}"

    side = _rope_side(result)
    limit = bound((low, high)[side.index])
    meaningful = (
        f"{kind.replace('lift', 'drop')} beyond {limit}"
        if _lower_is_better(result)
        else f"{kind} above {limit}"
    )
    possible = [c for c in readable if c.rope_status in ("inconclusive", side.cleared)]
    if possible:
        verdict = "could not tell"
        reason = f"a {meaningful} is not ruled out{names(possible)}"
    elif all(c.rope_status == "equivalent" for c in readable):
        verdict = "no meaningful effect"
        reason = (
            f"the interval rules out a {kind} outside {bound(low)} to {bound(high)}"
            f"{names(readable)}"
        )
    else:
        verdict = f"no meaningful {side.move}"
        reason = f"the interval rules out a {meaningful}{names(readable)}"
    undefined = [f"`{c.treatment}`" for c in comparisons if c.rope_status == "undefined"]
    if undefined:
        verdict = "could not tell"
        reason += (
            f", {'and' if possible else 'but'} {', '.join(undefined)} "
            f"{'has' if len(undefined) == 1 else 'have'} no interval to compare with the ROPE"
        )
    return _RopeReading(not possible and not undefined, verdict, reason)


def _select_focal_comparison(result: AnalysisResult) -> tuple[ComparisonResult | None, bool]:
    if not result.comparisons:
        return None, False
    if result.recommendation is not None and result.recommendation.action.startswith("ship_"):
        winner_name = result.recommendation.action.removeprefix("ship_")
        for comp in result.comparisons:
            if comp.treatment == winner_name:
                return comp, True
    if len(result.comparisons) == 1:
        return result.comparisons[0], False

    blocked = {g.variant for g in result.guardrails if g.variant is not None and _blocks(g)}
    pool = [c for c in result.comparisons if c.treatment not in blocked] or result.comparisons

    if result.method == "bayesian":
        focal = max(
            pool,
            key=lambda c: (
                c.probability_best if c.probability_best is not None else -1.0,
                c.probability_beats_control if c.probability_beats_control is not None else -1.0,
                _gain(result, c),
            ),
        )
        return focal, False

    sig_pos = [c for c in pool if _decided_direction(result, c) > 0]
    if sig_pos:
        return max(sig_pos, key=lambda c: _gain(result, c)), False

    focal = max(
        pool,
        key=lambda c: (_gain(result, c), -(c.p_value if c.p_value is not None else 1.0)),
    )
    return focal, False


_UNIT_FLAG_CAUSES = {
    "duplicate_units": "units repeat within an arm",
    "cross_arm_units": "units appear in more than one arm",
}


def _unit_flag_cause(flags: list[str]) -> str | None:
    """The unit-check flags among ``flags``, in words, or None when neither fired."""
    fired = [flag for flag in _UNIT_FLAG_CAUSES if flag in flags]
    if not fired:
        return None
    return " and ".join(f"{_UNIT_FLAG_CAUSES[flag]} (`{flag}`)" for flag in fired)


_ASSIGNMENT_FLAG_CAUSES = {
    "stratum_srm_detected": "a stratum fails its sample ratio check",
    "covariate_imbalance": "the pre-experiment covariate differs between arms",
    "covariate_leakage_suspected": "a CUPED covariate copies or nearly determines the outcome",
    "blank_outcome_imbalance": "the blank outcome rate differs across arms",
    "state_mismatch": "a look was forced past a --state mismatch",
}


def _data_quality_cause(flags: list[str]) -> str | None:
    """The non-SRM gating flags among ``flags``, in words, or None when none fired."""
    parts = [
        f"{_ASSIGNMENT_FLAG_CAUSES[flag]} (`{flag}`)"
        for flag in _ASSIGNMENT_FLAG_CAUSES
        if flag in flags
    ]
    unit_cause = _unit_flag_cause(flags)
    if unit_cause is not None:
        parts.insert(0, unit_cause)
    return " and ".join(parts) if parts else None


def _data_quality_next_step(flags: list[str], method: str) -> str | None:
    """Audit advice for non-SRM gating flags when no decision policy is enabled."""
    actions: list[str] = []
    if _unit_flag_cause(flags) is not None:
        actions.append("deduplicate exposures and drop or audit units seen in both arms")
    if "stratum_srm_detected" in flags:
        actions.append("audit randomization within each stratum")
    if "covariate_imbalance" in flags:
        actions.append("audit randomization and confirm the covariate predates assignment")
    if "covariate_leakage_suspected" in flags:
        actions.append("confirm every CUPED covariate was measured before assignment (or drop it)")
    if "blank_outcome_imbalance" in flags:
        actions.append("audit outcome logging and differential missingness across arms")
    if "state_mismatch" in flags and method == "bayesian":
        actions.append(
            "confirm a restatement (deduplication, bot filtering) explains the forced look"
        )
    elif "state_mismatch" in flags:
        actions.append(
            "audit the forced look in the state file and start a new state file with consistent "
            "cumulative data and settings"
        )
    if not actions:
        return None
    joined = "; ".join(actions)
    return f"{joined[0].upper()}{joined[1:]} before acting on these numbers."


def _exec_status_bullet(result: AnalysisResult, focal: ComparisonResult | None) -> str:
    if result.aa_check is not None:
        status = "Passed" if result.aa_check["passed"] else "Failed"
        return f"- **A/A Validation**: {status} — {result.aa_check['reason']}"

    rec = result.recommendation
    if rec is not None:
        action = rec.action
        if action == "investigate_data_quality":
            cause = _data_quality_cause(rec.risk_flags)
            if cause is not None and "srm_detected" not in rec.risk_flags:
                return f"- **Decision**: Do not ship — investigate data quality first: {cause}."
            return (
                "- **Decision**: Do not ship — investigate data quality first "
                "(sample ratio mismatch detected)."
            )
        if action.startswith("ship_"):
            winner = action.removeprefix("ship_")
            if result.risk_flags:
                return (
                    f"- **Decision**: Ship `{winner}` with caution "
                    "(see risk flags in Data quality)."
                )
            return f"- **Decision**: Ship `{winner}`."
        if action == "stop_and_rollback":
            blocked = {g.variant for g in result.guardrails if g.variant is not None and _blocks(g)}
            losers = [
                c.treatment
                for c in result.comparisons
                if c.treatment not in blocked and _decided_direction(result, c) < 0
            ]
            subject = (
                "All treatments"
                if len(losers) == len(result.comparisons) > 1
                else ", ".join(f"`{name}`" for name in losers)
            )
            excluded = [f"`{c.treatment}`" for c in result.comparisons if c.treatment in blocked]
            excluded_note = f"; {', '.join(excluded)} failed a guardrail" if excluded else ""
            return (
                f"- **Decision**: Stop and roll back — {subject} performed significantly "
                f"worse than `{result.control_variant}`{excluded_note}."
            )
        if GUARDRAIL_HOLD_NOTE in rec.rationale:
            held = "Keep running" if action == "continue_collecting_data" else "Do not ship yet"
            return (
                f"- **Decision**: {held} — the leading treatment's non-inferiority "
                "guardrail is inconclusive."
            )
        if action == "continue_collecting_data" and "before_planned_sample" in rec.risk_flags:
            return "- **Decision**: Keep running — the planned sample size is not reached yet."
        blocked = {g.variant for g in result.guardrails if g.variant is not None and _blocks(g)}
        reading = _rope_reading(
            result,
            [
                c
                for c in result.comparisons
                if c.treatment not in blocked and _decided_direction(result, c) >= 0
            ],
        )
        if action == "continue_collecting_data" and result.analysis_settings.non_inferiority:
            return "- **Decision**: Keep running — non-inferiority is not shown yet."
        if action == "continue_collecting_data":
            if reading is not None and not reading.ruled_out:
                return f"- **Decision**: Keep running — {reading.reason} yet."
            return "- **Decision**: Keep running — not enough evidence yet to call a winner."
        if action == "do_not_ship":
            global_guardrail_failed = any(
                g.variant is None and not g.passed for g in result.guardrails
            )
            eligible = [c for c in result.comparisons if c.treatment not in blocked]
            if (
                global_guardrail_failed
                or (result.comparisons and not eligible)
                or (
                    not result.guardrails_passed
                    and not any(g.variant is not None for g in result.guardrails)
                )
            ):
                return "- **Decision**: Do not ship — guardrail check failed."
            if (
                eligible
                and all(_gain(result, c) < 0 for c in eligible)
                and (
                    (result.method == "fixed" and all(c.significant for c in eligible))
                    or (
                        result.method == "bayesian"
                        and "unlikely to beat control" in rec.rationale.lower()
                    )
                )
            ):
                subject = f"`{eligible[0].treatment}`" if len(eligible) == 1 else "Treatments"
                return (
                    f"- **Decision**: Do not ship — {subject} underperformed "
                    f"`{result.control_variant}`."
                )
            guarded = result.analysis_settings.decision_policy["must_not_break_strata"]
            broke = [
                r
                for r in (result.stratified.regressions if result.stratified else [])
                if r.stratum in guarded
            ]
            if broke:
                names = ", ".join(f"`{r.stratum}` for `{r.treatment}`" for r in broke)
                others = len({r.treatment for r in broke}) < len(result.comparisons)
                others_note = ", and no other treatment qualified to ship" if others else ""
                return (
                    f"- **Decision**: Do not ship — a protected stratum regressed ({names})"
                    f"{others_note}."
                )
            held = [
                c
                for c in eligible
                if c.significant and _gain(result, c) > 0 and c.rope_status is not None
            ]
            if result.method == "fixed" and held:
                names = ", ".join(f"`{c.treatment}`" for c in held)
                verb = "is" if len(held) == 1 else "are"
                reason = (
                    "the relative ROPE is undefined (the control value is 0 or its relative "
                    "interval is unbounded)"
                    if all(c.rope_status == "undefined" for c in held)
                    else f"its lift did not clear the {_rope_side(result).bound} bound of the ROPE"
                    if len(held) == 1
                    else f"their lifts did not clear the {_rope_side(result).bound} bound of the ROPE"
                )
                return (
                    f"- **Decision**: Do not ship — {names} {verb} significantly better than "
                    f"`{result.control_variant}`, but {reason}."
                )
            # Bayesian losers and stratum regressions also give do_not_ship, for other reasons.
            rope_decided = rec.evidence.kind != "rule" and any(
                c.rope_status in _rope_side(result).ruled_out for c in eligible
            )
            if reading is not None and (result.method == "fixed" or rope_decided):
                return f"- **Decision**: Do not ship ({reading.verdict}) — {reading.reason}."
            if result.method == "fixed":
                return (
                    "- **Decision**: Do not ship (inconclusive) — no treatment reached "
                    "statistical significance."
                )
            return f"- **Decision**: Do not ship — keep `{result.control_variant}`."
        return f"- **Decision**: {action.replace('_', ' ').capitalize()}."

    if result.failed_srm is not None:
        return (
            "- **Status**: Data quality warning — sample ratio mismatch detected; "
            "treat results with caution (no decision policy enabled)."
        )
    cause = _data_quality_cause(result.risk_flags)
    if cause is not None:
        return (
            f"- **Status**: Data quality warning — {cause}; treat results with caution "
            "(no decision policy enabled)."
        )
    if not result.guardrails_passed:
        if all(g.passed or g.outcome == "inconclusive" for g in result.guardrails):
            return (
                "- **Status**: Caution — one or more non-inferiority guardrails are "
                "inconclusive (no decision policy enabled)."
            )
        return "- **Status**: Caution — one or more guardrails failed (no decision policy enabled)."
    if focal is None:
        return "- **Status**: Analysis complete (no decision policy enabled)."

    if result.method in ("sequential", "fixed", "group-sequential"):
        sig_pos = [c for c in result.comparisons if _decided_direction(result, c) > 0]
        sig_neg = [c for c in result.comparisons if _decided_direction(result, c) < 0]
        harm = "harmful rise" if _lower_is_better(result) else "negative lift"
        if sig_pos:
            names = ", ".join(f"`{c.treatment}`" for c in sig_pos)
            return (
                f"- **Status**: Statistically significant {_improvement(result)} for {names} "
                "(no decision policy enabled)."
            )
        if sig_neg and len(sig_neg) == len(result.comparisons):
            target = f"`{sig_neg[0].treatment}`" if len(sig_neg) == 1 else "all treatments"
            return (
                f"- **Status**: Statistically significant {harm} for {target} "
                "(no decision policy enabled)."
            )
        reading = _rope_reading(result, [c for c in result.comparisons if c not in sig_neg])
        if sig_neg:
            names = ", ".join(f"`{c.treatment}`" for c in sig_neg)
            others = "other arms inconclusive" if reading is None else reading.reason
            return (
                f"- **Status**: Mixed results — statistically significant {harm} for "
                f"{names}; {others} (no decision policy enabled)."
            )
        gs = result.analysis_settings.group_sequential
        interim = result.method == "sequential" or (
            gs is not None
            and not gs["final_look"]
            and any(_alpha_spent_early_look(gs, c.treatment) is None for c in result.comparisons)
        )
        if reading is not None:
            so_far = " so far" if interim and not reading.ruled_out else ""
            return (
                f"- **Status**: {reading.verdict.capitalize()}{so_far} — {reading.reason} "
                "(no decision policy enabled)."
            )
        if interim:
            return (
                "- **Status**: Inconclusive so far — significance boundary not yet reached "
                "(no decision policy enabled)."
            )
        return (
            "- **Status**: Inconclusive — no treatment reached statistical significance "
            "(no decision policy enabled)."
        )

    prob = focal.probability_beats_control
    if prob is None:
        return "- **Status**: Analysis complete (no decision policy enabled)."
    if prob >= 0.95:
        return (
            f"- **Status**: `{focal.treatment}` leads `{result.control_variant}` "
            f"({prob:.1%} chance of beating control; no decision policy enabled)."
        )
    all_tied = all(
        c.probability_beats_control == 0 and c.expected_loss == 0 for c in result.comparisons
    )
    if all_tied:
        subject = (
            f"`{focal.treatment}` ties" if len(result.comparisons) == 1 else "All treatments tie"
        )
        return (
            f"- **Status**: {subject} `{result.control_variant}` (identical posteriors: "
            "0.0% chance of beating control and no expected loss; no decision policy enabled)."
        )
    all_trailing = all(
        c.probability_beats_control is not None
        and c.probability_beats_control <= 0.05
        and c.expected_loss is not None
        and c.expected_loss > 0
        for c in result.comparisons
    )
    if all_trailing:
        if len(result.comparisons) == 1:
            return (
                f"- **Status**: `{focal.treatment}` trails `{result.control_variant}` "
                f"({prob:.1%} chance of beating control; no decision policy enabled)."
            )
        return (
            f"- **Status**: All treatments trail `{result.control_variant}` "
            f"(highest chance of beating control is {prob:.1%}; no decision policy enabled)."
        )
    reading = _rope_reading(result, result.comparisons)
    if reading is not None:
        return (
            f"- **Status**: {reading.verdict.capitalize()} — {reading.reason} "
            "(no decision policy enabled)."
        )
    return (
        f"- **Status**: Inconclusive — `{focal.treatment}` has {prob:.1%} chance of beating "
        f"`{result.control_variant}` (no decision policy enabled)."
    )


def _interval_level(result: AnalysisResult) -> str:
    """Level of the primary metric's intervals, such as '95%', for text about several of them.

    ``1 - alpha`` for Bayesian, which applies no correction, else ``1 - alpha_per_comparison``.
    A line about one interval prints that row's own ``ci_level``.
    """
    if result.method == "bayesian":
        return _fmt_level(1.0 - result.analysis_settings.alpha)
    return _fmt_level(1.0 - result.analysis_settings.multiple_comparisons["alpha_per_comparison"])


def _arm_means_cuped_adjusted(result: AnalysisResult) -> bool:
    cuped = result.analysis_settings.input_interpretation.get("cuped")
    return isinstance(cuped, dict) and bool(cuped.get("enabled"))


def _custom_prior_name(result: AnalysisResult) -> str | None:
    """The user's primary-metric prior, such as ``Beta(20500, 479500)``; None for a default prior.

    Under a custom prior the lift is still the observed difference while the interval is the
    posterior's, so the report labels the two apart (#559).
    """
    if result.method != "bayesian":
        return None
    priors = result.analysis_settings.priors
    family = priors.get("family")
    if family == "beta_binomial":
        a, b = priors["alpha_prior"], priors["beta_prior"]
        return None if (a, b) == (1.0, 1.0) else f"Beta({a:.6g}, {b:.6g})"
    if family in {"normal_inverse_gamma", "cuped_normal_inverse_gamma"}:
        if priors.get("beta0_scale") == "reference":
            return None
        return f"Normal-Inverse-Gamma({_nig_params(priors)})"
    return None


def _crossed_at_this_look(result: AnalysisResult, comp: ComparisonResult) -> bool:
    """Whether ``comp`` first crossed its boundary at this ``--state`` look, an early stop.

    Not at a group-sequential comparison's last look, where a crossing does not cut the test
    short, nor when an earlier look's evidence carries the verdict.
    """
    if not comp.significant:
        return False
    settings = result.analysis_settings
    if (gs := settings.group_sequential) is not None:
        return (
            gs["first_crossing_look"][comp.treatment] == gs["look_number"]
            and not gs["final_look"]
            and gs["information_fractions"][comp.treatment] < 1.0
        )
    seq = settings.sequential_state
    if seq is None or _decided_at_earlier_look(result, comp) is not None:
        return False
    earlier = [
        look["comparisons"][comp.treatment]
        for look in seq["previous_looks"]
        if look["look_number"] not in seq["srm_failed_looks"]
    ]
    return not any(
        c["significant"] and (c["absolute_lift"] > 0) == (comp.absolute_lift > 0) for c in earlier
    )


def _early_stop_note(result: AnalysisResult) -> str:
    """A sentence on the lifts estimated at the look that crossed the boundary (#631)."""
    if result.failed_srm is not None or _data_quality_cause(result.risk_flags) is not None:
        return ""
    names = [f"`{c.treatment}`" for c in result.comparisons if _crossed_at_this_look(result, c)]
    if not names:
        return ""
    return (
        f" {_and_list(names)} crossed the boundary at this look, and lifts estimated at a "
        "crossing overstate the size of the effect on average, so quote the interval."
    )


def _exec_lift_bullet(
    result: AnalysisResult, focal: ComparisonResult | None, is_winner: bool
) -> str:
    if focal is None:
        return "- **Lift**: No variant comparisons available."

    metric = focal.metric
    metric_name = _metric_plain_name(metric, focal.quantile)
    cuped = _arm_means_cuped_adjusted(result)
    if cuped:
        metric_name += " (CUPED-adjusted)"
    if _lower_is_better(result):
        metric_name += " (lower is better)"
    trt_disp = _fmt_exec_rate(focal.treatment_rate, metric)
    ctrl_disp = _fmt_exec_rate(focal.control_rate, metric)
    abs_disp = _fmt_exec_delta(focal.absolute_lift, metric)
    custom_prior = _custom_prior_name(result)
    if custom_prior is not None:
        abs_disp = f"observed {abs_disp}"

    if focal.relative_lift is None:
        lift_part = f"{abs_disp}; relative lift undefined because control is 0"
    else:
        rel_base = " to the unadjusted control mean" if cuped else ""
        lift_part = f"{abs_disp}, {_fmt_exec_rel(focal.relative_lift)} relative{rel_base}"

    if focal.ci_low is not None and focal.ci_high is not None:
        lo = _fmt_exec_delta(focal.ci_low, metric)
        hi = _fmt_exec_delta(focal.ci_high, metric)
        span = f"{lo} to {hi}"
        # Under sequential, the relative range is this look's: running intervals are absolute.
        if focal.relative_ci_low is not None and focal.relative_ci_high is not None:
            rel_lo = _fmt_exec_rel(focal.relative_ci_low)
            rel_hi = _fmt_exec_rel(focal.relative_ci_high)
            span += f", {rel_lo} to {rel_hi} relative"
        assert focal.ci_level is not None
        level = _fmt_level(focal.ci_level)
        if custom_prior is not None:
            ci_part = f"{level} credible interval under the custom prior {custom_prior}: {span}"
        elif result.method == "bayesian":
            ci_part = f"{level} range: {span}"
        elif result.method == "fixed":
            ci_part = f"{level} confidence interval: {span}"
        elif result.method == "group-sequential":
            ci_part = f"{level} repeated confidence interval: {lo} to {hi}"
        else:
            ci_part = f"{level} always-valid interval: {span}"
            seq = result.analysis_settings.sequential_state
            # Under current_look (bh, ebh with several treatments) the verdict is this look's,
            # so the summary quotes this look's interval only, as it does when the interval
            # across looks is inconsistent.
            running = (
                _running_interval(result, focal)
                if seq is not None
                and seq["stopping_rule"] == "running_max"
                and not inconsistent_running_intervals([focal], seq["running_intervals"])
                else None
            )
            if running is not None:
                run_lo = _fmt_exec_delta(running[0], metric)
                run_hi = _fmt_exec_delta(running[1], metric)
                ci_part = (
                    f"{level} always-valid interval across looks: "
                    f"{run_lo} to {run_hi}; this look's: {span}"
                )
    else:
        ci_part = "uncertainty interval unavailable"

    if len(result.comparisons) > 1:
        prefix = f"Winner `{focal.treatment}`" if is_winner else f"Leading arm `{focal.treatment}`"
    else:
        prefix = f"`{focal.treatment}`"

    summary = (
        f"{prefix} {metric_name}: {trt_disp} vs {ctrl_disp} for `{focal.control}` "
        f"({lift_part}; {ci_part})."
    )

    parts = focal.ratio_components
    if parts is not None:
        sides = [
            f"{name} {_fmt_exec_rate(side.treatment_mean, metric)} vs "
            f"{_fmt_exec_rate(side.control_mean, metric)}"
            + (f" ({_fmt_exec_rel(side.relative_lift)})" if side.relative_lift is not None else "")
            for name, side in (("numerator", parts.numerator), ("denominator", parts.denominator))
        ]
        summary += f" Per unit: {sides[0]}, {sides[1]}."

    others = [c for c in result.comparisons if c.treatment != focal.treatment]
    if others:
        other_parts: list[str] = []
        for comp in others:
            other_abs = _fmt_exec_delta(comp.absolute_lift, comp.metric)
            if comp.relative_lift is None:
                other_parts.append(f"`{comp.treatment}` ({other_abs}, relative lift undefined)")
            else:
                other_parts.append(
                    f"`{comp.treatment}` ({other_abs}, {_fmt_exec_rel(comp.relative_lift)} relative)"
                )
        summary += f" Other arms vs `{focal.control}`: {', '.join(other_parts)}."

    return f"- **Lift**: {summary}{_early_stop_note(result)}"


def _non_inferiority_text(ni: NonInferiorityResult, *, lower_is_better: bool = False) -> str:
    """One comparison's non-inferiority verdict, with the bound it was decided on."""
    if ni.non_inferior is None or ni.deciding_bound is None:
        return f"undetermined ({ni.null_reason})"
    bound = f"{ni.deciding_bound:.2%}"
    edge, margin, passes, fails = (
        ("upper", f"{ni.margin:+.2%}", "<", ">=")
        if lower_is_better
        else ("lower", f"{-ni.margin:.2%}", ">", "<=")
    )
    if ni.non_inferior:
        at_look = "" if ni.non_inferior_look is None else f" at look {ni.non_inferior_look}"
        return f"non-inferior ({edge} bound {bound}{at_look} {passes} {margin})"
    return f"not shown ({edge} bound {bound} {fails} {margin})"


def _exec_evidence_bullet(result: AnalysisResult, focal: ComparisonResult | None) -> str:
    if focal is None:
        return "- **Evidence**: No statistical comparisons available."
    if focal.non_inferiority is not None:
        verdict = _non_inferiority_text(
            focal.non_inferiority, lower_is_better=_lower_is_better(result)
        )
        return (
            f"- **Evidence**: Non-inferiority of `{focal.treatment}` at a relative margin of "
            f"{focal.non_inferiority.margin:.2%}: {verdict}."
        )

    if result.method == "bayesian":
        prob = focal.probability_beats_control
        if prob is None:
            return "- **Evidence**: Posterior probability summary unavailable."
        loss_str = _fmt_exec_loss(focal.expected_loss, focal.metric)
        if len(result.comparisons) > 1 and focal.probability_best is not None:
            return (
                f"- **Evidence**: `{focal.treatment}` has {prob:.1%} chance of beating "
                f"`{focal.control}` and {focal.probability_best:.1%} chance of being the best "
                f"arm overall (expected loss from choosing `{focal.treatment}` over "
                f"`{focal.control}`: {loss_str})."
            )
        return (
            f"- **Evidence**: `{focal.treatment}` has {prob:.1%} chance of beating "
            f"`{focal.control}` (expected loss from choosing `{focal.treatment}` over "
            f"`{focal.control}`: {loss_str})."
        )

    other_losers = [
        c.treatment
        for c in result.comparisons
        if c.treatment != focal.treatment and _decided_direction(result, c) < 0
    ]
    loser_note = ""
    if other_losers:
        names = ", ".join(f"`{name}`" for name in other_losers)
        loser_note = f" Note: {names} performed significantly worse than `{focal.control}`."

    drop = "harmful rise" if _lower_is_better(result) else "drop"

    if focal.significant is None:
        reason = focal.null_reason or "its test statistics are unavailable"
        return f"- **Evidence**: No statistical test for `{focal.treatment}`: {reason}.{loser_note}"

    mc = result.analysis_settings.multiple_comparisons
    n_comp = mc.get("n_comparisons", len(result.comparisons))
    correction = mc.get("correction", "none")
    adjusted = n_comp > 1 and correction != "none"

    if result.method == "sequential":
        p_label = "adjusted always-valid p" if adjusted else "always-valid p"
        p_expr = _fmt_exec_p_expr(p_label, focal.p_value)
        earlier = _decided_at_earlier_look(result, focal)
        crossed = "crossed the significance boundary"
        if earlier is not None and focal.e_threshold is not None:
            decided_e, look = earlier
            crossed += f" at look {look}"
            stats_detail = (
                f"running max e-value {_fmt_exec_e(decided_e)} vs threshold "
                f"{_fmt_exec_e(focal.e_threshold)}; this look's e-value "
                f"{_fmt_exec_e(focal.e_value)}; {p_expr}"
            )
        elif focal.e_value is not None and focal.e_threshold is not None:
            stats_detail = (
                f"e-value {_fmt_exec_e(focal.e_value)} vs threshold "
                f"{_fmt_exec_e(focal.e_threshold)}; {p_expr}"
            )
        else:
            stats_detail = p_expr
        if focal.significant:
            if _gain(result, focal) > 0:
                return (
                    f"- **Evidence**: Sequential test {crossed} for "
                    f"`{focal.treatment}` ({stats_detail}), indicating a statistically "
                    f"significant {_improvement(result)}.{loser_note}"
                )
            return (
                f"- **Evidence**: Sequential test {crossed} against "
                f"`{focal.treatment}` ({stats_detail}), indicating a statistically significant "
                f"{drop} vs `{focal.control}`.{loser_note}"
            )
        return (
            f"- **Evidence**: Sequential test has not reached the significance boundary yet "
            f"({stats_detail}); peeking remains statistically valid as more data arrives."
            f"{loser_note}"
        )

    gs = result.analysis_settings.group_sequential
    if gs is not None:
        p_label = "adjusted repeated p" if adjusted else "repeated p"
        p_expr = _fmt_exec_p_expr(p_label, focal.p_value)
        first = gs["first_crossing_look"][focal.treatment]
        critical = gs["critical_values"][focal.treatment]
        spent_look = _alpha_spent_early_look(gs, focal.treatment)
        z_expr = f"|z| = {abs(focal.test_statistic or 0.0):.2f}"
        if critical is not None:
            boundary = f"{z_expr} vs boundary {critical:.2f} at look {gs['look_number']}"
        elif spent_look is not None:
            boundary = f"{z_expr} at look {gs['look_number']}, with no alpha left"
        else:
            boundary = f"no alpha to spend at look {gs['look_number']}"
        crossing = _first_crossing(result, focal)
        if crossing is not None and crossing.look < gs["look_number"]:
            upper = crossing.z > 0
            side = "upper" if upper else "lower"
            direction = _improvement(result) if _decided_direction(result, focal) > 0 else drop
            bound = crossing.critical_value if upper else -crossing.critical_value
            return (
                f"- **Evidence**: Group-sequential test crossed the {side} boundary at look "
                f"{crossing.look} for `{focal.treatment}` (z = {crossing.z:+.2f} vs boundary "
                f"{bound:.2f}), indicating a statistically significant {direction}; the test can "
                f"stop. Later looks do not undo that verdict ({boundary}; {p_expr}).{loser_note}"
            )
        if focal.significant:
            direction = _improvement(result) if _gain(result, focal) > 0 else drop
            return (
                f"- **Evidence**: Group-sequential test crossed the boundary at look {first} for "
                f"`{focal.treatment}` ({boundary}; {p_expr}), indicating a statistically "
                f"significant {direction}; the test can stop.{loser_note}"
            )
        if spent_look is not None:
            reading = _rope_reading(result, [focal])
            outcome = (
                f", but {reading.reason}"
                if reading is not None and reading.ruled_out
                else " and its result is inconclusive"
            )
            return (
                f"- **Evidence**: No boundary crossed ({boundary}; {p_expr}). All alpha was spent "
                f"at look {spent_look}, before the planned maximum, so no later look can reject "
                f"for `{focal.treatment}`{outcome}.{loser_note}"
            )
        if gs["final_look"]:
            return (
                f"- **Evidence**: No boundary crossed by the final look ({boundary}; {p_expr}); "
                f"the difference is consistent with random chance.{loser_note}"
            )
        reading = _rope_reading(result, [c for c in result.comparisons if not c.significant])
        outlook = (
            f", but {reading.reason}"
            if reading is not None and reading.ruled_out
            else "; continue to the next planned look"
        )
        return (
            f"- **Evidence**: Group-sequential test has not crossed its boundary yet "
            f"({boundary}; {p_expr}){outlook}.{loser_note}"
        )

    p_label = "adjusted p" if adjusted else "p"
    p_expr = _fmt_exec_p_expr(p_label, focal.p_value)
    alpha_str = f"{result.analysis_settings.alpha:g}"
    if focal.significant:
        if _lower_is_better(result):
            direction = _improvement(result) if _gain(result, focal) > 0 else drop
        else:
            direction = "positive difference" if focal.absolute_lift > 0 else "negative difference"
        return (
            f"- **Evidence**: Statistically significant {direction} for "
            f"`{focal.treatment}` ({p_expr} vs alpha = {alpha_str}); valid for a "
            f"single planned look only.{loser_note}"
        )
    look = "early" if "before_planned_sample" in result.risk_flags else "planned"
    return (
        f"- **Evidence**: Not statistically significant ({p_expr} vs alpha = "
        f"{alpha_str}); difference is consistent with random chance at this {look} look."
        f"{loser_note}"
    )


def _exec_next_step_bullet(result: AnalysisResult) -> str:
    if result.aa_check is not None:
        resampling = result.aa_check.get("resampling")
        if resampling is not None and not resampling["passed"]:
            return (
                "- **Next step**: The analysis flags more A/A differences than alpha on this "
                "data; do not trust its p-values here until a more robust setup (more data, "
                "winsorization, a different metric) passes A/A resampling."
            )
        if result.aa_check["passed"]:
            breached = [g.name for g in result.guardrails if g.comparison is None and not g.passed]
            if breached:
                return (
                    "- **Next step**: Pre-period A/A checks passed, but threshold guardrail(s) "
                    f"{', '.join(breached)} moved past their limit and have no test; check their "
                    "instrumentation before an A/B rollout."
                )
            return (
                "- **Next step**: Pre-period A/A checks passed; randomization and metric "
                "instrumentation look healthy for an A/B rollout."
            )
        return (
            "- **Next step**: Audit randomization, traffic splitting, metric instrumentation, "
            "and pre-experiment covariate balance before launching an A/B test."
        )

    rec = result.recommendation
    if rec is not None:
        if (
            rec.action == "continue_collecting_data"
            and "abwise duration" not in rec.next_best_action
            and "before_planned_sample" not in rec.risk_flags
        ):
            return (
                f"- **Next step**: {rec.next_best_action} "
                "Use `abwise duration` to estimate remaining sample size."
            )
        return f"- **Next step**: {rec.next_best_action}"

    if result.failed_srm is not None:
        return (
            "- **Next step**: Audit traffic splitting, randomization, and event tracking "
            "before acting on these numbers."
        )
    dq_next = _data_quality_next_step(result.risk_flags, result.method)
    if dq_next is not None:
        return f"- **Next step**: {dq_next}"
    if not result.guardrails_passed:
        return (
            "- **Next step**: Investigate the failing guardrail metric(s) before making a "
            "rollout decision."
        )
    if "before_planned_sample" in result.risk_flags:
        return (
            "- **Next step**: Keep the test running and decide once, at "
            f"{result.analysis_settings.planned_n_total:,} visitors."
        )
    if result.method == "sequential":
        if any(c.significant for c in result.comparisons):
            return (
                "- **Next step**: Review the detailed metrics below "
                "(or re-run with `--recommend` to apply a decision policy)."
            )
        reading = _rope_reading(result, result.comparisons)
        if reading is not None and reading.ruled_out:
            return f"- **Next step**: The test can stop. Report that {reading.reason}."
        return (
            "- **Next step**: Keep collecting data and re-run as needed (use `abwise duration` "
            "to estimate sample size; add `--recommend` to enable policy recommendations)."
        )
    gs = result.analysis_settings.group_sequential
    if gs is not None:
        crossed = [c.treatment for c in result.comparisons if c.significant]
        uncrossed = [c for c in result.comparisons if not c.significant]
        spent = [
            c.treatment for c in uncrossed if _alpha_spent_early_look(gs, c.treatment) is not None
        ]
        if spent and (len(spent) == len(uncrossed) or gs["final_look"]):
            reading = _rope_reading(result, uncrossed)
            advice = (
                ", so report that as inconclusive, not as no effect."
                if reading is None
                else f". Report that {reading.reason}."
            )
            return (
                "- **Next step**: The test is over. "
                f"{', '.join(f'`{name}`' for name in spent)} spent all alpha before the planned "
                f"maximum without crossing a boundary{advice}"
            )
        if not uncrossed:
            return (
                "- **Next step**: The test has reached a verdict; review the detailed metrics "
                "below."
            )
        reading = _rope_reading(result, uncrossed)
        if reading is not None and reading.ruled_out:
            state = "is over" if gs["final_look"] else "can stop"
            return f"- **Next step**: The test {state}. Report that {reading.reason}."
        if gs["final_look"]:
            names = ", ".join(f"`{c.treatment}`" for c in uncrossed)
            detail = f": {reading.reason}" if reading is not None else ""
            return (
                f"- **Next step**: The test is over. {names} did not cross a boundary, so report "
                f"that as inconclusive, not as no effect{detail}."
            )
        if crossed:
            return (
                f"- **Next step**: {', '.join(f'`{name}`' for name in crossed)} crossed its "
                "boundary, so the test may stop; or keep it running for the other treatments "
                "and re-run with the same `--state` at the next planned look."
            )
        return (
            "- **Next step**: Keep the test running and re-run with the same `--state` at the "
            f"next planned look ({gs['n_total']:,} of {gs['max_n_total']:,} planned visitors so "
            "far)."
        )
    if result.method == "fixed":
        return (
            "- **Next step**: Review the detailed metrics below for this planned look "
            "(do not peek repeatedly with fixed-horizon testing; add `--recommend` to enable "
            "policy recommendations)."
        )
    return (
        "- **Next step**: Review the lift, probability of beating control, and expected loss "
        "below against your team's thresholds (or re-run with `--recommend` to apply a "
        "decision policy)."
    )


def _unit_checks_line(checks: dict[str, Any]) -> str:
    def count(key: str, noun: str) -> str:
        n = checks.get(key, 0)
        text = f"{n:,}" if isinstance(n, int) else str(n)
        return f"{text} {noun}" if n == 1 else f"{text} {noun}s"

    return (
        f"- Unit checks (`{checks.get('unit_column')}`): {count('units', 'unit')}, "
        f"{count('duplicate_rows', 'duplicate row')}, "
        f"{count('cross_arm_units', 'cross-arm unit')}, "
        f"{count('blank_units', 'blank unit id')}"
    )


def _exec_data_quality_bullet(result: AnalysisResult) -> str:
    parts: list[str] = []
    srm_p = _fmt_exec_p_expr("p", result.srm.p_value)
    if result.srm.passed:
        parts.append(f"SRM passed ({srm_p})")
    else:
        parts.append(f"SRM failed ({srm_p}; traffic split does not match expected)")
    since = result.srm_since_stop
    if since is not None and not since.passed:
        since_p = _fmt_exec_p_expr("p", since.p_value)
        parts.append(f"SRM failed on the users gained since an arm was stopped ({since_p})")

    if result.srm.observed:
        total = sum(result.srm.observed)
        arms = " / ".join(f"{n:,}" for n in result.srm.observed)
        parts.append(f"{total:,} total visitors ({arms} across arms)")

    total_guardrails = len(result.guardrails)
    if total_guardrails == 0:
        parts.append("no guardrails configured")
    elif result.guardrails_passed:
        noun = "guardrail" if total_guardrails == 1 else "guardrails"
        parts.append(f"{total_guardrails} {noun} passed")
    else:
        failed = [
            f"`{g.name}` (`{g.variant}`)" if g.variant is not None else f"`{g.name}`"
            for g in result.guardrails
            if not g.passed and g.outcome != "inconclusive"
        ]
        inconclusive = [
            f"`{g.name}` (`{g.variant}`)"
            for g in result.guardrails
            if not g.passed and g.outcome == "inconclusive"
        ]
        noun = "guardrail" if total_guardrails == 1 else "guardrails"
        if failed:
            parts.append(f"{len(failed)} of {total_guardrails} {noun} failed ({', '.join(failed)})")
        if inconclusive:
            parts.append(
                f"{len(inconclusive)} of {total_guardrails} {noun} inconclusive "
                f"({', '.join(inconclusive)})"
            )
        if not failed and not inconclusive:
            parts.append("guardrail check failed")

    if result.risk_flags:
        flags = ", ".join(f"`{flag}`" for flag in result.risk_flags)
        parts.append(f"risk flags: {flags}")
    else:
        parts.append("no risk flags")

    return f"- **Data quality**: {'; '.join(parts)}."


def _exec_running_interval_bullets(result: AnalysisResult) -> list[str]:
    """One bullet when ``running_interval_inconsistent`` fired, else none."""
    settings = result.analysis_settings
    state = settings.sequential_state or settings.group_sequential
    if state is None:
        return []
    names = inconsistent_running_intervals(result.comparisons, state["running_intervals"])
    if not names:
        return []
    return [
        "- **Interval across looks**: Do not quote it for "
        f"{', '.join(f'`{name}`' for name in names)}: it is empty or does not contain this "
        "look's estimate (`running_interval_inconsistent`). This can happen by chance, or "
        "because the lift changed between looks, as it does when users' values keep growing "
        "after they are first counted. Quote this look's interval instead. The verdict does not "
        "use the interval across looks."
    ]


def _executive_summary_lines(result: AnalysisResult) -> list[str]:
    focal, is_winner = _select_focal_comparison(result)
    return [
        "## Executive Summary",
        _exec_status_bullet(result, focal),
        _exec_lift_bullet(result, focal, is_winner),
        *_exec_running_interval_bullets(result),
        _exec_evidence_bullet(result, focal),
        _exec_next_step_bullet(result),
        _exec_data_quality_bullet(result),
    ]


def _comparison_lines(
    comp: ComparisonResult,
    method: str,
    *,
    cuped: bool = False,
    custom_prior: bool = False,
    lower_is_better: bool = False,
) -> list[str]:
    """One comparison's report lines.

    ``custom_prior`` marks a primary-metric comparison under a user prior: the lift is then the
    observed difference and the interval the posterior's, so both say which they are.
    """
    if comp.metric == "conversion_rate":
        metric_label = "CR"
        control_display = _fmt_pct(comp.control_rate)
        treatment_display = _fmt_pct(comp.treatment_rate)
        abs_lift_display = _fmt_pp(comp.absolute_lift)
        ci_low_display = _fmt_pp(comp.ci_low)
        ci_high_display = _fmt_pp(comp.ci_high)
    else:
        metric_label = {"ratio": "Ratio", "quantile": _quantile_label(comp.quantile)}.get(
            comp.metric, "ARPU"
        )
        control_display = _fmt_float(comp.control_rate, 6)
        treatment_display = _fmt_float(comp.treatment_rate, 6)
        abs_lift_display = _fmt_float(comp.absolute_lift, 6)
        ci_low_display = _fmt_float(comp.ci_low)
        ci_high_display = _fmt_float(comp.ci_high)
    relative_display = _fmt_pct(comp.relative_lift)
    if cuped:
        metric_label += " (CUPED-adjusted)"
        if comp.relative_lift is not None:
            relative_display += " (of the unadjusted control mean)"

    lines = [
        f"- Treatment: `{comp.treatment}` vs Control: `{comp.control}`",
        f"  - Metric: `{comp.metric}`",
        f"  - Control {metric_label}: {control_display}",
        f"  - Treatment {metric_label}: {treatment_display}",
        f"  - {'Observed absolute' if custom_prior else 'Absolute'} lift: {abs_lift_display}",
        f"  - {'Observed relative' if custom_prior else 'Relative'} lift: {relative_display}",
    ]
    if comp.ratio_components is not None:
        for name, side in (
            ("Numerator", comp.ratio_components.numerator),
            ("Denominator", comp.ratio_components.denominator),
        ):
            lines.append(
                f"  - {name} per unit: {_fmt_float(side.control_mean)} control, "
                f"{_fmt_float(side.treatment_mean)} treatment (lift "
                f"{_fmt_float(side.absolute_lift)}, SE {_fmt_float(side.standard_error)}; "
                f"{_fmt_pct(side.relative_lift)} relative)"
            )
        den = comp.ratio_components.denominator
        lines.append(
            f"  - Effective clusters: {_fmt_float(den.control_effective_clusters, 1)} control, "
            f"{_fmt_float(den.treatment_effective_clusters, 1)} treatment"
        )
    level = f"{_fmt_level(comp.ci_level)} " if comp.ci_level is not None else ""
    if method == "bayesian":
        credible = f"{level}credible interval" + (" under the custom prior" if custom_prior else "")
        lines.append(f"  - {credible} (absolute lift): [{ci_low_display}, {ci_high_display}]")
        if comp.relative_ci_low is not None and comp.relative_ci_high is not None:
            lines.append(
                f"  - {credible} (relative lift): "
                f"[{_fmt_pct(comp.relative_ci_low)}, {_fmt_pct(comp.relative_ci_high)}]"
            )
    elif method == "fixed":
        lines.append(
            f"  - {level}confidence interval (absolute lift): [{ci_low_display}, {ci_high_display}]"
        )
        if comp.relative_ci_low is not None and comp.relative_ci_high is not None:
            lines.append(
                f"  - {level}confidence interval (relative lift): "
                f"[{_fmt_pct(comp.relative_ci_low)}, {_fmt_pct(comp.relative_ci_high)}]"
            )
    elif method == "group-sequential":
        lines.append(
            f"  - {level}repeated confidence interval (absolute lift): "
            f"[{ci_low_display}, {ci_high_display}]"
        )
    else:
        lines.append(
            f"  - {level}always-valid confidence interval (absolute lift): "
            f"[{ci_low_display}, {ci_high_display}]"
        )
        if comp.relative_ci_low is not None and comp.relative_ci_high is not None:
            lines.append(
                f"  - {level}always-valid confidence interval (relative lift): "
                f"[{_fmt_pct(comp.relative_ci_low)}, {_fmt_pct(comp.relative_ci_high)}]"
            )
    if comp.rope_status is not None:
        side = rope_side(lower_is_better=lower_is_better)
        text = _ROPE_STATUS_TEXT[comp.rope_status].format(beyond=side.beyond, bound=side.bound)
        lines.append(f"  - ROPE: {text}")
    if comp.non_inferiority is not None:
        verdict = _non_inferiority_text(comp.non_inferiority, lower_is_better=lower_is_better)
        lines.append(f"  - Non-inferiority: {verdict}")

    if method == "bayesian":
        lines.extend(
            [
                f"  - P(treatment {'<' if lower_is_better else '>'} control): "
                f"{_fmt_float(comp.probability_beats_control, 4)}",
                f"  - Expected loss: {_fmt_float(comp.expected_loss, 6)}",
            ]
        )
        if comp.probability_best is not None:
            lines.append(f"  - P(best overall): {_fmt_float(comp.probability_best, 4)}")
        if comp.multi_arm_expected_loss is not None:
            lines.append(
                f"  - Multi-arm expected loss: {_fmt_float(comp.multi_arm_expected_loss, 6)}"
            )
        if (
            comp.probability_in_rope is not None
            and comp.probability_above_rope is not None
            and comp.probability_below_rope is not None
        ):
            lines.append(
                "  - P(< ROPE / in ROPE / > ROPE): "
                f"{_fmt_float(comp.probability_below_rope, 4)} / "
                f"{_fmt_float(comp.probability_in_rope, 4)} / "
                f"{_fmt_float(comp.probability_above_rope, 4)}"
            )
    elif method == "fixed":
        if comp.degrees_of_freedom is not None:
            lines.append(
                f"  - Welch t-statistic: {_fmt_float(comp.test_statistic, 4)} "
                f"(df={_fmt_float(comp.degrees_of_freedom, 2)})"
            )
        elif comp.metric == "conversion_rate" and comp.test_statistic is None:
            lines.append(
                "  - Test: Fisher's exact (sparse counts); the verdict follows this p-value, and "
                "the score intervals above can disagree with it"
            )
        else:
            lines.append(f"  - z-statistic: {_fmt_float(comp.test_statistic, 4)}")
        lines.extend(
            [
                f"  - Raw p-value: {_fmt_float(comp.raw_p_value, 6)}",
                f"  - Adjusted p-value: {_fmt_float(comp.p_value, 6)}",
                f"  - Significant: `{comp.significant}`",
            ]
        )
    elif method == "group-sequential":
        lines.extend(
            [
                f"  - z-statistic: {_fmt_float(comp.test_statistic, 4)}",
                f"  - Raw repeated p-value (smallest across looks): "
                f"{_fmt_float(comp.raw_p_value, 6)}",
                f"  - Adjusted repeated p-value: {_fmt_float(comp.p_value, 6)}",
                f"  - Significant (boundary crossed at this or an earlier look): "
                f"`{comp.significant}`",
            ]
        )
    else:
        lines.extend(
            [
                f"  - mSPRT tau: {_fmt_tau(comp.sequential_tau)}",
                f"  - e-value: {_fmt_float(comp.e_value, 4)}",
                f"  - e-threshold: {_fmt_float(comp.e_threshold, 4)}",
                f"  - Raw always-valid p-value: {_fmt_float(comp.raw_p_value, 6)}",
                f"  - Adjusted always-valid p-value: {_fmt_float(comp.p_value, 6)}",
                f"  - Significant now: `{comp.significant}`",
            ]
        )
    if comp.null_reason is not None:
        lines.append(f"  - Not tested: {comp.null_reason}.")

    return lines


def _fmt_allowed(g: GuardrailResult) -> str:
    allowed = _fmt_pct(g.max_relative_change)
    if (g.control == 0 or g.relative_change is None) and g.max_relative_change != 0:
        # A relative limit on a control of 0 (or cancellation residue) is an absolute margin of 0.
        allowed += " (0 absolute: control is 0)"
    return allowed


def _guardrail_lines(guardrails: list[GuardrailResult], method: str) -> list[str]:
    if not guardrails:
        return ["No guardrails provided."]

    lines: list[str] = []
    for g in guardrails:
        header = (
            f"- `{g.name}` (`{g.variant}`): pass=`{g.passed}`"
            if g.variant is not None
            else f"- `{g.name}`: pass=`{g.passed}`"
        )
        entry = [header]
        if g.mode != "threshold":
            entry.append(f"  - mode: `{g.mode}`")
        if g.test is not None:
            entry.append(f"  - test: `{g.test}`, outcome: `{g.outcome}`")
        entry.extend(
            [
                f"  - direction: `{g.direction}`",
                f"  - control: {g.control}",
                f"  - treatment: {g.treatment}",
                f"  - relative change: {_fmt_pct(g.relative_change)}",
                f"  - allowed: {_fmt_allowed(g)}",
            ]
        )
        if g.comparison is not None:
            comp = g.comparison
            level = f"{_fmt_level(comp.ci_level)} " if comp.ci_level is not None else ""
            entry.append(
                f"  - {level}interval (absolute lift): "
                f"{_fmt_lift_interval(comp.ci_low, comp.ci_high, comp.metric)}"
            )
            if method == "bayesian":
                entry.append(
                    f"  - P(treatment > control): {_fmt_float(comp.probability_beats_control, 4)}"
                )
            else:
                entry.append(f"  - p-value: {_fmt_float(comp.p_value, 6)}")
            if comp.sequential_tau is not None:
                entry.append(f"  - mSPRT tau: {_fmt_tau(comp.sequential_tau)}")
        if g.diagnostics:
            entry.append(f"  - diagnostics: {', '.join(f'`{d}`' for d in g.diagnostics)}")
        entry.append(f"  - reason: {g.reason}")
        lines.extend(entry)
    return lines


def _multiple_comparisons_line(mc: dict, *, stratified: bool = False) -> str:
    """The summary line for the correction, without naming one that does nothing.

    With a single comparison Bonferroni divides alpha by one, so labelling a plain
    two-arm test ``bonferroni`` reads as if a correction had been applied (#317). With strata
    the count is of pooled comparisons; ``_per_stratum_tests_line`` counts the rest.
    """
    n = mc.get("n_comparisons")
    alpha_per = mc.get("alpha_per_comparison")
    if n == 1:
        pooled = "1 pooled comparison" if stratified else "1 comparison"
        return f"- Multiple comparisons: none needed ({pooled}); alpha per comparison `{alpha_per}`"
    return (
        f"- Multiple comparisons: `{mc.get('correction')}` across {n} comparison(s), "
        f"alpha per comparison `{alpha_per}`"
    )


def _stratum_regression_rule(result: AnalysisResult) -> str:
    """The cutoff a stratum regression needs, in the method's own evidence."""
    strat = result.stratified
    assert strat is not None
    n_strata = len(strat.strata)
    n_treatments = len(strat.overall)
    level = strat.regression_test_level
    if result.method == "bayesian":
        cutoff = level / (2 * n_treatments)
        return f"P(beats control) <= alpha / (2 × {n_strata} × {n_treatments}) = `{cutoff:g}`"
    return f"adjusted p <= alpha / {n_strata} = `{level:g}`"


def _per_stratum_tests_line(result: AnalysisResult) -> str | None:
    """How many per-stratum tests ran, what corrects them, and the regression check's level."""
    strat = result.stratified
    if strat is None:
        return None
    n_strata = len(strat.strata)
    n_treatments = len(strat.overall)
    count = (
        f"{n_strata * n_treatments} ({n_strata} strata × {n_treatments} "
        f"treatment{'s' if n_treatments != 1 else ''})"
    )
    correction = result.analysis_settings.multiple_comparisons.get("correction")
    if n_treatments == 1:
        corrected = "not corrected across strata"
    elif result.method == "bayesian" or correction == "none":
        corrected = "not corrected across treatments or strata"
    else:
        corrected = f"`{correction}` across treatments only, not across strata"
    return (
        f"- Per-stratum tests: {count}, {corrected}; a stratum regression "
        f"(`stratum_regression_detected`) needs {_stratum_regression_rule(result)}"
    )


def _error_rate_label(multiple_comparisons: dict) -> str:
    """What alpha bounds under the run's correction."""
    return {
        "fwer": "family-wise",
        "fdr": "false discovery rate",
        "none": "per comparison, uncorrected",
    }.get(multiple_comparisons.get("error_rate", "fwer"), "family-wise")


def _decided_at_earlier_look(
    result: AnalysisResult, comp: ComparisonResult
) -> tuple[float, int] | None:
    """``(e-value, look number)`` when ``comp`` was decided on an earlier look's e-value."""
    seq = result.analysis_settings.sequential_state
    if seq is None or comp.e_value is None:
        return None
    decided = seq["decision_e_values"].get(comp.treatment)
    if decided is None or decided <= comp.e_value:
        return None
    return decided, seq["running_max_look_numbers"][comp.treatment]


def _running_interval(result: AnalysisResult, comp: ComparisonResult) -> tuple[float, float] | None:
    """The intersection of ``comp``'s always-valid intervals across looks, when tracked."""
    seq = result.analysis_settings.sequential_state
    if seq is None:
        return None
    interval = seq["running_intervals"].get(comp.treatment)
    if interval is None or interval["ci_low"] is None or interval["ci_high"] is None:
        return None
    return interval["ci_low"], interval["ci_high"]


def _sequential_comparison_lines(result: AnalysisResult, comp: ComparisonResult) -> list[str]:
    """Per-comparison lines for a look tracked with ``--state``."""
    seq = result.analysis_settings.sequential_state
    if seq is None or comp.treatment not in seq["running_max_e_values"]:
        return []
    running = _running_interval(result, comp)
    interval = (
        _fmt_lift_interval(running[0], running[1], comp.metric)
        if running is not None
        else f"n/a ({seq['running_intervals'][comp.treatment]['null_reason']})"
    )
    label = "absolute lift"
    if seq["stopping_rule"] == "current_look":
        # The intervals are simultaneous Bonferroni intervals; bh and ebh decide on this look.
        correction = result.analysis_settings.multiple_comparisons.get("correction", "bh")
        label += f", Bonferroni level; not what the {correction} verdict is decided on"
    return [
        f"  - Running max e-value: {_fmt_float(seq['running_max_e_values'][comp.treatment], 4)} "
        f"(look {seq['running_max_look_numbers'][comp.treatment]})",
        f"  - Decided on e-value: {_fmt_float(seq['decision_e_values'][comp.treatment], 4)}",
        f"  - {_interval_level(result)} always-valid interval across looks ({label}): {interval}",
    ]


def _stopped_arm_lines(result: AnalysisResult) -> list[str]:
    """The arms switched off with ``--stopped-arm``, as their last look left them."""
    if not result.stopped_arms:
        return []
    metric = result.analysis_settings.primary_metric
    lines = [
        "",
        "## Stopped Arms",
        "Results from each arm's last look, not from this one. They stay in the correction for "
        "multiple comparisons.",
    ]
    for arm in result.stopped_arms:
        comp = arm["comparison"]
        verdict = {
            True: "significant",
            False: "not significant",
            None: "not tested",
        }[comp["significant"]]
        visitors = arm["arms"][arm["treatment"]]["visitors"]
        srm = "; SRM failed at that look" if arm["srm_passed"] is False else ""
        lines.append(
            f"- `{arm['treatment']}` vs `{arm['control']}`, stopped after look "
            f"{arm['last_look']} ({visitors:,} visitors): lift "
            f"{_fmt_lift(comp['absolute_lift'], metric)}, interval "
            f"{_fmt_lift_interval(comp['ci_low'], comp['ci_high'], metric)}, "
            f"adjusted p={_fmt_float(comp['p_value'], 6)}, {verdict}{srm}"
        )
        for name, outcome in arm["guardrails"].items():
            lines.append(f"  - Guardrail `{name}`: {outcome.replace('_', '-')}")
    return lines


def _group_sequential_lines(gs: dict | None, looks_before_cap: list[int] | None) -> list[str]:
    """The boundary and look-history lines of a group-sequential look."""
    if gs is None:
        return []
    lines = [
        f"- Alpha spending: `{gs['spending']}` (Lan-DeMets), planned maximum "
        f"`{gs['max_n_total']:,}` visitors",
        *(
            [
                "- Planned maximum for the arms still running: "
                f"`{gs['max_n_total_remaining']:,}` visitors"
            ]
            if "max_n_total_remaining" in gs
            else []
        ),
        f"- Look: `{gs['look_number']}` ({gs['n_total']:,} visitors"
        f"{'; final look' if gs['final_look'] else ''}), alpha per comparison "
        f"`{gs['alpha_per_comparison']:g}`",
    ]
    for name, fraction in gs["information_fractions"].items():
        critical = gs["critical_values"][name]
        spent_look = _alpha_spent_early_look(gs, name)
        if critical is not None:
            boundary = f"`{critical:.4f}`"
        elif spent_look is not None:
            boundary = f"none (all alpha already spent at look {spent_look})"
        else:
            boundary = "none (no alpha to spend yet)"
        lines.append(
            f"- `{name}`: information fraction `{fraction:.4f}`, boundary on |z| {boundary}, "
            f"alpha spent so far `{_fmt_float(gs['alpha_spent'][name], 6)}`"
        )
    previous = gs["previous_looks"]
    if previous:
        history = ", ".join(
            f"{look['look_number']} ({look['n_total']:,} visitors)" for look in previous
        )
        lines.append(f"- Earlier looks: {history}")
    if looks_before_cap:
        lines.append(
            "- Left out, from before the `--winsorize` cap was kept: look(s) "
            f"{', '.join(map(str, looks_before_cap))} (a boundary crossed there does not count "
            "at this look)"
        )
    srm_failed = gs.get("srm_failed_looks") or []
    if srm_failed:
        failed_list = ", ".join(str(n) for n in srm_failed)
        lines.append(
            f"- SRM failed at look(s): {failed_list} "
            "(excluded from later looks' cumulative evidence)"
        )
    return lines


def _capped_revenue_share(result: AnalysisResult, winsor: dict[str, Any]) -> float:
    """The share of the capped revenue that the rows at the ``--winsorize`` cap hold.

    It is 1 when every payment is capped. 0 when the output does not hold the arms' means.
    """
    interp = result.analysis_settings.input_interpretation
    means = (interp.get("arpu_tail_diagnostics") or {}).get("per_variant_mean") or {}
    counts = dict(zip(result.srm.variants or [], result.srm.observed, strict=False))
    total = sum(float(mean or 0.0) * counts.get(name, 0) for name, mean in means.items())
    at_cap = float(winsor.get("capped_rate", 0.0)) * sum(counts.values())
    return at_cap * float(winsor.get("cap_value") or 0.0) / total if total > 0.0 else 0.0


def _sequential_state_lines(
    seq: dict | None, winsor: dict | None, looks_before_cap: list[int] | None
) -> list[str]:
    """Summary lines for a look tracked with ``--state``."""
    if seq is None:
        return []
    uncapped = (
        ""
        if not winsor or winsor.get("cap_look") == 1 or looks_before_cap is None
        else ", unless that look came before the one that sets the `--winsorize` cap"
    )
    rule = (
        f"a threshold crossed at any look stays crossed (running max e-value){uncapped}"
        if seq["stopping_rule"] == "running_max"
        else "decided on this look's e-values"
    )
    pinned = seq["sequential_tau_pinned"]
    taus = ", ".join(
        f"`{name}` {tau:.6g}"
        + ("" if pinned[name] else " (not fixed yet: too little data to set it from)")
        for name, tau in seq["sequential_tau"].items()
    )
    maxima = ", ".join(f"`{name}` {e:.4g}" for name, e in seq["running_max_e_values"].items())
    lines = [
        f"- Look: {seq['look_number']} ({len(seq['previous_looks'])} earlier look(s) in the "
        f"state file); {rule}",
        f"- mSPRT tau per treatment (fixed at its first look with signal): {taus}",
        f"- Running max e-value: {maxima}",
    ]
    stale = seq["stale_sequential_tau"]
    if stale:
        drift = ", ".join(_stale_tau_text(name, seq) for name in stale)
        lines.append(
            f"- Stale mSPRT tau (`stale_sequential_tau`): {drift}. The default tau pinned at an "
            "earlier look is more than 10x off the effect sizes this look's rates suggest, so "
            "the test is tuned to the wrong scale of lift. To fix it, start a new state file, "
            "ideally with an explicit `--sequential-tau` set to the smallest lift worth "
            "detecting (a different `--sequential-tau` with this state file is a mismatch)."
        )
    srm_failed = seq.get("srm_failed_looks") or []
    if srm_failed:
        failed_list = ", ".join(str(n) for n in srm_failed)
        lines.append(
            f"- SRM failed at look(s): {failed_list} "
            "(excluded from later looks' cumulative evidence)"
        )
    if seq["forced"]:
        lines.append(f"- Forced past state mismatches: {'; '.join(seq['mismatches'])}")
    return lines


def _stale_tau_text(name: str, seq: dict) -> str:
    pinned, default = seq["sequential_tau"][name], seq["default_sequential_tau"][name]
    ratio = max(pinned / default, default / pinned)
    return f"`{name}` pinned {pinned:.6g}, this look's default {default:.6g} ({ratio:.3g}x)"


def _nig_params(priors: dict[str, Any]) -> str:
    return ", ".join(f"{k}={priors[k]:.6g}" for k in ("mu0", "kappa0", "alpha0", "beta0"))


def _prior_line(priors: dict[str, Any]) -> str:
    """The prior in words, e.g. ``Beta(1, 1) on each arm's conversion rate (default)``."""
    family = priors.get("family")
    if family == "beta_binomial":
        a, b = priors["alpha_prior"], priors["beta_prior"]
        default = " (default)" if (a, b) == (1.0, 1.0) else ""
        return f"- Prior: Beta({a:.6g}, {b:.6g}) on each arm's conversion rate{default}"
    if family in {"normal_inverse_gamma", "cuped_normal_inverse_gamma"}:
        target = "CUPED-adjusted mean" if family.startswith("cuped_") else "mean"
        if priors.get("beta0_scale") == "reference":
            return (
                "- Prior: location- and scale-invariant reference prior "
                f"(kappa0=0, alpha0=-0.5, beta0=0) on each arm's {target} (default)"
            )
        return f"- Prior: Normal-Inverse-Gamma({_nig_params(priors)}) on each arm's {target}"
    if family == "delta_normal_asymptotic":
        return (
            "- Prior: none; posterior approximated by a normal on the delta-method ratio estimate"
        )
    return f"- Prior: {family}"


def _prior_outweighs_data_line(result: AnalysisResult) -> str:
    """The arms, pooled and within strata, with fewer visitors than the prior's pseudo-count."""
    priors = result.analysis_settings.priors
    if priors["family"] == "beta_binomial":
        pseudo_count = priors["alpha_prior"] + priors["beta_prior"]
    else:
        pseudo_count = priors["kappa0"]
    groups = [("", result.srm)]
    if result.stratified is not None:
        groups += [(f" in stratum `{s.name}`", s.srm) for s in result.stratified.strata]
    arms = ", ".join(
        f"`{name}`{where} ({n:,})"
        for where, srm in groups
        for name, n in zip(srm.variants or [], srm.observed, strict=True)
        if pseudo_count > n
    )
    return (
        f"- Prior outweighs data (`prior_outweighs_data`): {_custom_prior_name(result)} counts as "
        f"{pseudo_count:,.10g} visitors in each arm, more than the visitors in {arms}. Those "
        "posterior means rest more on the prior than on the data. Rerun without the custom prior "
        "to see what the data say alone."
    )


def _decision_policy_line(policy: dict[str, Any]) -> str:
    """The ship rule in words, naming the relative expected-loss threshold when one applied."""
    if not policy.get("enabled"):
        return (
            "- Decision policy: off (add `--recommend` or set `decision_policy.enabled` to opt in)"
        )
    thresholds = policy.get("thresholds")
    if not isinstance(thresholds, dict):
        return "- Decision policy: on"
    cutoff = thresholds.get("max_expected_loss")
    relative = thresholds.get("max_relative_expected_loss")
    if relative is None:
        loss = f"{cutoff:.6g} (absolute, metric units)"
    else:
        share = f"{relative * 100:.6g}% of |control value|"
        loss = (
            f"{share} (undefined: the control value is 0)"
            if cutoff is None
            else f"{cutoff:.6g} ({share})"
        )
    return (
        f"- Decision policy: ship when P(beats control) >= "
        f"{thresholds['bayes_prob_beats_control']:.6g} and expected loss <= {loss}"
    )


def build_markdown_report(result: AnalysisResult, looks_before_cap: list[int] | None = None) -> str:
    """The Markdown report; ``looks_before_cap`` as ``LookHistory.looks_before_cap`` gives it."""
    risk_flags_display = ", ".join(result.risk_flags) if result.risk_flags else "none"
    lines = [
        f"# A/B Analysis Report: {result.experiment_name}",
        "",
        *_executive_summary_lines(result),
        "",
        "## Summary",
        f"- Method: `{result.method}`",
        f"- Primary metric: `{result.analysis_settings.primary_metric}`",
    ]
    settings = result.analysis_settings
    if _lower_is_better(result):
        lines.append("- Primary direction: `decrease` (lower is better)")
    if settings.look_id is not None:
        lines.append(f"- Look ID: `{settings.look_id}`")
    if settings.planned_n_total is not None:
        lines.append(
            f"- Planned sample: `{sum(result.srm.observed):,}` of "
            f"`{settings.planned_n_total:,}` visitors reached"
        )
    if settings.replayed_look:
        lines.append(
            "- Replayed look: this input is already a look in the state file, so nothing was "
            "recorded"
        )
    if settings.config_source is not None:
        lines.append(f"- Project config: `{settings.config_source}`")
    if settings.rope is not None:
        lines.append(
            f"- ROPE (absolute lift): `[{_fmt_float(settings.rope[0])}, "
            f"{_fmt_float(settings.rope[1])}]`"
        )
    if settings.relative_rope is not None:
        lines.append(
            f"- ROPE (relative lift): `[{_fmt_pct(settings.relative_rope[0])}, "
            f"{_fmt_pct(settings.relative_rope[1])}]`"
        )
    if settings.non_inferiority is not None:
        ni = settings.non_inferiority
        limit = f"{ni['margin']:+.2%}" if _lower_is_better(result) else f"{-ni['margin']:.2%}"
        lines.append(
            f"- Non-inferiority margin (relative lift): `{limit}`, one-sided "
            f"alpha `{ni['one_sided_alpha']:g}` per comparison"
        )
    if result.method == "bayesian":
        lines.extend(
            [
                f"- Posterior samples: `{settings.samples}`",
                f"- Random seed: `{settings.random_seed}`",
                _prior_line(settings.priors),
            ]
        )
        if "prior_outweighs_data" in result.risk_flags:
            lines.append(_prior_outweighs_data_line(result))
        lines.append(_decision_policy_line(settings.decision_policy))
    elif result.method == "fixed":
        mc = settings.multiple_comparisons
        lines.extend(
            [
                f"- Alpha ({_error_rate_label(mc)}): `{settings.alpha}`",
                _multiple_comparisons_line(mc, stratified=result.stratified is not None),
                "- Horizon assumption: Fixed-horizon (valid for a single planned look only; "
                "do not peek repeatedly)",
            ]
        )
    elif result.method == "group-sequential":
        mc = settings.multiple_comparisons
        lines.extend(
            [
                f"- Alpha ({_error_rate_label(mc)}): `{settings.alpha}`",
                _multiple_comparisons_line(mc, stratified=result.stratified is not None),
            ]
        )
        lines.extend(_group_sequential_lines(settings.group_sequential, looks_before_cap))
    else:
        mc = settings.multiple_comparisons
        lines.extend(
            [
                f"- Alpha ({_error_rate_label(mc)}): `{settings.alpha}`",
                _multiple_comparisons_line(mc, stratified=result.stratified is not None),
                f"- mSPRT tau (primary metric): "
                f"`{settings.sequential_tau or 'default (10% of the average arm rate or mean)'}`",
            ]
        )
        lines.extend(
            _sequential_state_lines(
                settings.sequential_state,
                settings.input_interpretation.get("winsorization"),
                looks_before_cap,
            )
        )
    per_stratum = _per_stratum_tests_line(result)
    if per_stratum is not None:
        lines.append(per_stratum)
    lines += [
        f"- Control: `{result.control_variant}`",
        f"- Guardrails passed: `{result.guardrails_passed}`",
        f"- Risk flags: `{risk_flags_display}`",
    ]
    if result.aa_check is not None:
        lines.append(
            f"- A/A validation passed: `{result.aa_check['passed']}` ({result.aa_check['reason']})"
        )
        resampling = result.aa_check.get("resampling")
        if resampling is not None:
            lines.append(
                f"- A/A resampling passed: `{resampling['passed']}` ({resampling['reason']})"
            )
    if result.recommendation is not None:
        lines += [
            f"- Recommendation: `{result.recommendation.action}`",
            f"- Rationale: {result.recommendation.rationale}",
            f"- Decision evidence: {_fmt_evidence(result.recommendation.evidence)}",
            f"- Next best action: {result.recommendation.next_best_action}",
        ]
    lines += [
        "",
        "## Data Quality",
        f"- SRM passed: `{result.srm.passed}`",
        f"- SRM p-value: {_fmt_float(result.srm.p_value, 6)}",
        f"- SRM expected proportions: {', '.join(_fmt_pct(p) for p in result.srm.expected_proportions)}",
        f"- SRM reason: {result.srm.reason}",
    ]
    if result.srm_since_stop is not None:
        lines.append(
            "- SRM on users gained since an arm was stopped "
            f"({' / '.join(f'{n:,}' for n in result.srm_since_stop.observed)} across arms): "
            f"{result.srm_since_stop.reason}"
        )

    interp = settings.input_interpretation
    unit_checks = interp.get("unit_checks")
    if isinstance(unit_checks, dict):
        lines.append(_unit_checks_line(unit_checks))
    blank_outcomes = interp.get("blank_outcomes")
    if blank_outcomes:
        total = sum(blank_outcomes.values())
        arms = ", ".join(f"{name} {n:,}" for name, n in blank_outcomes.items())
        lines.append(f"- Blank outcomes skipped: {total:,} row{'' if total == 1 else 's'} ({arms})")
    blank_check = interp.get("blank_outcome_check")
    if isinstance(blank_check, dict):
        rates = blank_check.get("blank_rates") or {}
        rate_summary = ", ".join(f"{name} {_fmt_pct(float(r))}" for name, r in rates.items())
        p_text = _fmt_float(blank_check.get("p_value"), 6)
        threshold = float(blank_check.get("threshold", 0.001))
        if blank_check.get("passed") is False:
            lines.append(
                f"- Blank outcome balance: failed (`blank_outcome_imbalance`, p={p_text} < "
                f"{threshold:g}; rates: {rate_summary})"
            )
        else:
            lines.append(f"- Blank outcome balance: passed (p={p_text}; rates: {rate_summary})")
    winsor = interp.get("winsorization")
    if isinstance(winsor, dict):
        cap_look = winsor.get("cap_look")
        source = "" if cap_look is None else f" (set at look {cap_look})"
        lines.append(
            f"- Winsorization: pooled q=`{winsor.get('quantile')}`, "
            f"cap={_fmt_float(winsor.get('cap_value'), 4)}{source}, "
            f"capped={winsor.get('capped_count')} ({_fmt_pct(float(winsor.get('capped_rate', 0.0)))}), "
            f"variance reduction={_fmt_pct(float(winsor.get('variance_reduction_ratio', 0.0)))}"
        )
        # Both cutoffs are rare when look 1 had enough payers. The second is for few payers,
        # where capping every one of them may still be under twice the target.
        target = 1.0 - float(winsor.get("quantile") or 0.0)
        rate = float(winsor.get("capped_rate", 0.0))
        most = _capped_revenue_share(result, winsor) > 0.85
        if cap_look is not None and (rate > 2 * target or (rate > 1.5 * target and most)):
            effect = (
                "and those rows hold most of the capped revenue, so the lift mainly measures who "
                "paid, not how much."
                if most
                else "so the lift leaves out more of the large orders than planned."
            )
            lines.append(
                f"- The cap was set at look {cap_look} and now caps {_fmt_pct(rate)} of rows, "
                f"against the {_fmt_pct(target)} that `--winsorize` asks for, {effect}"
            )
    tail_diag = interp.get("arpu_tail_diagnostics")
    if isinstance(tail_diag, dict) and tail_diag.get("heavy_tailed"):
        if tail_diag.get("source") == "row_level":
            lines.append(
                f"- ARPU tail warning (`heavy_tailed_revenue`): "
                f"skewness={_fmt_float(tail_diag.get('max_arm_skewness'), 2)}, "
                f"max|y|/mean|y|={_fmt_float(tail_diag.get('max_to_mean_ratio'), 2)}, "
                f"Kohavi min n={_fmt_float(tail_diag.get('kohavi_min_n'), 0)} "
                f"(min arm n={tail_diag.get('min_arm_n')})"
            )
        else:
            lines.append(
                f"- ARPU tail warning (`heavy_tailed_revenue`): "
                f"max CV={_fmt_float(tail_diag.get('max_cv'), 2)} (> 3.0)"
            )
    cuped = interp.get("cuped")
    if isinstance(cuped, dict) and cuped.get("enabled"):
        raw_theta = cuped.get("theta")
        is_multi = isinstance(raw_theta, list)
        cross_fitted = bool(cuped.get("cross_fitted"))
        folds = cuped.get("folds")
        if is_multi:
            n_cov = cuped.get("n_covariates", len(raw_theta))
            rank = cuped.get("effective_rank")
            rank_str = f" (effective rank {rank})" if rank is not None else ""
            cf_str = f", {folds}-fold cross-fitted" if cross_fitted and folds is not None else ""
            adj_r2_label = "out-of-fold R^2" if cross_fitted else "adjusted R^2"
            lines.append(
                f"- CUPED variance reduction ({n_cov} covariate(s){rank_str}{cf_str}): "
                f"R^2={_fmt_float(cuped.get('r_squared'), 4)}, "
                f"{adj_r2_label}={_fmt_float(cuped.get('adjusted_r_squared'), 4)}, "
                f"variance reduction={_fmt_float(cuped.get('variance_reduction_pct'), 2)}%, "
                f"covariate balance p={_fmt_float(cuped.get('covariate_balance_p_value'), 6)}"
            )
            cov_rows = cuped.get("covariates")
            if isinstance(cov_rows, list) and cov_rows:
                lines.extend(
                    [
                        "",
                        "| Covariate | Theta | Pooled Mean | Marginal R^2 | Balance p |",
                        "| --- | --- | --- | --- | --- |",
                    ]
                )
                for row in cov_rows:
                    if not isinstance(row, dict):
                        continue
                    lines.append(
                        f"| `{row.get('name', '')}` "
                        f"| {_fmt_float(row.get('theta'), 4)} "
                        f"| {_fmt_float(row.get('pooled_mean'), 4)} "
                        f"| {_fmt_float(row.get('marginal_r_squared'), 4)} "
                        f"| {_fmt_float(row.get('balance_p_value'), 6)} |"
                    )
                lines.append("")
        else:
            cf_str = f" ({folds}-fold cross-fitted)" if cross_fitted and folds is not None else ""
            lines.append(
                f"- CUPED variance reduction{cf_str}: theta={_fmt_float(raw_theta, 4)}, "
                f"R^2={_fmt_float(cuped.get('r_squared'), 4)}, "
                f"variance reduction={_fmt_float(cuped.get('variance_reduction_pct'), 2)}%, "
                f"covariate balance p={_fmt_float(cuped.get('covariate_balance_p_value'), 6)}"
            )
        if cuped.get("covariate_imbalanced"):
            lines.append(
                "- CUPED covariate balance warning (`covariate_imbalance`): "
                "pre-experiment covariate differs significantly across arms (p < 0.001); "
                "verify randomization and ensure the covariate was measured strictly pre-assignment."
            )
        if cuped.get("covariate_leakage_suspected"):
            copies = cuped.get("covariates_equal_to_outcome")
            if copies:
                names = ", ".join(f"`{c}`" for c in copies)
                seen = f"covariate {names} holds the outcome's own value on every row."
            else:
                seen = (
                    "the covariates explain nearly all of the outcome's variance "
                    f"(R^2={_fmt_float(cuped.get('r_squared'), 4)}), where pre-experiment "
                    "covariates usually explain about half."
                )
            lines.append(
                f"- CUPED covariate leakage warning (`covariate_leakage_suspected`): {seen} A "
                "copy of the outcome or a value measured after assignment removes the treatment "
                "effect and makes the interval far too narrow. Confirm every covariate was "
                "measured before assignment."
            )

    if "expected_loss_scale_mismatch" in result.risk_flags:
        thresholds = settings.decision_policy.get("thresholds") or {}
        cutoff = thresholds.get("max_expected_loss")
        ctrl_rate = result.comparisons[0].control_rate if result.comparisons else None
        cutoff_str = f"{cutoff:g}" if isinstance(cutoff, (int, float)) else "0.001"
        rate_str = _fmt_pct(ctrl_rate) if ctrl_rate is not None else "unknown"
        lines.append(
            "- Expected-loss scale warning (`expected_loss_scale_mismatch`): "
            f"the default `max_expected_loss` ({cutoff_str}) exceeds 50% of the control "
            f"conversion rate ({rate_str}), so the expected-loss gate is effectively inactive; "
            "set `--max-relative-expected-loss` (e.g. `0.01`) or an explicit "
            "`--max-expected-loss` matched to the baseline rate."
        )

    lines.extend(["", "## Variant Comparisons"])

    bootstrap_ci = interp.get("bootstrap_ci")
    adjusted = _arm_means_cuped_adjusted(result)
    for comp in result.comparisons:
        lines.extend(
            _comparison_lines(
                comp,
                result.method,
                cuped=adjusted,
                custom_prior=_custom_prior_name(result) is not None,
                lower_is_better=_lower_is_better(result),
            )
        )
        lines.extend(_sequential_comparison_lines(result, comp))
        if isinstance(bootstrap_ci, dict) and isinstance(bootstrap_ci.get(comp.treatment), dict):
            bci = bootstrap_ci[comp.treatment]
            level = bci.get("confidence_level")
            level_text = f"{_fmt_level(level)}, " if isinstance(level, (int, float)) else ""
            single_look = (
                "; single-look, not valid across repeated looks"
                if result.method in {"sequential", "group-sequential"}
                else ""
            )
            lines.append(
                f"  - Bootstrap CI (absolute lift, {level_text}{bci.get('n_bootstrap')} "
                f"resamples{single_look}): "
                f"[{_fmt_float(bci.get('ci_low'))}, {_fmt_float(bci.get('ci_high'))}]"
            )

    lines.extend(_stopped_arm_lines(result))

    if result.method == "bayesian" and result.bayesian_arms:
        lines.extend(["", "## Joint Posterior Summary"])
        for arm in result.bayesian_arms:
            role = "control" if arm.is_control else "treatment"
            lines.append(
                f"- `{arm.variant}` ({role}): "
                f"P(best)={_fmt_float(arm.probability_best, 4)}, "
                f"multi-arm expected loss={_fmt_float(arm.multi_arm_expected_loss, 6)}"
            )

    if result.stratified is not None:
        lines.extend(_stratified_lines(result))

    lines.extend(["", "## Guardrails"])
    lines.extend(_guardrail_lines(result.guardrails, result.method))

    if result.secondary_metrics:
        lines.extend(["", "## Secondary Metrics"])
        family = result.analysis_settings.multiple_comparisons.get("secondary_metrics")
        if family is not None:
            lines.extend(
                [
                    "",
                    f"Benjamini-Hochberg false discovery rate control at alpha "
                    f"`{result.analysis_settings.alpha}` across all "
                    f"{family['n_comparisons']} secondary comparison(s)"
                    + (" (e-BH on the e-values)." if result.method == "sequential" else "."),
                ]
            )
        for sec in result.secondary_metrics:
            lines.extend(["", f"### {sec.name} (`{sec.metric}`)"])
            if sec.diagnostics:
                lines.append(f"- Diagnostics: {', '.join(f'`{d}`' for d in sec.diagnostics)}")
            for comp in sec.comparisons:
                lines.extend(_comparison_lines(comp, result.method))

    run_at = "" if settings.run_at is None else f" at `{settings.run_at}`"
    footer = f"Computed by abwise `{settings.abwise_version}`{run_at}, input hash"
    lines.extend(["", f"{footer} `{settings.input_hash}`", ""])

    return "\n".join(lines)


def _fmt_metric_value(value: float, metric: str) -> str:
    return _fmt_pct(value) if metric == "conversion_rate" else _fmt_float(value, 6)


def _fmt_lift(value: float | None, metric: str) -> str:
    """An absolute lift: signed percentage points for a rate (#317), plain decimals otherwise."""
    return _fmt_pp(value) if metric == "conversion_rate" else _fmt_float(value, 6)


def _fmt_lift_interval(lo: float | None, hi: float | None, metric: str) -> str:
    """An absolute-lift interval, in percentage points for a rate (#317)."""
    if lo is None or hi is None:
        return "n/a"
    if metric == "conversion_rate":
        return f"[{_fmt_pp(lo)}, {_fmt_pp(hi)}]"
    return f"[{_fmt_float(lo)}, {_fmt_float(hi)}]"


def _fmt_contrast_interval(c: InteractionContrast, metric: str) -> str:
    """A contrast's interval and its level, which can differ between the rows of one table."""
    interval = _fmt_lift_interval(c.ci_low, c.ci_high, metric)
    return interval if c.ci_level is None else f"{interval} ({_fmt_level(c.ci_level)})"


def _excluded_strata_note(names: list[str]) -> str:
    """Suffix naming the strata Cochran's Q left out, or nothing when it used them all."""
    if not names:
        return ""
    quoted = ", ".join(f"`{n}`" for n in names)
    return f" (leaves out {quoted}: zero or non-estimable effect variance)"


def _stratified_lines(result: AnalysisResult) -> list[str]:
    strat = result.stratified
    if strat is None:
        return []

    method = result.method
    metric = result.analysis_settings.primary_metric
    rate_label = "CR" if metric == "conversion_rate" else ("Ratio" if metric == "ratio" else "ARPU")
    lines: list[str] = ["", "## Stratified Analysis", "", "### Stratum-Weighted Overall"]
    level = _interval_level(result)
    # Under a custom prior, lifts stay observed while intervals are the posterior's (#559).
    custom = _custom_prior_name(result) is not None
    obs = "Observed " if custom else ""
    prior_tag = " (custom prior)" if custom else ""

    if method == "bayesian":
        lines.extend(
            [
                f"| Treatment | Control | Control {rate_label} | Treatment {rate_label} "
                f"| {obs}Absolute Lift | {obs}Relative Lift | {level} Credible Interval{prior_tag} "
                "| P(beats control) | Expected Loss |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for comp in strat.overall:
            lines.append(
                f"| `{comp.treatment}` | `{comp.control}` "
                f"| {_fmt_metric_value(comp.control_rate, comp.metric)} "
                f"| {_fmt_metric_value(comp.treatment_rate, comp.metric)} "
                f"| {_fmt_lift(comp.absolute_lift, comp.metric)} "
                f"| {_fmt_pct(comp.relative_lift)} "
                f"| {_fmt_lift_interval(comp.ci_low, comp.ci_high, comp.metric)} "
                f"| {_fmt_float(comp.probability_beats_control, 4)} "
                f"| {_fmt_float(comp.expected_loss, 6)} |"
            )
    elif method == "fixed":
        lines.extend(
            [
                f"| Treatment | Control | Control {rate_label} | Treatment {rate_label} "
                f"| Absolute Lift | Relative Lift | {level} Confidence Interval | p-value | Significant |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for comp in strat.overall:
            lines.append(
                f"| `{comp.treatment}` | `{comp.control}` "
                f"| {_fmt_metric_value(comp.control_rate, comp.metric)} "
                f"| {_fmt_metric_value(comp.treatment_rate, comp.metric)} "
                f"| {_fmt_lift(comp.absolute_lift, comp.metric)} "
                f"| {_fmt_pct(comp.relative_lift)} "
                f"| {_fmt_lift_interval(comp.ci_low, comp.ci_high, comp.metric)} "
                f"| {_fmt_float(comp.p_value, 6)} "
                f"| `{comp.significant}` |"
            )
    else:
        lines.extend(
            [
                f"| Treatment | Control | Control {rate_label} | Treatment {rate_label} "
                f"| Absolute Lift | Relative Lift | {level} Always-Valid CI | e-value | Always-Valid p | Significant |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for comp in strat.overall:
            lines.append(
                f"| `{comp.treatment}` | `{comp.control}` "
                f"| {_fmt_metric_value(comp.control_rate, comp.metric)} "
                f"| {_fmt_metric_value(comp.treatment_rate, comp.metric)} "
                f"| {_fmt_lift(comp.absolute_lift, comp.metric)} "
                f"| {_fmt_pct(comp.relative_lift)} "
                f"| {_fmt_lift_interval(comp.ci_low, comp.ci_high, comp.metric)} "
                f"| {_fmt_float(comp.e_value, 4)} "
                f"| {_fmt_float(comp.p_value, 6)} "
                f"| `{comp.significant}` |"
            )

    lines.extend(["", "### Per-Stratum Summary", "", f"Intervals are at the {level} level.", ""])
    lines.extend(
        [
            f"| Stratum | Weight | Visitors | SRM | Treatment | Control {rate_label} "
            f"| {obs}Absolute Lift | {obs}Relative Lift | Interval{prior_tag} | Evidence |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for st in strat.strata:
        srm_disp = "pass" if st.srm.passed else f"FAIL (p={st.srm.p_value:.3g})"
        for comp in st.comparisons:
            if method == "bayesian":
                evidence = f"P(win)={_fmt_float(comp.probability_beats_control, 4)}"
            elif method == "fixed":
                evidence = f"p={_fmt_float(comp.p_value, 6)} (`{comp.significant}`)"
            else:
                evidence = (
                    f"e={_fmt_float(comp.e_value, 4)}, "
                    f"p={_fmt_float(comp.p_value, 6)} (`{comp.significant}`)"
                )
            lines.append(
                f"| `{st.name}` | {st.weight * 100:.1f}% | {st.visitors:,} | {srm_disp} "
                f"| `{comp.treatment}` | {_fmt_metric_value(comp.control_rate, comp.metric)} "
                f"| {_fmt_lift(comp.absolute_lift, comp.metric)} "
                f"| {_fmt_pct(comp.relative_lift)} "
                f"| {_fmt_lift_interval(comp.ci_low, comp.ci_high, comp.metric)} | {evidence} |"
            )
    rule = _stratum_regression_rule(result)
    if strat.regressions:
        harmed = "; ".join(f"`{r.stratum}` for `{r.treatment}`" for r in strat.regressions)
        lines.extend(
            ["", f"Significant regressions (`stratum_regression_detected`, {rule}): {harmed}."]
        )
    else:
        lines.extend(["", f"No stratum regressed significantly ({rule})."])

    lines.extend(["", "### Subgroup Interaction Test & Contrasts"])
    for inter in strat.interactions:
        if inter.omnibus_q is not None:
            lines.append(
                f"- Omnibus heterogeneity (Cochran's Q) for `{inter.treatment}` vs `{inter.control}`: "
                f"Q={_fmt_float(inter.omnibus_q, 4)}, df={inter.omnibus_df}, "
                f"p={_fmt_float(inter.omnibus_p_value, 6)}, significant=`{inter.omnibus_significant}`"
                + _excluded_strata_note(inter.omnibus_excluded_strata)
            )
        elif inter.null_reason:
            lines.append(
                f"- Omnibus heterogeneity (Cochran's Q) for `{inter.treatment}` vs `{inter.control}`: "
                f"not tested: {inter.null_reason}"
            )
    if any(inter.omnibus_q is not None or inter.null_reason for inter in strat.interactions):
        lines.append("")

    if method == "bayesian":
        lines.extend(
            [
                f"| Treatment | Stratum A | Stratum B | {obs}Lift A | {obs}Lift B "
                f"| {obs}Contrast (B - A) | {level} Credible Interval{prior_tag} "
                "| P(Lift B > Lift A) |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for inter in strat.interactions:
            for c in inter.contrasts:
                lines.append(
                    f"| `{inter.treatment}` | `{c.stratum_a}` | `{c.stratum_b}` "
                    f"| {_fmt_lift(c.lift_a, inter.metric)} "
                    f"| {_fmt_lift(c.lift_b, inter.metric)} "
                    f"| {_fmt_lift(c.contrast, inter.metric)} "
                    f"| {_fmt_lift_interval(c.ci_low, c.ci_high, inter.metric)} "
                    f"| {_fmt_float(c.probability_positive, 4)} |"
                )
    elif method == "fixed":
        lines.extend(
            [
                "| Treatment | Stratum A | Stratum B | Lift A | Lift B | Contrast (B - A) "
                "| Confidence Interval | Raw p | Adjusted p | Significant |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for inter in strat.interactions:
            for c in inter.contrasts:
                lines.append(
                    f"| `{inter.treatment}` | `{c.stratum_a}` | `{c.stratum_b}` "
                    f"| {_fmt_lift(c.lift_a, inter.metric)} "
                    f"| {_fmt_lift(c.lift_b, inter.metric)} "
                    f"| {_fmt_lift(c.contrast, inter.metric)} "
                    f"| {_fmt_contrast_interval(c, inter.metric)} "
                    f"| {_fmt_float(c.raw_p_value, 6)} "
                    f"| {_fmt_float(c.p_value, 6)} "
                    f"| `{c.significant}` |"
                )
    else:
        lines.extend(
            [
                "| Treatment | Stratum A | Stratum B | Lift A | Lift B | Contrast (B - A) "
                "| Always-Valid CI | e-value | Adjusted p | Significant |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for inter in strat.interactions:
            for c in inter.contrasts:
                lines.append(
                    f"| `{inter.treatment}` | `{c.stratum_a}` | `{c.stratum_b}` "
                    f"| {_fmt_lift(c.lift_a, inter.metric)} "
                    f"| {_fmt_lift(c.lift_b, inter.metric)} "
                    f"| {_fmt_lift(c.contrast, inter.metric)} "
                    f"| {_fmt_contrast_interval(c, inter.metric)} "
                    f"| {_fmt_float(c.e_value, 4)} "
                    f"| {_fmt_float(c.p_value, 6)} "
                    f"| `{c.significant}` |"
                )

    untested = [
        f"- `{inter.treatment}`, `{c.stratum_a}` vs `{c.stratum_b}`: {c.null_reason}."
        for inter in strat.interactions
        for c in inter.contrasts
        if c.null_reason is not None
    ]
    if untested:
        lines.extend(["", "Untested contrasts:", *untested])

    if method == "fixed":
        note = (
            "> Note: Comparing subgroup p-values directly is invalid; rely on the formal "
            "interaction contrast and omnibus heterogeneity test above."
        )
    else:
        note = (
            "> Note: Comparing subgroup results directly is invalid; inspect the formal "
            "pairwise interaction contrasts and intervals above."
        )
    lines.extend(["", note])
    return lines


# ---------------------------------------------------------------------------------------------
# ``abwise did``. These render the JSON payload (``abwise schema did-output``), and use
# significant digits because a panel outcome can be in any unit.


def _fmt_did(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    sign = "+" if signed and value > 0 else ""
    return f"{sign}{value:.6g}"


def _did_confidence(alpha: float) -> str:
    return f"{(1.0 - alpha) * 100:.10g}%"


def _did_warnings(result: dict[str, Any]) -> dict[str, str]:
    """Plain-English text for every flag in the result, in the result's order."""
    share = result["panel"]["negative_weight_share"]
    overturning = [f"`{unit}`" for unit in result["leave_one_out"]["overturning_units"]]
    change = (
        "is no longer significant or changes sign"
        if result["effect"]["significant"]
        else "becomes significant"
    )
    if len(overturning) == 1:
        influential = (
            f"the result rests on one unit: without {overturning[0]} the estimate {change}"
        )
    else:
        either = f"{', '.join(overturning[:-1])} or {overturning[-1]}" if overturning else ""
        influential = (
            f"the result is fragile: without any one of {either} the estimate {change}, "
            "so no single unit is to blame"
        )
    text = {
        "pre_trend_violation": (
            "the pre-trend check failed: treated and never-treated units were not moving in "
            "parallel before treatment, so do not read the estimate as the effect of treatment"
        ),
        "pre_trend_untested": "there are too few periods before treatment to test pre-trends",
        "few_clusters": (
            "there are few clusters, so the test has little power and leans on units having "
            "similar noise"
        ),
        "zero_variance": (
            "the model fits the panel exactly, so there is no p-value or interval and no "
            "measure of uncertainty"
        ),
        "negative_weights": (
            f"{share:.1%} of the treatment weight is negative: if the effect differs between "
            "units or periods the estimate can be badly off, even in sign (check the schedule "
            "was not a staggered rollout)"
        ),
        "influential_unit": influential,
    }
    return {flag: text[flag] for flag in result["risk_flags"]}


def _did_status_bullet(result: dict[str, Any]) -> str:
    effect = result["effect"]
    warnings = _did_warnings(result)
    warnings.pop("pre_trend_untested", None)  # reported under Data quality
    notes = "; ".join(f"{text} (`{flag}`)" for flag, text in warnings.items())
    if "pre_trend_violation" in warnings or "zero_variance" in warnings:
        return f"- **Status**: Warning — {notes}."
    if effect["significant"]:
        direction = "positive" if effect["estimate"] > 0 else "negative"
        verdict = f"Statistically significant {direction} effect"
    else:
        verdict = "Inconclusive — the effect is not statistically significant"
    if warnings:
        return f"- **Status**: {verdict}, with a warning — {notes}."
    return f"- **Status**: {verdict}."


def _did_executive_summary_lines(result: dict[str, Any]) -> list[str]:
    effect, panel, pre_trend = result["effect"], result["panel"], result["pre_trend"]
    estimate = _fmt_did(effect["estimate"], signed=True)
    if effect["ci_low"] is None:
        interval = "no confidence interval"
    else:
        interval = (
            f"{_did_confidence(result['alpha'])} confidence interval: "
            f"{_fmt_did(effect['ci_low'], signed=True)} to "
            f"{_fmt_did(effect['ci_high'], signed=True)}"
        )
    if effect["relative_lift"] is None:
        relative = "relative lift unavailable because the counterfactual mean is not positive"
    else:
        relative = f"{_fmt_exec_rel(effect['relative_lift'])} relative"

    if effect["p_value"] is None:
        evidence = f"No t statistic or p-value (df = {effect['df']:.2f})."
    else:
        evidence = (
            f"t = {effect['t_statistic']:.4g}, df = {effect['df']:.2f}, "
            f"{_fmt_exec_p_expr('p', effect['p_value'])} vs alpha = {result['alpha']:g} "
            "(cluster-robust by unit, CR2)."
        )

    trend = {
        "passed": "pre-trend check passed",
        "failed": "pre-trend check failed",
        "not_testable": "pre-trend check not testable",
        "not_applicable": "pre-trend check not applicable to a switchback",
    }[pre_trend["status"]]
    if pre_trend["p_value"] is not None:
        trend += f" ({_fmt_exec_p_expr('p', pre_trend['p_value'])})"
    flags = ", ".join(f"`{flag}`" for flag in result["risk_flags"])
    quality = (
        f"{panel['n_units']} units x {panel['n_periods']} periods "
        f"({panel['n_ever_treated_units']} ever treated, "
        f"{panel['n_never_treated_units']} never treated); {trend}; "
        f"{f'risk flags: {flags}' if flags else 'no risk flags'}"
    )
    return [
        "## Executive Summary",
        _did_status_bullet(result),
        f"- **Effect**: {estimate} per unit-period ({interval}; {relative}).",
        f"- **Evidence**: {evidence}",
        f"- **Data quality**: {quality}.",
    ]


def _did_detectable_trend_lines(pre_trend: dict[str, Any]) -> list[str]:
    if pre_trend["minimum_detectable_slope"] is None:
        return []
    return [
        f"The pre-trend slope test is estimated to miss a linear trend of "
        f"{_fmt_did(pre_trend['minimum_detectable_slope'])} per average pre-period step "
        f"{1.0 - pre_trend['minimum_detectable_slope_power']:.0%} of the time (at level "
        f"{pre_trend['minimum_detectable_slope_alpha']:g}), and a trend of that size that "
        "continued after launch would bias this estimate by "
        f"{_fmt_did(pre_trend['effect_bias_at_minimum_detectable_slope'])}, up or down. "
        "With few units the real miss rate is higher.",
        "",
    ]


def render_did_report(result: dict[str, Any]) -> str:
    """Markdown report for an ``abwise did`` result."""
    effect, panel, pre_trend = result["effect"], result["panel"], result["pre_trend"]
    interval = "n/a"
    if effect["ci_low"] is not None:
        interval = f"[{_fmt_did(effect['ci_low'])}, {_fmt_did(effect['ci_high'])}]"
    rows = [
        ("Estimate (per unit-period)", _fmt_did(effect["estimate"])),
        ("Counterfactual mean", _fmt_did(effect["counterfactual_mean"])),
        ("Treated mean", _fmt_did(effect["treated_mean"])),
        ("Relative lift", _fmt_pct(effect["relative_lift"])),
        ("CR2 standard error", _fmt_did(effect["standard_error"])),
        ("Degrees of freedom", _fmt_float(effect["df"], 2)),
        ("t statistic", _fmt_did(effect["t_statistic"])),
        ("p-value", _fmt_did(effect["p_value"])),
        (f"{_did_confidence(result['alpha'])} confidence interval", interval),
        ("Significant", f"`{effect['significant']}`"),
    ]
    n_pre = pre_trend["n_pre_periods"]
    loo = result["leave_one_out"]
    loo_range = "n/a"
    if loo["estimate_min"] is not None:
        loo_range = f"{_fmt_did(loo['estimate_min'])} to {_fmt_did(loo['estimate_max'])}"
    loo_influential = "n/a"
    if loo["most_influential_unit"] is not None:
        loo_influential = (
            f"`{loo['most_influential_unit']}` "
            f"(estimate without it: {_fmt_did(loo['estimate_without_most_influential'])})"
        )
    skipped = ", ".join(f"`{unit}`" for unit in loo["skipped_units"]) or "none"
    warnings = _did_warnings(result)
    lines = [
        "# Difference-in-Differences Report",
        "",
        *_did_executive_summary_lines(result),
        "",
        "## Panel Summary",
        f"- Design: `{result['design']}`",
        f"- Units: {panel['n_units']} ({panel['n_ever_treated_units']} ever treated, "
        f"{panel['n_never_treated_units']} never treated)",
        f"- Periods: {panel['n_periods']}",
        f"- Observations: {panel['n_observations']} ({panel['n_treated_observations']} treated)",
        f"- Window: `{panel['first_period']}` to `{panel['last_period']}`",
        f"- Treatment start: `{panel['treatment_start'] or 'n/a'}`",
        f"- TWFE negative weight share: {_fmt_pct(panel['negative_weight_share'])}",
        "",
        "## Treatment Effect",
        "| Quantity | Value |",
        "| --- | --- |",
        *(f"| {name} | {value} |" for name, value in rows),
        "",
        *_did_detectable_trend_lines(pre_trend),
        "## Pre-Trend Check",
        f"- Status: `{pre_trend['status']}`",
        f"- Pre-periods: {'n/a' if n_pre is None else n_pre}",
        f"- Slope difference (per average pre-period step): {_fmt_did(pre_trend['slope_difference'])}",
        f"- Slope p-value: {_fmt_did(pre_trend['slope_p_value'])}",
        f"- Joint p-value: {_fmt_did(pre_trend['joint_p_value'])}",
        f"- Adjusted p-value: {_fmt_did(pre_trend['p_value'])}",
        f"- Reason: {pre_trend['reason'] or 'n/a'}",
        "",
        "## Leave-One-Unit-Out",
        f"- Refits: {loo['n_refits']} (skipped: {skipped})",
        f"- Estimate range: {loo_range}",
        f"- Most influential unit: {loo_influential}",
        f"- Sign changes: `{loo['sign_changes']}`",
        f"- Significance changes: `{loo['significance_changes']}`",
        "",
        "## Risk Flags",
        *([f"- `{flag}`: {text}." for flag, text in warnings.items()] or ["None"]),
        "",
    ]
    return "\n".join(lines)

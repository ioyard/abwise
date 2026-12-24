"""What to do about each gating risk flag: ``next_steps`` in the ``analyze`` result."""

from __future__ import annotations

import shlex
from collections.abc import Collection, Sequence
from typing import Any

from .models import AnalysisInput

_RAMP_STEPS = (
    "look for the plan in the experiment's notes, config or ticket. If it gives the split or the "
    "steps, cite it and analyze only users first exposed after the last step, against the "
    "documented split, with a new --state file if you use one. The split change sets that window, "
    "not the outcomes, so it is not post hoc. Once the planned ramp is finished, you can instead "
    "run --method fixed over all phases, with one stratum per phase and the split live in it "
    "(strata[].expected_split, or expected_share= in an aggregated table's --columns). If there is "
    "no such plan and nobody can confirm one, still report the lift and interval for only those "
    "users, say what decision follows if the ramp was planned, and state that this is unconfirmed, "
    "because an unexplained step can be a bucketing bug. With no documented split, say that the "
    "overall SRM check could not be done: the default equal split is only an assumption, and the "
    "split seen in the same data is circular."
)

GATING_STEPS: dict[str, str] = {
    "srm_detected": (
        "Compare each arm's share of newly exposed users by day. If the shares move in one or more "
        f"clean steps between steady levels, {_RAMP_STEPS} In every other case, run abwise srm on "
        "one day or segment at a time to find where the shares go wrong, and fix the cause. Do not "
        "reweight the counts or pass a blended --expected-split."
    ),
    "stratum_srm_detected": (
        "Find the failed strata in stratified.strata[].srm (--validate-only leaves it out) and "
        "audit assignment and logging there. If the strata are periods and the shares move in "
        f"clean steps between them, {_RAMP_STEPS} Do not drop a stratum to clear the flag."
    ),
    "duplicate_units": (
        "Check that unit= is the id that was randomized. If a unit has several real rows, such as "
        "the members of an account or the sessions of a user, aggregate to one row per unit "
        "(numerator= and denominator= for a per-row rate). If the rows are copies made by a join "
        "or an export, remove the copies."
    ),
    "cross_arm_units": (
        "Find out how units got into more than one arm: assignment that changed between visits, "
        "ids that people share, or a wrong join. Fix the cause and export again. Drop these units "
        "only if the treatment cannot have caused the switch."
    ),
    "covariate_imbalance": (
        "Check when the covariate was measured. If it was before assignment, the arms held "
        "different users from the start, so audit randomization and keep the covariate. If it was "
        "after, the treatment may have changed it, so drop it and rerun."
    ),
    "covariate_leakage_suspected": (
        "Check that every CUPED covariate was measured before assignment. Drop any that was not, "
        "or that is the outcome itself, and rerun."
    ),
    "blank_outcome_imbalance": (
        "Find the column whose blank_outcome_check failed: in the full result, "
        "input_interpretation holds the outcome's check, and its metric_columns[] each "
        "guardrail's. Find out why its blanks differ across arms, such as a logging gap, crashes "
        "or a late join, then fix that and export again. Fill blanks with 0 only if a blank means "
        "zero. Do not drop the blank rows, or the guardrail, to clear the flag."
    ),
    "state_mismatch": (
        "Find out why the look needed --force. Then rerun the corrected cumulative totals with a "
        "new --state file and the old sequential_tau as --sequential-tau. Every later look in "
        "this state file stays flagged."
    ),
    "expected_split_changed": (
        "The pooled lift mixes the treatment effect with any drift between the phases before and "
        "after the split changed, even when SRM passes. Compare the expected_split of each look "
        f"in the state file with the rollout log. If the traffic split changed, {_RAMP_STEPS} If "
        "it never changed and a look was given the wrong weights, replay every look in order, "
        "with the right split and the same settings, into a new --state file. Every later look "
        "in this state file stays flagged."
    ),
    "control_inferred": (
        "Find out which arm is the control, then rerun with --control NAME, and with a new --state "
        "file if the recorded control is wrong. The first arm was only a guess, so do not name it "
        "without confirming it."
    ),
}

# The strata already carry their own splits, so a planned change between them raises neither flag.
_SPLIT_PER_STRATUM_STEPS = {
    "srm_detected": (
        "The check already allows for the split declared for each stratum, so a planned change "
        "between strata does not explain this. Compare each arm's share of newly exposed users by "
        "day within each stratum with its declared split, using abwise srm. If a declared split "
        "or a stratum's boundary does not match the rollout log, correct it from the log. "
        "Otherwise find where users are lost or added, and fix the cause. The loss can be too "
        "small to fail in any one stratum. Do not reweight the counts or fit the declared splits "
        "to them."
    ),
    "stratum_srm_detected": (
        "Find the failed strata in stratified.strata[].srm (--validate-only leaves it out). Check "
        "in the rollout log that each one's declared split was live for the whole stratum. If it "
        "was not, correct the split, or divide the stratum where the split changed. If it was, "
        "audit assignment and logging there. Do not fit the declared split to the counts or drop "
        "a stratum to clear the flag."
    ),
}

_BAYESIAN_STATE_MISMATCH = (
    "Confirm that a restatement, such as deduplication or bot filtering, explains the lower "
    "counts. If it does not, fix the export and rerun. The next look is compared with this "
    "look's counts."
)


def _srm_command(arms: Sequence[str]) -> str:
    users, weights = (
        shlex.quote(",".join(f"<{arm} {noun}>" for arm in arms)) for noun in ("users", "weight")
    )
    return f"abwise srm --visitors {users} --expected-split {weights}"


def next_steps(risk_flags: Collection[str], inp: AnalysisInput) -> list[dict[str, Any]]:
    """One entry per gating flag in ``risk_flags``, in ``GATING_STEPS`` order."""
    steps = dict(GATING_STEPS)
    if any(stratum.expected_split is not None for stratum in inp.strata):
        steps |= _SPLIT_PER_STRATUM_STEPS
    return [
        {
            "for": flag,
            "kind": "gating",
            "do": _BAYESIAN_STATE_MISMATCH
            if flag == "state_mismatch" and inp.method == "bayesian"
            else do,
            "command": _srm_command([v.name for v in inp.variants])
            if flag in {"srm_detected", "stratum_srm_detected"}
            else None,
        }
        for flag, do in steps.items()
        if flag in risk_flags
    ]

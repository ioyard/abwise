"""JSON Schema for ``abwise inspect`` output. Kept free of numpy so ``abwise schema`` stays fast."""

from __future__ import annotations

from typing import Any

from .did_schema import ABWISE_VERSION, _object
from .models import MAX_UNMAPPED_COLUMNS, SCHEMA_VERSION

_STATUSES = ["pass", "warn", "fail", "not_checked"]


def _field(kind: str | list[str], description: str, **extra: Any) -> dict[str, Any]:
    return {"type": kind, "description": description, **extra}


def _count(description: str, *, nullable: bool = False) -> dict[str, Any]:
    kind: str | list[str] = ["integer", "null"] if nullable else "integer"
    return _field(kind, description, minimum=0)


def _list(description: str, item: dict[str, Any]) -> dict[str, Any]:
    return _field("array", description, items=item)


def _collapse() -> dict[str, Any]:
    rate = _field(["number", "null"], "Share of those units with a nonzero outcome.")
    text = {"type": "string"}
    return _object(
        {
            "variant": text,
            "stratum": _field(["string", "null"], "Null means over all units."),
            "first_day": text,
            "last_day": text,
            "visitors": _count("The arm's units first exposed on those days."),
            "rate": rate,
            "other_arms_visitors": _count("The other arms' units on the same days."),
            "other_arms_rate": rate,
            "other_days_visitors": _count("The arm's units on the days not flagged."),
            "other_days_rate": rate,
        }
    )


_CHECKS: dict[str, tuple[str, dict[str, Any]]] = {
    "grain": (
        "What a row is. 'warn' when units have several rows, as in a user-day or event export: "
        "analyze reads each row as one unit, so aggregate first.",
        {
            "rows_are": {
                "type": "string",
                "enum": ["one_per_unit", "one_per_unit_and_day", "several_per_unit"],
            },
            "units_with_several_rows": _count("Units with more than one row."),
            "most_rows_for_a_unit": _count("The largest number of rows for one unit."),
        },
    ),
    "repeated_rows": (
        "Rows of a unit that equal another row in every column, mapped or not: the usual sign of "
        "a join fan-out. 'warn' when there are any.",
        {
            "repeated_rows": _count("Copies beyond the first of each row."),
            "units_affected": _count("Units with a repeated row."),
            "most_copies_of_a_row": _count("How often the most repeated row appears."),
            "example_rows": _list(
                "Row numbers of the first repeated row and its copies, at most 5. The header is "
                "row 1.",
                {"type": "integer"},
            ),
        },
    ),
    "events_before_exposure": (
        "Events dated before their unit's first exposure (the earliest exposed_at over its rows). "
        "'fail' when there are any.",
        {
            "compared_by": {
                "type": "string",
                "enum": ["time", "day"],
                "description": (
                    "'time' when both columns hold times of day, both with or both without a UTC "
                    "offset. Otherwise 'day', which cannot see an early event on the day of "
                    "exposure."
                ),
            },
            "events_compared": _count("Dated events of units with an exposure date."),
            "events_not_compared": _count("Dated events with no unit or no exposure date."),
            "events_before_exposure": _count("Events dated before the first exposure."),
            "units_affected": _count("Units with such an event."),
            "by_arm": _field(
                ["array", "null"],
                "Per arm; null when variant= is not mapped.",
                items=_object(
                    {
                        "variant": {"type": "string"},
                        "units": _count("Units in the arm."),
                        "units_with_early_events": _count("Those with an early event."),
                    }
                ),
            ),
        },
    ),
    "split_by_day": (
        "Whether the split between arms stays the same from one day of first exposure to the next, "
        "counting units. 'warn' for clean steps, 'fail' for an irregular drift. It does not know "
        "the planned split, so it does not replace the SRM check.",
        {
            "pattern": {
                "type": "string",
                "enum": ["steady", "clean_steps", "irregular"],
                "description": (
                    "'clean_steps' when the split moves and no arm's share goes both up and down, "
                    "as in a planned ramp. 'irregular' when a share comes back."
                ),
            },
            "phases": _list(
                "Runs of days with one split each, in order. The split first drifts on the "
                "first_day of the second.",
                _object(
                    {
                        "first_day": {"type": "string"},
                        "last_day": {"type": "string"},
                        "units": _count("Units first exposed in the phase."),
                        "shares": _field(
                            "object",
                            "Each arm's share of them.",
                            additionalProperties={"type": "number"},
                        ),
                    }
                ),
            ),
            "detectable_change": _field(
                "number",
                "Roughly the smallest change in the smallest arm's share, halfway through, that is "
                "found 80% of the time (0.05 is 5 points). 'not_checked' when it is no smaller "
                "than that share.",
            ),
            "units_left_out": _count("Units with no exposure date, no arm or two arms."),
        },
    ),
    "partial_last_day": (
        "Whether the last day in exposed_at and in event_at has under half of the usual units. "
        "'warn' when one does. Needs 7 earlier days. A short last day in event_at counts only if units "
        "were still first exposed on that day, since events run out once enrollment ends.",
        {
            "by_column": _list(
                "One entry per mapped date column.",
                _object(
                    {
                        "column": {"type": "string"},
                        "last_day": {"type": "string"},
                        "units": _count("Units first exposed, or with an event, on the last day."),
                        "usual_units": _field(
                            ["number", "null"],
                            "The fewest units expected from the days before; null with under 7.",
                        ),
                        "partial": _field(
                            ["boolean", "null"],
                            "Null when it cannot be told: too little data, or events after "
                            "the last exposure.",
                        ),
                    }
                ),
            )
        },
    ),
    "one_arm_outcome_collapse": (
        "Days of first exposure on which one arm's outcomes nearly vanish while the other arms' do "
        "not, over all units and within each stratum=. 'warn' when there are any. Broken tracking "
        "does this, and so does a real breakage in that arm. A blank outcome counts as none. On the most recent days, so does an "
        "arm that converts later, such as after a free trial.",
        {
            "cells_checked": _count(
                "Arm-days (and arm-days within a stratum) with enough outcomes for a total "
                "collapse to be flagged."
            ),
            "cells_not_checked": _count("Arm-days with too few outcomes to check. Not a pass."),
            "not_covered": _field(
                ["string", "null"],
                "What the check could not see, in words. If nothing was flagged, the status is "
                "then 'not_checked'.",
            ),
            "collapses": _list("One entry per run of flagged days.", _collapse()),
        },
    ),
}


def _check_schema(name: str, description: str, evidence: dict[str, Any]) -> dict[str, Any]:
    return {
        **_object(
            {
                "id": {"type": "string", "const": name},
                "status": {"type": "string", "enum": _STATUSES},
                "summary": _field("string", "What was found, in words."),
                "evidence": {
                    **_object(evidence),
                    "type": ["object", "null"],
                    "description": "Null when the check could not start.",
                },
                "fix": _field(["string", "null"], "What to do about it; null on 'pass'."),
            }
        ),
        "description": description,
    }


def build_inspect_output_schema() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"https://ioyard.dev/abwise/schemas/v{SCHEMA_VERSION}/inspect-output.json",
        "title": "abwise inspect output",
        "description": (
            f"Output JSON contract for 'abwise inspect' (schema_version {SCHEMA_VERSION}): data "
            "checks on a raw export, with no method and no inference."
        ),
        **_object(
            {
                "schema_version": {"type": "string", "const": SCHEMA_VERSION},
                "abwise_version": ABWISE_VERSION,
                "columns": _field(
                    "object",
                    "The header read for each role: those in --columns, or without it those "
                    "recognised by name.",
                    additionalProperties={"type": "string"},
                ),
                "unmapped_columns": _field(
                    "array",
                    f"Headers with no role, at most {MAX_UNMAPPED_COLUMNS}. Only repeated_rows "
                    "reads them.",
                    items={"type": "string"},
                    maxItems=MAX_UNMAPPED_COLUMNS,
                ),
                "unmapped_column_count": _count("How many headers have no role."),
                "data": _object(
                    {
                        "rows": _count("Data rows."),
                        "units": _count("Distinct units; null without unit=.", nullable=True),
                        "units_by_arm": _field(
                            ["object", "null"],
                            "Units in one arm only, per arm; null without unit= and variant=.",
                            additionalProperties={"type": "integer"},
                        ),
                        "units_in_two_arms": _count(
                            "Units whose rows name more than one arm. The checks by arm leave them "
                            "out.",
                            nullable=True,
                        ),
                        "rows_without_unit": _count("Rows with a blank unit.", nullable=True),
                        "rows_without_arm": _count("Rows with a blank arm.", nullable=True),
                    }
                ),
                "checks": _list(
                    "One entry per check, always in this order. 'fail': the data contradict a "
                    "working experiment. 'warn': a likely problem, or one that may be planned. "
                    "'not_checked': a column is missing or holds too little, which is not a pass.",
                    {"oneOf": [_check_schema(name, *spec) for name, spec in _CHECKS.items()]},
                ),
            }
        ),
    }

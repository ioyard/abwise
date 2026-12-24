"""Guardrails and secondary metrics that name columns of a row-level table."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from .connectors import ColumnMapping, _build_payload_from_row_level
from .models import METRIC_COLUMN_KEYS, RowMetricMomentsPayload, names_metric_column
from .parsing import SUPPORTED_METRICS
from .table import Table, UsageOptionError

_LABELS = {"guardrails": "Guardrail", "secondary_metrics": "Secondary metric"}
_KINDS = {"guardrails": "guardrail", "secondary_metrics": "secondary_metric"}


@dataclass(frozen=True)
class MetricColumns:
    """One entry of ``guardrails`` or ``secondary_metrics``, and the headers its values are in."""

    key: str
    index: int
    name: str
    metric: str
    headers: dict[str, str]

    @property
    def label(self) -> str:
        return f"{_LABELS[self.key]} {self.name!r}"


def parse_metric_columns(key: str, entries: Any) -> list[MetricColumns]:
    """The entries of the ``key`` list that name columns; the others are left to the parser."""
    if not isinstance(entries, list):
        return []
    parsed = []
    for index, entry in enumerate(entries):
        if not names_metric_column(entry):
            continue
        name, metric = entry.get("name"), entry.get("metric")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{key}[{index}]: 'name' must be a non-empty string.")
        where = f"{key}[{index}] ({name!r})"
        if not isinstance(metric, str) or metric not in SUPPORTED_METRICS:
            raise ValueError(
                f"{where}: 'metric' must be one of: {', '.join(sorted(SUPPORTED_METRICS))}; "
                f"got {metric!r}."
            )
        given = [field for field in ("variants", "control", "treatment") if field in entry]
        if given:
            raise ValueError(
                f"{where}: {', '.join(map(repr, given))} cannot be combined with a column, which "
                "already gives every arm's values."
            )
        needed = METRIC_COLUMN_KEYS[1:] if metric == "ratio" else METRIC_COLUMN_KEYS[:1]
        if {field for field in METRIC_COLUMN_KEYS if field in entry} != set(needed):
            raise ValueError(
                f"{where}: metric {metric!r} takes {' and '.join(map(repr, needed))}, and no "
                "other column."
            )
        headers = {}
        for field in needed:
            header = entry[field]
            if not isinstance(header, str) or not header.strip():
                raise ValueError(f"{where}: {field!r} must be a column header, got {header!r}.")
            headers[field] = header.strip()
        if len(set(headers.values())) < len(headers):
            raise ValueError(f"{where}: numerator_column and denominator_column must differ.")
        parsed.append(MetricColumns(key, index, name, metric, headers))
    return parsed


def with_metric_columns(
    mapping: ColumnMapping | None, metrics: Sequence[MetricColumns]
) -> ColumnMapping:
    """``mapping`` with the metrics' headers added, so that one read of the file covers both."""
    if mapping is None or mapping.shape != "row_level":
        raise UsageOptionError(
            f"{metrics[0].label} reads a column, which needs a row-level table (one row per unit) "
            "mapped by header: pass --columns variant=...,outcome=... (or numerator= and "
            "denominator=)."
        )
    roles = dict(mapping.roles)
    for metric in metrics:
        for field, header in metric.headers.items():
            for role in ("variant", "is_control"):
                if mapping.roles.get(role) == header:
                    raise UsageOptionError(
                        f"{metric.label}: {field} {header!r} is mapped as {role}= in --columns."
                    )
            if header not in roles.values():
                roles[f"{metric.key}[{metric.index}].{field}"] = header
    return replace(mapping, roles=roles)


def _metric_payload(table: Table, mapping: ColumnMapping, metric: MetricColumns) -> dict[str, Any]:
    if metric.metric == "conversion_rate":
        header = metric.headers["column"]
        if not table.columns[header].is_binary():
            raise UsageOptionError(
                f"{metric.label}: column {header!r} is not 0/1, which metric 'conversion_rate' "
                "needs. Use metric 'arpu' for its mean."
            )
    roles = {"variant": mapping.roles["variant"], **metric.headers}
    try:
        return _build_payload_from_row_level(
            table.select(roles), {"primary_metric": metric.metric}, tail_diagnostics=False
        )
    except ValueError as exc:
        raise ValueError(f"{metric.label}: {exc}") from exc


def fill_metric_columns(
    payload: dict[str, Any],
    table: Table,
    mapping: ColumnMapping,
    metrics: Sequence[MetricColumns],
    entries: dict[str, Any],
) -> None:
    """Put ``entries`` in ``payload`` with each column replaced by its per-arm ``variants``.

    ``entries`` holds the ``guardrails`` and ``secondary_metrics`` lists that ``metrics`` index.
    """
    filled = {key: list(entries[key]) for key in dict.fromkeys(m.key for m in metrics)}
    read = []
    moments = {}
    for metric in metrics:
        built = _metric_payload(table, mapping, metric)
        # The parser takes is_control from the primary metric's arms.
        unused = {"is_control", "conversions"} if metric.metric == "arpu" else {"is_control"}
        variants = [{k: v for k, v in row.items() if k not in unused} for row in built["variants"]]
        entry = filled[metric.key][metric.index]
        filled[metric.key][metric.index] = {
            **{k: v for k, v in entry.items() if k not in METRIC_COLUMN_KEYS},
            "variants": variants,
        }
        interpretation = built["input_interpretation"]
        for key in ("_arpu_row_moments", "_ratio_row_moments"):
            if key in interpretation:
                moments[metric.key, metric.index] = interpretation[key]
        blanks = {
            key: value
            for key, value in interpretation.items()
            if key in ("blank_outcomes", "blank_outcome_check")
        }
        read.append(
            {
                "kind": _KINDS[metric.key],
                "index": metric.index,
                "name": metric.name,
                **metric.headers,
                **blanks,
            }
        )
    payload.update(filled)
    payload["input_interpretation"] |= {
        "metric_columns": read,
        "_metric_row_moments": RowMetricMomentsPayload(moments),
    }

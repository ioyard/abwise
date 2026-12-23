"""Relative lift, zero-control detection, ratio moments, ROPE and non-inferiority helpers."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from typing import Any, NamedTuple

from .models import (
    ComparisonResult,
    NonInferiorityResult,
    RatioComponentLift,
    RatioComponents,
    RatioDenominatorLift,
    VariantInput,
)
from .parsing import _RATIO_FIELDS
from .stats import ratio_arm_mean_and_var, ratio_centred_sums, ratio_effective_clusters

_EPS = sys.float_info.epsilon


def _mean_rounding_error(n1: int, mean1: float, n2: int, mean2: float) -> float:
    """Bound on the rounding error of ``mean2 - mean1`` when each mean is ``sum / n``."""
    return (n1 + n2) * _EPS * max(abs(mean1), abs(mean2))


def _ratio_mean_and_var(variant: VariantInput) -> tuple[float, float]:
    """Ratio estimate and its Delta-method variance."""
    return ratio_arm_mean_and_var(variant, label=f"Variant {variant.name!r}")


# Slack on top of the n-ulp summation bound when deciding whether an arm's mean is 0 up to
# floating-point cancellation (0.1 + 0.2 - 0.3 = 5.55e-17).
_CONTROL_ZERO_ULPS = 16


def _unadjusted_control_mean(control: VariantInput, metric: str) -> float:
    if metric == "conversion_rate":
        return control.conversions / control.visitors
    if metric == "ratio":
        return float(control.numerator_sum or 0.0) / float(control.denominator_sum or 1.0)
    return float(control.revenue_sum or 0.0) / control.visitors


def _control_mean_is_zero(control: VariantInput, metric: str) -> bool:
    """Whether the unadjusted control mean is 0 up to summation rounding.

    Cauchy-Schwarz bounds the cancellation residue on the mean by ``n * eps * RMS``, which keeps
    the check unit-invariant.
    """
    if metric == "conversion_rate":
        return control.conversions == 0
    if metric == "quantile":
        return False
    n = control.visitors
    if metric == "ratio":
        total = float(control.numerator_sum or 0.0)
        sum_sq = float(control.numerator_sum_squares or 0.0)
    else:
        total = float(control.revenue_sum or 0.0)
        sum_sq = float(control.revenue_sum_squares or 0.0)
    if total == 0.0:
        return True
    if sum_sq <= 0.0:
        return False
    rms = math.sqrt(sum_sq) / math.sqrt(n)
    tol = min((n + _CONTROL_ZERO_ULPS) * _EPS, 0.5) * rms
    return abs(total / n) <= tol


def _relative(diff: float, control: float) -> float | None:
    if control == 0:
        return None
    rel = diff / abs(control)
    return rel if math.isfinite(rel) else None


def _relative_for_control(diff: float, control: VariantInput, metric: str) -> float | None:
    """``diff`` relative to ``|unadjusted control mean|``, or ``None`` when that is 0 up to
    rounding.
    """
    if _control_mean_is_zero(control, metric):
        return None
    return _relative(diff, _unadjusted_control_mean(control, metric))


def _ratio_components(control: VariantInput, treatment: VariantInput) -> RatioComponents:
    """Per-unit numerator and denominator means, with unpooled ``sqrt(s_c^2/n_c + s_t^2/n_t)``
    errors.
    """
    arms = []
    for v in (control, treatment):
        n = v.visitors
        sums = [float(getattr(v, f)) for f in _RATIO_FIELDS]
        s_yy, s_xx, _ = ratio_centred_sums(v, label=f"Variant {v.name!r}")
        arms.append(((sums[0] / n, s_yy / (n - 1) / n), (sums[2] / n, s_xx / (n - 1) / n)))
    (c_num, c_den), (t_num, t_den) = arms

    def lift(
        c: tuple[float, float], t: tuple[float, float], rel: float | None
    ) -> RatioComponentLift:
        return RatioComponentLift(
            control_mean=c[0],
            treatment_mean=t[0],
            absolute_lift=t[0] - c[0],
            relative_lift=rel,
            standard_error=math.sqrt(c[1] + t[1]),
        )

    num_rel = (
        None
        if _control_mean_is_zero(control, "ratio")
        else _relative(t_num[0] - c_num[0], c_num[0])
    )
    den = lift(c_den, t_den, _relative(t_den[0] - c_den[0], c_den[0]))
    return RatioComponents(
        numerator=lift(c_num, t_num, num_rel),
        denominator=RatioDenominatorLift(
            **vars(den),
            control_effective_clusters=ratio_effective_clusters(
                control, label=f"Variant {control.name!r}"
            ),
            treatment_effective_clusters=ratio_effective_clusters(
                treatment, label=f"Variant {treatment.name!r}"
            ),
        ),
    )


def _relative_interval(
    control: VariantInput,
    metric: str,
    absolute: tuple[float | None, float | None],
    den: float,
    denom_var: float,
    fieller: tuple[float, float] | None,
) -> tuple[float | None, float | None]:
    """Interval for ``absolute_lift / |unadjusted control mean|``, or ``(None, None)``.

    ``fieller`` is the interval for ``absolute_lift / den``, ``None`` when unbounded.
    """
    low, high = absolute
    if low is None or high is None or _control_mean_is_zero(control, metric):
        return None, None
    if denom_var <= 0.0:
        bounds: tuple[float, float] | None = (low / abs(den), high / abs(den))
    else:
        bounds = fieller
        if bounds is not None and den < 0.0:
            bounds = (-bounds[1], -bounds[0])
    if bounds is None or not all(math.isfinite(b) for b in bounds):
        return None, None
    if metric == "conversion_rate":
        # A rate cannot fall by more than 100%; cutting the set there keeps its coverage.
        bounds = (max(bounds[0], -1.0), max(bounds[1], -1.0))
    return bounds


def _comparison(
    control: VariantInput,
    treatment: VariantInput,
    metric: str,
    control_rate: float,
    treatment_rate: float,
    **stats: Any,
) -> ComparisonResult:
    diff = treatment_rate - control_rate
    if "relative_lift" not in stats:
        stats["relative_lift"] = (
            _relative(diff, control_rate)
            if metric == "quantile"
            else _relative_for_control(diff, control, metric)
        )
    if metric == "ratio":
        stats.setdefault("ratio_components", _ratio_components(control, treatment))
    return ComparisonResult(
        treatment=treatment.name,
        control=control.name,
        metric=metric,
        control_rate=control_rate,
        treatment_rate=treatment_rate,
        absolute_lift=diff,
        **stats,
    )


class RopeSide(NamedTuple):
    """The side of the ROPE a treatment has to clear to ship."""

    cleared: str
    lost: str
    bound: str
    beyond: str
    move: str
    index: int
    sign: float

    def estimate_clears(self, estimate: float, rope: Sequence[float]) -> bool:
        return self.sign * estimate >= self.sign * rope[self.index]

    @property
    def ruled_out(self) -> frozenset[str]:
        """Statuses whose interval holds no meaningful improvement."""
        return frozenset({"equivalent", "futile", self.lost})


_ROPE_HIGH = RopeSide("above_rope", "below_rope", "upper", "above", "lift", 1, 1.0)
_ROPE_LOW = RopeSide("below_rope", "above_rope", "lower", "below", "drop", 0, -1.0)


def rope_side(*, lower_is_better: bool) -> RopeSide:
    return _ROPE_LOW if lower_is_better else _ROPE_HIGH


def classify_rope_status(
    comp: ComparisonResult,
    *,
    rope: tuple[float, float] | None,
    relative_rope: tuple[float, float] | None,
    lower_is_better: bool = False,
) -> str | None:
    """Classify a comparison's interval against a configured absolute or relative ROPE."""
    if rope is None and relative_rope is None:
        return None
    if rope is not None:
        low, high = rope
        ci_low, ci_high = comp.ci_low, comp.ci_high
    else:
        assert relative_rope is not None
        low, high = relative_rope
        ci_low, ci_high = comp.relative_ci_low, comp.relative_ci_high
    if ci_low is None or ci_high is None or not (math.isfinite(ci_low) and math.isfinite(ci_high)):
        return "undefined"
    if ci_low > high:
        return "above_rope"
    if ci_high < low:
        return "below_rope"
    if ci_low >= low and ci_high <= high:
        return "equivalent"
    ruled_out = ci_low >= low if lower_is_better else ci_high <= high
    return "futile" if ruled_out else "inconclusive"


def attach_rope_status(
    comparisons: list[ComparisonResult],
    *,
    rope: tuple[float, float] | None,
    relative_rope: tuple[float, float] | None,
    lower_is_better: bool = False,
) -> list[ComparisonResult]:
    """Populate ``rope_status`` on each comparison in place and return the list."""
    if rope is None and relative_rope is None:
        return comparisons
    for comp in comparisons:
        comp.rope_status = classify_rope_status(
            comp, rope=rope, relative_rope=relative_rope, lower_is_better=lower_is_better
        )
    return comparisons


def attach_non_inferiority(
    comparisons: list[ComparisonResult], margin: float | None, *, lower_is_better: bool = False
) -> None:
    """Set ``non_inferiority`` on each comparison in place.

    The relative interval is at ``1 - alpha_per_comparison``, so reading one bound against the
    margin is a one-sided test at half of ``alpha_per_comparison``.
    """
    if margin is None:
        return
    for comp in comparisons:
        bound = comp.relative_ci_high if lower_is_better else comp.relative_ci_low
        if bound is None:
            comp.non_inferiority = NonInferiorityResult(
                margin=margin,
                deciding_bound=None,
                non_inferior=None,
                null_reason=comp.null_reason
                or "no finite relative interval to decide on (for example a control mean of 0, "
                "or a control interval that contains 0)",
            )
            continue
        comp.non_inferiority = NonInferiorityResult(
            margin=margin,
            deciding_bound=bound,
            non_inferior=bound < margin if lower_is_better else bound > -margin,
        )

"""Group-sequential boundaries from a Lan-DeMets (1983) alpha-spending function.

Each ``c_k`` solves P(|Z_j| < c_j for j < k, |Z_k| >= c_k) = alpha(t_k) - alpha(t_{k-1}) under
H0, by the recursive integration of Armitage, McPherson & Rowe (1969).
"""

from __future__ import annotations

import itertools
import json
import math
import shlex
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from fractions import Fraction
from statistics import NormalDist
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np

from .comparison import classify_rope_status
from .models import DecisionPolicy
from .planning import (
    DurationPlan,
    _msprt_conversion_variances,
    _validate_target_power,
    allocate_split,
)
from .state import (
    _ARM_FIELDS,
    _CONFIG_FIELDS,
    _COUNT_ARM_FIELDS,
    _CUPED_SETTINGS_FIELDS,
    _LOOK_OPTIONAL,
    _OPTIONAL,
    COUNT_FIELDS,
    EXPECTED_SPLIT,
    PRIMARY_DIRECTION,
    STATE_SCHEMA_VERSION,
    STOPPED_ARMS,
    LookHistory,
    StateError,
    _count,
    _cuped_settings,
    _identity_problem,
    _is_int,
    _is_number,
    _is_str_list,
    _srm_failed,
    _srm_fields_problem,
    _uses_cuped,
    _winsorization,
    _winsorization_problem,
    direction_problem,
    expected_shares,
    intersect_intervals,
    require_ledger,
    srm_record,
    stopped_arms_problem,
)

if TYPE_CHECKING:
    from .models import AnalysisInput, AnalysisResult, ComparisonResult

SPENDING_FUNCTIONS = ("obrien-fleming", "pocock")

# Grid density of Jennison & Turnbull (2000, section 19.2.1), who report r = 16 accurate to
# about 1e-6 in the error probabilities.
_GRID_R = 32
# The smallest (t_k - t_{k-1}) / t_k. Below it the transition density between looks is too
# narrow to integrate on a grid of practical size.
MIN_INFORMATION_STEP = 1e-3
LATE_FIRST_LOOK = 0.8
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
# Where _log_upper_tail switches from erfc to the asymptotic series. erfc is still accurate
# here, and the series truncated after its x^-10 term is within 10395 x^-12 (2e-14) relative.
_ASYMPTOTIC_TAIL_FROM = 30.0
# Beyond |z| = 38 the normal tail underflows to 0, so no boundary after the first look is larger.
_MAX_CRITICAL = 38.0


def alpha_spent(t: float, alpha: float, spending: str) -> float:
    """Cumulative two-sided type I error the spending function allows by information ``t``.

    ``obrien-fleming``: ``2 (2 - 2 Phi(z_{1 - alpha/4} / sqrt(t)))``. ``pocock``:
    ``alpha log(1 + (e - 1) t)`` (Lan & DeMets 1983).
    """
    return alpha if t >= 1.0 else math.exp(_log_alpha_spent(t, alpha, spending))


def _log_alpha_spent(t: float, alpha: float, spending: str) -> float:
    """``log(alpha_spent(t, alpha, spending))``, finite where ``alpha_spent`` underflows to 0."""
    if t <= 0.0:
        return -math.inf
    if t >= 1.0:
        return math.log(alpha)
    if spending == "obrien-fleming":
        z = -NormalDist().inv_cdf(alpha / 4.0)
        return math.log(4.0) + float(_log_upper_tail(np.array([z / math.sqrt(t)]))[0])
    if spending == "pocock":
        return math.log(alpha) + math.log(math.log1p((math.e - 1.0) * t))
    raise ValueError(f"spending must be one of {', '.join(SPENDING_FUNCTIONS)}, got {spending!r}.")


def _upper_tail(x: np.ndarray) -> np.ndarray:
    """``1 - Phi(x)`` elementwise, accurate in both tails until it underflows near ``x = 38``."""
    return np.array([0.5 * math.erfc(v / math.sqrt(2.0)) for v in x.ravel()]).reshape(x.shape)


def _log_upper_tail(x: np.ndarray) -> np.ndarray:
    """``log(1 - Phi(x))`` elementwise, finite for every finite ``x``.

    Past ``_ASYMPTOTIC_TAIL_FROM`` it is the asymptotic series of Abramowitz & Stegun 26.2.12.
    """
    # Below 0 the tail is near 1, so take log1p of the other tail, 1 - Phi(|x|).
    tail = _upper_tail(np.abs(x))
    with np.errstate(divide="ignore"):
        out = np.where(x < 0.0, np.log1p(-tail), np.log(tail))
    far = x > _ASYMPTOTIC_TAIL_FROM
    if far.any():
        v = x[far]
        w = 1.0 / (v * v)
        series = 1.0 + w * (-1.0 + w * (3.0 + w * (-15.0 + w * (105.0 - 945.0 * w))))
        out[far] = -0.5 * v * v - np.log(v) - _LOG_SQRT_2PI + np.log(series)
    return out


def _grid_density(fractions: Sequence[float]) -> int:
    """The grid parameter ``r`` that resolves every transition between ``fractions``.

    Keeps the central spacing ``3 / (2 r)`` below a third of the narrowest transition's standard
    deviation, ``sqrt((t_k - t_{k-1}) / t_k)``.
    """
    narrowest = min(
        (math.sqrt((t - prev) / t) for prev, t in itertools.pairwise(fractions)), default=1.0
    )
    return max(_GRID_R, math.ceil(4.5 / narrowest))


def _grid(mean: float, low: float, high: float, r: int) -> tuple[np.ndarray, np.ndarray]:
    """Simpson points and weights over ``(low, high)``, centred on ``mean``.

    Jennison & Turnbull (2000, section 19.2.1). A boundary past the grid's span is not a point:
    a panel stretched to it would multiply the edge density by its width.
    """
    i = np.arange(1, 6 * r, dtype=float)
    x = np.where(
        i < r,
        mean - 3.0 - 4.0 * np.log(r / i),
        np.where(
            i <= 5 * r,
            mean - 3.0 + 3.0 * (i - r) / (2.0 * r),
            mean + 3.0 + 4.0 * np.log(r / np.maximum(6 * r - i, 1.0)),
        ),
    )
    inside = x[(x > low) & (x < high)]
    ends = [v for v in (low, high) if x[0] < v < x[-1]]
    odd = np.unique(np.concatenate([inside, ends])) if ends else inside
    if odd.size < 2:
        odd = np.array([low, high])
    mids = 0.5 * (odd[:-1] + odd[1:])
    points = np.empty(2 * odd.size - 1)
    points[0::2], points[1::2] = odd, mids
    widths = odd[1:] - odd[:-1]
    weights = np.zeros_like(points)
    weights[0:-1:2] += widths / 6.0
    weights[2::2] += widths / 6.0
    weights[1::2] = 4.0 * widths / 6.0
    return points, weights


class _Recursion:
    """The density of ``Z_k`` on the continuation region, look by look.

    ``drift`` is ``theta sqrt(I_max)``: ``Z_k`` has mean ``drift sqrt(t_k)`` (0 under H0).
    """

    def __init__(self, drift: float = 0.0, r: int = _GRID_R) -> None:
        self.drift = drift
        self.r = r
        self.t_prev = 0.0
        self.points: np.ndarray | None = None
        self.mass: np.ndarray | None = None  # weight times density at each point

    def crossing(self, t: float, critical: float) -> tuple[float, float]:
        """P(stopped at no earlier look, Z at ``t`` >= ``critical``), and the same <= -critical."""
        if not math.isfinite(critical):
            return 0.0, 0.0
        if self.points is None:
            mean = self.drift * math.sqrt(t)
            upper = _upper_tail(np.array([critical - mean]))[0]
            lower = _upper_tail(np.array([critical + mean]))[0]
            return float(upper), float(lower)
        assert self.mass is not None
        dt = t - self.t_prev
        shift = self.points * math.sqrt(self.t_prev) + self.drift * dt
        sd = math.sqrt(dt)
        cut = critical * math.sqrt(t)
        upper = float(self.mass @ _upper_tail((cut - shift) / sd))
        lower = float(self.mass @ _upper_tail((cut + shift) / sd))
        return upper, lower

    def log_crossing(self, t: float, critical: float) -> float:
        """``log`` of the sum of ``crossing``'s two probabilities, a closed form at the first look."""
        if self.points is None and math.isfinite(critical):
            mean = self.drift * math.sqrt(t)
            tails = _log_upper_tail(np.array([critical - mean, critical + mean]))
            return float(np.logaddexp(tails[0], tails[1]))
        upper, lower = self.crossing(t, critical)
        spent = upper + lower
        return math.log(spent) if spent > 0.0 else -math.inf

    def advance(self, t: float, critical: float) -> None:
        """Move to the look at ``t``, continuing where ``|Z| < critical``."""
        points, weights = _grid(self.drift * math.sqrt(t), -critical, critical, self.r)
        if self.points is None:
            density = _INV_SQRT_2PI * np.exp(-0.5 * (points - self.drift * math.sqrt(t)) ** 2)
        else:
            assert self.mass is not None
            dt = t - self.t_prev
            sd = math.sqrt(dt)
            u = (
                points[:, None] * math.sqrt(t)
                - self.points[None, :] * math.sqrt(self.t_prev)
                - self.drift * dt
            ) / sd
            density = (math.sqrt(t) / sd) * _INV_SQRT_2PI * (np.exp(-0.5 * u * u) @ self.mass)
        self.points, self.mass, self.t_prev = points, weights * density, t


def _bracketed_root(
    f: Callable[[float], float], low: float, high: float, tol: float
) -> tuple[float, float]:
    """Shrink ``[low, high]``, where ``f(low) > 0 >= f(high)``, to width ``tol`` around a root.

    The Illinois variant of false position, with bisection wherever ``f`` is infinite.
    """
    f_low, f_high = f(low), f(high)
    side = 0
    for _ in range(200):
        if high - low <= tol:
            break
        if math.isfinite(f_low) and math.isfinite(f_high) and f_low != f_high:
            mid = high - f_high * (high - low) / (f_high - f_low)
            if not low < mid < high:
                mid = 0.5 * (low + high)
        else:
            mid = 0.5 * (low + high)
        f_mid = f(mid)
        if f_mid > 0.0:
            low, f_low = mid, f_mid
            if side == 1:
                f_high *= 0.5
            side = 1
        else:
            high, f_high = mid, f_mid
            if side == -1:
                f_low *= 0.5
            side = -1
    return low, high


def _solve_critical(recursion: _Recursion, t: float, log_target: float) -> float:
    """The ``c`` at which the two-sided crossing probability at ``t`` is ``exp(log_target)``.

    In logs: an early O'Brien-Fleming look can spend less than the smallest float.
    """
    first = recursion.points is None
    if log_target == -math.inf or (not first and math.exp(log_target) == 0.0):
        return math.inf

    def excess(c: float) -> float:
        return recursion.log_crossing(t, c) - log_target

    if excess(0.0) <= 0.0:
        return 0.0
    high = _MAX_CRITICAL
    while excess(high) > 0.0:
        if not first:
            return _MAX_CRITICAL
        high *= 2.0
    low, high = _bracketed_root(excess, 0.0, high, 1e-10)
    return 0.5 * (low + high)


def _log_increment(log_now: float, log_before: float) -> float:
    """``log(exp(log_now) - exp(log_before))``, ``-inf`` when nothing is added."""
    if log_now <= log_before:
        return -math.inf
    return log_now + math.log1p(-math.exp(log_before - log_now))


def boundaries(
    fractions: Sequence[float], alpha: float, spending: str, *, final: bool = False
) -> tuple[list[float], list[float]]:
    """Two-sided critical values at information ``fractions``, and the cumulative alpha spent.

    ``fractions`` must increase strictly from above 0. ``final`` makes the last look spend the
    rest of ``alpha``. A look with nothing to spend gets ``inf``.
    """
    _check_fractions(fractions)
    recursion = _Recursion(r=_grid_density(fractions))
    critical: list[float] = []
    cumulative: list[float] = []
    log_before = -math.inf
    for k, t in enumerate(fractions):
        time = 1.0 if final and k == len(fractions) - 1 else min(t, 1.0)
        log_spent = _log_alpha_spent(time, alpha, spending)
        c = _solve_critical(recursion, t, _log_increment(log_spent, log_before))
        critical.append(c)
        cumulative.append(alpha_spent(time, alpha, spending))
        recursion.advance(t, c)
        log_before = log_spent
    return critical, cumulative


def crossing_probabilities(
    fractions: Sequence[float], critical: Sequence[float], drift: float = 0.0
) -> list[tuple[float, float]]:
    """P(first crossing at look k, above ``c_k``) and P(first crossing at k, below ``-c_k``)."""
    _check_fractions(fractions)
    recursion = _Recursion(drift, _grid_density(fractions))
    out = []
    for t, c in zip(fractions, critical, strict=True):
        out.append(recursion.crossing(t, c))
        recursion.advance(t, c)
    return out


def drift_for_power(fractions: Sequence[float], critical: Sequence[float], power: float) -> float:
    """The drift at which the boundaries reject above with probability ``power``.

    The maximum sample size is ``(drift / (z_{1-alpha/2} + z_power))^2`` times the fixed one
    (Jennison & Turnbull 2000, chapter 2).
    """

    def shortfall(drift: float) -> float:
        return power - sum(up for up, _ in crossing_probabilities(fractions, critical, drift))

    high = 1.0
    while shortfall(high) > 0.0:
        high *= 2.0
    low, high = _bracketed_root(shortfall, 0.0, high, 1e-10)
    return 0.5 * (low + high)


_P_FLOOR = 1e-300


def repeated_p_value(
    fractions: Sequence[float],
    z: float,
    alpha: float,
    critical: float,
    spending: str,
    *,
    final: bool = False,
) -> float:
    """The smallest level at which the boundaries over ``fractions`` reject ``z`` at the last
    (Jennison & Turnbull 2000, section 9.1). ``critical`` is the boundary at ``alpha``.
    """
    z = abs(z)

    def margin(log_level: float) -> float:
        """Positive while the boundary at ``exp(log_level)`` does not reject ``z``."""
        return boundaries(fractions, math.exp(log_level), spending, final=final)[0][-1] - z

    crossed = z >= critical
    if crossed:
        low, high = math.log(_P_FLOOR), math.log(alpha)
        if margin(low) <= 0.0:
            return _P_FLOOR
    else:
        low, high = math.log(alpha), 0.0
        if margin(high) > 0.0:
            return 1.0
    # exp(log(alpha)) need not be alpha, so the side of alpha is pinned to the decision.
    p = math.exp(_bracketed_root(margin, low, high, 1e-6)[1])
    return min(p, alpha) if crossed else max(p, math.nextafter(alpha, 1.0))


def _power_design(
    fractions: Sequence[float], critical: Sequence[float], power: float, scale: float = 1.0
) -> tuple[float, float]:
    """The drift that reaches ``power``, and the expected stopping fraction at that drift.

    ``scale`` is ``sd_true / se_test``, so the test rejects when ``|W| >= c / scale``.
    """
    scaled = [c / scale for c in critical]
    drift = drift_for_power(fractions, scaled, power)
    stops = [up + low for up, low in crossing_probabilities(fractions, scaled, drift)]
    expected = sum(p * t for p, t in zip(stops, fractions, strict=True)) + (1.0 - sum(stops))
    return drift, expected


def group_sequential_duration(
    fixed: DurationPlan, *, looks: int, spending: str, daily_total_traffic: int
) -> DurationPlan:
    """The maximum sample size of a group-sequential test with ``looks`` equal looks.

    ARPU plans scale the ``fixed`` one by ``R`` (Jennison & Turnbull 2000, chapter 2). Conversion
    plans are solved for the analysis statistic, whose SE is the larger of pooled and unpooled
    (unpooled only with CUPED).
    """
    if isinstance(looks, bool) or not isinstance(looks, int) or not 1 <= looks <= MAX_LOOKS:
        raise ValueError(f"looks must be a whole number from 1 to {MAX_LOOKS}, got {looks!r}.")
    if spending not in SPENDING_FUNCTIONS:
        raise ValueError(
            f"spending must be one of {', '.join(SPENDING_FUNCTIONS)}, got {spending!r}."
        )
    assert fixed.n_per_variant is not None and fixed.n_total is not None
    alpha = fixed.diagnostics["alpha_per_comparison"]
    power = fixed.assumptions["power"]
    _validate_target_power(power, alpha)
    fractions = [k / looks for k in range(1, looks + 1)]
    critical, _ = boundaries(fractions, alpha, spending)
    proportions = fixed.assumptions.get("expected_split")
    n_variants = fixed.assumptions["n_variants"]
    if fixed.assumptions["metric"] == "conversion_rate":
        p1, p2 = fixed.diagnostics["p_control"], fixed.diagnostics["p_treatment"]
        r2 = fixed.assumptions.get("cuped_r_squared", 0.0)
        variance_factor = 1.0 - r2
        weights = (
            [(1.0, 1.0)] if proportions is None else [(proportions[0], p) for p in proportions[1:]]
        )
        required, expected = 0.0, 1.0
        for w_c, w_t in weights:
            v_test, v_true = _msprt_conversion_variances(p1, p2, w_c, w_t)
            if r2 > 0.0:  # CUPED tests on unpooled residual moments, never the pooled null
                v_test = v_true
            drift, stop = _power_design(fractions, critical, power, math.sqrt(v_true / v_test))
            n = drift**2 * v_true * variance_factor / (p2 - p1) ** 2
            if n > required:
                required, expected = n, stop
    else:
        drift, expected = _power_design(fractions, critical, power)
        z_fixed = NormalDist().inv_cdf(1.0 - alpha / 2.0) + NormalDist().inv_cdf(power)
        inflation = (drift / z_fixed) ** 2
        required = inflation * (fixed.n_per_variant if proportions is None else fixed.n_total)
    if proportions is None:
        n_per_variant = max(2, math.ceil(required))
        n_by_variant = [n_per_variant] * n_variants
        n_total = n_per_variant * n_variants
        estimated_days = n_per_variant / (daily_total_traffic / n_variants)
    else:
        n_by_variant = allocate_split(required, proportions)
        n_total = sum(n_by_variant)
        n_per_variant = n_by_variant[0]
        estimated_days = n_total / daily_total_traffic
    return DurationPlan(
        method=GROUP_SEQUENTIAL,
        estimated_days=estimated_days,
        n_per_variant=n_per_variant,
        n_by_variant=n_by_variant,
        n_total=n_total,
        assumptions={**fixed.assumptions, "looks": looks, "spending": spending},
        diagnostics={
            **fixed.diagnostics,
            "fixed_horizon_n_per_variant": fixed.n_per_variant,
            "fixed_horizon_n_total": fixed.n_total,
            "group_sequential_inflation": n_total / fixed.n_total,
            "critical_values": critical,
            "expected_n_total_at_mde": expected * n_total,
            "note": (
                "Maximum sample size for looks at equal fractions of n_total; pass n_total to "
                "'analyze --method group-sequential --max-n-total'. The test stops at the first "
                "look past its boundary, after expected_n_total_at_mde visitors on average when "
                "the true effect is the MDE."
            ),
        },
    )


def _check_fractions(fractions: Sequence[float]) -> None:
    previous = 0.0
    for t in fractions:
        if not (math.isfinite(t) and t > previous):
            raise ValueError(
                f"Information fractions must increase strictly from above 0, got {list(fractions)}."
            )
        if (t - previous) / t < MIN_INFORMATION_STEP:
            raise ValueError(
                f"Each look must add at least {MIN_INFORMATION_STEP:.1%} of the information so "
                f"far, got {list(fractions)}."
            )
        previous = t


GROUP_SEQUENTIAL = "group-sequential"
DEFAULT_SPENDING = "obrien-fleming"
CORRECTIONS = ("none", "bonferroni")
MAX_LOOKS = 50
PLANNED_SPLIT = "planned_split"

_REQUIRED = (
    "state_schema_version",
    "method",
    *_CONFIG_FIELDS,
    "treatments",
    "spending",
    "max_n_total",
    "created_at",
    "looks",
)
_LOOK_FIELDS = ("look_number", "timestamp", "arms", "n_total", "final_look", "comparisons")
_COMPARISON_NUMBERS = {
    "information_fraction",
    "alpha_spent",
    "z",
    "repeated_p_value",
    "absolute_lift",
}
_COMPARISON_INTERVAL = {"ci_low", "ci_high", "running_ci_low", "running_ci_high"}
_COMPARISON_FIELDS = {
    *_COMPARISON_NUMBERS,
    *_COMPARISON_INTERVAL,
    "critical_value",
    "p_value",
    "significant",
}


def _information(visitors: Mapping[str, float], control: str, treatment: str) -> float:
    """A comparison's information in visitors, ``1 / (1/n_c + 1/n_t)`` (0 with an empty arm)."""
    n_c, n_t = visitors[control], visitors[treatment]
    return 0.0 if n_c <= 0 or n_t <= 0 else 1.0 / (1.0 / n_c + 1.0 / n_t)


def information_fractions(
    looks: Sequence[dict[str, int]],
    control: str,
    treatment: str,
    max_n_total: int,
    planned_split: Mapping[str, float] | None = None,
) -> list[float]:
    """Each look's information fraction for one comparison, from its visitors per arm.

    Information is ``1 / (1/n_c + 1/n_t)``, over what ``max_n_total`` visitors would give at
    ``planned_split`` (default: the first look's split).
    """
    if planned_split is None:
        first = looks[0]
        planned = _information(first, control, treatment) * max_n_total / sum(first.values())
    else:
        shares = _shares(planned_split)
        visitors = {arm: float(share * max_n_total) for arm, share in shares.items()}
        planned = _information(visitors, control, treatment)
    return [_information(arms, control, treatment) / planned for arms in looks]


def planned_maximum(split: Mapping[str, float], arms: Iterable[str], max_n_total: int) -> int:
    """The planned maximum visitors across ``arms``: their share of ``max_n_total`` at ``split``."""
    shares = _shares(split)
    return math.ceil(max_n_total * sum(shares[arm] for arm in arms))


def _shares(split: Mapping[str, float]) -> dict[str, Fraction]:
    """Each arm's exact share, reading 0.1 as 1/10 so that rounding never adds a visitor."""
    weights = {arm: Fraction(str(weight)) for arm, weight in split.items()}
    total = sum(weights.values())
    return {arm: weight / total for arm, weight in weights.items()}


def _planned_split_problem(split: Any, arms: Sequence[str], max_n_total: int) -> str | None:
    """What is wrong with a planned split of ``max_n_total`` visitors over ``arms``, or None."""
    if not isinstance(split, dict) or set(split) != set(arms):
        return f"must give a weight to exactly {', '.join(arms)}"
    if not all(_is_number(weight) and weight > 0 for weight in split.values()):
        return "must have positive, finite weights"
    if min(_shares(split).values()) * max_n_total < 1:
        return f"must plan at least one of the {max_n_total} visitors for each arm"
    return None


def alpha_spent_early_look(fractions: Sequence[float], *, final: bool) -> int | None:
    """The 1-indexed look before the planned final one that spent the last of alpha, if any."""
    interim = fractions[:-1] if final else fractions
    return next((k for k, t in enumerate(interim, start=1) if t >= 1.0), None)


class Crossing(NamedTuple):
    look: int
    z: float
    critical_value: float
    repeated_p_value: float  # the smallest on this crossing's side, unadjusted
    overridden_look: int | None = None  # where an earlier gain crossed


def deciding_crossing(
    gs: dict[str, Any], comp: ComparisonResult, *, lower_is_better: bool
) -> Crossing | None:
    """The first crossing as a loss, else the first crossing, among the looks that count.

    A look crosses as a loss exactly when its repeated interval lies wholly on the harmful side.
    ``gs`` is this look's ``analysis_settings.group_sequential``.
    """
    first = gs["first_crossing_look"][comp.treatment] if comp.significant else None
    if first is None:
        return None
    looks = [
        Crossing(look["look_number"], row["z"], row["critical_value"], row["repeated_p_value"])
        for look in gs["previous_looks"][first - 1 :]
        for row in [look["comparisons"][comp.treatment]]
    ]
    critical, own_p = (gs[key][comp.treatment] for key in ("critical_values", "repeated_p_values"))
    looks.append(Crossing(gs["look_number"], comp.test_statistic or 0.0, critical, own_p))
    # When this look is the only crossing, it is reported even if its SRM check failed.
    looks = [x for x in looks if x.look not in gs["srm_failed_looks"]] or looks
    crossed = [x for x in looks if x.critical_value is not None and abs(x.z) >= x.critical_value]
    decided = next((x for x in crossed if (x.z > 0) == lower_is_better), crossed[0])
    return decided._replace(
        repeated_p_value=min(x.repeated_p_value for x in crossed if (x.z > 0) == (decided.z > 0)),
        overridden_look=None if decided is crossed[0] else crossed[0].look,
    )


def look_that_spent_alpha(gs: dict[str, Any], treatment: str) -> int | None:
    """The look before the planned final one that spent the last of ``treatment``'s alpha."""
    fractions = [
        *(look["comparisons"][treatment]["information_fraction"] for look in gs["previous_looks"]),
        gs["information_fractions"][treatment],
    ]
    return alpha_spent_early_look(fractions, final=gs["final_look"])


def at_look_that_spent_alpha(
    gs: dict[str, Any],
    comp: ComparisonResult,
    rope: tuple[float, float] | None,
    *,
    lower_is_better: bool,
) -> tuple[ComparisonResult, int | None]:
    """``comp`` with its last interval and ROPE status, and that look, once it has none now."""
    if rope is None or comp.rope_status != "undefined":
        return comp, None
    look = look_that_spent_alpha(gs, comp.treatment)
    if look is None or look == gs["look_number"] or look in gs["srm_failed_looks"]:
        return comp, None
    row = gs["previous_looks"][look - 1]["comparisons"][comp.treatment]
    comp = replace(comp, ci_low=row["ci_low"], ci_high=row["ci_high"])
    comp.rope_status = classify_rope_status(
        comp, rope=rope, relative_rope=None, lower_is_better=lower_is_better
    )
    return comp, look


class GroupSequentialHistory(LookHistory):
    """The looks of one group-sequential test, read from (and written to) ``path``."""

    def __init__(self, path: str, data: dict[str, Any] | None) -> None:
        self.path = path
        self._data = data
        self.mismatches: list[str] = []
        self.forced = False
        self.spending: str = DEFAULT_SPENDING if data is None else data["spending"]
        self.max_n_total: int | None = None if data is None else data["max_n_total"]
        self.planned_split: dict[str, float] | None = (data or {}).get(PLANNED_SPLIT)
        self.n_total = 0
        self.final = False
        self.alpha_level = 0.0
        self.fractions: dict[str, list[float]] = {}
        self.critical: dict[str, list[float]] = {}
        self.spent: dict[str, list[float]] = {}
        self._own_p: dict[str, float] = {}
        self._maximum = 0

    @staticmethod
    def _validate_data(data: Any, path: str) -> None:
        _validate(data, path)

    @property
    def compromised(self) -> bool:
        """Never: a group-sequential look cannot be forced past a mismatch."""
        return False

    @classmethod
    def open(
        cls,
        path: str,
        *,
        max_n_total: int | None,
        spending: str | None,
        planned_split: dict[str, float] | None = None,
    ) -> GroupSequentialHistory:
        """Read ``path``, or start the first look, which needs ``max_n_total``."""
        history = cls.load(path)
        assert isinstance(history, GroupSequentialHistory)
        if max_n_total is not None and (
            isinstance(max_n_total, bool) or not isinstance(max_n_total, int) or max_n_total < 2
        ):
            raise StateError(f"--max-n-total must be a whole number >= 2, got {max_n_total!r}.")
        if spending is not None and spending not in SPENDING_FUNCTIONS:
            raise StateError(
                f"--spending must be one of {', '.join(SPENDING_FUNCTIONS)}, got {spending!r}."
            )
        if history._data is None:
            if max_n_total is None:
                raise StateError(
                    "The first look of a group-sequential test needs --max-n-total: the planned "
                    "maximum number of visitors across all arms (n_total from 'abwise duration "
                    "--method group-sequential')."
                )
            history.max_n_total = max_n_total
            history.spending = spending or DEFAULT_SPENDING
            history.planned_split = planned_split
            return history
        for flag, given, recorded in (
            ("--max-n-total", max_n_total, history.max_n_total),
            ("--spending", spending, history.spending),
        ):
            if given is not None and given != recorded:
                raise StateError(
                    f"{flag} {given} does not match the {recorded} recorded in {path} at the "
                    "first look: the plan of a group-sequential test is fixed when it starts. "
                    f"Drop {flag}, or start a new state file for a new test."
                )
        recorded_split = history.planned_split
        if planned_split is not None:
            if recorded_split is None:
                problem = f"cannot be added: the test in {path} started without --planned-split"
            elif _shares(planned_split) != _shares(recorded_split):
                problem = f"does not match the {format_split(recorded_split)} recorded in {path}"
            else:
                return history
            raise StateError(
                f"--planned-split {format_split(planned_split)} {problem}, and the plan of a "
                "group-sequential test is fixed when it starts. Drop --planned-split, or start a "
                "new state file for a new test."
            )
        return history

    def _recorded_look(self, inp: AnalysisInput) -> dict[str, Any] | None:
        """Also a look recorded with ``--recommend`` the other way: it changes no number."""
        policies = (DecisionPolicy(), DecisionPolicy(enabled=True, source="decision_policy"))
        recorded = super()._recorded_look
        found = [recorded(replace(inp, decision_policy=policy)) for policy in policies]
        return max(filter(None, found), key=lambda look: look["look_number"], default=None)

    def check(self, inp: AnalysisInput, *, correction: str, force: bool) -> None:
        """Check this look continues the test, and set each comparison's fraction and boundary.

        There is no ``--force``: a boundary computed from a broken history controls nothing.
        """
        if force:
            raise StateError(
                "--force does not apply to --method group-sequential: its boundaries assume every "
                "look continues the same test."
            )
        if correction not in CORRECTIONS:
            raise ValueError(
                f"--method group-sequential supports the corrections {', '.join(CORRECTIONS)}, "
                f"not {correction!r}."
            )
        assert self.max_n_total is not None
        self._stop_arms(inp)

        def find_mismatches() -> list[str]:
            return self._config_mismatches(inp, correction) + self._count_mismatches(inp)

        self._rewind_if_replay(inp, find_mismatches)
        if self._data is not None:
            mismatches = find_mismatches()
            plan = f"--max-n-total {self.max_n_total} --spending {self.spending}"
            if self.planned_split:
                plan += f" --planned-split {shlex.quote(format_split(self.planned_split))}"
            self._reject_turned_direction(
                inp,
                mismatches,
                test="group-sequential test",
                route="The recommendation and the report depend on it. If "
                f"{inp.primary_direction} is right, replay every look in order into a new state "
                f"file with --primary-direction {inp.primary_direction} {plan}.",
            )
            if mismatches:
                fell = self._count_mismatches(inp, self.looks[-1:])
                self._reject_stale(inp, fell)
                listed = "\n".join(f"  - {m}" for m in mismatches)
                raise StateError(
                    f"This look does not continue the group-sequential test in {self.path} "
                    f"(look {self.look_number}):\n{listed}\n"
                    "Every look must analyze the cumulative data of the same experiment with the "
                    "same settings, or the boundaries no longer control the type I error."
                    f"{self._changed_arms_advice(inp)}"
                )
            if len(self.looks) >= MAX_LOOKS:
                raise StateError(
                    f"The test in {self.path} has had {MAX_LOOKS} looks, the most a "
                    "group-sequential test supports: its boundaries are for a few scheduled "
                    "looks. To check results continuously, start a new state file with "
                    "--method sequential, which stays valid at any number of looks."
                )
            last = self.looks[-1] if self.looks else None
            if last is not None and last["final_look"]:
                raise StateError(
                    f"The test in {self.path} reached its planned maximum (max_n_total "
                    f"{self.max_n_total}) at look {last['look_number']} and is over; that look's "
                    "verdict is final. Start a new state file for a new test."
                )
        control = next(v.name for v in inp.variants if v.is_control)
        treatments = [v.name for v in inp.variants if not v.is_control]
        if self._data is None and self.planned_split is not None:
            problem = _planned_split_problem(
                self.planned_split, [control, *treatments], self.max_n_total
            )
            if problem:
                raise StateError(f"--planned-split {problem}.")
        visitors = [
            *(
                {arm: counts["visitors"] for arm, counts in look["arms"].items()}
                for look in self.looks
            ),
            {v.name: v.visitors for v in inp.variants},
        ]
        self.n_total = sum(visitors[-1].values())
        self._maximum = planned_maximum(
            self.planned_split or visitors[0], visitors[-1], self.max_n_total
        )
        self.final = self.n_total >= self._maximum
        # A stopped arm keeps its share of alpha: the others test at the level they started at.
        family = len(treatments) + len(self.stopped)
        self.alpha_level = inp.alpha if correction == "none" else inp.alpha / family
        for name in treatments:
            fractions = information_fractions(
                visitors, control, name, self.max_n_total, self.planned_split
            )
            if fractions[0] <= 0.0:
                raise StateError(
                    f"The first look of {self.path} has no visitors in {control} or {name}, so "
                    "the comparison has no information to plan from."
                )
            if len(fractions) > 1 and (
                (fractions[-1] - fractions[-2]) / fractions[-1] < MIN_INFORMATION_STEP
            ):
                if self._only_outcomes_changed(inp, (control, name)):
                    raise StateError(
                        f"Look {self.look_number} adds almost no information for {name} since "
                        f"look {self.look_number - 1} of {self.path}: {control} and {name} have the "
                        "same visitors as at that look, and only their outcomes changed. --method "
                        "group-sequential counts information in visitors, so each look must add "
                        "some. If every unit is enrolled at the start, waiting will not help: "
                        "plan such a test with --method sequential from its first look."
                    )
                raise StateError(
                    f"Look {self.look_number} adds almost no information for {name} since look "
                    f"{self.look_number - 1} of {self.path} (less than "
                    f"{MIN_INFORMATION_STEP:.1%}): wait for more visitors in {control} and {name}."
                )
            self.fractions[name] = fractions
            self.critical[name], self.spent[name] = boundaries(
                fractions, self.alpha_level, self.spending, final=self.final
            )

    def _only_outcomes_changed(self, inp: AnalysisInput, arms: tuple[str, str]) -> bool:
        last = self.looks[-1]["arms"]
        changed = {
            field
            for v in inp.variants
            if v.name in arms
            for field, recorded in last[v.name].items()
            if _count(v, field) != recorded
        }
        return bool(changed) and "visitors" not in changed

    @property
    def critical_values(self) -> dict[str, float]:
        """Each comparison's two-sided boundary on ``|z|`` at this look (``inf``: none)."""
        return {name: critical[-1] for name, critical in self.critical.items()}

    @property
    def alpha_spent_early(self) -> bool:
        """Whether any comparison spent all its alpha before the planned final look."""
        return any(
            alpha_spent_early_look(fractions, final=self.final) is not None
            for fractions in self.fractions.values()
        )

    @property
    def first_look_late(self) -> bool:
        """Whether the first look already had ``LATE_FIRST_LOOK`` of the planned visitors."""
        assert self.max_n_total is not None
        first = self.looks[0]["n_total"] if self.looks else self.n_total
        return first / self.max_n_total >= LATE_FIRST_LOOK

    def decide(self, comparisons: list[ComparisonResult], correction: str) -> None:
        """Set each comparison's repeated p-value and verdict, kept from its first crossing."""
        m = len(comparisons) + len(self.stopped)
        for comp in comparisons:
            own = repeated_p_value(
                self.fractions[comp.treatment],
                comp.test_statistic or 0.0,
                self.alpha_level,
                self.critical[comp.treatment][-1],
                self.spending,
                final=self.final,
            )
            self._own_p[comp.treatment] = own
            if comp.test_statistic is None:
                continue
            raw = min([own, *self._earlier(comp.treatment, "repeated_p_value")])
            comp.raw_p_value = raw
            comp.p_value = raw if correction == "none" else min(1.0, raw * m)
            comp.significant = raw <= self.alpha_level

    def _earlier(self, treatment: str, field: str) -> list[Any]:
        return [
            look["comparisons"][treatment][field]
            for look in self.looks
            if not _srm_failed(look) and not self._had_another_cap(look)
        ]

    def _first_crossing(self, treatment: str) -> int | None:
        for look in self.looks:
            if _srm_failed(look) or self._had_another_cap(look):
                continue
            if look["comparisons"][treatment]["repeated_p_value"] <= self.alpha_level:
                return look["look_number"]
        return self.look_number if self._own_p[treatment] <= self.alpha_level else None

    def running_intervals(self, comparisons: list[ComparisonResult]) -> dict[str, dict[str, Any]]:
        """Per treatment, the intersection of the repeated confidence intervals so far."""
        return {
            comp.treatment: intersect_intervals(
                [
                    *zip(
                        self._earlier(comp.treatment, "ci_low"),
                        self._earlier(comp.treatment, "ci_high"),
                        strict=True,
                    ),
                    (comp.ci_low, comp.ci_high),
                ]
            )
            for comp in comparisons
        }

    def look_settings(
        self, comparisons: list[ComparisonResult], *, srm_passed: bool = True
    ) -> dict[str, Any]:
        """The ``analysis_settings.group_sequential`` object for this look."""
        names = [c.treatment for c in comparisons]
        return {
            "spending": self.spending,
            "max_n_total": self.max_n_total,
            **({PLANNED_SPLIT: self.planned_split} if self.planned_split else {}),
            **({"max_n_total_remaining": self._maximum} if self.stopped else {}),
            "look_number": self.look_number,
            "n_total": self.n_total,
            "final_look": self.final,
            "alpha_per_comparison": self.alpha_level,
            "information_fractions": {name: self.fractions[name][-1] for name in names},
            "alpha_spent": {name: self.spent[name][-1] for name in names},
            "critical_values": {name: _finite(self.critical[name][-1]) for name in names},
            "previous_looks": [dict(look) for look in self.looks],
            "repeated_p_values": {name: self._own_p[name] for name in names},
            "first_crossing_look": {name: self._first_crossing(name) for name in names},
            "running_intervals": self.running_intervals(comparisons),
            "srm_failed_looks": self.srm_failed_looks(srm_passed=srm_passed),
        }

    def record(
        self,
        inp: AnalysisInput,
        result: AnalysisResult,
        *,
        correction: str,
        now: datetime | None = None,
    ) -> str:
        """The state file's new content: the history with ``result`` appended as a look."""
        gs = result.analysis_settings.group_sequential
        if gs is None:
            raise ValueError("record() needs a result analyzed with this history.")
        stamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        data: dict[str, Any]
        if self._data is None:
            data = {
                "state_schema_version": STATE_SCHEMA_VERSION,
                "method": GROUP_SEQUENTIAL,
                "experiment_name": inp.experiment_name,
                "primary_metric": inp.primary_metric,
                PRIMARY_DIRECTION: inp.primary_direction,
                "alpha": inp.alpha,
                "correction": correction,
                "control_variant": result.control_variant,
                "cuped": _uses_cuped(inp),
                "winsorization": _winsorization(inp),
                "treatments": [c.treatment for c in result.comparisons],
                "spending": self.spending,
                "max_n_total": self.max_n_total,
                "created_at": stamp,
                "looks": [],
            }
            if self.planned_split is not None:
                data[PLANNED_SPLIT] = self.planned_split
            cuped = _cuped_settings(inp)
            if cuped is not None:
                data["cuped_settings"] = cuped
        else:
            data = {**self._data, "looks": list(self.looks)}
            self._record_missing_indicators(data, inp)
        self._record_cap(data, inp, result)
        fields = COUNT_FIELDS.get(inp.primary_metric, ("visitors",))
        intervals = gs["running_intervals"]
        data["looks"].append(
            {
                "look_number": self.look_number,
                "timestamp": stamp,
                **srm_record(result),
                "look_id": result.analysis_settings.look_id,
                "input_hash": result.analysis_settings.input_hash,
                "abwise_version": result.analysis_settings.abwise_version,
                EXPECTED_SPLIT: expected_shares(inp),
                "arms": {v.name: {f: _count(v, f) for f in fields} for v in inp.variants},
                "n_total": self.n_total,
                "final_look": self.final,
                "comparisons": {
                    c.treatment: {
                        "information_fraction": self.fractions[c.treatment][-1],
                        "alpha_spent": self.spent[c.treatment][-1],
                        "critical_value": _finite(self.critical[c.treatment][-1]),
                        "z": c.test_statistic or 0.0,
                        "repeated_p_value": self._own_p[c.treatment],
                        "p_value": c.p_value,
                        "significant": c.significant,
                        "absolute_lift": c.absolute_lift,
                        "ci_low": c.ci_low,
                        "ci_high": c.ci_high,
                        "running_ci_low": intervals[c.treatment]["ci_low"],
                        "running_ci_high": intervals[c.treatment]["ci_high"],
                    }
                    for c in result.comparisons
                },
            }
        )
        _validate(data, self.path)
        return json.dumps(data, indent=2) + "\n"


def format_split(split: Mapping[str, float]) -> str:
    return ",".join(f"{arm}={weight:.15g}" for arm, weight in split.items())


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _validate(data: Any, path: str) -> None:

    def fail(msg: str) -> StateError:
        return StateError(f"State file {path} is not a usable group-sequential state file: {msg}")

    require_ledger(data, path)
    method = data.get("method")
    if method == "bayesian":
        raise fail(
            "it records a bayesian test; analyze it with --method bayesian, or start a new "
            "state file."
        )
    if method is None and "sequential_tau" in data:
        raise fail(
            "it records a sequential (mSPRT) test; analyze it with --method sequential, or "
            "start a new state file."
        )
    if method is not None and method != GROUP_SEQUENTIAL:
        raise fail(f'"method" is {method!r}, not "group-sequential"; start a new state file.')
    version = data.get("state_schema_version")
    if version != STATE_SCHEMA_VERSION:
        raise fail(
            f"unsupported state_schema_version {version!r} (this abwise reads "
            f"{STATE_SCHEMA_VERSION!r})."
        )
    missing = [k for k in _REQUIRED if k not in data]
    if missing:
        raise fail(f"missing field(s) {', '.join(missing)}.")
    extra = sorted(set(data) - set(_REQUIRED) - set(_OPTIONAL) - {PLANNED_SPLIT})
    if extra:
        raise fail(f"unknown field(s) {', '.join(extra)}.")
    for key in ("experiment_name", "control_variant", "created_at"):
        if not isinstance(data[key], str):
            raise fail(f"{key} must be a string.")
    if not isinstance(data["primary_metric"], str) or data["primary_metric"] not in COUNT_FIELDS:
        raise fail(f"primary_metric must be one of {', '.join(COUNT_FIELDS)}.")
    if data["correction"] not in CORRECTIONS:
        raise fail(f"correction must be one of {', '.join(CORRECTIONS)}.")
    if not _is_number(data["alpha"]) or not 0 < data["alpha"] < 1:
        raise fail("alpha must be a number between 0 and 1.")
    if not isinstance(data["cuped"], bool):
        raise fail("cuped must be true or false.")
    cuped = data.get("cuped_settings")
    if cuped is not None and (
        not isinstance(cuped, dict) or set(cuped) != set(_CUPED_SETTINGS_FIELDS)
    ):
        raise fail(f"cuped_settings must have exactly {', '.join(_CUPED_SETTINGS_FIELDS)}.")
    winsorization = _winsorization_problem(data)
    if winsorization:
        raise fail(winsorization)
    direction = direction_problem(data)
    if direction:
        raise fail(direction)
    if not _is_str_list(data["treatments"]) or not data["treatments"]:
        raise fail("treatments must be a non-empty list of variant names.")
    if data["spending"] not in SPENDING_FUNCTIONS:
        raise fail(f"spending must be one of {', '.join(SPENDING_FUNCTIONS)}.")
    if not _is_int(data["max_n_total"]) or data["max_n_total"] < 2:
        raise fail("max_n_total must be a whole number >= 2.")
    planned_split = data.get(PLANNED_SPLIT)
    if PLANNED_SPLIT in data:
        problem = _planned_split_problem(
            planned_split, [data["control_variant"], *data["treatments"]], data["max_n_total"]
        )
        if problem:
            raise fail(f"{PLANNED_SPLIT} {problem}.")
    looks: Any = data["looks"]
    if not isinstance(looks, list) or not looks:
        raise fail("looks must be a non-empty list.")
    if len(looks) > MAX_LOOKS:
        raise fail(f"it records {len(looks)} looks, more than the {MAX_LOOKS} supported.")
    stopped = data.get(STOPPED_ARMS)
    last_look = (
        {k: v for k, v in stopped.items() if _is_int(v)} if isinstance(stopped, dict) else {}
    )
    for i, look in enumerate(cast("list[Any]", looks)):
        running = [t for t in data["treatments"] if i < last_look.get(t, len(looks))]
        arms = [data["control_variant"], *running]
        problem = _look_problem(look, i + 1, arms)
        if problem:
            raise fail(f"looks[{i}]{problem}")
        if look["n_total"] != sum(counts["visitors"] for counts in look["arms"].values()):
            raise fail(f"looks[{i}].n_total must be the visitors of its arms.")
        first = {arm: counts["visitors"] for arm, counts in looks[0]["arms"].items()}
        maximum = planned_maximum(planned_split or first, arms, data["max_n_total"])
        if look["final_look"] != (look["n_total"] >= maximum):
            raise fail(
                f"looks[{i}].final_look must say whether n_total reached max_n_total (its share "
                "for the arms still running)."
            )
        if i < len(looks) - 1 and look["final_look"]:
            raise fail(f"looks[{i}] is the final look, so no look may follow it.")
    problem = stopped_arms_problem(data)
    if problem:
        raise fail(problem)
    level = data["alpha"] / (1 if data["correction"] == "none" else len(data["treatments"]))
    for i, look in enumerate(data["looks"]):
        for name, comp in look["comparisons"].items():
            critical = comp["critical_value"]
            crossed = critical is not None and abs(comp["z"]) >= critical
            if (comp["repeated_p_value"] <= level) != crossed:
                raise fail(
                    f"looks[{i}].comparisons.{name}.repeated_p_value must be at most {level!r} "
                    "exactly when |z| reaches critical_value."
                )
    for name in data["treatments"]:
        compared = looks[: last_look.get(name)]
        fractions = information_fractions(
            [{arm: c["visitors"] for arm, c in look["arms"].items()} for look in compared],
            data["control_variant"],
            name,
            data["max_n_total"],
            planned_split,
        )
        recorded = [look["comparisons"][name]["information_fraction"] for look in compared]
        if recorded != fractions:
            raise fail(
                f"the information_fraction of {name} must follow from the arms' visitors, "
                "max_n_total and any planned_split."
            )
        try:
            _check_fractions(fractions)
        except ValueError as exc:
            raise fail(f"the looks of {name}: {exc}") from exc


def _look_problem(look: Any, number: int, arms_expected: list[str]) -> str | None:
    if not isinstance(look, dict):
        return " must be an object."
    missing = [k for k in _LOOK_FIELDS if k not in look]
    if missing:
        return f" is missing field(s) {', '.join(missing)}."
    extra = sorted(set(look) - set(_LOOK_FIELDS) - set(_LOOK_OPTIONAL))
    if extra:
        return f" has unknown field(s) {', '.join(extra)}."
    if not _is_int(look["look_number"]) or look["look_number"] != number:
        return f".look_number must be {number}."
    if not isinstance(look["timestamp"], str):
        return ".timestamp must be a string."
    if not _is_int(look["n_total"]) or look["n_total"] < 1:
        return ".n_total must be a whole number >= 1."
    if not isinstance(look["final_look"], bool):
        return ".final_look must be true or false."
    problem = _srm_fields_problem(look) or _identity_problem(look)
    if problem:
        return problem
    arms: Any = look["arms"]
    if not isinstance(arms, dict) or set(arms) != set(arms_expected):
        return f".arms must have an entry for exactly {', '.join(arms_expected)}."
    for arm, counts in arms.items():
        if (
            not isinstance(counts, dict)
            or "visitors" not in counts
            or not set(counts) <= _ARM_FIELDS
            or not all(
                _is_int(v) and v >= 0 if k in _COUNT_ARM_FIELDS else _is_number(v)
                for k, v in counts.items()
            )
        ):
            return (
                f".arms.{arm} must map visitors (and conversions) to whole numbers >= 0, "
                "and revenue_sum, numerator_sum or denominator_sum to numbers."
            )
    comparisons: Any = look["comparisons"]
    if not isinstance(comparisons, dict) or set(comparisons) != set(arms_expected[1:]):
        return ".comparisons must have an entry for exactly the treatments."
    for name, comp in comparisons.items():
        if (
            not isinstance(comp, dict)
            or set(comp) != _COMPARISON_FIELDS
            or not (
                (comp["p_value"] is None and comp["significant"] is None)
                or (
                    _is_number(comp["p_value"])
                    and 0 <= comp["p_value"] <= 1
                    and isinstance(comp["significant"], bool)
                )
            )
            or not all(_is_number(comp[k]) for k in _COMPARISON_NUMBERS)
            or not all(comp[k] is None or _is_number(comp[k]) for k in _COMPARISON_INTERVAL)
            or not (comp["critical_value"] is None or _is_number(comp["critical_value"]))
            or not 0 <= comp["alpha_spent"] < 1
            or not 0 <= comp["repeated_p_value"] <= 1
        ):
            return (
                f".comparisons.{name} must hold numeric {', '.join(sorted(_COMPARISON_NUMBERS))} "
                "(alpha_spent and repeated_p_value in [0, 1]), critical_value as a number or "
                f"null, {', '.join(sorted(_COMPARISON_INTERVAL))} as numbers or null, and "
                "p_value in [0, 1] with significant true or false, or both null."
            )
    return None

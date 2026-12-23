"""Generate docs/validation.md: false positives, interval coverage and power by method.

Every row simulates experiments with a known truth and runs abwise's own analysis on them,
in-process. The simulated experiments depend only on the scenario and the part,
``default_rng([BASE, crc32(scenario), part])``, so every method in both tables is run on the
same experiments (a row with fewer runs uses the first ones), and adding or changing a row
never moves another row's numbers. Part 0 is the null set (no effect) and part 1 the effect
set (the treatment multiplied by 1.05). Non-inferiority rows add part 2, the margin set (the
treatment multiplied by 1 - margin). The reliability table adds part 3, the calibration set
(each run draws its true parameters, then its data). Bayesian posterior draws have their own seed
per run, ``SeedSequence([BASE, crc32("posterior/" + scenario), part, run])``, so they never
consume the data stream. A row with a ``seed_key`` uses it in place of the scenario id, for
experiments of its own: the detection rows, sized by ``abwise duration``'s planners, and the
fresh group-sequential null set.

The page ends with the counts as JSON in an HTML comment. ``tests/test_validation_page.py``
re-renders the page from it, checks the claims against it, and (slow) regenerates every
(row, part) and compares the counts exactly.

    uv run python scripts/make_validation_page.py --jobs 2
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import time
import zlib
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

from abwise.decision import evaluate_aa_check
from abwise.engine import analyze, parse_payload
from abwise.frequentist import _frequentist_comparisons
from abwise.group_sequential import boundaries, group_sequential_duration
from abwise.models import AnalysisInput, VariantInput
from abwise.planning import (
    DurationPlan,
    fixed_horizon_duration_conversion,
    sequential_duration_conversion,
)
from abwise.state import LookHistory
from abwise.stats import mean_and_var_from_aggregates

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "validation.md"
BASE = 373
ALPHA = 0.05
LIFT = 1.05
LOOKS = 20
BAYES_SAMPLES = 4000
DATA_START = "<!-- validation-data"
DATA_END = "-->"
# The truth of the conversion calibration set: both arms' true rates come from this Beta
# (alpha, beta), whose mean is 5%. The matched-prior row analyses with the same prior.
CONV_TRUTH = (200.0, 3800.0)
# The 14 bins of reported probability, half-open [low, high) with 1.0 in the top bin.
CALIBRATION_EDGES = (0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)
# A calibration bin is judged only when it has at least this many runs.
MIN_JUDGED_RUNS = 100
# The smallest model error worth acting on: a revenue bin passes within max(3 SE, this) of its
# mean baseline. At 0.95 it means 7% wrong calls instead of 5%.
MODEL_ERROR_FLOOR = 0.02

# --- Scenarios ------------------------------------------------------------------------------


Draw = Callable[[np.random.Generator, int, float], dict[str, np.ndarray]]


def _draw_conversion(rate: float) -> Draw:
    def draw(rng: np.random.Generator, n: int, lift: float) -> dict[str, np.ndarray]:
        return {"y": (rng.random(n) < rate * lift).astype(float)}

    return draw


def _draw_heavy_revenue(rng: np.random.Generator, n: int, lift: float) -> dict[str, np.ndarray]:
    buyer = rng.random(n) < 0.10
    z = rng.standard_normal(n)
    return {"y": np.where(buyer, np.exp(3.0 + 1.5 * z), 0.0) * lift}


def _draw_cuped(rng: np.random.Generator, n: int, lift: float) -> dict[str, np.ndarray]:
    x = rng.standard_normal(n)
    e = rng.standard_normal(n)
    return {"y": (10.0 + 3.0 * (0.7 * x + 0.714 * e)) * lift, "x": x}


@dataclass(frozen=True)
class Scenario:
    id: str
    description: str
    metric: str  # "conversion_rate" or "arpu"
    n_control: int
    n_treatment: int
    control_mean: float  # true control mean; the true absolute lift is 0.05 times it
    draw: Draw
    expected_split: tuple[float, float] | None = None
    cuped: bool = False


SCENARIOS: dict[str, Scenario] = {
    s.id: s
    for s in [
        Scenario(
            "conv-5",
            "Conversion rate 5%, 10,000 per arm.",
            "conversion_rate",
            10_000,
            10_000,
            0.05,
            _draw_conversion(0.05),
        ),
        Scenario(
            "conv-rare",
            "Conversion rate 0.5%, 10,000 per arm (about 50 conversions each).",
            "conversion_rate",
            10_000,
            10_000,
            0.005,
            _draw_conversion(0.005),
        ),
        Scenario(
            "conv-uneven",
            "Conversion rate 5%, 18,000 control and 2,000 treatment, `expected_split` 0.9/0.1.",
            "conversion_rate",
            18_000,
            2_000,
            0.05,
            _draw_conversion(0.05),
            expected_split=(0.9, 0.1),
        ),
        Scenario(
            "revenue-heavy",
            "Revenue per visitor: 10% buyers, buyer revenue `exp(3 + 1.5z)` (lognormal, "
            "heavy tail), 5,000 per arm.",
            "arpu",
            5_000,
            5_000,
            0.10 * math.exp(3.0 + 1.5**2 / 2.0),
            _draw_heavy_revenue,
        ),
        Scenario(
            "revenue-cuped",
            "Revenue per visitor with CUPED: `y = 10 + 3(0.7x + 0.714e)` with standard normal "
            "`x` (the pre-period covariate) and `e`, correlation 0.7, 5,000 per arm.",
            "arpu",
            5_000,
            5_000,
            10.0,
            _draw_cuped,
            cuped=True,
        ),
    ]
}


# --- Plans ----------------------------------------------------------------------------------

PLANNED_POWER = 0.80


@cache
def plans() -> dict[str, DurationPlan]:
    """What ``abwise duration`` plans, by method, to detect the effect set's lift on ``conv-5``."""
    rate, traffic = SCENARIOS["conv-5"].control_mean, 10_000
    args = (rate, LIFT - 1.0, traffic, 2, ALPHA, PLANNED_POWER)
    fixed = fixed_horizon_duration_conversion(*args)
    return {
        "fixed": fixed,
        "sequential": sequential_duration_conversion(*args),
        "group-sequential": group_sequential_duration(
            fixed, looks=LOOKS, spending="obrien-fleming", daily_total_traffic=traffic
        ),
    }


def planned_n(method: str) -> int:
    n = plans()[method].n_per_variant
    assert n is not None
    return n


# --- Rows -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    id: str
    # 1: one planned look; 2: 20 equal looks; 3: non-inferiority; 4: reliability;
    # 5: detection of the effect set's lift at a planned sample size
    table: int
    scenario: str
    method: str  # fixed, sequential, bayesian, group-sequential
    runs: int
    # 0: null set (false positives, or non-inferiority power), 1: effect set (coverage),
    # 2: margin set (non-inferiority passes at a true lift of -margin),
    # 3: calibration set (true parameters drawn per run)
    parts: tuple[int, ...]
    # "calibrated", "misuse", "non_inferiority", "calibration", "model_check", "corrected",
    # "planned" or "none"
    claim: str
    label: str
    margin: float | None = None  # relative non-inferiority margin, table 3 only
    prior: tuple[float, float] | None = None  # Beta(alpha, beta) analysis prior, table 4 only
    lift_sd: float | None = None  # SD of the true relative lift, table 4 revenue rows only
    # Revenue rows: add control_mean * r to every treatment value instead of multiplying by
    # 1 + r, so the treatment's SD does not change with the lift.
    additive_lift: bool = False
    seed_key: str | None = None  # replaces the scenario id in the seeds
    n_per_arm: int = 0  # table 5 only
    looks: int = LOOKS  # tables 3 and 5: LOOKS, or 1 for a single analysis at the full size


ONE_LOOK_METHODS = ("fixed", "sequential", "bayesian")
MANY_LOOK_METHODS = (
    ("fixed", "misuse", "fixed, checked at every look (misuse)"),
    ("bayesian", "misuse", "bayesian, checked at every look (misuse)"),
    ("sequential", "calibrated", "sequential"),
    ("group-sequential", "calibrated", "group-sequential, 20 planned O'Brien-Fleming looks"),
)
# Each scenario's relative margin, picked so the power at a true lift of 0 is neither 0 nor 1.
NON_INFERIORITY_MARGINS = {
    "fixed": {"conv-5": 0.10, "revenue-heavy": 0.30, "revenue-cuped": 0.01},
    "sequential": {"conv-5": 0.20},
}

SEQUENTIAL_PLAN = "detection/sequential-plan/sequential"
FRESH_NULL = f"{LOOKS}-looks/conv-5-fresh/group-sequential"
# (method, the method whose planned size the row uses, looks, claim)
DETECTION = (
    ("fixed", "fixed", 1, "planned"),
    ("bayesian", "fixed", 1, "none"),
    ("group-sequential", "fixed", LOOKS, "none"),
    ("sequential", "fixed", LOOKS, "none"),
    ("group-sequential", "group-sequential", LOOKS, "planned"),
    ("sequential", "sequential", LOOKS, "planned"),
)


def _rows() -> list[Row]:
    rows = []
    for scenario in SCENARIOS:
        for method in ONE_LOOK_METHODS:
            bayes = method == "bayesian"
            rows.append(
                Row(
                    f"one-look/{scenario}/{method}",
                    1,
                    scenario,
                    method,
                    1_000 if bayes else 2_000,
                    (0, 1),
                    "none" if bayes else "calibrated",
                    method,
                )
            )
    for scenario in ("conv-5", "revenue-heavy"):
        for method, claim, label in MANY_LOOK_METHODS:
            rows.append(
                Row(
                    f"{LOOKS}-looks/{scenario}/{method}",
                    2,
                    scenario,
                    method,
                    1_000,
                    (0, 1) if scenario == "conv-5" else (0,),
                    claim,
                    label,
                )
            )
    rows.append(
        Row(
            FRESH_NULL,
            2,
            "conv-5",
            "group-sequential",
            10_000,
            (0,),
            "calibrated",
            f"group-sequential, {LOOKS} planned O'Brien-Fleming looks, fresh experiments",
            seed_key="conv-5/fresh",
        )
    )
    for method, plan, looks, claim in DETECTION:
        rows.append(
            Row(
                f"detection/{plan}-plan/{method}",
                5,
                "conv-5",
                method,
                2_000,
                (1,),
                claim,
                method,
                seed_key=f"conv-5/{plan}-plan",
                n_per_arm=planned_n(plan),
                looks=looks,
            )
        )
    for method, margins in NON_INFERIORITY_MARGINS.items():
        looks = 1 if method == "fixed" else LOOKS
        for scenario, margin in margins.items():
            rows.append(
                Row(
                    f"non-inferiority/{scenario}/{method}",
                    3,
                    scenario,
                    method,
                    2_000,
                    (0, 2),
                    "non_inferiority",
                    f"{method}, margin {100 * margin:g}%"
                    + (f", {looks} looks" if looks > 1 else ""),
                    margin,
                    looks=looks,
                )
            )
    rows.append(
        Row(
            "calibration/conv-5/matched-prior",
            4,
            "conv-5",
            "bayesian",
            20_000,
            (3,),
            "calibration",
            f"bayesian, matched prior Beta({CONV_TRUTH[0]:.0f}, {CONV_TRUTH[1]:.0f})",
            prior=CONV_TRUTH,
        )
    )
    rows.append(
        Row(
            "calibration/conv-5/default-prior",
            4,
            "conv-5",
            "bayesian",
            20_000,
            (3,),
            "none",
            "bayesian, default prior Beta(1, 1)",
        )
    )
    for name, lift_sd in (("lift-sd-5", 0.05), ("lift-sd-25", 0.25)):
        rows.append(
            Row(
                f"calibration/revenue-heavy/{name}",
                4,
                "revenue-heavy",
                "bayesian",
                20_000,
                (3,),
                "model_check",
                f"bayesian, multiplicative lifts ~ N(0, {lift_sd:.0%})",
                lift_sd=lift_sd,
            )
        )
    rows.append(
        Row(
            "calibration/revenue-heavy/additive-lift-sd-25",
            4,
            "revenue-heavy",
            "bayesian",
            20_000,
            (3,),
            "corrected",
            "bayesian, additive lifts ~ N(0, 25%)",
            lift_sd=0.25,
            additive_lift=True,
        )
    )
    return rows


ROWS: list[Row] = _rows()
ROWS_BY_ID: dict[str, Row] = {r.id: r for r in ROWS}


def seed_sequence(scenario: str, part: int) -> list[int]:
    """The seed of a scenario's simulated experiments: the same for every method and table."""
    return [BASE, zlib.crc32(scenario.encode()), part]


def posterior_seed(scenario: str, part: int, run: int) -> int:
    """The Bayesian ``random_seed`` of one run, from a stream separate from the data's."""
    key = [BASE, zlib.crc32(f"posterior/{scenario}".encode()), part, run]
    return int(np.random.SeedSequence(key).generate_state(1)[0])


# --- One analysis ---------------------------------------------------------------------------


def _arm(name: str, sums: dict[str, np.ndarray], k: int, m: int, metric: str) -> dict[str, Any]:
    """The arm's summary at look ``k``, over its first ``m`` units."""
    arm: dict[str, Any] = {"name": name, "visitors": m}
    if metric == "conversion_rate":
        arm["conversions"] = round(sums["y"][k])
        return arm
    arm |= {
        "conversions": round(sums["pos"][k]),
        "revenue_sum": float(sums["y"][k]),
        "revenue_sum_squares": float(sums["yy"][k]),
    }
    if "x" in sums:
        arm |= {
            "covariate_sum": float(sums["x"][k]),
            "covariate_sum_squares": float(sums["xx"][k]),
            "outcome_covariate_sum": float(sums["xy"][k]),
        }
    return arm


def _look_sums(draw: dict[str, np.ndarray], sizes: list[int], metric: str) -> dict[str, np.ndarray]:
    """Running sums of each per-unit quantity at each look's sample size."""
    starts = [0, *sizes[:-1]]
    y = draw["y"]
    parts = {"y": y}
    if metric != "conversion_rate":
        parts |= {"yy": y * y, "pos": (y > 0).astype(float)}
    if "x" in draw:
        x = draw["x"]
        parts |= {"x": x, "xx": x * x, "xy": x * y}
    return {key: np.cumsum(np.add.reduceat(v, starts)) for key, v in parts.items()}


def _payload(
    sc: Scenario, method: str, arms: list[dict[str, Any]], seed: int, tau: float | None
) -> dict[str, Any]:
    arms[0]["is_control"] = True
    payload: dict[str, Any] = {
        "experiment_name": "validation",
        "method": method,
        "primary_metric": sc.metric,
        "alpha": ALPHA,
        "variants": arms,
    }
    if sc.expected_split is not None:
        payload["expected_split"] = list(sc.expected_split)
    if method == "bayesian":
        payload |= {"samples": BAYES_SAMPLES, "random_seed": seed}
    if tau is not None:
        payload["sequential_tau"] = tau
    return payload


@dataclass
class Look:
    flagged: bool
    abs_ci: tuple[float | None, float | None]
    rel_ci: tuple[float | None, float | None]
    tau: float | None


def _look(
    sc: Scenario,
    row: Row,
    data: list[dict[str, np.ndarray]],
    k: int,
    sizes: tuple[int, int],
    seed: int,
    tau: float | None,
    critical: float | None,
) -> Look:
    names = ("control", "B")
    arms = [_arm(n, d, k, m, sc.metric) for n, d, m in zip(names, data, sizes, strict=True)]
    if row.method == "group-sequential":
        # Boundaries are computed once per row, as tests/test_group_sequential.py does, and
        # passed straight to the comparison code; a --state look history per run is too slow.
        assert critical is not None
        variants = [VariantInput(**a) for a in arms]
        inp = AnalysisInput("validation", "group-sequential", variants, primary_metric=sc.metric)
        (comp,) = _frequentist_comparisons(
            inp, variants[0], variants[1:], critical_values={"B": critical}
        )
        flagged = abs(comp.test_statistic or 0.0) >= critical
    else:
        inp = parse_payload(_payload(sc, row.method, arms, seed, tau))
        result = analyze(inp)
        (comp,) = result.comparisons
        flagged = bool(evaluate_aa_check(result, inp)["flagged_variants"])
    return Look(
        flagged,
        (comp.ci_low, comp.ci_high),
        (comp.relative_ci_low, comp.relative_ci_high),
        comp.sequential_tau,
    )


def _non_inferiority_counts(row: Row, part: int, runs: int) -> dict[str, int]:
    """Runs where ``analyze --non-inferiority-margin`` calls the treatment non-inferior at any
    look. A row with several looks carries a ``--state`` history from look to look.

    Part 0 (no effect) gives the power at a true lift of 0, part 2 (the treatment multiplied by
    1 - margin) the error rate at the margin. Part 0 draws the same experiments as the null set
    of every other row of the scenario.
    """
    sc = SCENARIOS[row.scenario]
    assert row.margin is not None
    rng = np.random.default_rng(seed_sequence(row.scenario, part))
    lift = 1.0 - row.margin if part == 2 else 1.0
    counts = {"runs": runs, "non_inferior": 0}
    plan = [
        (round(k * sc.n_control / row.looks), round(k * sc.n_treatment / row.looks))
        for k in range(1, row.looks + 1)
    ]
    for _ in range(runs):
        data = [
            _look_sums(sc.draw(rng, sc.n_control, 1.0), [c for c, _ in plan], sc.metric),
            _look_sums(sc.draw(rng, sc.n_treatment, lift), [t for _, t in plan], sc.metric),
        ]
        names = ("control", "B")
        history = LookHistory("", None) if row.looks > 1 else None
        for k, sizes in enumerate(plan):
            arms = [_arm(n, d, k, m, sc.metric) for n, d, m in zip(names, data, sizes, strict=True)]
            payload = _payload(sc, row.method, arms, 0, None)
            payload["non_inferiority_margin"] = row.margin
            inp = parse_payload(payload)
            result = analyze(inp, history=history)
            (comp,) = result.comparisons
            assert comp.non_inferiority is not None
            if comp.non_inferiority.non_inferior:
                counts["non_inferior"] += 1
                break
            if history is not None:
                recorded = history.record(inp, result, correction="bonferroni")
                history = LookHistory("", json.loads(recorded))
    return counts


def calibration_experiments(
    row: Row, part: int, runs: int
) -> list[tuple[float, float, tuple[int, int]]]:
    """The row's simulated experiments: per run, the (control, treatment) true rates drawn
    from CONV_TRUTH and the (control, treatment) conversions. The row's prior plays no part,
    so every row of the scenario sees the same experiments."""
    sc = SCENARIOS[row.scenario]
    rng = np.random.default_rng(seed_sequence(row.scenario, part))
    experiments = []
    for _ in range(runs):
        control, treatment = draw_conv_truth(rng)
        x_c, x_t = rng.binomial([sc.n_control, sc.n_treatment], [control, treatment])
        experiments.append((control, treatment, (int(x_c), int(x_t))))
    return experiments


def revenue_experiments(row: Row, part: int, runs: int) -> list[tuple[float, list[dict[str, Any]]]]:
    """The revenue row's simulated experiments: per run, the true relative lift r and the
    (control, treatment) arm summaries. Each run draws a standard normal u and sets
    r = lift_sd * u before drawing its data, so every revenue row sees the same control data,
    the same u and the same untreated treatment draws. The treatment is multiplied by 1 + r,
    or with an additive lift has control_mean * r added."""
    sc = SCENARIOS[row.scenario]
    assert row.lift_sd is not None
    rng = np.random.default_rng(seed_sequence(row.scenario, part))
    experiments = []
    for _ in range(runs):
        r = row.lift_sd * float(rng.standard_normal())
        control = _draw_heavy_revenue(rng, sc.n_control, 1.0)["y"]
        treatment = _draw_heavy_revenue(rng, sc.n_treatment, 1.0)["y"]
        treatment = treatment + sc.control_mean * r if row.additive_lift else treatment * (1.0 + r)
        arms = [
            _arm(name, _look_sums({"y": y}, [len(y)], sc.metric), 0, len(y), sc.metric)
            for name, y in (("control", control), ("B", treatment))
        ]
        experiments.append((r, arms))
    return experiments


def _calibration_runs(
    row: Row, part: int, runs: int
) -> list[tuple[bool, list[dict[str, Any]], tuple[float, float] | None]]:
    """Per run: whether the treatment truly wins, the arm summaries, and the (corrected,
    posted) baselines (None for conversion rows)."""
    if row.lift_sd is None:
        sc = SCENARIOS[row.scenario]
        names, sizes = ("control", "B"), (sc.n_control, sc.n_treatment)
        return [
            (
                truly_wins(control, treatment),
                [
                    {"name": name, "visitors": n, "conversions": x}
                    for name, n, x in zip(names, sizes, conversions, strict=True)
                ],
                None,
            )
            for control, treatment, conversions in calibration_experiments(row, part, runs)
        ]
    lift_sd, control_mean = row.lift_sd, SCENARIOS[row.scenario].control_mean
    return [
        (
            r > 0,
            [control, treatment],
            (
                baseline(*relative_z_and_se(control, treatment, control_mean), lift_sd),
                baseline(*posted_relative_z_and_se(control, treatment), lift_sd),
            ),
        )
        for r, (control, treatment) in revenue_experiments(row, part, runs)
    ]


def _calibration_counts(row: Row, part: int, runs: int) -> dict[str, Any]:
    """Each run's reported ``probability_beats_control``, binned, with whether it truly won.

    ``reported_sum`` is the sum of k / BAYES_SAMPLES, exact at 5 decimals. Revenue rows add
    ``baseline_sum`` and ``posted_baseline_sum``, rounded to 6 decimals, which replay only up
    to float summation error.
    """
    sc = SCENARIOS[row.scenario]
    reported_k = [0] * (len(CALIBRATION_EDGES) - 1)
    baselines = [[0.0, 0.0] for _ in reported_k]
    bins = [{"runs": 0, "wins": 0} for _ in reported_k]
    for run, (wins, arms, base) in enumerate(_calibration_runs(row, part, runs)):
        payload = _payload(sc, row.method, arms, posterior_seed(row.scenario, part, run), None)
        if row.prior is not None:
            alpha, beta = row.prior
            payload["priors"] = {"beta": {"alpha_prior": alpha, "beta_prior": beta}}
        (comp,) = analyze(parse_payload(payload)).comparisons
        assert comp.probability_beats_control is not None
        i = calibration_bin(comp.probability_beats_control)
        bins[i]["runs"] += 1
        bins[i]["wins"] += wins
        reported_k[i] += round(comp.probability_beats_control * BAYES_SAMPLES)
        if base is not None:
            baselines[i][0] += base[0]
            baselines[i][1] += base[1]
    for b, k, (base_sum, posted_sum) in zip(bins, reported_k, baselines, strict=True):
        b["reported_sum"] = round(k / BAYES_SAMPLES, 5)
        if row.lift_sd is not None:
            b["baseline_sum"] = round(base_sum, 6)
            b["posted_baseline_sum"] = round(posted_sum, 6)
    return {"runs": runs, "bins": bins}


def look_sizes(n: int) -> list[int]:
    return [round(k * n / LOOKS) for k in range(1, LOOKS + 1)]


def _detection_counts(row: Row, part: int, runs: int) -> dict[str, Any]:
    """``first_look[k]`` counts runs first flagged at look ``k + 1``, and ``last_look`` runs
    flagged at the last look, whether or not an earlier look flagged them.

    Conversions are drawn as one binomial per look, the same distribution as drawing visitors
    one by one. A one-look row analyses only the full sample, on the same experiments.
    """
    assert row.seed_key is not None
    sc = SCENARIOS[row.scenario]
    rng = np.random.default_rng(seed_sequence(row.seed_key, part))
    sizes = look_sizes(row.n_per_arm)
    new = np.diff([0, *sizes])
    critical: list[float | None] = [None] * LOOKS
    if row.method == "group-sequential":
        critical = list(plans()["group-sequential"].diagnostics["critical_values"])
    first_look, last_look = [0] * LOOKS, 0
    last = LOOKS - 1
    for run in range(runs):
        data = [{"y": np.cumsum(rng.binomial(new, sc.control_mean * lift))} for lift in (1.0, LIFT)]
        seed = posterior_seed(row.seed_key, part, run)
        tau: float | None = None
        first: int | None = None
        for k in range(LOOKS - row.looks, LOOKS):
            if first is not None and k != last:
                continue
            look = _look(sc, row, data, k, (sizes[k], sizes[k]), seed, tau, critical[k])
            if row.method == "sequential" and tau is None:
                tau = look.tau
            if look.flagged and first is None:
                first = k
                first_look[k] += 1
        last_look += look.flagged
    return {"runs": runs, "first_look": first_look, "last_look": last_look}


def _excludes(ci: tuple[float | None, float | None], truth: float) -> bool:
    """Whether the interval excludes the truth. A ``null`` bound excludes nothing on its side."""
    low, high = ci
    return (low is not None and truth < low) or (high is not None and truth > high)


# --- One (row, part) ------------------------------------------------------------------------


def simulate(row_id: str, part: int, runs: int | None = None) -> dict[str, Any]:
    """Run one (row, part) and return its counts.

    Part 0 counts runs with a false positive at any look. Part 1 counts, for the absolute and
    the relative interval, runs where no look's interval excludes the true lift (covered), and
    separately runs where some look's interval had a ``null`` bound (null). Both tables use
    the same definition: a ``null`` bound excludes nothing on its side, so it cannot miss.
    ``runs`` runs only the first runs, for tests.
    """
    row = ROWS_BY_ID[row_id]
    if row.table == 3:
        return _non_inferiority_counts(row, part, row.runs if runs is None else runs)
    if row.table == 4:
        return _calibration_counts(row, part, row.runs if runs is None else runs)
    if row.table == 5:
        return _detection_counts(row, part, row.runs if runs is None else runs)
    sc = SCENARIOS[row.scenario]
    rng = np.random.default_rng(seed_sequence(row.seed_key or row.scenario, part))
    lift = LIFT if part == 1 else 1.0
    truth = {"abs": sc.control_mean * (lift - 1.0), "rel": lift - 1.0}
    looks = 1 if row.table == 1 else LOOKS
    plan = [
        (round(k * sc.n_control / looks), round(k * sc.n_treatment / looks))
        for k in range(1, looks + 1)
    ]
    critical: list[float | None] = [None] * looks
    if row.method == "group-sequential":
        bounds, _ = boundaries([k / looks for k in range(1, looks + 1)], ALPHA, "obrien-fleming")
        critical = list(bounds)
    # abwise reports no relative interval for group-sequential, so there is none to check.
    kinds = ("abs",) if row.method == "group-sequential" else ("abs", "rel")
    runs = row.runs if runs is None else runs
    counts: dict[str, Any] = {"runs": runs}
    if part == 0:
        counts["false_positives"] = 0
    else:
        counts |= {f"{kind}_{what}": 0 for kind in kinds for what in ("covered", "null")}
    for run in range(runs):
        data = [
            _look_sums(sc.draw(rng, sc.n_control, 1.0), [c for c, _ in plan], sc.metric),
            _look_sums(sc.draw(rng, sc.n_treatment, lift), [t for _, t in plan], sc.metric),
        ]
        seed = posterior_seed(row.scenario, part, run)
        tau: float | None = None
        missed = dict.fromkeys(kinds, False)
        null = dict.fromkeys(kinds, False)
        for k, sizes in enumerate(plan):
            look = _look(sc, row, data, k, sizes, seed, tau, critical[k])
            if row.method == "sequential" and k == 0:
                # Pin tau at the first look's value, as --state does; without it the default
                # tau would be re-estimated from each look's data.
                tau = look.tau
            if part == 0:
                if look.flagged:
                    counts["false_positives"] += 1
                    break
                continue
            for kind in kinds:
                ci = look.abs_ci if kind == "abs" else look.rel_ci
                missed[kind] |= _excludes(ci, truth[kind])
                null[kind] |= ci[0] is None or ci[1] is None
        if part == 1:
            # Every look runs, even after a miss, so the null column counts every run with a
            # null bound at some look, whether or not it also missed.
            for kind in kinds:
                counts[f"{kind}_covered"] += not missed[kind]
                counts[f"{kind}_null"] += null[kind]
    return counts


def _timed(task: tuple[str, int]) -> tuple[str, int, dict[str, Any], float]:
    start = time.process_time()
    counts = simulate(*task)
    return task[0], task[1], counts, time.process_time() - start


def _cost(task: tuple[str, int]) -> float:
    row = ROWS_BY_ID[task[0]]
    if row.table == 4:
        # One Bayesian call per run on drawn counts: measured at about the cost of a one-look
        # Bayesian run (0.62 ms against 0.66 ms, and 0.23 ms for fixed).
        return row.runs * 4.0
    per_call = 4.0 if row.method == "bayesian" else 1.0
    looks = {2: LOOKS, 3: row.looks, 5: row.looks}.get(row.table, 1)
    return row.runs * looks * per_call


def run_all(jobs: int) -> dict[str, Any]:
    tasks = sorted(((r.id, p) for r in ROWS for p in r.parts), key=_cost, reverse=True)
    wall = time.perf_counter()
    cpu = time.process_time()
    if jobs <= 1:
        done = [_timed(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            done = list(pool.map(_timed, tasks))
    wall = time.perf_counter() - wall
    # The parent's own CPU time over the run; with --jobs 1 it already includes every task.
    # Worker processes are not in it, so their task times are added only with --jobs > 1.
    cpu = time.process_time() - cpu
    if jobs > 1:
        cpu += sum(task_cpu for *_, task_cpu in done)
    results: dict[str, dict[str, dict[str, Any]]] = {r.id: {} for r in ROWS}
    for row_id, part, counts, _ in done:
        results[row_id][str(part)] = counts
    return {
        "base_seed": BASE,
        "runtime": {
            "jobs": jobs,
            "cpus": os.cpu_count(),
            "wall_seconds": round(wall),
            "cpu_seconds": round(cpu),
        },
        "rows": results,
    }


# --- Claims ---------------------------------------------------------------------------------


# A non-inferiority test is one-sided at half of alpha (one treatment, so no correction).
NI_LEVEL = ALPHA / 2


def mc_se(p: float, runs: int) -> float:
    return math.sqrt(p * (1.0 - p) / runs)


def draw_conv_truth(rng: np.random.Generator) -> tuple[float, float]:
    """One calibration run's true conversion rates, (control, treatment), from CONV_TRUTH."""
    control, treatment = rng.beta(*CONV_TRUTH, size=2)
    return float(control), float(treatment)


def truly_wins(control: float, treatment: float) -> bool:
    return treatment > control


def _mean_and_var(arm: dict[str, Any]) -> tuple[float, float]:
    return mean_and_var_from_aggregates(
        arm["visitors"], arm["revenue_sum"], arm["revenue_sum_squares"]
    )


def posted_relative_z_and_se(
    control: dict[str, Any], treatment: dict[str, Any]
) -> tuple[float, float]:
    """z and sigma for the baseline as posted on #395: the relative estimate
    rel = m_t / m_c - 1, its delta-method SE
    sigma = (1 + rel) * sqrt(v_t / (n_t m_t^2) + v_c / (n_c m_c^2)), and z = rel / sigma."""
    (m_c, v_c), (m_t, v_t) = _mean_and_var(control), _mean_and_var(treatment)
    rel = m_t / m_c - 1.0
    sigma = (1.0 + rel) * math.sqrt(
        v_t / (treatment["visitors"] * m_t * m_t) + v_c / (control["visitors"] * m_c * m_c)
    )
    return rel / sigma, sigma


def relative_z_and_se(
    control: dict[str, Any], treatment: dict[str, Any], control_mean: float
) -> tuple[float, float]:
    """z and sigma for the corrected baseline, from two revenue arm summaries.

    The difference d = m_t - m_c is Normal with mean control_mean * r and SE
    se = sqrt(s_t^2 / n_t + s_c^2 / n_c), so the relative estimate d / control_mean has SE
    sigma = se / control_mean, and z = d / se. The true control mean makes the likelihood exact
    in r. The delta-method SE of m_t / m_c - 1 moves with the noise in m_c, which moves with d,
    and on exactly Normal arms puts the baseline about 0.15 off in the end bins.
    """
    (m_c, v_c), (m_t, v_t) = _mean_and_var(control), _mean_and_var(treatment)
    se = math.sqrt(v_t / treatment["visitors"] + v_c / control["visitors"])
    return (m_t - m_c) / se, se / control_mean


def baseline(z: float, sigma: float, tau: float) -> float:
    """P(r > 0) under a correctly specified model: an estimate z * sigma ~ N(r, sigma^2) and
    the true lift distribution r ~ N(0, tau^2) as the prior."""
    return NormalDist().cdf(z * tau / math.sqrt(tau * tau + sigma * sigma))


_EDGES_K = [round(e * BAYES_SAMPLES) for e in CALIBRATION_EDGES]


def calibration_bin(p: float) -> int:
    """The index of the bin that holds a reported probability.

    abwise reports ``probability_beats_control`` as k / BAYES_SAMPLES, so the bin is found on
    the integer k, which makes the edges exact.
    """
    k = round(p * BAYES_SAMPLES)
    return min(bisect.bisect_right(_EDGES_K, k) - 1, len(_EDGES_K) - 2)


def bin_label(i: int) -> str:
    return f"{CALIBRATION_EDGES[i]:.2f}–{CALIBRATION_EDGES[i + 1]:.2f}"


def observed_se(b: dict[str, Any]) -> float | None:
    """The Monte Carlo SE of a bin's observed win rate; None for an empty bin."""
    return mc_se(b["wins"] / b["runs"], b["runs"]) if b["runs"] else None


# The bin rule of each judging reliability claim: the bin sum the observed win rate is
# compared with, the floor under 3 SE, and how a miss reads. "model_check" is the rule posted
# on #395 and decides the multiplicative revenue rows' status. "corrected" is the same rule against the
# baseline corrected after the first run, which the page reports beside the posted one. It
# decides the additive-lift row's status, whose rule was posted on #434 before its run.
BIN_RULES = {
    "calibration": ("reported_sum", 0.0, "more than 3 SE from the mean reported"),
    "model_check": (
        "posted_baseline_sum",
        MODEL_ERROR_FLOOR,
        f"more than max(3 SE, {MODEL_ERROR_FLOOR}) from the mean posted baseline",
    ),
    "corrected": (
        "baseline_sum",
        MODEL_ERROR_FLOOR,
        f"more than max(3 SE, {MODEL_ERROR_FLOOR}) from the mean corrected baseline",
    ),
}


def bin_verdict(b: dict[str, Any], claim: str = "calibration") -> str:
    """'not judged' below MIN_JUDGED_RUNS runs, else whether the observed win rate is within
    max(3 Monte Carlo SEs, the claim's floor) of the bin's mean target m (the reported
    probability, or the baseline), with the SE taken at m."""
    if b["runs"] < MIN_JUDGED_RUNS:
        return "not judged"
    key, floor, _ = BIN_RULES[claim]
    m = b[key] / b["runs"]
    gap = abs(b["wins"] / b["runs"] - m)
    return "within" if gap <= max(3 * mc_se(m, b["runs"]), floor) else "outside"


# The Claim cell of each reliability row, by its claim. Only claims in BIN_RULES judge bins.
RELIABILITY_CLAIM_TEXT = {
    "calibration": "observed within 3 SE of the mean reported in every judged bin",
    "model_check": (
        f"observed within max(3 SE, {MODEL_ERROR_FLOOR}) of the mean posted baseline in every "
        "judged bin"
    ),
    "corrected": (
        f"observed within max(3 SE, {MODEL_ERROR_FLOOR}) of the mean corrected baseline in "
        "every judged bin"
    ),
    "none": "none (illustration)",
}


def bin_verdicts(row: Row, bins: list[dict[str, Any]]) -> list[str]:
    """Each bin's verdict under the row's claim; a row with no claim judges no bin."""
    if row.claim not in BIN_RULES:
        return ["not judged"] * len(bins)
    return [bin_verdict(b, row.claim) for b in bins]


def calibration_misses(bins: list[dict[str, Any]], claim: str = "calibration") -> list[str]:
    return [
        f"bin {bin_label(i)} observed win rate {BIN_RULES[claim][2]}"
        for i, b in enumerate(bins)
        if bin_verdict(b, claim) == "outside"
    ]


def detected_by(counts: dict[str, Any], look: int) -> int:
    """Runs first flagged at look ``look`` or earlier."""
    return sum(counts["first_look"][:look])


def median_look(counts: dict[str, Any], total: int) -> int | None:
    """The first look by which at least half of ``total`` runs were detected, if any."""
    return next((k for k in range(1, LOOKS + 1) if 2 * detected_by(counts, k) >= total), None)


@dataclass(frozen=True)
class PlannerCheck:
    row_id: str
    figure: str
    planned: str
    simulated: str
    agrees: bool


def planner_checks(rows: dict[str, dict[str, dict[str, Any]]]) -> list[PlannerCheck]:
    """Each figure ``abwise duration`` gives for the detection lift against its simulation,
    at 3 Monte Carlo SEs."""
    checks = []

    def rate(method: str, figure: str, count: int, planned: float, *, at_least: bool) -> None:
        row_id = f"detection/{method}-plan/{method}"
        runs = rows[row_id]["1"]["runs"]
        gap = count / runs - planned
        tolerance = 3 * mc_se(planned, runs)
        checks.append(
            PlannerCheck(
                row_id,
                f"{method}: {figure}",
                f"{'at least ' if at_least else ''}{planned:.0%}",
                _cell(count, runs),
                gap >= -tolerance and (at_least or gap <= tolerance),
            )
        )

    fixed, sequential, group = (
        rows[f"detection/{m}-plan/{m}"]["1"] for m in ("fixed", "sequential", "group-sequential")
    )
    rate(
        "fixed",
        f"detected at {planned_n('fixed'):,} per arm",
        fixed["last_look"],
        PLANNED_POWER,
        at_least=False,
    )
    n = planned_n("group-sequential")
    rate(
        "group-sequential",
        f"detected at any of {LOOKS} looks up to {n:,} per arm",
        detected_by(group, LOOKS),
        PLANNED_POWER,
        at_least=False,
    )
    # Undetected runs stop at the last look, so they use the full size.
    stops = np.repeat(
        [*look_sizes(n), n], [*group["first_look"], group["runs"] - detected_by(group, LOOKS)]
    )
    mean, se = float(stops.mean()), float(stops.std()) / math.sqrt(len(stops))
    expected = plans()["group-sequential"].diagnostics["expected_n_total_at_mde"] / 2
    checks.append(
        PlannerCheck(
            "detection/group-sequential-plan/group-sequential",
            "group-sequential: mean visitors per arm when the test stops",
            f"{expected:,.0f}",
            f"{mean:,.0f} ± {se:,.0f}",
            abs(mean - expected) <= 3 * se,
        )
    )
    n = planned_n("sequential")
    rate(
        "sequential",
        f"over the threshold at {n:,} per arm, earlier looks ignored",
        sequential["last_look"],
        PLANNED_POWER,
        at_least=False,
    )
    half_n = plans()["sequential"].diagnostics["n_per_variant_at_50_power"]
    look = bisect.bisect_right(look_sizes(n), half_n)
    rate(
        "sequential",
        f"detected by {half_n:,} per arm (simulated to look {look}, {look_sizes(n)[look - 1]:,})",
        detected_by(sequential, look),
        0.5,
        at_least=True,
    )
    return checks


def claim_misses(row: Row, rows: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    """The claimed bounds this row misses; empty when it meets them or claims nothing."""
    if row.claim == "none":
        return []
    counts = rows[row.id]
    if row.claim in BIN_RULES:
        return calibration_misses(counts["3"]["bins"], row.claim)
    if row.claim == "planned":
        return [
            f"{c.figure} is {c.simulated}, planned {c.planned}"
            for c in planner_checks(rows)
            if c.row_id == row.id and not c.agrees
        ]
    misses = []
    if row.claim == "non_inferiority":
        at_margin = counts["2"]
        if at_margin["non_inferior"] / at_margin["runs"] > NI_LEVEL + 3 * mc_se(
            NI_LEVEL, at_margin["runs"]
        ):
            misses.append("non-inferior at the margin more than 2.5% + 3 SE of the time")
        return misses
    null = counts["0"]
    fp = null["false_positives"] / null["runs"]
    if row.claim == "calibrated":
        if fp > ALPHA + 3 * mc_se(ALPHA, null["runs"]):
            misses.append("false-positive rate above 5% + 3 SE")
        if "1" in counts:
            eff = counts["1"]
            floor = 1 - ALPHA - 3 * mc_se(ALPHA, eff["runs"])
            for kind, name in (("abs", "absolute"), ("rel", "relative")):
                if f"{kind}_covered" in eff and eff[f"{kind}_covered"] / eff["runs"] < floor:
                    misses.append(f"{name} coverage below 95% - 3 SE")
    elif row.claim == "misuse" and fp < 0.10:
        misses.append("false-positive rate below 10%, so the misuse did not show")
    return misses


# --- Page -----------------------------------------------------------------------------------


def _rate(count: int, runs: int) -> str:
    p = count / runs
    return f"{100 * p:.1f}% ± {100 * mc_se(p, runs):.1f}"


def _cell(count: int, runs: int) -> str:
    return f"{count:,} ({_rate(count, runs)})"


def _status_text(row: Row, rows: dict[str, dict[str, dict[str, Any]]]) -> str:
    if row.claim == "none":
        return "reported only"
    if claim_misses(row, rows):
        return "**approximate**"
    return "inflated, as expected" if row.claim == "misuse" else "meets claim"


def _table(table: int, rows: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    lines = [
        "| Scenario | Method | Runs per set | False positives (null set) "
        "| Absolute coverage (effect set) | Relative coverage (effect set) | No finite bound "
        "| Status |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in (r for r in ROWS if r.table == table):
        counts = rows[row.id]
        null = counts["0"]
        cells = [
            f"`{row.scenario}`",
            row.label,
            f"{row.runs:,}",
            _cell(null["false_positives"], null["runs"]),
        ]
        if "1" in counts:
            eff = counts["1"]
            has_rel = "rel_covered" in eff
            cells += [
                _cell(eff["abs_covered"], eff["runs"]),
                _cell(eff["rel_covered"], eff["runs"]) if has_rel else "none reported",
                f"{eff['abs_null']:,} / " + (f"{eff['rel_null']:,}" if has_rel else "none"),
            ]
        else:
            cells += ["not run", "not run", "not run"]
        cells.append(_status_text(row, rows))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _non_inferiority_table(rows: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    lines = [
        "| Scenario | Method | Runs per set | Non-inferior at a true lift of -margin "
        "| Non-inferior at a true lift of 0 (power) | Status |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in (r for r in ROWS if r.table == 3):
        counts = rows[row.id]
        cells = [
            f"`{row.scenario}`",
            row.label,
            f"{row.runs:,}",
            _cell(counts["2"]["non_inferior"], counts["2"]["runs"]),
            _cell(counts["0"]["non_inferior"], counts["0"]["runs"]),
            _status_text(row, rows),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _detection_table(rows: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    lines = [
        "| Scenario | Method | Visitors per arm | Looks | Runs | Detected by the last look "
        "| Half of all runs detected by | Median first detection, detected runs only | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in (r for r in ROWS if r.table == 5):
        counts = rows[row.id]["1"]
        runs, detected = counts["runs"], detected_by(counts, LOOKS)
        half, median = "one look", "one look"
        if row.looks > 1:
            sizes = look_sizes(row.n_per_arm)
            k = median_look(counts, runs)
            half = "not reached"
            if k is not None:
                share = _rate(detected_by(counts, k), runs)
                half = f"look {k}, {sizes[k - 1]:,} per arm ({share} by then)"
            k = median_look(counts, detected)
            assert k is not None
            median = f"look {k}, {sizes[k - 1]:,} per arm"
        cells = [
            f"`{row.scenario}`",
            row.label,
            f"{row.n_per_arm:,}",
            str(row.looks),
            f"{runs:,}",
            _cell(detected, runs),
            half,
            median,
            _status_text(row, rows),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _planner_table(rows: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    return [
        "| `abwise duration` figure | Planned | Simulated | Within 3 SE |",
        "|---|---:|---:|---|",
        *(
            f"| {c.figure} | {c.planned} | {c.simulated} | {'yes' if c.agrees else '**no**'} |"
            for c in planner_checks(rows)
        ),
    ]


def _reliability_table(rows: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    lines = [
        "| Scenario | Method | Runs | Claim | Status |",
        "|---|---|---:|---|---|",
    ]
    for row in (r for r in ROWS if r.table == 4):
        cells = [
            f"`{row.scenario}`",
            row.label,
            f"{rows[row.id]['3']['runs']:,}",
            RELIABILITY_CLAIM_TEXT[row.claim],
            _status_text(row, rows),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _bin_table(row: Row, rows: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    has_baseline = row.lift_sd is not None
    lines = [
        f"`{row.scenario}`, {row.label}:",
        "",
        "| Reported probability | Runs | Mean reported "
        + ("| Baseline (posted) | Baseline (corrected) " if has_baseline else "")
        + "| Observed win rate | Bin |",
        "|---|---:|---:|" + ("---:|---:|" if has_baseline else "") + "---:|---|",
    ]
    bins = rows[row.id]["3"]["bins"]
    for i, (b, verdict) in enumerate(zip(bins, bin_verdicts(row, bins), strict=True)):
        se = observed_se(b)
        means = ["reported_sum"]
        if has_baseline:
            means += ["posted_baseline_sum", "baseline_sum"]
        if se is None:
            cells = ["none"] * (len(means) + 1)
        else:
            cells = [f"{b[key] / b['runs']:.3f}" for key in means]
            cells.append(f"{b['wins'] / b['runs']:.3f} ± {se:.3f}")
        lines.append("| " + " | ".join([bin_label(i), f"{b['runs']:,}", *cells, verdict]) + " |")
    return lines


def _revenue_result(rows: dict[str, dict[str, dict[str, Any]]], claim: str) -> str:
    """How each revenue row fares under one baseline's rule, as a clause."""
    parts = []
    for row in (r for r in ROWS if r.claim == "model_check"):
        bins = rows[row.id]["3"]["bins"]
        judged = sum(bin_verdict(b, claim) != "not judged" for b in bins)
        misses = len(calibration_misses(bins, claim))
        name = f"the multiplicative {row.lift_sd:.0%} row"
        parts.append(
            f"{name} misses in {misses} of {judged} judged bins"
            if misses
            else f"{name} is within in all {judged} judged bins"
        )
    return " and ".join(parts)


def render(data: dict[str, Any]) -> str:
    rows = data["rows"]
    rt = data["runtime"]
    approximate = [(r.id, claim_misses(r, rows)) for r in ROWS if claim_misses(r, rows)]
    matched = rows["calibration/conv-5/matched-prior"]["3"]["bins"]
    matched_verdicts = [bin_verdict(b) for b in matched]
    matched_judged = sum(v != "not judged" for v in matched_verdicts)
    matched_within = matched_verdicts.count("within")
    top = rows["calibration/revenue-heavy/lift-sd-5"]["3"]["bins"][CALIBRATION_EDGES.index(0.95)]
    top_reported, top_observed = top["reported_sum"] / top["runs"], top["wins"] / top["runs"]
    wide_gap, additive_gap = (
        max(
            abs(b["wins"] - b["baseline_sum"]) / b["runs"]
            for b in rows[f"calibration/revenue-heavy/{name}"]["3"]["bins"]
            if b["runs"] >= MIN_JUDGED_RUNS
        )
        for name in ("lift-sd-25", "additive-lift-sd-25")
    )
    additive = ROWS_BY_ID["calibration/revenue-heavy/additive-lift-sd-25"]
    additive_verdict = (
        "misses its rule" if claim_misses(additive, rows) else "meets its rule in every judged bin"
    )
    first_null = rows[f"{LOOKS}-looks/conv-5/group-sequential"]["0"]
    fresh_null = rows[FRESH_NULL]["0"]
    fresh_gap = abs(fresh_null["false_positives"] / fresh_null["runs"] - ALPHA)
    excess_verdict = (
        "so the excess in the smaller set is noise"
        if fresh_gap <= 3 * mc_se(ALPHA, fresh_null["runs"])
        else "so the rate really differs from 5%"
    )
    same_size = {
        m: rows[f"detection/fixed-plan/{m}"]["1"]
        for m in ("fixed", "group-sequential", "sequential")
    }
    detected = {m: _rate(detected_by(c, LOOKS), c["runs"]) for m, c in same_size.items()}
    half_by = {}
    for m in ("group-sequential", "sequential"):
        counts = rows[f"detection/{m}-plan/{m}"]["1"]
        k = median_look(counts, counts["runs"])
        assert k is not None
        half_by[m] = look_sizes(planned_n(m))[k - 1]
    scenario_lines = [f"- `{s.id}`: {s.description}" for s in SCENARIOS.values()]
    lines = [
        "# Validation",
        "",
        "This page shows how often each `abwise analyze` method reports a difference that is "
        "not there, how often its intervals contain the true lift, and what that safety costs in "
        "[power and time to detection](#power-and-time-to-detection). Every number comes from "
        "simulated experiments with a known truth, analysed by abwise's own code. It also shows "
        "what goes wrong when a method is used the wrong way, such as checking a fixed-horizon "
        "test every day.",
        "",
        "The page is generated by "
        "[`scripts/make_validation_page.py`](../scripts/make_validation_page.py). A slow test "
        "regenerates every count on each pull request and fails if one moves, so a change to "
        "the statistics has to update this page in the same diff.",
        "",
        "## What is simulated",
        "",
        "Each row compares a control with one treatment at alpha = 0.05, on one of these "
        "scenarios. Unless a section says otherwise, every method is run on the same simulated "
        "experiments of a scenario, so the rows of a scenario compare methods on the same data:",
        "",
        *scenario_lines,
        "",
        "Each row runs two sets of experiments:",
        "",
        "- **Null set:** no effect. A false positive is a run where the A/A check, the same rule "
        "`--aa` uses, flags the treatment. For group-sequential it is a run where |z| reaches "
        "that look's boundary.",
        "- **Effect set:** the treatment is multiplied by 1.05 (a conversion rate of 5% becomes "
        "5.25%; every revenue value is 5% higher), so the true relative lift is 5% and the true "
        "absolute lift is 5% of the control mean. A run is covered when the interval contains "
        "the true lift; a `null` bound (abwise found no finite bound) excludes nothing on its "
        "side, so it cannot miss. Whether abwise could bound the interval is reported "
        "separately: the **No finite bound** column counts runs with a `null` bound "
        "(absolute / relative), whether or not they are covered.",
        "",
        "Each cell shows the count, the rate and one Monte Carlo standard error, "
        "`sqrt(p(1 - p) / runs)`, where `p` is the observed rate. With 2,000 runs a rate near 5% "
        "has an SE of about 0.5 percentage points.",
        "",
        "## One planned look",
        "",
        "Each run is analysed once, at its full sample size. Fixed and sequential rows run "
        "2,000 experiments per set. Bayesian rows run 1,000, with `samples=4000` posterior "
        "draws, to keep the page under a few CPU-minutes. They use the first 1,000 experiments "
        "of the fixed and sequential rows, and each run's posterior draws have their own seed, "
        "separate from the data's.",
        "",
        *_table(1, rows),
        "",
        f"## {LOOKS} looks at the same experiment",
        "",
        f"Each run is analysed at {LOOKS} equally spaced looks on the same growing data. A "
        "false positive is a run flagged at any look. A run is covered when no look's interval "
        "excludes the truth, with `null` bounds treated as in the first table; the **No finite "
        "bound** column counts runs with a `null` bound at some look. Early looks of a "
        "sequential test often have an unbounded relative interval. Coverage is measured on "
        "`conv-5` only, and each set has 1,000 runs: the first 1,000 experiments of the "
        "one-look rows, whose last look is the one-look analysis. The last row is the "
        "exception, with 10,000 experiments of its own.",
        "",
        "- **fixed, checked at every look** and **bayesian, checked at every look** are the "
        "misuse: acting on the first look that looks significant.",
        "- **sequential** keeps `sequential_tau` at the first look's value for every later look, "
        "as `--state` does.",
        f"- **group-sequential** plans {LOOKS} equal looks with O'Brien-Fleming spending. Its "
        "boundaries are computed once and passed to abwise's comparison code; the false-positive "
        "rule is |z| at or above the look's boundary. abwise reports no relative interval for "
        "group-sequential.",
        "",
        *_table(2, rows),
        "",
        "The first `conv-5` group-sequential row has "
        f"{_rate(first_null['false_positives'], first_null['runs'])} false positives, which "
        "leaves open whether the true rate is above 5%. The last row settles it with 10,000 new "
        "experiments that share none with the first row: "
        f"{_rate(fresh_null['false_positives'], fresh_null['runs'])}, {excess_verdict}.",
        "",
        "## Power and time to detection",
        "",
        "At 10,000 per arm no method detects a 5% lift reliably, so the tables above do not show "
        "power. These rows use the same rates as the `conv-5` effect set, 5% against 5.25%, at "
        "the sample sizes [`abwise duration`](duration.md) plans for 80% power. A run is "
        "detected when the method flags the treatment, by the false-positive rule above.",
        "",
        f"The first four rows analyse the same 2,000 experiments of {planned_n('fixed'):,} per "
        "arm, the size at which one fixed look has about 80% power. **At that size, fixed "
        f"detects the lift in {detected['fixed']} of runs, group-sequential with {LOOKS} looks "
        f"in {detected['group-sequential']} and sequential in {detected['sequential']}.** "
        "Sequential buys the right to look at any time, without planning the looks or the end, "
        f"and pays for it in visitors: its own plan for 80% power is {planned_n('sequential'):,} "
        f"per arm, {planned_n('sequential') / planned_n('fixed'):.1f} times the fixed size, "
        f"against {planned_n('group-sequential') / planned_n('fixed'):.2f} times for "
        "group-sequential. The last two rows run those two methods at their own planned sizes, "
        f"where half of the runs are detected by {half_by['group-sequential']:,} visitors per arm "
        f"with group-sequential and {half_by['sequential']:,} with sequential.",
        "",
        "Fixed and Bayesian analyses are run once, because checking them at every look is the "
        "misuse shown above. For the others, **half of all runs detected by** counts every run, "
        "detected or not. The **detected runs only** median leaves out the runs that never "
        "detect the lift, so it flatters a method that misses many of them. Looks are 5% of "
        "the row's sample size apart, so both are rounded up to the next look.",
        "",
        *_detection_table(rows),
        "",
        "The sequential rows use the default `sequential_tau`, about 10% of the conversion "
        "rate. The cost depends on how far the true lift is from tau, so it differs for other "
        "lifts.",
        "",
        "### Does the planner agree?",
        "",
        "Each figure is what `abwise duration` reports for `--baseline-rate 0.05 "
        "--relative-mde 0.05`, with "
        f"`--looks {LOOKS}` for group-sequential, against the same runs. The sequential plan "
        "counts only a test over the threshold at the planned size, so with earlier looks "
        f"counted too, more than 80% are detected: "
        f"{_rate(detected_by(rows[SEQUENTIAL_PLAN]['1'], LOOKS), rows[SEQUENTIAL_PLAN]['1']['runs'])} here.",
        "",
        *_planner_table(rows),
        "",
        "## Non-inferiority",
        "",
        "Each run is analysed with `--non-inferiority-margin M`, which "
        "calls the treatment non-inferior when the lower bound of its 95% relative interval "
        "is above `-M`: a one-sided test at 2.5% ([Non-inferiority margin]"
        "(methods.md#non-inferiority-margin)). `fixed` runs are analysed once. `sequential` runs "
        f"are analysed at {LOOKS} equal looks with a `--state` history, and count when any look "
        "calls the treatment non-inferior. Each row runs 2,000 experiments per set:",
        "",
        "- **At the margin:** the treatment is multiplied by `1 - M`, so the true relative "
        "lift is exactly `-M`. A run that calls it non-inferior is an error, and the claim is "
        "at most 2.5%.",
        "- **At a true lift of 0:** the null set of the first table, the same experiments. A "
        "run that calls the treatment non-inferior is the right answer, so this column is the "
        "power. It is reported only.",
        "",
        "The margins differ by scenario and method, so the power is neither close to 0 nor to 1. "
        "Rows with different margins do not compare the methods.",
        "",
        *_non_inferiority_table(rows),
        "",
        "## Reliability of the probability of beating control",
        "",
        "A Bayesian analysis reports `probability_beats_control`, and `--recommend` ships when "
        "it reaches `bayes_prob_beats_control` (`--prob-threshold`, 0.95 by default). The "
        "simulations in this section show how far to trust that number:",
        "",
        "- **The Beta-Binomial code is correct, prior included.** With a prior that matches how "
        "the true rates vary, the observed win rate matches the reported probability in "
        f"{matched_within} of {matched_judged} judged bins. A gap on your data comes from the "
        "prior or the model, not from the computation.",
        "- **With the default prior and small lifts, a reported probability is overconfident.** "
        f"On realistic revenue lifts, a reported {top_reported:.2f} truly wins about "
        f"{top_observed:.0%} of the time. The default prior is flat, so it does not pull a noisy "
        "estimate toward zero. Plan for power, set a ROPE or use a stricter "
        "`bayes_prob_beats_control` (see [How often a reported probability wins]"
        "(methods.md#how-often-a-reported-probability-wins)).",
        "- **On skewed revenue at 5,000 per arm, the model's error is small but not ruled "
        f"out.** With an additive lift, the revenue row {additive_verdict}, and the observed "
        f"win rate is at most {additive_gap:.3f} from the corrected baseline. That is just "
        f"above the {MODEL_ERROR_FLOOR} floor, and in the middle bins the rule allows 3 SE, "
        f"more than {MODEL_ERROR_FLOOR}, so it cannot rule out a model error of about "
        f"{MODEL_ERROR_FLOOR} there. On the same experiments with a multiplicative lift the "
        f"gap reaches {wide_gap:.3f}, mostly because scaling the treatment also scales its "
        "SD. Smaller arms were not checked, and there the model's "
        "approximation on heavy-tailed revenue is expected to be weaker. The flat prior's overconfidence "
        "remains, so do not read a probability a few points past the threshold as a clear "
        "win.",
        "",
        "A reliable probability means what it says. Of the runs reported at about 0.9, about "
        "90% should have a treatment that truly beats control.",
        "",
        "Each run draws its own true parameters, simulates both arms, and is analysed once with "
        f"`--method bayesian` and `samples={BAYES_SAMPLES}`. Each row runs 20,000 experiments. "
        "The runs are grouped into 14 bins of reported probability: 0.1 wide from 0.1 to 0.9, "
        "with each end split at the decision threshold, so 0.90–0.95, 0.95–0.99 and 0.99–1.00 "
        "at the top and 0.00–0.01, 0.01–0.05 and 0.05–0.10 at the bottom. Each bin is "
        "half-open, `[low, high)`, and 1.0 is in the top bin. Each bin shows its runs, the "
        "mean reported probability, and the observed win rate with one Monte Carlo SE.",
        "",
        f"- **`conv-5`, matched prior Beta({CONV_TRUTH[0]:.0f}, {CONV_TRUTH[1]:.0f}):** both "
        f"arms' true conversion rates are drawn from Beta({CONV_TRUTH[0]:.0f}, "
        f"{CONV_TRUTH[1]:.0f}), whose mean is 5%, with 10,000 visitors per arm. The treatment "
        "truly wins when its true rate is above control's. The analysis passes the same prior "
        "through `priors.beta`, so the reported probability is the exact posterior probability "
        "up to the posterior draws, and the row is calibrated by construction. It checks the "
        "Beta-Binomial implementation, prior included, under a matched prior. It says nothing "
        "about how the default prior behaves on realistic effects.",
        "- **`conv-5`, default prior Beta(1, 1):** the same 20,000 experiments, with the same "
        "posterior seeds, analysed with no prior given. It is an illustration with no pass "
        "claim, so its bins are not judged. It shows that the flat prior's overconfidence hits "
        "conversion metrics too, not only revenue. The flat prior applies no shrinkage. Here "
        "the true differences average about 1.6 standard errors, and the matched prior pulls "
        "each estimate about 29% toward zero, so a flat-prior probability still overstates the "
        "chance that the treatment truly wins. The gap grows as true lifts shrink compared "
        "with the noise. The runs that cross 0.95 are partly the lucky ones, which is the "
        "[winner's curse](agents.md#agent-playbook).",
        "- **`revenue-heavy`, multiplicative lifts ~ N(0, 5%):** each run draws a true relative lift `r` "
        "from N(0, 0.05²) and multiplies every treatment revenue value by `1 + r`, with 5,000 "
        "visitors per arm. The treatment truly wins when `r` is above 0. The analysis uses the "
        "default reference prior. Lifts of a few percent are realistic, and the relative SE "
        "here is about 19%, so the true lift is small compared with the noise.",
        "- **`revenue-heavy`, multiplicative lifts ~ N(0, 25%):** the same draws with wider "
        "lifts, so the top and bottom bins fill up. Each run draws a standard normal `u` and "
        "sets `r = τu`, so all three revenue rows see the same control data and the same `u`, "
        "scaled to their τ.",
        "- **`revenue-heavy`, additive lifts ~ N(0, 25%):** the 25% row's experiments, with the "
        "same posterior seeds, but the lift is added instead of multiplied: every treatment "
        "revenue value gets `μ_c · r` added, with `μ_c` the true control mean. The treatment's "
        "mean moves by the same amount as in the 25% row, and its SD does not change.",
        "",
        "Each revenue bin also shows two **baselines**, the mean probability that a correctly "
        "specified model would report. That model has a Normal likelihood for the run's "
        "relative estimate and the true lift distribution N(0, τ²) as its prior, so it reports "
        "`Φ(z · τ / sqrt(τ² + σ²))`. The two baselines differ in `z` and `σ`, and both come from "
        "the arms' sums, not from the reported probability, which can be exactly 0 or 1.",
        "",
        "- **Posted baseline:** the baseline in the rules posted before any run. It takes the "
        "relative estimate `rel = mean_t / mean_c - 1`, its delta-method SE "
        "`σ = (1 + rel) · sqrt(s_t² / (n_t · mean_t²) + s_c² / (n_c · mean_c²))`, and "
        "`z = rel / σ`. The multiplicative rows' status and bin verdicts use this baseline.",
        "- **Corrected baseline:** changed after the first run, because the posted baseline is "
        "wrong even on exactly Normal arms ([details](#appendix-changes-after-the-first-run)). "
        "It takes `z = (mean_t - mean_c) / se` with `se = sqrt(s_t² / n_t + s_c² / n_c)`, and "
        "`σ = se / μ_c`, with `μ_c` the true control mean. It is exact on Normal arms whose SD "
        "does not change with the lift. The additive row's status and bin verdicts use it, "
        "because its rule named it before that row's run.",
        "",
        "The gap between the mean reported probability and the corrected baseline is the cost "
        "of the flat prior. The gap between the corrected baseline and the observed win rate is "
        "model error that abwise and the baseline share, because both read the same `z`. It has "
        "two sources. Skewed, zero-inflated revenue is one, because a large buyer raises both "
        "an arm's mean and its SE. The multiplicative design is the other. Multiplying the "
        "treatment by `1 + r` also scales its SD, and the baseline does not model that. At "
        "τ = 5% the SD moves by about 5%, so the second source is small. At τ = 25% it is "
        "large, so that row's gap does not measure the revenue model alone. The additive row "
        "removes the second source, so its gap is the cost of the Normal model on this revenue, "
        "at 5,000 per arm.",
        "",
        "The rules were posted on [issue #395]"
        "(https://github.com/ioyard/abwise/issues/395#issuecomment-7581001741) before any run. "
        f"Only bins with at least {MIN_JUDGED_RUNS} runs are judged. For the matched-prior "
        "row, the observed win rate in each judged bin must be within three Monte Carlo SEs of "
        "the bin's mean reported probability `m`, with the SE taken at `m`: "
        "`sqrt(m(1 - m) / runs)`. Across 14 bins, a correct implementation misses about 5% of "
        "the time. For both multiplicative rows, the observed win rate in each judged bin must "
        f"be within `max(3 SE, {MODEL_ERROR_FLOOR})` of the bin's mean posted baseline `b`, "
        "with the SE taken at `b`. The additive row's rule, [posted on issue #434]"
        "(https://github.com/ioyard/abwise/issues/434#issuecomment-7603109437) before its run, "
        "is the same against the corrected baseline. The "
        f"{MODEL_ERROR_FLOOR} floor is the smallest model error worth "
        "acting on. At 0.95 it means 7% wrong calls instead of 5%, which is 40% more. No row "
        "is judged on the gap between the reported probability and the observed win rate. A "
        "row that misses its rule in any bin is marked **approximate**.",
        "",
        *_reliability_table(rows),
        "",
        f"Against the corrected baseline, {_revenue_result(rows, 'corrected')}.",
        "",
        *(line for r in ROWS if r.table == 4 for line in [*_bin_table(r, rows), ""]),
        "## What each method claims",
        "",
        "A row's status checks a claimed bound at three Monte Carlo SEs of the nominal rate, "
        "`sqrt(0.05 * 0.95 / runs)`, or `sqrt(0.025 * 0.975 / runs)` for non-inferiority. A row "
        "that misses one is kept as it is and marked "
        '**approximate**, never reseeded or tuned. A misuse row is marked "inflated, as '
        'expected" when its false-positive rate is at least 10%.',
        "",
        "Each claim holds only under its method's assumptions, so a row that meets it here says "
        "that the assumptions held well enough in that scenario, not that they always do:",
        "",
        "- **fixed** claims a false-positive rate of at most 5% and 95% coverage at one planned "
        "look. The z- and Welch tests behind it are large-sample approximations: with "
        "heavy-tailed revenue and a small arm a single fixed-horizon look can reject about 10% "
        "of the time ([Group-sequential tests](methods.md#group-sequential-tests)). It claims "
        "nothing when checked repeatedly, and its misuse rows show a rate well above 5%: "
        "Armitage, McPherson and Rowe (1969) give 24.8% for 20 looks at normal data.",
        "- **sequential** (mSPRT) claims at most 5% false positives and at least 95% coverage "
        "over every look at once, however often you check. That is exact for a normal statistic "
        "with known variance and a `sequential_tau` fixed before the data; here the variance is "
        "estimated, and tau is the default, set from the data (from the first look's data in "
        "the repeated-look table), so the guarantee holds approximately (the **Units** note in [Statistical methods](methods.md) on the "
        "default tau, [Sequential looks](methods.md#sequential-looks---state) on pinning it).",
        f"- **group-sequential** claims the same over its planned looks, here {LOOKS}, when the "
        "looks happen as planned. Its boundaries assume each look's z-statistic is normal, so "
        "the guarantee is asymptotic: with heavy-tailed revenue and a small arm it can reject "
        "up to about 17% of the time at alpha 0.05 "
        "([Group-sequential tests](methods.md#group-sequential-tests)).",
        "- **bayesian** reports posterior probabilities and credible intervals. It makes no "
        "frequentist claim, so its rows are reported only. The false-positive rule is the A/A "
        "check's: P(treatment beats control) at or beyond 97.5% or 2.5%. Repeated looks inflate "
        "it like they inflate the fixed test, and abwise flags them with "
        "`bayesian_repeated_looks` when it can see them through `--state`.",
        "- **fixed with a non-inferiority margin** claims that a treatment exactly `M` worse "
        "is called non-inferior at most 2.5% of the time (`alpha / 2`, one treatment). It "
        "rests on the same large-sample interval as the fixed rows above.",
        "- **sequential with a non-inferiority margin** claims the same over every look at once. "
        "The exact bound for a normal statistic with known variance is `(alpha / 2) / (1 - "
        "alpha / 2)`, 2.56% ([Statistical guardrails](methods.md#statistical-guardrails)).",
        "- **`abwise duration`** claims the planned figures in [Does the planner agree?]"
        "(#does-the-planner-agree). A detection row at a method's own planned size meets its "
        "claim when each of that method's figures is within three Monte Carlo SEs. The other "
        "detection rows are reported only.",
        "",
        "`abwise did` is not simulated on this page, but its p-value and interval hold for one "
        "analysis at an end date fixed in advance, so decide that date before launch and treat "
        "interim runs as descriptive. In a separate one-off simulation of 1,000 geo tests with "
        "no true effect ([#607](https://github.com/ioyard/abwise/issues/607)), which this page "
        "does not regenerate, one planned analysis gave 4.7% false positives at alpha 0.05 "
        "(Monte Carlo SE 0.7%) and stopping at the first significant of 6 weekly runs gave "
        "12.7% (SE 1.1%).",
        "",
    ]
    if approximate:
        lines += [
            "Rows marked approximate, by row id (`table/scenario/method`), with the bound each "
            "misses.",
            "",
            *(f"- `{row_id}`: {'; '.join(misses)}." for row_id, misses in approximate),
            "",
        ]
    lines += [
        "## Appendix: changes after the first run",
        "",
        "**The revenue baseline's `σ`.** The rules defined `σ` as the delta-method SE of "
        "`rel = mean_t / mean_c - 1`, with `z = rel / σ`. That baseline is wrong even on "
        "exactly Normal arms. The noise in `mean_c` moves both `rel` and its SE, so the SE "
        "grows with the estimate. On exactly Normal arms, the posted baseline is about 0.15 off "
        "the true posterior in the end bins. The corrected baseline divides the difference in "
        "means by the true control mean, so its `σ` does not move with the estimate. The page "
        "reports the corrected baseline beside the posted one, but a rule changed after seeing "
        "the data does not decide a row's status. The additive row's rule named the corrected "
        "baseline before that row's run, so it decides that row's status. Against the posted "
        "baseline, "
        f"{_revenue_result(rows, 'model_check')}. Against the corrected baseline, "
        f"{_revenue_result(rows, 'corrected')}.",
        "",
        "**The matched-prior row's false-alarm rate.** The rules said that across 14 bins a "
        "correct implementation misses about 4% of the time. Simulation puts it at about 5%. "
        "The two end bins hold only a few expected wins each, so their tails trip more often "
        "than a normal approximation says.",
        "",
        "## Regenerate",
        "",
        "<!-- docs-test: skip -->",
        "```bash",
        "uv run python scripts/make_validation_page.py --jobs 2",
        "```",
        "",
        f"The last run took {rt['wall_seconds']} seconds of wall time and {rt['cpu_seconds']} "
        f"CPU-seconds with `--jobs {rt['jobs']}` on a {rt['cpus']}-core machine. The simulated "
        "experiments use `numpy.random.default_rng([BASE, crc32(scenario), part])` with "
        f"`BASE = {data['base_seed']}` and part 0 for the null set, 1 for the effect set, 2 "
        "for the margin set and 3 for the calibration set, so every method sees the same data "
        "and adding a row changes no other row. The detection rows and the fresh "
        "group-sequential row replace `scenario` with a key of their own. Each Bayesian "
        "run's `random_seed` comes from "
        '`SeedSequence([BASE, crc32("posterior/" + scenario), part, run])`. The counts below '
        "feed the tables and the tests.",
        "",
        DATA_START,
        json.dumps(data, indent=1, sort_keys=True),
        DATA_END,
        "",
    ]
    return "\n".join(lines)


def load(text: str) -> dict[str, Any]:
    """The counts embedded at the end of the page."""
    start = text.index(DATA_START) + len(DATA_START)
    end = text.index(DATA_END, start)
    return json.loads(text[start:end])


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate docs/validation.md.")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes (default 1)")
    parser.add_argument("--output", type=Path, default=PAGE)
    args = parser.parse_args()
    data = run_all(args.jobs)
    args.output.write_text(render(data), encoding="utf-8")
    rt = data["runtime"]
    print(f"wrote {args.output}: {rt['wall_seconds']} s wall, {rt['cpu_seconds']} CPU-s")


if __name__ == "__main__":
    main()

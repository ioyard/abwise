from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, TypeGuard


@dataclass(frozen=True)
class NamedControl:
    """The control arm the caller named; ``label`` says in errors where the name came from."""

    name: str
    source: Literal["cli", "config"]
    label: str


@dataclass
class VariantInput:
    name: str
    visitors: int
    conversions: int = 0
    revenue_sum: float | None = None
    revenue_sum_squares: float | None = None
    is_control: bool = False
    expected_share: float | None = None
    numerator_sum: float | None = None
    numerator_sum_squares: float | None = None
    denominator_sum: float | None = None
    denominator_sum_squares: float | None = None
    numerator_denominator_sum: float | None = None
    covariate_sum: float | None = None
    covariate_sum_squares: float | None = None
    outcome_covariate_sum: float | None = None
    covariate_sums: list[float] | None = None
    covariate_gram: list[list[float]] | None = None
    outcome_covariate_sums: list[float] | None = None
    values: list[float] | None = None
    # Centred sum of squares from raw rows only, never from JSON.
    revenue_centred_ss: float | None = None
    # Centred ``(s_yy, s_xx, s_xy)`` of numerator and denominator, from raw rows only.
    ratio_centred_sums: tuple[float, float, float] | None = None


@dataclass
class GuardrailInput:
    name: str
    control: float | None = None
    treatment: float | None = None
    direction: str = "decrease"
    max_relative_change: float = 0.0
    metric: str | None = None
    variants: list[VariantInput] | None = None
    sequential_tau: float | None = None
    test: str | None = None
    quantile: float | None = None


METRIC_COLUMN_KEYS = ("column", "numerator_column", "denominator_column")


def names_metric_column(entry: Any) -> TypeGuard[dict[str, Any]]:
    """Whether a guardrail or secondary metric entry takes its values from a table's columns."""
    return isinstance(entry, dict) and any(key in entry for key in METRIC_COLUMN_KEYS)


DIRECTIONS = ("increase", "decrease")
GUARDRAIL_TESTS = ("harm", "non_inferiority")
GUARDRAIL_HOLD_NOTE = "Not shipped: the non-inferiority guardrail(s)"


@dataclass
class SecondaryMetricInput:
    name: str
    metric: str
    variants: list[VariantInput]
    sequential_tau: float | None = None
    quantile: float | None = None


DEFAULT_MAX_EXPECTED_LOSS = 0.001
DEFAULT_MAX_RELATIVE_EXPECTED_LOSS = 0.01


BAYESIAN_POLICY_KEYS = (
    "bayes_prob_beats_control",
    "max_expected_loss",
    "max_relative_expected_loss",
)


@dataclass
class DecisionThresholds:
    """Bayesian ship thresholds; at most one of the two expected-loss caps is set."""

    bayes_prob_beats_control: float = 0.95
    max_expected_loss: float | None = None
    max_relative_expected_loss: float | None = None


@dataclass
class DecisionPolicy:
    enabled: bool = False
    thresholds: DecisionThresholds | None = None
    source: str = "none"
    must_not_break_strata: tuple[str, ...] = ()


@dataclass
class BetaPrior:
    alpha_prior: float
    beta_prior: float


@dataclass
class NigPrior:
    mu0: float
    kappa0: float
    alpha0: float
    beta0: float


@dataclass
class BayesianPriors:
    beta: BetaPrior | None = None
    nig: NigPrior | None = None


@dataclass
class StratumInput:
    name: str
    variants: list[VariantInput]
    # Weight per variant name, when this stratum ran at its own split.
    expected_split: dict[str, float] | None = None


@dataclass(frozen=True)
class CrossFitCupedPayload:
    """Cross-fitted CUPED moments. Set by row-level connectors only, never from JSON."""

    folds: int
    seed: int
    arms: dict[str, dict[str, Any]]
    diagnostics: dict[str, Any]


@dataclass(frozen=True)
class RowCupedMomentsPayload:
    """Centred CUPED moments of raw rows. Set by row-level connectors only, never from JSON.

    Each arm holds ``n``, ``s_yy``, ``x_offset`` (covariate mean minus the shared origin), ``s_xx``
    and ``s_xy``.
    """

    covariate_origin: list[float]
    arms: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class RowArpuMomentsPayload:
    """Each arm's centred sum of squared revenue. Set by row-level connectors only, never from JSON."""

    arms: dict[str, float]
    strata: dict[str, dict[str, float]]


@dataclass(frozen=True)
class RowRatioMomentsPayload:
    """Each arm's centred ``(s_yy, s_xx, s_xy)``. Set by row-level connectors only, never from JSON."""

    arms: dict[str, tuple[float, float, float]]
    strata: dict[str, dict[str, tuple[float, float, float]]]


@dataclass(frozen=True)
class RowMetricMomentsPayload:
    """The centred sums of guardrails and secondary metrics read from columns, by list and index.

    Set by row-level connectors only, never from JSON.
    """

    metrics: dict[tuple[str, int], RowArpuMomentsPayload | RowRatioMomentsPayload]


@dataclass(frozen=True)
class RowWinsorization:
    """The ``--winsorize`` capping applied. Set by row-level connectors only, never from JSON."""

    quantile: float
    covariates: bool
    cap: float | None


class RowBootstrapCI(dict):
    pass


@dataclass
class AnalysisInput:
    experiment_name: str
    method: str
    variants: list[VariantInput]
    primary_metric: str = "conversion_rate"
    primary_direction: str = "increase"
    alpha: float = 0.05
    sequential_tau: float | None = None
    quantile: float | None = None
    correction: str | None = None
    guardrails: list[GuardrailInput] = field(default_factory=list)
    secondary_metrics: list[SecondaryMetricInput] = field(default_factory=list)
    secondary_correction: str | None = None
    decision_policy: DecisionPolicy = field(default_factory=DecisionPolicy)
    random_seed: int = 7
    samples: int = 50000
    input_interpretation: dict[str, Any] = field(default_factory=dict)
    expected_split: list[float] | dict[str, float] | None = None
    look_id: str | None = None
    priors: BayesianPriors | None = None
    rope: tuple[float, float] | None = None
    relative_rope: tuple[float, float] | None = None
    non_inferiority_margin: float | None = None
    planned_n_total: int | None = None
    strata: list[StratumInput] = field(default_factory=list)
    covariate_names: list[str] | None = None
    cross_fit_cuped: CrossFitCupedPayload | None = None
    winsorization: RowWinsorization | None = None
    cuped_row_moments: RowCupedMomentsPayload | None = None
    stopped_arms: list[str] = field(default_factory=list)

    @property
    def lower_is_better(self) -> bool:
        return self.primary_direction == "decrease"

    @property
    def n_comparisons(self) -> int:
        """The correction family: a stopped arm stays in it, so its alpha is never reused."""
        return sum(1 for v in self.variants if not v.is_control) + len(self.stopped_arms)


@dataclass
class AnalysisSettings:
    primary_metric: str
    alpha: float
    multiple_comparisons: dict[str, Any]
    sequential_tau: float | None
    samples: int | None
    random_seed: int | None
    priors: dict[str, Any]
    decision_policy: dict[str, Any]
    input_interpretation: dict[str, Any]
    input_hash: str
    abwise_version: str
    sequential_state: dict[str, Any] | None = None
    group_sequential: dict[str, Any] | None = None
    config_source: str | None = None
    look_id: str | None = None
    replayed_look: bool = False
    run_at: str | None = None
    rope: list[float] | None = None
    relative_rope: list[float] | None = None
    non_inferiority: dict[str, Any] | None = None
    planned_n_total: int | None = None
    primary_direction: str = "increase"


@dataclass
class RatioComponentLift:
    """Per-unit mean of one side of a ratio (numerator or denominator) in each arm."""

    control_mean: float
    treatment_mean: float
    absolute_lift: float
    relative_lift: float | None
    standard_error: float


@dataclass
class RatioDenominatorLift(RatioComponentLift):
    """The denominator side, with each arm's Kish effective number of rows (clusters)."""

    # Kish: (sum d)^2 / sum d^2 over the arm's row denominators d.
    control_effective_clusters: float
    treatment_effective_clusters: float


@dataclass
class RatioComponents:
    numerator: RatioComponentLift
    denominator: RatioDenominatorLift


@dataclass
class NonInferiorityResult:
    """A treatment's non-inferiority verdict against a relative margin.

    True when ``relative_ci_low`` is above ``-margin`` (or ``relative_ci_high`` below ``margin``
    when lower is better), one-sided at half of ``alpha_per_comparison``. None without a bound.
    """

    margin: float
    deciding_bound: float | None
    non_inferior: bool | None
    null_reason: str | None = None
    non_inferior_look: int | None = None


@dataclass
class ComparisonResult:
    treatment: str
    control: str
    metric: str
    control_rate: float
    treatment_rate: float
    absolute_lift: float
    relative_lift: float | None
    test: str | None = None
    p_value: float | None = None
    raw_p_value: float | None = None
    test_statistic: float | None = None
    degrees_of_freedom: float | None = None
    e_value: float | None = None
    e_threshold: float | None = None
    significant: bool | None = None
    probability_beats_control: float | None = None
    expected_loss: float | None = None
    probability_in_rope: float | None = None
    probability_above_rope: float | None = None
    probability_below_rope: float | None = None
    rope_status: str | None = None
    non_inferiority: NonInferiorityResult | None = None
    probability_best: float | None = None
    multi_arm_expected_loss: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    ci_level: float | None = None
    relative_ci_low: float | None = None
    relative_ci_high: float | None = None
    sequential_tau: float | None = None
    ratio_components: RatioComponents | None = None
    quantile: float | None = None
    null_reason: str | None = None


@dataclass
class BayesianArmSummary:
    variant: str
    is_control: bool
    probability_best: float
    multi_arm_expected_loss: float | None


@dataclass
class GuardrailResult:
    name: str
    direction: str
    control: float
    treatment: float
    relative_change: float | None
    max_relative_change: float
    passed: bool
    reason: str
    variant: str | None = None
    mode: str = "threshold"
    comparison: ComparisonResult | None = None
    test: str | None = None
    outcome: str | None = None
    diagnostics: list[str] | None = None


@dataclass
class SecondaryMetricResult:
    name: str
    metric: str
    comparisons: list[ComparisonResult]
    bayesian_arms: list[BayesianArmSummary] | None = None
    diagnostics: list[str] = field(default_factory=list)


@dataclass
class DecisionEvidence:
    """The statistic a recommendation was decided on; ``kind`` names what the number is."""

    kind: str
    value: float | None


@dataclass
class Recommendation:
    action: str
    rationale: str
    evidence: DecisionEvidence
    next_best_action: str
    risk_flags: list[str] = field(default_factory=list)


@dataclass
class SrmResult:
    passed: bool
    p_value: float
    test: str
    variants: list[str] | None
    observed: list[int]
    expected: list[float]
    expected_proportions: list[float]
    reason: str


@dataclass
class StratumResult:
    name: str
    weight: float
    visitors: int
    srm: SrmResult
    comparisons: list[ComparisonResult]
    bayesian_arms: list[BayesianArmSummary] | None = None


@dataclass
class InteractionContrast:
    stratum_a: str
    stratum_b: str
    lift_a: float
    lift_b: float
    contrast: float
    se: float | None = None
    p_value: float | None = None
    raw_p_value: float | None = None
    test_statistic: float | None = None
    degrees_of_freedom: float | None = None
    e_value: float | None = None
    e_threshold: float | None = None
    significant: bool | None = None
    probability_positive: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    ci_level: float | None = None
    sequential_tau: float | None = None
    null_reason: str | None = None


@dataclass
class InteractionResult:
    treatment: str
    control: str
    metric: str
    omnibus_q: float | None = None
    omnibus_df: int | None = None
    omnibus_p_value: float | None = None
    omnibus_significant: bool | None = None
    contrasts: list[InteractionContrast] = field(default_factory=list)
    omnibus_excluded_strata: list[str] = field(default_factory=list)
    null_reason: str | None = None


@dataclass
class StratumRegression:
    stratum: str
    treatment: str


@dataclass
class StratifiedResult:
    strata: list[StratumResult]
    overall: list[ComparisonResult]
    interactions: list[InteractionResult]
    regression_test_level: float
    regressions: list[StratumRegression]
    bayesian_arms: list[BayesianArmSummary] | None = None
    risk_flags: list[str] = field(default_factory=list)


SCHEMA_VERSION = "1"
MAX_UNMAPPED_COLUMNS = 20


@dataclass
class AnalysisResult:
    experiment_name: str
    method: str
    analysis_settings: AnalysisSettings
    control_variant: str
    comparisons: list[ComparisonResult]
    guardrails_passed: bool
    guardrails: list[GuardrailResult]
    srm: SrmResult
    recommendation: Recommendation | None
    bayesian_arms: list[BayesianArmSummary] | None = None
    secondary_metrics: list[SecondaryMetricResult] = field(default_factory=list)
    risk_flags: list[str] = field(default_factory=list)
    next_steps: list[dict[str, Any]] = field(default_factory=list)
    not_checked: list[str] = field(default_factory=list)
    unmapped_columns: list[str] | None = None
    unmapped_column_count: int | None = None
    aa_check: dict[str, Any] | None = None
    stratified: StratifiedResult | None = None
    stopped_arms: list[dict[str, Any]] | None = None
    srm_since_stop: SrmResult | None = None
    # Set when the strata ran at different splits. ``comparisons`` and ``bayesian_arms`` are then
    # the stratum-weighted ones, and ``to_dict`` nulls them at the top level.
    pooled_null_reason: str | None = None

    @property
    def failed_srm(self) -> SrmResult | None:
        """The SRM check that failed: of all users, or else of those gained since a stop."""
        checks = (self.srm, self.srm_since_stop)
        return next((c for c in checks if c is not None and not c.passed), None)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"schema_version": SCHEMA_VERSION, **asdict(self)}
        if self.stopped_arms is None:
            del out["stopped_arms"], out["srm_since_stop"]
        reason = out.pop("pooled_null_reason")
        if reason is not None:
            named = ("treatment", "control", "metric")
            out["comparisons"] = [
                {k: v if k in named else None for k, v in row.items()} | {"null_reason": reason}
                for row in out["comparisons"]
            ]
            out["bayesian_arms"] = None
        return out

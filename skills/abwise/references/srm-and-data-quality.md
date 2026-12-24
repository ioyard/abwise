# SRM and data-quality gates

Read this when `srm.passed` is `false`, a data-quality flag appears in `risk_flags`, or you run an A/A check.

## Diagnosing a failed SRM check

1. **Size the shortfall.** Using `srm.variants`, compute `srm.observed - srm.expected` (and its share of `expected`) per arm and lead with it (for example, "treatment is 4% short").
2. **Localise by stratum.** Rerun full `analyze` with `--stratum-column` on platform, browser, country, app version, or exposure day and inspect `stratified.strata[].srm` (`--validate-only` raises `stratum_srm_detected` without naming the stratum). Each stratum uses `p < 0.001 / S`, so compare `srm.p_value` across strata.
3. **Account for traffic ramps.** Stratified SRM applies one expected split to every stratum. After a mid-test split change, run `abwise srm` per day or phase against the split live then. To estimate lift after a planned ramp, follow [Traffic ramps](state-and-peeking.md#traffic-ramps-restatements-and-stopping-one-arm).
4. **Small arms:** below 1,000 expected visitors per arm, `srm.test` switches to `exact_binomial` or `monte_carlo` (where `p <= 1e-06` is the Monte Carlo floor). A failure is still valid evidence.
5. **Name the likely stage** (Fabijan et al. 2019):
   - **Assignment:** bucketing bug, split change, or users re-entering under new IDs (`duplicate_units` or `cross_arm_units` point here).
   - **Execution:** redirects, crashes, or slower loads dropping events in one arm.
   - **Log processing:** bot filtering, deduplication, or late data hitting arms unevenly.
   - **Analysis:** a post-assignment filter or join, or the wrong `--expected-split`.
   - **Interference:** overlapping experiments or variants.

Recommend fixing the cause and re-running SRM. Reweighting counts hides the bias without removing it.

## Row-level flags

- **Unit IDs (`unit=`):** `duplicate_units` and `cross_arm_units` are hard data-quality gates, like SRM. `blank_unit_ids` is diagnostic (those rows were skipped by the unit checks); report it.
- **Blank outcomes:** `blank_outcomes` is diagnostic (skipped rows are counted in `input_interpretation.blank_outcomes`). Fill blanks with `0` before analysis only when blank genuinely means zero. `blank_outcome_imbalance` (`p < 0.001` across arms) is a hard gate.
- **One-arm outcome collapse (`exposed_at=`):** `one_arm_outcome_collapse` is diagnostic, so `--recommend` can still say ship. Do not pass that ship on until the cause is known. Report the arm, stratum, dates and rates in `input_interpretation.outcome_collapse_check.collapses`, and check event logs for that slice. If tracking broke, exclude that slice (those days, in that stratum) from every arm, not only the affected one, and re-run. If the product broke, the lift is real for those days: keep the rows. If the flagged days are the most recent and one arm simply converts later (such as after a free trial), analyze only users with a full conversion window, in every arm.
- **Covariate leakage:** `covariate_leakage_suspected` fires when a CUPED covariate equals the outcome or explains at least 99% of outcome variance. Confirm every `--covariate-column` predates assignment.

## A/A checks and resampling

- `--aa` checks SRM, covariate balance, and null differences on primary, secondary, and statistical guardrail metrics (`alpha / K` across `K` secondary and guardrail comparisons; `aa_check.flagged_metrics` lists failures). Threshold guardrails have no test and cannot fail `--aa`, so inspect `guardrails[].passed` directly.
- On row-level pre-period data, `--aa-resamples 1000` measures empirical false-positive rate (for example, before trusting a t-test on `heavy_tailed_revenue`).
- Resampling permutes individual rows, so it only reflects the true design when rows match the randomization unit. For cluster-randomized tests, aggregate to one row per cluster (`numerator=`, `denominator=`, `unit=<cluster id>`) before running `--aa-resamples`; member-level rows can pass even when true false positives are several times `alpha`.

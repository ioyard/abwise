---
name: abwise
description: Analyze A/B or A/B/n experiments and geo or switchback panels (difference-in-differences), check sample ratio mismatch (SRM), or plan test duration and power with the abwise CLI. Use when choosing a statistical method (sequential, group-sequential, fixed, Bayesian), running abwise on warehouse/CSV/JSON data, or turning abwise output into a ship/wait/rollback decision.
---

`abwise` is an analysis and planning CLI (no traffic allocation or live control loops). Read flags from `abwise <command> --help`, Draft 2020-12 output contracts and `risk_flags` definitions from `abwise schema --all`, and starter inputs from `abwise example-input [analyze|duration|srm|did]`. Use this skill for workflow order, method choice, and statistical sharp edges the CLI cannot enforce.

## Workflow

### 1. Check data quality first

Verify randomization health before reading any lift estimate.

- Visitor counts only: run `abwise srm --visitors 50000,48500` (or named splits like `--visitors control=50000,v1=48500 --expected-split control=0.9,v1=0.1`).
- Pre-flight dry run: run `abwise analyze <file> --method <method> --validate-only` to check `risk_flags` without running inference or mutating `--state`.
- Pre-period A/A check: run `abwise analyze <pre-period file> --method <method> --aa` only on pre-launch or true A/A data. Never run `--aa` on experiment results, where a real lift fails it.
- Full analysis: inspect `srm.passed` and top-level `risk_flags` first.
- `risk_flags: []` covers only the mapped columns. Before recommending ship, read `unmapped_columns` and `not_checked`, and compare outcome rates by day and by segment.
- **Hard gate:** if `srm.passed` is `false`, or `risk_flags` contains any gating flag (`srm_detected`, `stratum_srm_detected`, `covariate_imbalance`, `covariate_leakage_suspected`, `duplicate_units`, `cross_arm_units`, `blank_outcome_imbalance`, `state_mismatch`, `expected_split_changed`, `control_inferred`), stop lift interpretation and investigate data quality first. Follow `next_steps` when the result has it.
- On a failed SRM check, first compute treatment share by exposure day. One or more clean steps between steady shares suggest an allocation ramp, but an unexplained step may be a bucketing bug, so look for the plan in the experiment's notes, config or ticket. The allocation change defines the post-ramp window, not outcomes, so analyzing it is not post-hoc. Never pass a blended `--expected-split` to silence the flag.
  - **The plan gives the split or the steps:** that confirms the ramp, so cite it. Analyze only users first exposed after the last step, against the documented split, or every phase of a finished ramp with its own split ([Traffic ramps](references/state-and-peeking.md#traffic-ramps-restatements-and-stopping-one-arm)). If it still fails SRM, stop as above.
  - **Nobody can confirm it, or a note mentions a ramp but gives no split:** give a conditional answer. Report the lift and interval for users first exposed after the last step, say what decision follows if the ramp was planned, and state plainly that this is unconfirmed.
  - **No documented split:** say the overall SRM check could not be done. Do not assume 50/50, and do not test against the split seen in the same data, which is circular. A share that is steady across days and segments is useful evidence but does not replace the check.
- For any other SRM failure, size and localise the shortfall before reporting ([`references/srm-and-data-quality.md`](references/srm-and-data-quality.md)). Never reweight counts to make SRM pass.

### 2. Choose the statistical method

Always pass `--method`. Ask the user if the look cadence is unknown. Default to `sequential` when unsure.

- `sequential` (always-valid mSPRT): interim looks, daily monitoring, or any running test checked repeatedly on cumulative data.
- `fixed` (z, Welch t, or Fisher exact): strictly one pre-committed read at the planned end. Pass `--planned-n-total` (also supported on `bayesian`) to hold early reads.
- `group-sequential` (Lan-DeMets alpha spending): a fixed number of scheduled looks with known `--max-n-total` and the same `--state` file at every look. Units must keep arriving across looks. Once `significant` turns true, later looks keep that verdict even if the lift flips sign: report the direction from `z` at `first_crossing_look` in `previous_looks`, not the later look's `absolute_lift`. If a later look crosses as a loss after a gain, report the loss.
- `bayesian` (posterior sampling): decisions based on posterior probability to beat control, `probability_best`, `expected_loss`, or ROPE probabilities.

Read [`references/state-and-peeking.md`](references/state-and-peeking.md) before a second look, any `--state` or `--look-id` run, a mid-test traffic ramp, restated counts, stopping one arm, or a novelty check.

For sizing (`abwise duration`) or power and MDE (`abwise power`), match `--method` to the analysis method and read [`references/planning.md`](references/planning.md).

### 3. Prepare inputs honestly

- For CSV or XLSX exports, map columns explicitly with `--columns role=header,...` so column order and extra columns do not matter. With one row per user, map `outcome=`, plus `unit=` to check for duplicate and cross-arm units:
  ```bash
  abwise analyze rows.csv --method sequential \
    --columns variant=variant,outcome=purchased,unit=user_id
  ```
  With one row per variant, map the totals:
  ```bash
  abwise analyze export.csv --method sequential \
    --columns variant=variant_name,visitors=exposed_users,conversions=converters,is_control=is_control
  ```
- Never fabricate missing sufficient statistics (`revenue_sum_squares`, ratio sums, or aggregated CUPED moments). Ask for row-level data or a warehouse re-query instead.
- Never sum per-day rows into one row per variant. Returning users would be counted twice. Query cumulative distinct users per variant instead.
- Never pass session, visit, or impression counts as `conversion_rate` `visitors` when users were randomized. Correlated sessions inflate false positives well above `alpha`. Aggregate to one row per user and analyze as `ratio`.
- Prefer named splits (`--expected-split control=5,treatment=95`) over positional weights.
- When `analyze` rejects aggregated ARPU or ratio sums for variance cancellation, pass the row-level export instead.
- For revenue, ratio, or quantile metrics, CUPED/CUPAC, cluster-randomized designs, guardrails, ROPE, non-inferiority, or sparse data, read [`references/metrics-and-cuped.md`](references/metrics-and-cuped.md).
- For geo or switchback panels, read [`references/did.md`](references/did.md) and run `abwise did`.

### 4. Report results accurately

- Emit JSON (`--output result.json` or stdout) for decisions and `--report report.md` for human summaries. Use `--text` only when a human reads stdout directly.
- Pass `--no-config` on `analyze`, `duration`, or `power` for reproducible runs unaffected by `./pyproject.toml`, and check `config_source` and `config_unused`.
- Pass `--recommend` only when an automated action is requested, and add `--primary-direction decrease` for lower-is-better metrics (`abwise` never infers direction).
- Quote every interval with its own `ci_level`. One output can mix levels (for example, multiplicity-adjusted primary intervals beside a 90% guardrail interval). Never assume 95% from `alpha`.
- Quote `recommendation.evidence` by its `kind`:
  - `p_value`, `always_valid_p_value`, `repeated_p_value`, and `srm_p_value` are p-values, never "confidence" or a probability that the lift is real.
  - `probability_beats_control` is a posterior probability. Under the default flat prior it overstates true win rates when true lifts are small relative to noise, so do not treat a value just above threshold as near-certain.
  - `rule` has no numeric value.
- Never report a non-significant result as "no effect". Quote the interval or `rope_status`.
- For stratified runs, use `stratified.interactions` (`subgroup_interaction_detected`, Bonferroni-adjusted across pairs under `bayesian`) for subgroup differences rather than per-stratum p-values, and report every harmed stratum in `stratified.regressions` (`stratum_regression_detected`) even when shipping.
- Treat any contrast with a non-null `null_reason` as untested (no evidence either way).
- On `control_inferred`, find out which arm is the control and rerun with `--control NAME`. Never pass the guessed arm without confirming it.
- Check `analysis_settings.input_interpretation.primary_metric_source` when `--primary-metric` was omitted.
- When `control_rate == 0`, `relative_lift` and relative CIs are `null`. Evaluate `absolute_lift` and `ci_low`/`ci_high`.
- Exit codes: `0` is a valid run (failed SRM and A/A checks still exit `0`), `1` is a data, settings, or state error, and `2` is a CLI invocation or flag-conflict error. Run `abwise doctor --strict` once in an unverified environment.

## References

Open a reference only when the run takes its branch.

- [`references/srm-and-data-quality.md`](references/srm-and-data-quality.md): sizing and localising failed SRM, row-level unit and leakage flags, A/A resampling.
- [`references/state-and-peeking.md`](references/state-and-peeking.md): `--state`, retries, traffic ramps, restatements, `--stopped-arm`, early-stop lift inflation, group-sequential guardrails, novelty checks.
- [`references/metrics-and-cuped.md`](references/metrics-and-cuped.md): CUPED/CUPAC, heavy tails, cluster-randomized tests, guardrails, ROPE, non-inferiority, expected loss, priors, sparse data.
- [`references/planning.md`](references/planning.md): `duration` and `power` caveats, CUPED and cluster planning, ROPE power cost, sequential tau, Bayesian bounds.
- [`references/did.md`](references/did.md): geo and switchback panels (`abwise did`), pre-trend bias, staggered rollouts, randomized time windows.

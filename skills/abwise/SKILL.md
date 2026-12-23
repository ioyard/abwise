---
name: abwise
description: Analyze A/B or A/B/n experiments and geo or switchback panels (difference-in-differences), check sample ratio mismatch (SRM), or plan test duration and power with the abwise CLI. Use when choosing a statistical method (sequential, group-sequential, fixed, Bayesian), running abwise on warehouse/CSV/JSON data, or turning abwise output into a ship/wait/rollback decision.
---

`abwise` is an analysis and planning CLI (no traffic allocation or live control loops). Read live CLI flags from `abwise <command> --help` and exact Draft 2020-12 contracts from `abwise schema --all`, and a starter input from `abwise example-input [analyze|duration|srm|did]`; follow this workflow for statistical judgement and sharp edges.

## Workflow

### 1. Check SRM, validate inputs, and run A/A checks first

Verify randomization health before trusting any lift estimate.

- Visitor counts only: run `abwise srm --visitors 50000,48500` (pass `--expected-split 90,10` for unequal allocations, or name both: `--visitors control=50000,v1=48500 --expected-split control=0.9,v1=0.1`).
- Pre-flight dry run: run `abwise analyze <file> --method <method> --validate-only` to surface the data-quality `risk_flags` `analyze` would raise without running inference or mutating `--state` (matches `abwise schema validate-output`).
- Pre-period A/A test: run `abwise analyze <pre-period file> --method <method> --aa` only on data from before the change launched (or an A/A split), never on the experiment's results, where a real effect fails it, to verify SRM, CUPED covariate balance, and no primary, secondary or statistical-guardrail difference (`aa_check.passed`; failures add `aa_validation_failed` to `risk_flags` and exit `0`).
- Full analysis: inspect `srm.passed` and top-level `risk_flags` in `abwise analyze` JSON first.
- **Gate:** if `srm.passed` is `false`, or `srm_detected`, `stratum_srm_detected`, `covariate_imbalance`, `covariate_leakage_suspected`, `duplicate_units`, `cross_arm_units`, `blank_outcome_imbalance` or `state_mismatch` appears in `risk_flags`, halt lift interpretation and report a data-quality investigation first (each gates `--recommend` to `investigate_data_quality`, and all except `state_mismatch` fail `--aa`).
- **On a failed SRM check, size and localise it before reporting:** size the shortfall per arm, localise it with `--stratum-column`, and name the stage that caused it, following [`references/srm-and-data-quality.md`](references/srm-and-data-quality.md). Recommend fixing the cause and re-running the SRM check; reweighting the counts keeps the bias.

### 2. Choose the statistical method

Always pass `--method`. If the look cadence is unknown, ask the user. When unsure, use `sequential`, which stays valid at any look cadence. Match `--method` to the look cadence and decision frame:

- `sequential` (mSPRT, always-valid): use for interim looks, daily monitoring, and any running experiment re-checked on cumulative data.
- `fixed` (z / Welch t / Fisher exact): use strictly for one pre-committed read at the planned end. `--planned-n-total` (also `bayesian`) holds early reads.
- `group-sequential` (Lan-DeMets alpha spending): use when units keep arriving, the maximum duration is known and the looks are few and scheduled (weekly, say; at most 50, then exit `1`). Plan with `abwise duration --method group-sequential --looks K`, then pass its `n_total` as `--max-n-total` and the same `--state` at every look; the test stops at the first look where `significant` turns true. A later look keeps that verdict even when its lift points the other way: report the direction from the `z` at `first_crossing_look` (in `previous_looks`), not this look's `absolute_lift`.
- `bayesian` (posterior sampling): use when decisions rest on probability to beat control, joint multi-arm `probability_best`, `expected_loss`, or ROPE probabilities; supports configurable conjugate priors (`--prior-beta`, `--prior-nig`).
- Looking at an experiment more than once (`--state`, `--look-id`, scheduled group-sequential looks, repeated Bayesian reads, a traffic ramp) or asked whether a lift is a novelty effect: read [`references/state-and-peeking.md`](references/state-and-peeking.md) before the second look or the novelty check.

For sizing (`abwise duration --method <sequential|fixed|bayesian|group-sequential>`) or power/MDE (`abwise power --method <fixed|sequential>`), match `--method` to the method you will analyze with. Read [`references/planning.md`](references/planning.md) before planning.

### 3. Prepare and map inputs

- **Wide warehouse / dbt / BI exports (CSV or XLSX):** pass `--columns role=header,...` so extra columns are ignored and column order does not matter:
  ```bash
  abwise analyze export.csv --method sequential \
    --columns variant=variant_name,visitors=exposed_users,conversions=converters,is_control=is_control
  ```
- **Real sufficient statistics only:** compute every count, sum, and sum of squares from raw data or the warehouse (`revenue_sum_squares` for aggregated ARPU; all five sufficient sums for aggregated ratios; `covariate_sums`/`covariate_gram`/`outcome_covariate_sums` for aggregated multivariate CUPED). When required moments are missing, request the row-level export or re-query the warehouse rather than estimating or fabricating summary numbers. Never sum per-day rows of a daily export into one row per variant, because returning users would count twice. Re-query cumulative distinct users per variant instead.
- **XLSX workbooks, stdin, unparseable CSV, raw warehouse tables, user-randomized session counts, rejected ARPU sums, or a table analysed without `--primary-metric`:** read [`references/inputs.md`](references/inputs.md).
- **Row-level exports with a user id:** add `unit=<user id column>` to `--columns`; [`references/srm-and-data-quality.md`](references/srm-and-data-quality.md) explains the unit and blank-outcome flags it raises.
- **Revenue or ratio metrics, CUPED/CUPAC covariates, or cluster-randomized tests** (accounts, households or stores assigned whole): read [`references/metrics-and-cuped.md`](references/metrics-and-cuped.md).
- **Geo or switchback tests** (whole regions treated): read [`references/did.md`](references/did.md) and run `abwise did`.

### 4. Emit JSON for decisions, Markdown for humans

- Write structured JSON (`--output result.json` or stdout) for programmatic checks and pair it with `--report report.md` (or `--report - --output result.json`) for a human audit trail (PR comments, tickets, stakeholder summaries). `--text` prints only the Markdown report to stdout instead of JSON: use it when a human reads the output directly, never when you parse it.
- **Decide from the JSON fields:** inspect `srm.passed`, `guardrails_passed`, top-level `risk_flags`, and `comparisons` (plus `bayesian_arms` in Bayesian mode, `aa_check` under `--aa`, or `stratified` when `--stratum-column` / JSON `strata` is supplied — use `stratified.interactions` (flagged `subgroup_interaction_detected`, Bonferroni-adjusted across pairs under `bayesian` while intervals stay `1 - alpha`) for subgroup differences (in absolute lift; compare `relative_lift` too), not per-stratum p-values, and report each harmed stratum in `stratified.regressions` (`stratum_regression_detected`) even when shipping; a contrast with a non-null `null_reason` was not tested: no evidence either way).
- Pass `--recommend` only for an automated verdict (`recommendation.action`), never for a lower-is-better primary metric ([`references/metrics-and-cuped.md`](references/metrics-and-cuped.md)); otherwise judge by the user's criteria.
- Quote `recommendation.evidence` by its `kind`: `probability_beats_control` is a posterior probability, and under the default flat prior it overstates how often the treatment truly wins when true lifts are small compared with the noise, so do not read a value just past the threshold as a near-certain win (`docs/methods.md`, "How often a reported probability wins"); `p_value`, `always_valid_p_value`, `repeated_p_value` and `srm_p_value` are p-values, never "confidence" or a chance the effect is real; `rule` has no value.
- Pass `--no-config` (`analyze`, `duration`, `power`) for a reproducible run unaffected by any `./pyproject.toml` `[tool.abwise]` defaults, and check `config_source` (`analysis_settings.config_source` in `analyze`, top level in `duration` and `power`). `duration` and `power` read only `method` and `cuped_r_squared`; `config_unused` lists the `alpha` or `expected_split` they skipped. A malformed `[tool.abwise]` exits `1` naming the file and key in all three. An error that ends `This <key> is set in [tool.abwise] in <path>` comes from the config: fix that key, override it with its flag, or pass `--no-config`.

## Sharp edges

- **Exit codes:** `1` is a value, data or state error; `2` is a command-line invocation error (flags, paths, or `analyze` with no method). A failed SRM or A/A check exits `0`.
- **Method-scoped flags exit 2 on mismatch:** a flag outside its method, or a combination abwise rejects, exits `2` with a message naming it. Read [`references/flag-combinations.md`](references/flag-combinations.md) instead of retrying variations.
- **Thresholds, guardrails and sparse data:** before reporting a passed guardrail, non-significant result, ROPE or expected-loss verdict, or `sparse_conversions` interval, read [`references/metrics-and-cuped.md`](references/metrics-and-cuped.md).
- **Stdout report pairing:** `--report -` requires `--output FILE` (otherwise exit 2) so Markdown and JSON never collide on stdout; `--text` prints the report alone in place of the JSON.
- **Output paths must be distinct files:** an `--output`, `--report` or `--state` that is the input, another of those, or the `./pyproject.toml` being read exits 2 with nothing written. Name outputs differently from inputs.
- **Which arm is control:** without an `is_control` column, the variant named `control` is the control, otherwise the first row. If `control_inferred` is in `risk_flags`, the control was guessed from row order: confirm `control_variant` before reading any lift.
- **Zero control rate:** `relative_lift` and relative CIs are `null` when `control_rate == 0`; evaluate `absolute_lift` and `ci_low`/`ci_high`.
- **Unverified runtime:** run `abwise doctor --strict` once in CI or a fresh sandbox to verify the installation.

## References

Open a reference only when the run takes its branch.

- [`references/srm-and-data-quality.md`](references/srm-and-data-quality.md): sizing and localising a failed SRM check, row-level unit flags, covariate leakage, A/A resampling.
- [`references/state-and-peeking.md`](references/state-and-peeking.md): `--state` and `--look-id` for sequential, group-sequential and Bayesian looks, lock files, fixed-horizon peeking, novelty effects (the same users over two windows, first-exposure cohorts).
- [`references/planning.md`](references/planning.md): `duration` and `power` inputs, CUPED and cluster planning, Bayesian planning bounds.
- [`references/inputs.md`](references/inputs.md): XLSX sheets, stdin, CSV encoding, warehouse SQL, session denominators, rejected ARPU sums, the metric a table implies.
- [`references/metrics-and-cuped.md`](references/metrics-and-cuped.md): CUPED/CUPAC, heavy tails, cluster-randomized tests, guardrails, ROPE, expected loss, sparse conversions.
- [`references/did.md`](references/did.md): geo and switchback panels with `abwise did`.
- [`references/flag-combinations.md`](references/flag-combinations.md): which flags each method accepts and which combinations exit `2`.

For flags and output contracts at your installed version, run `abwise <command> --help` and `abwise schema --all`. For derivations, SQL templates and full input tables, read the `docs/` folder of the abwise repository at the tag matching `abwise --version`.

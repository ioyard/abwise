# Repeated looks and `--state`

Read this before a second look, any `--state` or `--look-id` run, a traffic ramp, restated data, stopping one arm, or a novelty check.

## Planned sample size and peeking

- Passing `--look-id` under `--method fixed` without `--planned-n-total` raises `fixed_horizon_peeking`. Use `--method sequential --state` for repeated looks.
- Under `fixed` or `bayesian`, pass `--planned-n-total N` on scheduled runs. Below `N`, `before_planned_sample` holds `--recommend` to `continue_collecting_data` (report as still running, not a loss). `past_planned_sample` means more than 10% past `N`: ask whether the test was already read at `N`, because re-checking inflates false positives above `alpha`. Never edit `N` to force a decision.
- Under `bayesian`, pass `--state <exp>.bayes.json` whenever an experiment may be checked more than once. From the second distinct look onward, `bayesian_repeated_looks` is added (diagnostic only). Default Bayesian thresholds were calibrated for one planned read; daily stopping over 28 days inflated null ship rates to ~21% in simulation.

## State files, retries, and locks

- Pass the same `--state <file>` (and `--experiment-name` for per-day CSVs) at every look.
- A hidden `.<name>.lock` file sits beside every state file. Leave it alone and do not commit it.
- Do not use `--force` to bypass count decreases or setting mismatches unless it is a known Bayesian restatement. On sequential state files, `--force` raises `state_mismatch` and blocks `--recommend` on that look and every later look.
- A read-only state file usually means the ledger was frozen after a decision. Report it instead of changing file permissions.
- Rerunning the latest look with identical data and settings is idempotent (`analysis_settings.replayed_look: true`, nothing recorded). If a supposedly new look comes back with `replayed_look: true`, check the export rather than reporting a new look. Never delete or hand-edit a state file to retry.
- Upgrading `abwise` between looks is safe (`abwise_version` is recorded per look and never triggers a mismatch).
- `stale_sequential_tau` means the pinned default tau is over 10x off the current data's default. Report it and suggest starting a new state file with an explicit `--sequential-tau` if needed.
- On sequential state files, guardrail regressions stick across later looks (`sequential_state.guardrails[].regressed_look`), while a primary-metric sign flip drops its carried verdict. Do not start a new state file to clear a guardrail regression.
- Looks that failed SRM are excluded from cumulative sequential and group-sequential evidence (`srm_failed_looks`).
- Under `sequential` and `group-sequential`, `--winsorize` pins its cap at `winsorization.cap_look` and excludes earlier looks. Avoid taking look 1 with only a handful of payers.
- `running_interval_inconsistent` means `running_intervals` is empty or excludes this look's estimate. Quote this look's `ci_low`/`ci_high` and ask whether outcomes use a fixed per-user window.

## Early stops, group-sequential limits, and guardrails

- **Optimistic lift at early stops:** at the first look where `sequential` or `group-sequential` turns `significant`, point lifts overstate the true effect on average. Quote the interval alongside the lift; waiting one more look usually keeps the verdict while shrinking the bias.
- **`alpha_spent_before_final_look`:** a group-sequential comparison spent all alpha before `--max-n-total`, so later looks cannot reject. Keep any earlier crossing; otherwise report inconclusive (unless `rope_status` at the alpha-spending look was `equivalent` or `futile`). Do not re-run the same data with `--method fixed` or a new state file.
- **Fixed cohorts:** `group-sequential` requires new visitors at each look. When all units enroll at launch, use `--method sequential --state` from look 1. If `first_look_near_maximum` fires (>= 80% of `--max-n-total` at look 1), report that verdict and do not raise `--max-n-total` in a new state file.
- **Guardrails beside `group-sequential`:** `group-sequential` rejects statistical guardrails and `secondary_metrics`. Run two commands on the same cumulative totals with separate state files: primary with `--method group-sequential --state <name>.primary.json`, and guardrails/secondaries with `--method sequential --state <name>.guardrails.json`. Take the primary verdict only from run 1 (ignore `comparisons` and omit `--recommend` in run 2). Run 1's `--recommend` has not seen the guardrails, so ship only if run 1 recommends `ship_<variant>` and every guardrail passes in run 2, and set explicit `sequential_tau` on secondary metrics.

## Traffic ramps, restatements, and stopping one arm

- **Traffic ramps:** never pool cumulative totals across an arm-split change (for example 5% to 50% treatment). Calendar drift creates fake lift under every method. Start `--state` and sample-size counting at the final split using only users first exposed after it; inspect earlier phases separately for harm only. To use every phase of a finished ramp, run one `--method fixed` analysis stratified by phase with each phase's planned split (`strata[].expected_split`, or `expected_share=` in `--columns`) and report `stratified.overall`. Never pass a blended `--expected-split` to clear `srm_detected`: with `--state` it raises `expected_split_changed`, which stays on every later look of that file. `--planned-split` protects alpha on a `group-sequential` ramp but does not remove this pooling bias. Before launch, recommend ramping total enrollment while keeping the split between arms fixed (for example 5% control and 5% treatment).
- **Restated counts or outcomes:** `abwise` only catches restatements when counts drop below an earlier look. Do not report a carried verdict from before a restatement. Under `sequential`, run cleaned cumulative totals into a new state file with the old `sequential_tau` passed as `--sequential-tau`. Under `group-sequential`, replay every earlier look in order with cleaned data into a new state file.
- **Stopping one arm (`--stopped-arm`):** under `sequential` (`none`, `bonferroni`, `holm`) or `group-sequential`, omit the stopped arm from the export and `--expected-split` and pass `--stopped-arm NAME` with the same `--state` file (later looks omit the flag). Keep `--alpha`, `--correction`, and `--max-n-total` unchanged. Report the stopped arm from `stopped_arms`, check `srm_since_stop`, and plan the final group-sequential look at `max_n_total_remaining`.

## Novelty and cohort checks

- **Is the lift fading for the same users?** Build one row per user with outcomes in days 0 to 6 (`orders_w1`) and days 7 to 13 (`orders_w2`) after first exposure, keeping only users whose second window closed. Run `abwise analyze <file> --method fixed --columns variant=variant,numerator=orders_w2,denominator=orders_w1,unit=user_id` once on final data. A significant negative `absolute_lift` means relative lift fell (`ratio_components` shows week 1 and week 2 lifts). Report limits: calendar shifts look like fade, the outcome must be repeatable across windows, and non-significance does not prove stability.
- **Does the lift vary by join cohort?** Group users by exposure week (or day) over a common closed post-exposure window, then run `abwise analyze <file> --method fixed --stratum-column exposure_week` once on final data. Read `stratified.interactions` and `subgroup_interaction_detected` (not per-cohort p-values), and check `relative_lift` alongside absolute lift. Never difference cumulative `--state` looks or split by calendar half.

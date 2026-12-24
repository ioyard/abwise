# Geo and switchback panels (`abwise did`)

Read this when whole regions, stores, or time slots were treated rather than individual users.

## Standard balanced-panel workflow

- Pre-flight with `abwise did panel.csv --validate-only` (checks panel balance, `pre_trend_violation`, `few_clusters`, and `negative_weights` without estimating the effect), then run `abwise did panel.csv --columns unit=...,period=...,outcome=...,treated=...` (`--output did.json --report did.md` for audit trails).
- **Period labels:** 8-digit calendar dates (`20261130`) parse as `YYYYMMDD` dates spaced in days. 6-digit `YYYYMM` labels (`202611`) stay plain integers with an 89-unit gap at year-end; convert them to ISO dates first.
- **Minimum units:** `did` requires at least 2 treated and 2 untreated units. Staggered rollouts need 2 units per launch date. A single treated region needs synthetic control or a placebo test, which `abwise` does not implement.
- **One planned read only:** `did` has no sequential method or `--state`. Agree on the end date before launch and read the p-value and interval once there; treat interim runs as descriptive only.

## Relative effect with an interval on skewed panels

When pre-launch region sizes differ widely, consider a log outcome. Choose raw or log before reading any effect, and report only that one. For logs, add a column with the natural log of each region-period total and pass it as `outcome`:

`abwise did panel_log.csv --columns unit=region,period=week,outcome=log_revenue,treated=live`

Convert `effect.estimate`, `effect.ci_low` and `effect.ci_high` with `exp(x) - 1` and report those as the relative effect and its interval.

- Parallel trends now means equal percentage growth without treatment, not equal absolute growth.
- Ignore the printed `relative_lift`. It divides the estimate by a mean log value, so it is meaningless here.
- The result is a geometric average of each region's percentage change, with every region counted equally whatever its size. It is not the percentage change in total revenue.
- If any outcome is zero, use the unlogged per-capita rate as `outcome` instead. Do not use `log(1 + y)`, because its effect depends on the unit of `y`.

## Diagnostics to report

- **`pre_trend_violation`:** halt effect interpretation.
- **Passing pre-trend check:** never claim parallel trends hold. Compare `pre_trend.effect_bias_at_minimum_detectable_slope` (linear trend bias missed ~20% of the time, higher with few units) against `effect.estimate` and flag when it is comparable in size.
- **`negative_weights`:** over 5% negative weight across treated cells; estimates can be badly biased under heterogeneous effects. Report with the estimate.
- **`influential_unit`:** name `leave_one_out.overturning_units`. Each listed unit flips significance on its own, so multiple listed units mean a fragile result, not multiple outliers.
- **`few_clusters`, `pre_trend_untested`, `zero_variance`:** report alongside the estimate (`zero_variance` means no uncertainty measure).

## Staggered rollouts and rollbacks

For launches at different dates, pass `--comparison-group`. It returns `cohorts[]` and one combined `effect` whose interval allows for shared controls.

- **The comparison group is an assumption, not a tuning knob.** Pick it before reading results, name it in the write-up, and never switch because the other one is significant.
  - `never-treated`: when units that never launch are a fair picture of the rest and there are 5 or more.
  - `not-yet-treated`: when launch order was random or unrelated to how units were trending. Prefer it when almost every unit launches in the end.
- **Both groups need units not to react before their own launch.** Ask about announcements, staff training and early access. If units could react early, code `treated = 1` from that date; a passing pre-trend check does not rule it out.
- **`treated_cells_not_estimated`:** say which cohorts and periods the combined effect leaves out.
- **Dropping units to clear an error** (a lone launch, one never-treated unit, already treated in period 1) narrows what the estimate covers. Say so.
- For a rollback where controls stay treated, code `treated = 1` from switch-off onward (sign reversed; assumes prior effect had settled).
- If the error names units switching more than once, investigate outages or logging glitches; never flip cells to pass the check.

## Single-market randomized time windows

When time blocks in one market (or several markets on one shared schedule) were randomized independently with fixed probability:

- Aggregate to **one row per randomized block** (combining shared-schedule markets first; if 4-hour blocks were randomized, one row is a 4-hour block, not an hour).
- Trim carryover washout from the start of every block in SQL before aggregating; never drop whole blocks.
- Run `abwise analyze windows.csv --method fixed --columns variant=arm,outcome=mean_minutes,unit=window` (or `numerator=...,denominator=...` for totals). If the same clock windows repeat daily, `abwise did` with `unit=day,period=hour` also works.
- Never analyze orders, users, sub-block hours, or per-market copies as `analyze` rows (severe false-positive inflation). A strict alternating on/off schedule cannot be analyzed this way, and carryover past the washout biases the estimate without raising a flag.

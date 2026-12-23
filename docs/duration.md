# Duration and power

`abwise duration` estimates how many visitors, and how many days, a test needs before it can reach a decision. [`abwise power`](#power-and-minimum-detectable-effect) answers the reverse questions for a sample size you already have.

```bash
# Sequential conversion rate: mSPRT sample size
abwise duration --method sequential --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000 --n-variants 3

# Classic fixed-horizon (only valid if you look once, at the end)
abwise duration --method fixed --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000 --n-variants 3

# Group-sequential: four planned looks; the maximum sample size, about 2% above fixed-horizon
abwise duration --method group-sequential --looks 4 --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000
abwise duration --method group-sequential --spending pocock --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000

# CUPED-adjusted planning: expected R^2 = 0.30 cuts variance and required traffic by ~30%
abwise duration --method fixed --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000 --cuped-r-squared 0.3

# Cluster-randomized: whole accounts of ~25 users are assigned, intraclass correlation 0.02
abwise duration --method fixed --baseline-rate 0.04 --relative-mde 0.1 --daily-traffic 50000 --icc 0.02 --cluster-size 25

# Unequal traffic splits (e.g. 90/10 canary ramp or 80/10/10 holdout; control first)
abwise duration --method fixed --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000 --expected-split 0.9,0.1
abwise duration --method sequential --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000 --n-variants 3 --expected-split 80,10,10

# Bayesian assurance (simulation-based)
abwise duration --method bayesian --baseline-rate 0.04 --relative-mde 0.08 --daily-traffic 60000 --max-days 60

# ARPU duration planning (pass --baseline-sd or --baseline-cv)
abwise duration --metric arpu --method sequential --baseline-mean 12.5 --baseline-sd 25.0 --relative-mde 0.05 --daily-traffic 50000
abwise duration --metric arpu --method fixed --baseline-mean 12.5 --baseline-cv 2.0 --relative-mde 0.05 --daily-traffic 50000
abwise duration --metric arpu --method bayesian --baseline-mean 12.5 --baseline-sd 25.0 --relative-mde 0.1 --daily-traffic 50000 --max-expected-loss 0.05
# Same rule, scale-free: expected loss up to 1% of the baseline mean ($0.125 here)
abwise duration --metric arpu --method bayesian --baseline-mean 12.5 --baseline-sd 25.0 --relative-mde 0.1 --daily-traffic 50000 --max-relative-expected-loss 0.01

# Absolute MDE: +0.2 pp conversion, or a difference in means for a metric whose baseline is 0
abwise duration --method fixed --baseline-rate 0.04 --absolute-mde 0.002 --daily-traffic 50000
abwise duration --metric arpu --method fixed --baseline-mean 0 --baseline-sd 5 --absolute-mde 0.25 --daily-traffic 1000

# From a CSV/XLSX/JSON file or stdin (the file's `method` field counts; --method overrides it)
abwise duration examples/duration_inputs.csv
abwise duration examples/duration_inputs.xlsx --sheet Sheet1
abwise duration examples/duration_arpu.csv
echo '{"method": "sequential", "baseline_rate": 0.04, "relative_mde": 0.05, "daily_traffic": 50000}' | abwise duration -
cat examples/duration_inputs.csv | abwise duration - --input-format csv
```

Methods (there is no default: pass `--method`, a `method` input field, or set `method` in `[tool.abwise]`, otherwise `duration` exits 2, or 1 with an input file; see [Exit codes](#exit-codes)):
- `sequential`: smallest sample size at which the always-valid mSPRT test reaches the target power for every treatment arm, so at least that share of tests whose true effect is the MDE have crossed by then. It is not a limit on how long the test runs ([When a sequential test ends](#when-a-sequential-test-ends)). Diagnostics include `fixed_horizon_n_per_variant` (the fixed z-test's size; see [Mean plans](#mean-plans)), `sequential_inflation` (`n_per_variant` over `fixed_horizon_n_per_variant`: about 1.9 with the default settings and an equal split for relative MDEs of 10% to 20%, and more for smaller or larger ones; see [Choosing `--sequential-tau`](#choosing---sequential-tau)) and, when `--power` is above 0.5, `n_per_variant_at_50_power` and `estimated_days_at_50_power`, the same point for half the tests.
- `fixed`: classic fixed-horizon sample size (two-proportion z test for `conversion_rate`, Welch's t-test for `arpu`, the tests `analyze --method fixed` runs; see [Mean plans](#mean-plans)). Only valid if you analyze once.
- `group-sequential`: the maximum sample size of a group-sequential test with `--looks` equally spaced looks (default 5) and a `--spending` function (`obrien-fleming`, the default, or `pocock`): solved for the power of the statistic `analyze` uses. For `arpu` that is the fixed-horizon z-test size (the looks use z statistics) times the inflation factor `R` of Jennison & Turnbull (2000, chapter 2), the ratio of the squared drifts at which the boundaries and a single look reach the target power. For `conversion_rate` the analysis standard error is the larger of the pooled null and the unpooled one (with `--cuped-r-squared` above 0, the unpooled residual one alone, as CUPED analysis uses), so the size is solved for that statistic directly (as the `sequential` plan is): with a skewed split or a large lift, the two-proportion plan scaled by `R` would fall short of the power asked for. Pass the plan's `n_total` to `analyze --method group-sequential --max-n-total`. Diagnostics include `fixed_horizon_n_per_variant`, `fixed_horizon_n_total`, `group_sequential_inflation` (`n_total` over the fixed-horizon `n_total`: 1.025 for five O'Brien-Fleming looks, 1.21 for Pocock, at `alpha` 0.05 and 80% power with an equal split), the `critical_values` of the equally spaced looks, and `expected_n_total_at_mde`, the visitors used on average when the true effect is the MDE, since the test stops at the first crossing. See [Group-sequential tests](methods.md#group-sequential-tests).
- `bayesian`: simulation-based assurance, the probability of reaching the Bayesian decision thresholds within `--max-days`. Simulations are vectorised and the earliest qualifying day is found by doubling then bisecting, so a plan takes from under a second to about 15 seconds even over a 365-day horizon; see [Monte Carlo error](#monte-carlo-error-of-bayesian-assurance) (Beta-Binomial for unadjusted `conversion_rate`, Normal-Inverse-Gamma for `arpu` and for `conversion_rate` when `--cuped-r-squared > 0` or the plan is [cluster-randomized](#cluster-randomized-plans)).

`sequential`, `fixed` and `group-sequential` apply a Bonferroni correction across `n_variants - 1` comparisons.

Inputs:
- `--metric` chooses `conversion_rate` (default) or `arpu`.
- For `conversion_rate`: `--baseline-rate`, `--relative-mde` or `--absolute-mde`, and `--daily-traffic` are required. The planned treatment rate `baseline_rate * (1 + relative_mde)` (or `baseline_rate + absolute_mde`) must stay inside `(0, 1)`; a lift past either end is an error rather than being clamped (the same rule applies to `abwise power`).
- For `arpu`: `--baseline-mean`, either `--baseline-sd` or `--baseline-cv` (`sd = |mean| * cv`, not both), `--relative-mde` or `--absolute-mde`, and `--daily-traffic` are required.
  - To fill `--baseline-cv` from past data, run `abwise analyze` (add `--validate-only` to skip the test) on a past test or an A/A split of history, measured over a window as long as the planned test, and copy the control's `per_variant_cv` from `arpu_tail_diagnostics`. Row-level input also reports `per_variant_mean`, for `--baseline-mean`. With `--winsorize`, both describe the capped values. A mean of 0 has no CV and reports `0.0`, which `duration` rejects.
- The effect size is either `--relative-mde` (a fraction of the baseline, e.g. `0.05` for +5%) or `--absolute-mde` (in metric units: a rate difference for `conversion_rate`, so `0.002` is +0.2 pp, or a difference in means for `arpu`), exactly one of them. The sample size depends only on the absolute difference and the standard deviation, so `--absolute-mde` also plans a metric whose baseline is 0 or signed (net revenue change, margin): `--baseline-mean 0` is accepted with `--absolute-mde` and `--baseline-sd` (`--baseline-cv` needs a non-zero mean). At a zero baseline, `assumptions.relative_mde` is `null`; `--method sequential` needs an explicit `--sequential-tau` in metric units, because the default (10% of the average mean) has no scale there, so pass the same value to `analyze`; and `--max-relative-expected-loss` is rejected in favour of `--max-expected-loss`. An `absolute_mde` from `--input` is dropped when `--metric` overrides the file's metric (`conversion_rate` when the file names none and sets no ARPU columns), since its units belong to that metric.
- Required assumptions can come from flags or `--input`. The command never prompts. Missing values exit 2, or 1 with an input file (see [Exit codes](#exit-codes)).
- `--method` is required, as a flag or a `method` field in `--input`. Use `sequential` if you will check results as they come in, `fixed` for a single planned look, `group-sequential` for a few planned looks, `bayesian` to plan a Bayesian analysis. Pick the method you will analyze with, since `analyze` needs the same `--method`.
- Optional: `--n-variants` (default 2, including control), `--expected-split` (comma-separated positive weights in variant order, control first, e.g. `0.9,0.1` or `80,10,10`; must have length `n_variants` and are normalized to sum to 1), `--cuped-r-squared` (expected CUPED/CUPAC variance-reduction $R^2 \in [0, 1)$, default `0.0`; scales outcome variance by $(1 - R^2)$ across all methods and metrics, and can also be defaulted via `cuped_r_squared` in `[tool.abwise]`; a `conversion_rate` plan with it above 0 is for the unpooled test CUPED analysis runs on residual moments, not the pooled two-proportion test, which matters at an uneven `--expected-split`), `--icc`, `--cluster-size` and `--cluster-size-cv` (see [Cluster-randomized plans](#cluster-randomized-plans)), `--alpha` (0.05; `alpha` in `[tool.abwise]` is not read, see `config_unused`), `--power` (in `(alpha_per_comparison, 1)` where `alpha_per_comparison = alpha / (n_variants - 1)`, default `0.8`; values at or below `alpha_per_comparison` exit 1), `--sequential-tau` (defaults to 10% of the average planned rate or mean, i.e. of the baseline and the baseline with the MDE applied, the same rule `analyze` uses), `--looks` (5, from 1 to 50) and `--spending` (`obrien-fleming`), `--prob-threshold`, `--max-expected-loss` (default `0.001`, in metric units) or `--max-relative-expected-loss` (a fraction of `|baseline_rate|` or `|baseline_mean|`, not both; see [Expected-loss thresholds](methods.md#expected-loss-thresholds)), `--assurance-target`, `--max-days`, `--input-format {json,csv}`, `--output`, `--no-config` (ignore `[tool.abwise]` in `./pyproject.toml`, its `method` and `cuped_r_squared`; without it, a malformed config there exits `1`, see [Reusable project config](inputs.md#reusable-project-config)).
- With `--expected-split`, `n_by_variant` is the smallest total whose split (the same split `power` uses for `--n-total`) gives every arm its required share, so feeding `n_total` back into `power` reproduces it. With three or more arms and one arm getting less than about 1 in 300,000 visitors, the search stops early and the total, while still enough for every arm, can exceed the smallest.
- `--input` takes a CSV/XLSX/JSON file or `-` for stdin with **named** fields/columns: `metric`, `method`, `baseline_rate`, `baseline_mean`, `baseline_sd`, `baseline_cv`, `relative_mde` or `absolute_mde`, `daily_traffic`, `n_variants`, `expected_split` (JSON array of positive numbers like `[0.9, 0.1]` or comma-separated string like `"0.9,0.1"` in CSV/XLSX), `cuped_r_squared`, `icc`, `cluster_size`, `cluster_size_cv`, `alpha`, `power`, `sequential_tau`, `looks`, `spending`, `prob_threshold`, `max_expected_loss`, `max_relative_expected_loss`, `assurance_target`, `max_days`. An XLSX workbook with more than one sheet holding data needs `--sheet`, as in `analyze` (see [CSV/XLSX input](inputs.md#csvxlsx-input)). Unknown columns or fields are an error. A JSON `null` field means the same as leaving it out, as `abwise schema duration-input` allows, so defaults and CLI flags still apply. An input holds one scenario: a single JSON object, or exactly one CSV/XLSX data row under the header (blank rows are ignored). Several data rows, or a JSON array of several entries, exit 1 with an error naming the count; run `abwise duration` once per scenario. CLI flags override input values (which override `[tool.abwise]` `method` and `cuped_r_squared`); either expected-loss flag replaces both expected-loss fields from the file, either MDE flag replaces both MDE fields, and a file setting both of a pair exits 1 (both flags of a pair exit 2).
- Settings the chosen metric or method does not use are an error rather than being silently ignored (exit 2 when any of them is a flag, 1 when all come from the input file): `--baseline-rate` is rejected for `arpu`; `--baseline-mean`, `--baseline-sd`, and `--baseline-cv` are rejected for `conversion_rate`; `--alpha`, `--power` and `--sequential-tau` do not apply to `bayesian`; `--prob-threshold`, `--max-expected-loss`, `--max-relative-expected-loss`, `--assurance-target` and `--max-days` apply only to `bayesian`; `--sequential-tau` applies only to `sequential`; `--looks` and `--spending` apply only to `group-sequential`.
- With neither `--max-expected-loss` nor `--max-relative-expected-loss`, Bayesian plans use `analyze --recommend`'s defaults: `--max-relative-expected-loss 0.01` for `arpu` and clustered (ratio) plans, `--max-expected-loss 0.001` for `conversion_rate`.
- Bayesian plans report `expected_loss_threshold` (`absolute` or `relative`), `max_relative_expected_loss` and `max_expected_loss` (the absolute cutoff simulated) in `assumptions`, matching `analyze`'s `analysis_settings.decision_policy.thresholds`. When `--cuped-r-squared > 0`, `assumptions.cuped_r_squared` is also included.
- `--prob-threshold` must be in `(0, 1)`, `--assurance-target` in `(0, 0.998]` (see [Monte Carlo error of Bayesian assurance](#monte-carlo-error-of-bayesian-assurance)) and `--max-days` from 1 to 36500 (100 years), whether set by flag or `--input` file; anything else exits 1 with the same message form `analyze` gives for an out-of-range threshold. A Bayesian plan sizes the test to ship the treatment, so it also exits 1 when the MDE lowers the treatment (a drop in the rate, or in the mean), however long `--max-days` is; give a positive change, or use `--method fixed` for a metric where lower is better. `fixed`, `sequential` and `group-sequential` plan two-sided tests and accept either direction. `duration` does not read these three from `[tool.abwise]`; only `method` and `cuped_r_squared` come from there. A `[tool.abwise]` `method` that is not one of the four exits `1`, naming the key. Every plan gives at least 2 visitors per arm, the minimum `abwise power` accepts: fixed-horizon plans round up to 2, so even a near-perfect `--cuped-r-squared` keeps the duration → power round trip working, and a Bayesian plan only picks a day with at least 2 per arm, reporting no day when `--max-days` is too short for that.
- Output (`abwise schema duration-output`) reports `estimated_days` (`n_total / daily_traffic` for frequentist modes), `recommended_weeks` and `recommended_days` (see [Whole weeks](#whole-weeks)), `n_by_variant` (per-arm sample sizes in variant order), `n_total`, and `n_per_variant` (control arm sample size, equal to every arm under an equal split). With unequal splits, the plan sizes for the worst-case treatment arm so every treatment reaches target power. `clustering` describes a [cluster-randomized plan](#cluster-randomized-plans), or is `null`. `config_source` is the absolute path of the `pyproject.toml` whose `[tool.abwise]` table was loaded (it can set `method` and `cuped_r_squared`), or `null` when there was none or `--no-config` was passed. `config_unused` lists the `[tool.abwise]` keys `duration` does not read that would have changed this plan, a sorted subset of `alpha` and `expected_split`: `alpha` when it differs from the alpha the plan used (not listed for `bayesian`, which has no alpha), `expected_split` when its weights differ from the plan's split (a table keyed by variant name is always listed). Pass `--alpha` or `--expected-split` to use them. It is `[]` when none apply or no config was loaded.

Example `--input` file:

```csv
method,baseline_rate,relative_mde,daily_traffic,n_variants,alpha,power
sequential,0.04,0.05,50000,3,0.05,0.8
```

ARPU `--input` file:

```csv
metric,method,baseline_mean,baseline_sd,relative_mde,daily_traffic,n_variants,alpha,power
arpu,sequential,12.5,25.0,0.05,50000,2,0.05,0.8
```

### Exit codes

A mistake in a flag exits `2`. The same mistake in the input file exits `1`, as for every [input value error](stability.md#exit-codes).

| Problem | Exit `2` | Exit `1` |
|---|---|---|
| No method, or a missing required assumption | No input file is given. | An input file is given, even when flags supply some of the values. |
| Both fields of a pair: `relative_mde` and `absolute_mde`, `max_expected_loss` and `max_relative_expected_loss`, or `baseline_sd` and `baseline_cv` | Both are flags. | Both are in the input file. An MDE or expected-loss flag replaces both fields of its pair, so the file's pair is then no error. A `--baseline-sd` or `--baseline-cv` flag does not replace both. |
| A setting the metric or method does not use, or an incomplete set of `--icc`, `--cluster-size` and `--cluster-size-cv` | At least one of the settings involved is a flag. | All of the settings involved come from the input file. |

`analyze` is different. An `analyze` input with no `method` exits `2`, as [Exit codes](stability.md#exit-codes) lists.

### Monte Carlo error of Bayesian assurance

A Bayesian plan estimates assurance by simulating experiments, so each estimate carries Monte Carlo error. With $t$ the `--assurance-target` and $n$ the number of simulated experiments, `duration` measures that error at the target, $s_t = \sqrt{t(1-t)/n}$.

`duration` simulates 300 experiments for each day the search checks. While the estimate is within $3 s_t$ of the target, it simulates more, doubling the total each time, up to 4,800 experiments. A day counts as reaching the target only when its estimate is at least $3 s_t$ above the target. A day still within $3 s_t$ after 4,800 experiments does not count. The rule therefore favors later days: a day whose true assurance is just above the target can be passed over, and, for a target of 0.8, a day just under it clears the target less than 0.5% of the time. At 4,800 experiments, $3 s_t$ is about 0.017 for a target of 0.8.

This caps the target. Even a day on which all $n$ simulated experiments ship clears $t$ only when $1 - t \ge 3 s_t$, that is $t \le n/(n+9)$, about 0.99813 at 4,800. `duration` therefore accepts `--assurance-target` up to 0.998 and exits 1 above it, instead of searching for a day it could never select. At 0.998 a day clears only when all 4,800 simulated experiments ship.

Days far from the target cost one batch, and only days near the target cost more. A plan with no day near the target runs in under a second. On four cores of an Intel i5-13500, a 5-day plan took about 1.4 seconds, a 43-day plan about 6.4 and a 496-day plan about 6. A slower 4-core machine took up to about 15 seconds.

The output reports the selected day's precision next to `diagnostics.assurance_at_selected_day`:

- `diagnostics.assurance_mc_se` is the plug-in standard error of that estimate, $\sqrt{a(1-a)/n}$, which is a precision guide and not a calibrated interval. Because the number of experiments depends on the results, the estimate scatters somewhat more than this standard error suggests. It is `0` when every simulated experiment ships, which does not mean the assurance is exactly 1.
- `diagnostics.assurance_sims_at_selected_day` is $n$, the number of simulated experiments behind the estimate.

Both are `null` when no day within `--max-days` reaches the target.

### Whole weeks

Traffic and conversion usually differ by day of the week. A 31-day test samples three weekdays five times and the other four only four times, which tilts the estimate toward those three days, so the usual practice is to run complete weeks, and at least one (Kohavi, Longbotham, Sommerfield & Henne 2009; Kohavi, Tang & Xu 2020, ch. 2). Beside the exact `estimated_days`, which is unchanged, `duration` reports `recommended_weeks` (`estimated_days` rounded up to whole weeks, at least 1) and `recommended_days` (`7 * recommended_weeks`); both are `null` when a Bayesian plan finds no day within `--max-days`. When `estimated_days` is under 7, `diagnostics.weekly_cycle_note` says the sample size is reached before a full weekly cycle.

```bash
abwise duration --method fixed --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 10000
# "estimated_days": 30.8608, "recommended_weeks": 5, "recommended_days": 35
```

For `--method sequential`, `estimated_days` is when at least `--power` of tests at the MDE have crossed, not a latest end date, and `recommended_days` rounds it up to whole weeks. When day-of-week effects matter, also take early stopping decisions at week boundaries (day 7, 14, ...): the mSPRT stays valid at any look, but a stop on day 10 carries the same weekday imbalance.

### Outcome windows

If each unit's outcome is measured over a fixed window after exposure ([Choosing the outcome window](sql.md#choosing-the-outcome-window)), plan for it in two ways:

- **Add the window to the calendar.** `estimated_days` and `recommended_days` are days of enrolment. The last units enrolled need their whole window before they count, so with a 7-day window a 21-day plan is read on day 28.
- **Measure the baseline over the same window.** Suppose 10% of users convert eventually but only 7.5% within 7 days. A +5% relative lift then needs 79,217 users per arm, not 57,763:

```bash
abwise duration --method fixed --baseline-rate 0.075 --relative-mde 0.05 --daily-traffic 10000
abwise duration --method fixed --baseline-rate 0.1 --relative-mde 0.05 --daily-traffic 10000
```

### When a sequential test ends

`n_per_variant` of a `sequential` plan is not a maximum. With a 4% baseline, a +5% MDE and 50,000 visitors a day, at least 80% of tests with a true +5% lift have crossed by 324,953 visitors per arm (day 13), and at least half by 196,283 (day 8):

```bash
abwise duration --method sequential --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000
# "n_per_variant": 324953, "n_per_variant_at_50_power": 196283
```

The rest are still running, a smaller lift takes longer, and with no lift the test usually never crosses: `analyze --recommend` keeps returning `continue_collecting_data`. Decide before the test starts how it ends:

- **A ROPE** stops a flat test. With its upper bound at the planned MDE, `analyze --method sequential --recommend --relative-rope 0.05` returns `do_not_ship`, with `rope_status: "equivalent"`, once the interval lies inside ±5% (use `--rope` for a plan made with `--absolute-mde`). It also raises the bar to ship: the estimate must reach +5%, so a smaller lift is not shipped even when significant, and a true +5% lift ships only about half the time at any one look. A lower bound can keep the planned power but ends fewer flat tests. Choose the bound with [What the upper bound costs in power](methods.md#what-the-upper-bound-costs-in-power).
- **A last day fixed in advance** covers what the ROPE has not settled by then, which it may not have at the planned size: a test still undecided on that day ends as inconclusive.

The plan assumes its `assumptions.sequential_tau`. Pass the same value to `analyze` as `--sequential-tau`, so the test you run is the one you planned.

### Choosing `--sequential-tau`

The mSPRT needs the fewest visitors when tau is close to the true absolute effect. The default tau is 10% of the average planned rate or mean, so it suits relative MDEs of about 10% to 20%. For a smaller MDE it makes the plan much larger than it needs to be. With a 4% baseline, `--alpha` 0.05 and 80% power:

| Relative MDE | `n_per_variant`, default tau | `n_per_variant`, tau = absolute MDE | Extra visitors with the default |
|---|---|---|---|
| 20% | 20,052 | 19,993 | 0.3% |
| 10% | 76,792 | 76,501 | 0.4% |
| 5% | 324,953 | 299,032 | 9% |
| 2% | 2,274,652 | 1,842,758 | 23% |
| 1% | 9,916,722 | 7,336,076 | 35% |
| 0.5% | 43,004,585 | 29,274,360 | 47% |

The extra percentage depends on the relative MDE and hardly at all on the baseline, and it is the same for `arpu`. It also grows for large MDEs, which are common at low baselines. At a 1% baseline and a +100% MDE, the default needs 7,527 visitors per arm and a tau of 0.01 needs 4,494.

For an MDE well outside 10% to 20%, set `--sequential-tau` near the absolute MDE, which the plan reports as `diagnostics.absolute_delta`. It is in metric units: 0.0004 for +1% on a 4% baseline.

```bash
abwise duration --method sequential --baseline-rate 0.04 --relative-mde 0.01 --daily-traffic 50000
# "n_per_variant": 9916722, "sequential_inflation": 2.62
abwise duration --method sequential --baseline-rate 0.04 --relative-mde 0.01 --daily-traffic 50000 --sequential-tau 0.0004
# "n_per_variant": 7336076, "sequential_inflation": 1.94
```

Choose the value before the test starts, and pass it to `analyze --method sequential --sequential-tau` at every look. If `analyze` uses its default instead, the 7,336,076 visitors per arm planned above give 60% power, not 80%.

A tau set for a small MDE costs visitors when the true lift is several times larger. These are the visitors per arm for 80% power on a 4% baseline, with tau set for a 2% MDE (0.0008) and with the default:

| True relative lift | tau = 0.0008 | Default tau |
|---|---|---|
| 2% | 1,842,758 | 2,274,652 |
| 4% | 472,071 | 521,188 |
| 6% | 233,429 | 221,303 |
| 10% | 107,675 | 76,792 |
| 20% | 44,571 | 20,052 |

The larger lifts still reach 80% power long before the 1,842,758 visitors planned for the 2% MDE. Keep the default if finding a large lift early matters more to you than a shorter plan.

### Mean plans

`arpu` plans (`duration` and `power`) make two assumptions:

- **The test is Welch's t.** `fixed` sizes the test for Welch's t, which `analyze --method fixed` runs on means: the noncentral t distribution at the Welch-Satterthwaite degrees of freedom of the planned arms, `2n - 2` with equal arms (statsmodels' `TTestIndPower`), and those of the uneven arms with `--expected-split`. `duration` searches for the smallest size that reaches the target, since the degrees of freedom change with the size. With many users this is the normal reference to within a user or two per arm (25,117 against 25,118 per arm for a baseline mean of 10, SD 20 and a 5% lift; 1,570 against 1,571 at 20%). With few users it matters: 8 users per arm detect a 45.2% lift on a mean of 100 with SD 30 at 80% power, where the normal reference said 42.0%, a lift Welch's test detects with power 0.74. Welch's test estimates its degrees of freedom from the data, slightly below `2n - 2`, so in simulation the 45.2% lift reaches 0.792 rather than 0.80. `sequential` and `group-sequential` plan a z statistic, as their analyses use, and their `fixed_horizon_n_per_variant` diagnostic is the fixed z-test's size, which can be one or two users below the `fixed` plan. A [cluster-randomized](#cluster-randomized-plans) plan is for the ratio metric's z-test.
- **Both arms have the control's SD.** `--baseline-sd` (or `|mean| * cv`) is taken as the standard deviation of both arms, whatever the lift. If a lift multiplies every user's value, as is common for revenue, the treatment SD is `sd * (1 + relative_mde)` and the plan falls short. For a baseline mean of 10 and SD 20 at the planned sizes:

  | `--relative-mde` | `n_per_variant` planned | power if the treatment SD grows with the lift |
  |---|---|---|
  | 0.05 | 25,118 | 0.780 |
  | 0.20 | 1,571 | 0.718 |

  To plan for a lift like this, pass the root mean square of the two SDs, `--baseline-sd` `sd * sqrt((1 + (1 + relative_mde)^2) / 2)`, with equal arms.

## Power and minimum detectable effect

`abwise power` takes a fixed sample size (`--n-per-variant` for an equal split, or `--n-total` with optional `--expected-split`) and solves for whichever quantity you leave out:

- give `--relative-mde`, or `--absolute-mde` (in metric units, as in `duration`), to get the **power**: the chance the test detects a lift of that size;
- leave both out to get the **minimum detectable effect (MDE)**: the smallest relative lift detectable at `--power` (in `(alpha_per_comparison, 1)` where `alpha_per_comparison = alpha / (n_variants - 1)`, default `0.8`; values at or below `alpha_per_comparison` exit 1), reported with the same difference in metric units as `absolute_mde`. At `--baseline-mean 0` no relative lift exists, so `solved_for` is `absolute_mde` and `relative_mde` is `null`.

```bash
# What power do 10,000 users per variant give for a +10% lift on an 8% baseline?
abwise power --method fixed --baseline-rate 0.08 --n-per-variant 10000 --relative-mde 0.1

# What is the smallest lift 10,000 users per variant can detect with 80% power?
abwise power --method fixed --baseline-rate 0.08 --n-per-variant 10000

# With expected CUPED variance reduction R^2 = 0.40
abwise power --method fixed --baseline-rate 0.08 --n-per-variant 10000 --cuped-r-squared 0.4

# Unequal traffic split: pass total users with --n-total and --expected-split (control first)
abwise power --method fixed --baseline-rate 0.08 --n-total 20000 --expected-split 0.9,0.1 --relative-mde 0.1
abwise power --method fixed --baseline-rate 0.08 --n-total 100000 --n-variants 3 --expected-split 80,10,10

# ARPU, 90% power
abwise power --method fixed --metric arpu --baseline-mean 12.5 --baseline-sd 25 --n-per-variant 20000 --power 0.9

# A signed metric whose baseline is 0: power for a +0.2 difference in means, then the smallest detectable one
abwise power --method fixed --metric arpu --baseline-mean 0 --baseline-sd 5 --n-per-variant 20000 --absolute-mde 0.2
abwise power --method fixed --metric arpu --baseline-mean 0 --baseline-sd 5 --n-per-variant 20000

# The same questions for the always-valid sequential test
abwise power --method sequential --baseline-rate 0.04 --n-per-variant 50000 --relative-mde 0.1

# 120 accounts per arm averaging 25 users (3,000 users), sizes varying with cv 0.6
abwise power --method fixed --baseline-rate 0.04 --n-per-variant 3000 --icc 0.02 --cluster-size 25 --cluster-size-cv 0.6
```

- `--method` is required (no default). `--method fixed` is the classic single-look two-sided test. For conversion rates, power matches statsmodels' `power_proportions_2indep` and sample size matches `samplesize_proportions_2indep_onetail` (pooled variance under the null), not `NormalIndPower` with Cohen's h, which differs most with unequal splits. For `arpu`, it is Welch's t-test (see [Mean plans](#mean-plans)); with equal arms both match statsmodels' `TTestIndPower`. A CUPED plan (`--cuped-r-squared` above 0) uses the unpooled test CUPED analysis runs on residual moments instead, and a cluster-randomized plan (`--icc`) the unpooled ratio-metric test. `--method sequential` uses the mSPRT, which needs a larger effect for the same power but lets you look as often as you like.
- `--n-variants` applies the same Bonferroni correction as `analyze` and `duration`.
- `--cuped-r-squared` ($0 \le R^2 < 1$, default `0.0`, or `cuped_r_squared` from `[tool.abwise]`) scales outcome variance by $(1 - R^2)$ to compute CUPED-adjusted power or MDE (for `conversion_rate`, of the unpooled test CUPED analysis runs; `sequential` drops the pooled null term too), and is reported in `assumptions.cuped_r_squared` when positive. `--method` can also come from `method` in `[tool.abwise]`; `bayesian`, `group-sequential` or an unknown value there exits `1`, naming the key. `alpha` and `expected_split` in `[tool.abwise]` are not read: `config_unused` lists them when they would change the plan. `--no-config` ignores `[tool.abwise]`; without it, a malformed config exits `1`.
- `--icc`, `--cluster-size` and `--cluster-size-cv` plan a cluster-randomized test as in `duration`; `--n-per-variant` and `--n-total` still count members (users), not clusters.
- For unequal splits, pass `--n-total` together with `--expected-split` (comma-separated positive weights in variant order, control first; `--n-per-variant` and `--n-total` are mutually exclusive). Power and MDE are evaluated for the worst-case treatment arm so every treatment meets the reported guarantee.
- The formulas are shared with `duration`: feeding `duration`'s `n_per_variant` (for equal splits) or `n_total` with the same `--expected-split` and `--cuped-r-squared` back into `power` returns the planned power and MDE.
- Output (`abwise schema power-output`) reports `solved_for` (`power`, `relative_mde`, or `absolute_mde` at a zero baseline), `power`, `relative_mde` (given, solved, or implied by `--absolute-mde`; `null` at a zero baseline), `absolute_mde` (the size of the difference in metric units), `n_per_variant` (control arm size), `n_by_variant`, `n_total`, the `assumptions` used, `clustering` (`null` unless the plan is cluster-randomized), and `config_source` and `config_unused` (as in `duration`).

## Cluster-randomized plans

When whole clusters are randomized (accounts and their users, households, stores) and analysed [as a ratio metric on one row per cluster](methods.md#cluster-randomized-tests), members of one cluster are correlated and each adds less information than an independent user. `--icc` and `--cluster-size` on `duration` and `power` multiply the outcome variance by the design effect, so the plan needs that many times more members:

$$\mathrm{DE} = 1 + \bigl((1 + cv^2)\, m - 1\bigr)\, \rho$$

- `--icc` is $\rho \in [0, 1]$, the intraclass correlation of the outcome itself (for `conversion_rate`, of the 0/1 conversion of each member): the share of its variance that lies between clusters.
- `--cluster-size` is $m \ge 1$, the mean members per cluster over the planned test. Clusters gain members as a test runs, so use the mean size over a window as long as the plan; if `estimated_days` comes out much longer or shorter, re-plan with the size over that many days.
- `--cluster-size-cv` is $cv \ge 0$, the coefficient of variation of cluster sizes (their population standard deviation over their mean, default `0`). With `cv = 0` the design effect is Kish's $1 + (m - 1)\rho$ for equal clusters (Kish 1965; Donner & Klar 2000). Unequal sizes make it larger. The $(1 + cv^2)$ form (Eldridge, Ashby & Kerry 2006) is the large-sample variance of the ratio estimator `analyze` uses, which weights each cluster by its size. It assumes independent clusters, a mean outcome per member that does not depend on the cluster's size, the same outcome variance for every member, and the same correlation $\rho$ between any two members of a cluster. When bigger clusters convert or spend differently, the formula no longer applies, and the true variance can be larger or smaller.
- The design effect multiplies variance and applies to every `--metric` and to `--method` `fixed`, `sequential` and `bayesian`. `group-sequential` rejects `--icc`, `--cluster-size` and `--cluster-size-cv` (exit `2`): its ratio analysis counts clusters, not members, toward `--max-n-total`. Sample sizes (`n_per_variant`, `n_by_variant`, `n_total`) and `--daily-traffic` still count members.
- The plan is for the ratio-metric analysis. For `conversion_rate`, `fixed` and `sequential` therefore plan the z-test with unpooled arm variances rather than the pooled two-proportion test, which matters at uneven `--expected-split`. `sequential` uses the ratio metric's default `sequential_tau`, 10% of the average planned rate with no `1e-6` floor. `bayesian` simulates the normal (Normal-Inverse-Gamma) model with members as observations, a good approximation with many clusters.
- `--cuped-r-squared` above 0 (including a `cuped_r_squared` default in `[tool.abwise]`) is an error with `--icc` (exit `1`): the ratio metric takes no CUPED covariates, and adjustment would change the ICC anyway.
- The `clustering` output block reports `icc`, `cluster_size`, `cluster_size_cv`, `design_effect`, `design_effect_formula` (`1 + (m - 1) * icc` or `1 + ((1 + cv^2) * m - 1) * icc`, saying which form was used), `clusters_by_variant` (whole clusters per arm at the mean size, `ceil(n / cluster_size)`, or `null` when a Bayesian plan does not reach its target) and `clusters_total`. Without `--icc`, `clustering` is `null`.
- `--icc` and `--cluster-size` go together, and `--cluster-size-cv` needs both (otherwise exit `2`, or `1` when all of them come from the input file). Values out of range exit `1`.
- **Estimating the ICC.** Split a past period's clusters into two arms at random (an A/A split) and run `abwise analyze --method fixed` twice: on one row per cluster as a ratio metric, and on each arm's member totals as `conversion_rate` or `arpu`, which treats members as independent. The squared ratio of the two confidence-interval widths estimates the design effect; solve the formula above for $\rho = (\mathrm{DE} - 1) / ((1 + cv^2) m - 1)$. With few clusters the estimate is noisy, so err high.
- With few clusters per arm the analysis rejects a true null more often than `alpha`, and `analyze` flags `few_clusters` below 20 effective clusters per arm; unequal cluster sizes need more than 20 clusters to get there. See [Cluster-randomized tests](methods.md#cluster-randomized-tests) and check `clusters_by_variant`.

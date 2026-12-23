# Statistical methods

This page gives the formula and the guarantee behind each `abwise` number, and the caveats you need to read it. For options and fields, run `abwise <command> --help` and `abwise schema --all`. For simulated error rates, coverage and power, see [Validation](validation.md).

Notation: arm $k$ has $n_k$ randomized units, $c$ is control, $t$ is a treatment, and $m$ is the number of treatments. The absolute lift is $D = \hat\theta_t - \hat\theta_c$.

## Fixed-horizon tests

`fixed` is valid for one read at a sample size planned in advance.

- **Conversion rate.** A two-proportion z-test with the pooled variance, and a Newcombe hybrid score interval. When any expected cell of the 2x2 table is below 5, the p-value comes from Fisher's exact test and `sparse_conversions` is raised.
- **ARPU.** Welch's t-test and interval with Welch-Satterthwaite degrees of freedom.
- **Ratio.** A z-test on the difference in ratios of totals, with the delta-method variance (Deng, Knoblich & Lu 2018).
- **Quantile.** See [Quantile metrics](#quantile-metrics).

**On a sparse table, read `significant` or `p_value`, not the interval.** No reported interval inverts Fisher's test, so an interval can exclude 0 when the test does not reject, and the reverse.

## Sequential test (mSPRT)

`sequential` runs the mixture sequential probability ratio test (Johari et al. 2017) on $D$ with standard error $s$. With mixing distribution $N(0, \tau^2)$, the e-value is

$$E = \sqrt{\frac{s^2}{s^2 + \tau^2}} \exp\left(\frac{\tau^2 D^2}{2 s^2 (s^2 + \tau^2)}\right)$$

The always-valid p-value is `raw_p_value = min(1, 1/E)`. The always-valid interval holds every difference the test does not reject at `alpha_per_comparison`.

- **Guarantee.** Under the null, $E$ is a nonnegative martingale. By Ville's inequality it crosses $1/\alpha$ at any look with probability at most $\alpha$. You can look at any time and stop for any reason.
- **The guarantee is approximate.** It is exact for a normal statistic with known variance and a `sequential_tau` fixed before the data. `abwise` plugs in the estimated variance, so it holds once each arm has enough data for that estimate to be stable.
- **Standard error.** For `conversion_rate`, $s$ is the larger of the Laplace-smoothed pooled standard error and the unpooled Agresti-Caffo standard error. The first stops the variance collapsing at 0 or 1 events, and the second keeps interval coverage. The cost is slower detection when the smaller arm has the lower rate.
- **Default `sequential_tau`.** 10% of the average absolute mean of the two arms. A conversion-rate guardrail floors it at `0.01 * sqrt(p * (1 - p))`, where `p` is the average rate, so that rare-event regressions stay detectable. The test has the most power when tau is close to the true absolute lift.

## Sequential looks (`--state`)

Every look must re-analyze the **cumulative** data of one experiment with one fixed test. `--state` records each look and checks this.

- **Tau is pinned.** The default tau depends on the data, so it would drift between looks. The first look with enough events to set it fixes it for the rest of the test. `stale_sequential_tau` means that the pinned default is more than 10 times away from the one that current data gives. The test is valid but has little power.
- **The `--winsorize` cap is pinned** by the first look with a usable cap, because a new cap defines a new metric. A cap set by a small first look can bind on far more than the intended share of later rows.
- **Stopping rule.** Under `none`, `bonferroni` and `holm`, the verdict uses the running maximum $\max_{s \le t} E_s$, which Ville's inequality also bounds. A threshold crossed at an earlier look stays crossed. So `significant` can be `true` while this look's own `e_value` is below `e_threshold`. The verdict uses this look's e-value alone when the estimate has changed sign since the crossing, and under `bh` or `ebh` with two or more treatments.
- **Running interval.** The always-valid intervals of successive looks form one confidence sequence, so their intersection has the same coverage. It describes one quantity only if a unit's value does not change after a look counts it. `running_interval_inconsistent` means that the intersection is empty or excludes the current estimate. Quote the current look's interval then, and check for an open-ended outcome window, a fading lift or a changing mix of users.
- **Excluded looks.** Looks with a failed SRM check, and forced looks, never support a later verdict.
- **Guardrails.** A regression shown at an earlier look stands at every later look, even when later data is inconclusive. Shipping past harm is the costly error, and the guarantee covers all looks.

Give each unit a fixed outcome window and count it once that window has closed ([Choosing the outcome window](https://github.com/ioyard/docs/blob/main/abwise/sql.md#choosing-the-outcome-window)).

### When traffic ramps during the test

If the split between arms changes during a test, do not pool the phases (Kohavi, Tang & Xu 2020, chapters 3 and 15). Most control users then come from before the change and most treatment users from after it, so any drift in the metric over time appears as a lift. This biases every method, including `sequential`. Passing the blended split as `--expected-split` clears the SRM flag but not the bias.

Ramp the share of users who enter the test and keep the split between arms fixed. If the split must change, count only users first exposed after the final split went live, in every arm, and start a new state file there. To use the ramp data of a finished test, run one `fixed` analysis with the phase as the stratum and read `stratified.overall`.

### The estimate at an early stop

A test that stops when it crosses a boundary tends to stop while its estimate is high. The interval keeps its guarantee, but the lift at that look overstates the true effect on average, for a loss as for a win. In a test planned for 80% power, the reported lift averages about 1.4 times the true lift under `sequential` at the default tau. With 5 group-sequential looks, stops before the last average 1.37 times (O'Brien-Fleming) or 1.47 times (Pocock). Underpowered tests overstate more.

Quote the interval with the lift. One more look after the crossing moves the estimate toward the true lift on average, because the added users were not selected for a high result.

### When earlier outcomes are restated

Evidence carried between looks assumes that a counted outcome does not change. Refunds, bot filtering or deduplication that rewrite earlier rows break this assumption, and `abwise` cannot detect it when the totals still grow.

Count each user only after their refund window has closed. If history was restated, start a new state file on the cleaned totals and pass the old `sequential_tau`. The new file is valid at `alpha` because each e-value uses the cumulative totals alone.

A group-sequential boundary depends on every look taken. Replay each earlier look, in order, with cleaned data into a new state file. A Bayesian state file carries no evidence between looks.

### Stopping one arm

You can stop a treatment and keep testing the others under `sequential` and `group-sequential`.

- The stopped arm stays in the correction family. Each remaining treatment keeps its cut-off, so it crosses falsely with probability at most $\alpha/m$, whenever and for whatever reason you stopped the other. No alpha is reused.
- Keep the remaining arms in their existing proportions, control included. A change of proportions is a [ramp](#when-traffic-ramps-during-the-test).
- `srm_since_stop` tests only the users gained since the stop. The pooled check can hide a loss that starts there.
- `bh` and `ebh` guarantee only the rejections of one look, so they do not support stopping one arm.

## Group-sequential tests

`group-sequential` tests at a few looks, up to a maximum sample size fixed in advance. With 5 equal looks at `alpha` 0.05 and 80% power, the maximum sample is 2.5% larger than the fixed-horizon one with O'Brien-Fleming spending and 21% larger with Pocock spending.

- **Boundaries.** Lan & DeMets (1983) alpha spending at information fraction $t$, with $\alpha/2$ spent on each side:
  - `obrien-fleming`: $\alpha(t) = 2\left(2 - 2\Phi(z_{1-\alpha/4}/\sqrt{t})\right)$
  - `pocock`: $\alpha(t) = \alpha \log(1 + (e - 1)t)$

  Look $k$'s boundary $c_k$ solves $P(|Z_j| < c_j \text{ for } j < k,\ |Z_k| \ge c_k) = \alpha(t_k) - \alpha(t_{k-1})$ under the null, by the recursive integration of Armitage, McPherson & Rowe (1969) on the grid of Jennison & Turnbull (2000, chapter 19). Looks need not be equally spaced or fixed in number.
- **Information fraction.** A comparison's information is $1/(1/n_c + 1/n_t)$, divided by its value at `--max-n-total` with the first look's split. This counts units, so it assumes equal variance per unit in both arms. Keep the split fixed for ARPU and ratio metrics: a changing split with unequal variances can push the error above `alpha`.
- **Final look.** The look that reaches the maximum spends the remaining alpha. `alpha_spent_before_final_look` means that a comparison reached its planned information early, and its later looks cannot reject.
- **Every look must add units.** Later outcomes from units already counted add no information here. If every unit is enrolled at the start, use `sequential`.
- **Statistic.** $z = D/s$ with the standard error of the sequential test for conversion rates and the unpooled standard error otherwise.
- **p-value.** The smallest repeated p-value so far (Jennison & Turnbull 2000, section 9.1): the smallest `alpha` whose boundaries would have rejected.
- **Verdict.** The test rejects at the first crossing, and later looks do not undo it. The direction is the sign of $z$ at that crossing, which a later estimate can contradict.
- **Interval.** The repeated interval $D \pm c_k s$ (Jennison & Turnbull 2000, chapter 9). Together, the intervals of all looks cover the true lift with probability at least `1 - alpha_per_comparison`.
- **Large samples.** The guarantee is asymptotic. With heavy-tailed revenue and a small arm, simulated error reached 17% at `alpha` 0.05. A `fixed` Welch test reached 10%. When `heavy_tailed_revenue` is raised, use larger arms, or cap or transform the metric with a rule chosen in advance.

### Guardrails and secondary metrics beside a group-sequential test

`group-sequential` tests the primary metric only. Run the guardrails and secondary metrics under `sequential` on the same cumulative totals, with a separate state file.

- Take the primary verdict from the group-sequential run only. Shipping when either run is significant gives the primary metric a second chance at a false positive.
- Do not split `alpha` between the runs. A guardrail can only block a ship decision, so it adds no false wins. With $g$ guardrails, the chance of a false block can reach about $g\alpha$.

## Bayesian priors and ROPE

Every pairwise and joint summary comes from one matrix of posterior draws, so the summaries agree with each other. Intervals are equal-tailed `(1 - alpha)` credible intervals.

- **Conversion rate.** `Beta(a + conversions, b + visitors - conversions)`, with default prior `Beta(1, 1)`.
- **ARPU, and any CUPED metric.** The conjugate Normal-Inverse-Gamma update, for arm mean $\bar x$ and within-arm sum of squared deviations $SS$:

  $$\kappa_n = \kappa_0 + n, \quad \mu_n = \frac{\kappa_0\mu_0 + n\bar x}{\kappa_n}, \quad \alpha_n = \alpha_0 + \frac n2, \quad \beta_n = \beta_0 + \frac{SS}2 + \frac{\kappa_0 n(\bar x - \mu_0)^2}{2\kappa_n}$$

  The arm mean is Student-t with $2\alpha_n$ degrees of freedom, location $\mu_n$ and scale $\sqrt{\beta_n/(\alpha_n\kappa_n)}$. The default is the Jeffreys reference prior $p(\mu, \sigma^2) \propto 1/\sigma^2$, which gives $t_{n-1}(\bar x, s/\sqrt n)$ and does not depend on the unit of the metric.
- **Ratio.** The delta-method normal approximation. It takes no custom prior.
- **Joint summaries.** `multi_arm_expected_loss` is $E[\max_j\theta_j - \theta_i]$, over control and every treatment.
- **Lifts are observed, not shrunk.** `absolute_lift` and `relative_lift` stay the sample values under a custom prior. The intervals and probabilities use the prior, so a strong prior can give an interval that excludes the reported lift.
- **`prior_outweighs_data`.** A prior counts as `a + b` or $\kappa_0$ extra visitors in each arm. The flag means that this exceeds an arm's own visitors. The prior applies again in every stratum.
- **Monte Carlo error.** A probability or expected loss close to a decision threshold can fall on either side of it for different seeds. Use more `samples` and fix `--random-seed`.

### Building a prior from past experiments

Use the spread of true arm rates across comparable experiments, not the total from one period. A period with 500,000 visitors would count as 500,000 extra visitors in every arm.

For past control rates with mean $r$ and standard deviation $s$, set $M = r(1-r)/s^2 - 1$ and use `Beta(r * M, (1 - r) * M)`. Rates that average 5% with a standard deviation of 0.345 percentage points give about `Beta(200, 3800)`. If the past experiments were small, first subtract their average sampling variance $r(1-r)/n$ from $s^2$. For revenue, $\kappa_0$ is the variance between visitors divided by the variance of true arm means.

## How often a reported probability wins

`probability_beats_control` is a posterior probability under a prior that is nearly flat on the lift. It is not the share of such results that truly win. The flat prior does not shrink noisy estimates, so the runs that cross a threshold are partly the lucky ones.

If true lifts vary between experiments as $N(0, \tau^2)$ and the lift's standard error is $\sigma$, a run reported at $p$ truly wins with probability

$$\Phi\left(\frac{\Phi^{-1}(p)}{\sqrt{1 + \sigma^2 / \tau^2}}\right)$$

| σ/τ | Reported 0.80 | Reported 0.90 | Reported 0.95 | Reported 0.97 | Reported 0.99 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.724 | 0.818 | 0.878 | 0.908 | 0.950 |
| 2 | 0.647 | 0.717 | 0.769 | 0.800 | 0.851 |
| 4 | 0.581 | 0.622 | 0.655 | 0.676 | 0.714 |

Read $\sigma$ from the interval: its half-width over 1.96 at `alpha` 0.05. Estimate $\tau^2$ as the variance of past measured lifts minus their mean squared standard error. The raw spread of measured lifts overstates $\tau$.

More data shrinks $\sigma$. At 80% planned power for a lift equal to $\tau$, a reported 0.95 wins about 0.94 of the time. A ROPE also helps. A higher `--prob-threshold` helps little when $\sigma/\tau$ is above 1. Custom priors act on each arm, not on the lift. The [validation page](validation.md#reliability-of-the-probability-of-beating-control) checks this formula.

## Expected-loss thresholds

`expected_loss` is $E[\max(\theta_c - \theta_t, 0)]$ in the unit of the metric. Under `--primary-direction decrease` the difference is reversed.

A Bayesian ship decision needs `expected_loss` at or below a cutoff. If several treatments pass, the winner's regret against control and the other passing treatments must also be at or below it. Two strong, nearly tied treatments therefore hold until one pulls ahead.

- **Absolute cutoff.** The default for `conversion_rate` is 0.001. This is large for a rare event: `expected_loss_scale_mismatch` means that it exceeds half the control rate.
- **Relative cutoff.** The default for `arpu` and `ratio` is 0.01 of the observed control value. The cutoff is scaled once by that value. A per-draw ratio would diverge when draws of the control come near 0.
- **Control near 0.** A relative cutoff is undefined at a control of 0 (`relative_expected_loss_undefined`) and mostly noise when the control's interval includes 0. Use an absolute cutoff.

## Repeated Bayesian looks

The posterior is a correct summary of the data at any look. The decision thresholds carry no error rate across looks. In an A/A simulation with 28 daily looks, deciding once on the last day shipped 5.3% of null changes, and shipping at the first look that met the thresholds shipped 21.2%.

Optional stopping leaves a Bayesian conclusion intact only when the prior matches the distribution of true effects (Rouder 2014; Deng, Lu & Chen 2016). The default prior does not (de Heide & Grünwald 2021). Decide once at a planned sample size, or use `sequential` for interim looks. `bayesian_repeated_looks` marks a second distinct look, and only `--state` can reveal one.

## Planned sample size

`fixed` and `bayesian` decide once. `--planned-n-total` marks a read before the planned size (`before_planned_sample`) and one more than 10% past it (`past_planned_sample`). It changes no estimate, interval or p-value.

A late read matters because a second read after a non-significant first one is a second chance. With no true effect, reading at $N$ and again at $1.1N$ raises a 5% error rate to 6.4%, and at $1.25N$ to 7.1%.

## Relative-lift intervals

`relative_lift` is $D/|C|$, where $C$ is the control's observed, unadjusted value. It is `null` at a control of 0.

- **Bayesian.** Equal-tailed quantiles of the posterior draws of the ratio.
- **Fixed conversion rate without CUPED.** The Koopman (1984) score interval for $p_t/p_c$, minus 1, with constrained rates fitted as in Miettinen & Nurminen (1985) and no $N/(N-1)$ factor. It excludes 0 exactly when the pooled z-test rejects.
- **All other `fixed` metrics, and `sequential`.** The Fieller (1954) interval, which holds every $r$ with $|D - rC| \le q\,SE(D - rC)$ and

  $$\mathrm{Var}(D - rC) = \mathrm{Var}(D) - 2r\,\mathrm{Cov}(D, C) + r^2\,\mathrm{Var}(C)$$

  $q$ is a normal quantile for ratios and quantiles. For ARPU and CUPED it is Welch's t at the smallest degrees of freedom over all $r$, which is conservative in small samples. For `sequential` it is the always-valid radius over $SE(D)$, so the relative interval is also anytime-valid.
- **`null` bounds.** The Fieller interval is bounded only when $|C| > q\,SE(C)$. A control that is not clearly away from 0 gives `null`. The score interval is `null` only when the control has no conversions.
- **CUPED** removes noise from $D$ but not from $C$. Its relative interval can be much wider than the absolute interval divided by the control mean.

## Which test produced each p-value

`test` names the two-sided test behind `p_value`, `raw_p_value` and `significant`.

| `test` | Rows | Procedure | Reference |
|---|---|---|---|
| `pooled_z` | `fixed` `conversion_rate` | Two-proportion z-test, pooled variance | `statsmodels` `proportions_ztest` |
| `fisher_exact` | `fixed` `conversion_rate`, an expected cell below 5 | Fisher's exact test | `scipy.stats.fisher_exact` |
| `welch_t` | `fixed` `arpu`, and `fixed` with CUPED | Welch's t-test | `scipy.stats.ttest_ind_from_stats(equal_var=False)` |
| `delta_z` | `fixed` `ratio` | z-test, delta-method variance | `scipy.stats.norm.sf` |
| `quantile_z` | `fixed` `quantile` | z-test, order-statistic variance | `scipy.stats.norm.sf` |
| `msprt` | `sequential` | mSPRT, `min(1, 1/e_value)` | Closed form |
| `group_sequential_z` | `group-sequential` | Smallest repeated p-value so far | Multivariate normal integral |
| `stratified_pooled_z` | `stratified.overall`, `fixed` `conversion_rate` | Cochran-Mantel-Haenszel variance on the weighted lift | `scipy.stats.norm.sf` |
| `stratified_fisher_exact` | `stratified.overall`, `fixed` `conversion_rate`, sparse strata | Exact Cochran-Mantel-Haenszel test | Convolved `scipy.stats.hypergeom` |
| `stratified_welch_t` | `stratified.overall`, `fixed` `arpu` | t-test on the weighted lift, Welch-Satterthwaite degrees of freedom | `scipy.stats.t.sf` |
| `stratified_delta_z` | `stratified.overall`, `fixed` `ratio` | z-test on the combined ratio estimator | `scipy.stats.norm.sf` |
| `stratified_msprt` | `stratified.overall`, `sequential` | mSPRT on the weighted lift | Closed form |

`test` is `null` exactly when `p_value` is, which includes every Bayesian row. A verdict against a margin, from a guardrail or a non-inferiority test, is not the test named here.

## Multiple comparisons

`correction` controls errors across the $m$ treatment-control comparisons of one metric.

| `correction` | Controls at `alpha` | Adjusted `p_value` |
|---|---|---|
| `bonferroni` (default) | Family-wise error rate | `min(1, m * p)` |
| `holm` | Family-wise error rate | Step-down: running maximum of `(m - k + 1) * p_(k)` |
| `bh` | False discovery rate | Step-up: running minimum of `m * p_(k) / k` |
| `ebh` | False discovery rate | e-BH (Wang & Ramdas 2022) on the e-values, `sequential` only |
| `none` | Each comparison alone | `p` |

- **Dependence.** Under `fixed`, `bh` assumes independent or positively dependent p-values, the usual case for comparisons that share a control. Under `sequential`, `bh` and `ebh` give the same result and hold under any dependence.
- **Rejections collected across looks.** Every correction holds for the decisions you take at the run where you stop. Only `bonferroni` and `holm` also cover acting on one arm now and another at a later look.
- **Intervals stay Bonferroni** at `alpha / m` under `holm`, `bh` and `ebh`, because those procedures have no matching interval. A significant comparison can have an interval that contains 0.
- **Secondary metrics.** By default each metric is its own family. With 10 independent null metrics and one treatment, a `fixed` run has about a 40% chance of at least one false positive. `secondary_correction: "bh"` controls the false discovery rate across all metrics and treatments.
- **Guardrails** ignore `correction`, and **Bayesian** results have none.

## One-sided level of each verdict

A verdict in one direction uses one end of an interval, so its error rate is one-sided. These levels hold under `bonferroni` and `none`.

| Verdict | One-sided level |
|---|---|
| `significant`, as a gain or as a loss | `alpha_per_comparison / 2` |
| `rope_status`, for each end of the interval | `alpha_per_comparison / 2` |
| `non_inferiority.non_inferior` on the primary metric | `alpha_per_comparison / 2` |
| Guardrail `regressed` or `non_inferior` | `alpha`, never corrected |
| `stratified.regressions` with $S$ strata | `alpha_per_comparison / (2 * S)` |

A primary metric and a guardrail with the same data and margin can disagree, because the primary metric is tested at half the level. For equivalence at the conventional 5% (Schuirmann 1987; Lakens 2017), use `--alpha 0.10`, which also moves the run's other tests to 10%.

## Minimum meaningful lift (ROPE gating)

A lift can be significant and too small to matter. A region of practical equivalence (ROPE) `[low, high]` says which lifts count as no change. Under `--primary-direction decrease`, the two bounds swap roles.

| `rope_status` | Interval | Reading |
|---|---|---|
| `above_rope` | Entirely above `high` | A meaningful lift |
| `inconclusive` | Reaches above `high`, but not entirely | A meaningful lift is still possible |
| `equivalent` | Entirely inside | No meaningful change |
| `futile` | Below `high`, reaching under `low` | No meaningful lift. A loss is still possible |
| `below_rope` | Entirely below `low` | A meaningful loss |
| `undefined` | Missing | For example, a relative ROPE with a control of 0 |

**A ship decision does not mean that the interval clears the ROPE.** It needs the method's own rule against 0 and a point estimate at or above `high` (for `bayesian`, `probability_above_rope >= 0.5`). `rope_status` can still be `inconclusive`. If you need the whole interval above `high`, require `above_rope`.

"Not significant" does not mean "no effect". Report the interval as the range of lifts that the data allows. To judge whether the test was large enough, compute power at the planned effect. Power at the observed lift only restates the p-value (Hoenig & Heisey 2001).

### What the upper bound costs in power

A true lift equal to the upper bound ships at most about half the time at any one look, however large the sample, because its estimate falls below the bound as often as above it. So a bound at the planned MDE cuts 80% power to 50%.

A bound costs nothing if it is at or below the smallest lift that can be significant. `abwise power --power 0.5` returns that lift. For a plan with 80% power it is about 0.70 of the MDE under `fixed`, and about 0.8 under `sequential` with the default tau. If the bound is fixed, plan for an MDE of about 1.4 times the bound under `fixed` or 1.3 times under `sequential`.

## Non-inferiority margin

`--non-inferiority-margin M` asks whether a treatment is at most a fraction $M$ worse than control. The treatment is non-inferior when `relative_ci_low > -M`, or `relative_ci_high < M` under `--primary-direction decrease`.

- **Level.** One-sided `alpha_per_comparison / 2`. For a fixed conversion rate the verdict matches the score test of $p_t/p_c$ against $1 - M$ in `statsmodels`.
- **Non-inferior can still be worse.** A shipped treatment can be significantly worse than control by less than the margin.
- **Sequential.** The verdict holds at any look. For a normal statistic with known variance, its error over all looks is at most $a/(1-a)$ with $a$ = `alpha_per_comparison / 2`, which is 2.56% at the defaults. It can be several times larger when the split is uneven and the first looks hold few users in the smaller arm. Wait for about 300 users in the smaller arm of a conversion test, and for more with heavy-tailed revenue.

## Statistical guardrails

A guardrail tests one metric per treatment against a margin $r$ (`max_relative_change`), one-sided at `alpha`. For `direction: "decrease"`, with a positive control:

| Method | `regressed` | `non_inferior` |
|---|---|---|
| `fixed`, `sequential` | Lower bound of $\theta_t - (1 + r)\theta_c$ is above 0 | Upper bound is below 0 |
| `bayesian` | $P(\theta_t - \theta_c > r\lvert\theta_c\rvert) \ge 1 - \alpha$ | $P(\theta_t - \theta_c \ge r\lvert\theta_c\rvert) \le \alpha$ |

Any other result is `inconclusive`. Signs mirror for `"increase"`.

- **Passing a harm test does not show safety.** `test: "harm"`, the default, passes unless a regression is shown, so a small sample passes. `test: "non_inferiority"` passes only when the regression is ruled out (FDA 2016).
- **The contrast includes the control's noise.** Comparing the interval for $D$ with $r$ times the observed control would pass too often at the margin.
- **Procedures.** `fixed` uses the Miettinen-Nurminen score test for conversion rates, Welch's t with Satterthwaite degrees of freedom for ARPU, and z-tests for ratios and quantiles. `sequential` uses the mSPRT confidence sequence at `2 * alpha`, with Agresti-Caffo estimates for conversion rates (Agresti & Caffo 2000; Price & Bonett 2004).
- **Sparse conversion tables** never show non-inferiority, because the score test is unreliable there.
- **Sequential error.** For a normal statistic with known variance, each one-sided error over all looks is at most $\alpha/(1-\alpha)$, 0.053 at `alpha` 0.05. Extreme rates, uneven splits or hundreds of looks can exceed it.
- **No correction, on purpose.** The costly guardrail error is a missed regression, and a correction makes each arm less sensitive (Schultzberg, Ankargren & Frånberg 2024). With $m$ treatments, the chance of at least one false failure grows toward $m\alpha$.

## Standalone SRM check

The sample ratio mismatch (SRM) check compares visitor counts with the expected split. It fails at `p < 0.001`, or at `p < 0.001 / S` in each of $S$ strata.

- **Large counts.** Chi-square goodness of fit.
- **An arm that expects fewer than 1,000 visitors.** The exact binomial test for two arms. For three or more, a Monte Carlo test of the chi-square statistic with the Besag-Clifford (1991) p-value, which stops after 1,000 exceedances or 1,000,000 draws. Its seed is fixed, and its smallest p-value is about `1e-6`.

**A failed check makes every lift unreliable.** The missing users can differ from the ones who remain, so reweighting the counts does not remove the bias. Find the cause, fix it and check again. Common causes are a changed split, users who re-enter under a new id, a crash in one arm, bot filtering, and a filter on something the treatment affects (Fabijan et al. 2019).

## A/A validation (`--aa`)

`--aa` checks traffic where every arm had the same experience. It tests the split, the units, covariate balance and each metric's difference from control.

- **Level.** The primary metric uses the run's own rule. Under `bayesian` that is `probability_beats_control` at or beyond `1 - alpha / (2m)` or `alpha / (2m)`. Secondary metrics and guardrails are tested two-sided at `alpha / K` for $K$ comparisons. A healthy run with one treatment therefore fails up to about `2 * alpha` of the time in total. Skewed revenue on an unequal split, and few clusters, raise this under `fixed` and `bayesian`.
- **Rare events on an uneven split.** Under `bayesian`, one or two events can flag a healthy run, because the flat prior weighs more in the smaller arm. Use `fixed` or `sequential`.

`--aa-resamples N` shuffles the rows into arms $N$ times, reruns the analysis and reports how often an unadjusted p-value is at or below `alpha`. For `bayesian` it uses $2\min(P, 1 - P)$ with $P$ = `probability_beats_control`.

- **Rows must be the randomized units.** If clusters were assigned, member rows can pass while the real error rate is several times `alpha`. Aggregate to [one row per cluster](#cluster-randomized-tests) first.
- **`calibration`.** `inflated` comes from an exact binomial test at one-sided 0.025, Holm-corrected across treatments. `consistent` means that no departure was detected, not that the rate equals `alpha`.
- **`p_values_too_small`** is a one-sided Kolmogorov-Smirnov test against uniform. Discrete p-values from conversion counts can trip it in a calibrated test, so read `p_value_quantiles` at the level you use.
- **Each resample is one look,** so this does not validate a sequential stopping rule.

## Stratified analysis and interaction tests

`stratified.overall` compares arms within each stratum and weights by the stratum's population share $w_s = N_s/N$:

$$\hat\Delta = \sum_s w_s\hat\Delta_s, \qquad \widehat{\mathrm{Var}}(\hat\Delta) = \sum_s w_s^2\,\widehat{\mathrm{Var}}(\hat\Delta_s)$$

A different mix of strata between arms does not bias it, unlike the pooled `comparisons`.

- **Fixed conversion rate.** The Cochran-Mantel-Haenszel variance $\bar p_s(1 - \bar p_s)\frac{N_s}{N_s - 1}(1/n_{c,s} + 1/n_{t,s})$. When the Mantel-Fleiss rule finds the strata sparse, the exact conditional test replaces it. The interval is Newcombe's from stratified Wilson intervals (Yan & Su 2010).
- **Ratio.** The combined estimator $\left(\sum_s w_s\bar X_{s,a}\right)/\left(\sum_s w_s\bar D_{s,a}\right)$ with its stratified delta-method variance.
- **Bayesian.** Independent posteriors per stratum, weighted by $w_s$ draw by draw.
- **Pairwise interactions.** $\hat\Delta_b - \hat\Delta_a$ for each pair of strata, with the sum of the two variances. `correction` applies across pairs. Bayesian contrasts report unadjusted intervals, and the flag uses a Bonferroni-adjusted one.
- **Omnibus test, `fixed` only.** Cochran's $Q = \sum_s(\hat\Delta_s - \bar\Delta_{IVW})^2/\widehat{\mathrm{Var}}(\hat\Delta_s)$ against $\chi^2_{S'-1}$ over the $S'$ strata with a usable variance.

### Caveats for subgroup analysis

- **Do not compare subgroup p-values.** Significant in one stratum and not in another is not evidence that the effects differ (Gelman & Stern 2006). Read `stratified.interactions`.
- **Interactions are on the absolute scale.** The same relative lift on two baselines is an interaction here. Compare each stratum's `relative_lift` before you conclude that the treatment works differently.
- **Stratum verdicts are not corrected across strata.** With 8 strata and no effect, about 34% of `fixed` tests have at least one significant stratum.
- **Choose strata in advance.** For exploratory search over many splits, use honest sample splitting (Wager & Athey 2018).
- **Interaction tests have little power,** so a non-significant one is weak evidence that strata agree.

### Checking for a novelty effect

Two designs answer different questions. Neither shows why a lift changed.

#### Following the same users

This design asks whether the lift fades as each user gets used to the change. Measure every user over two equal windows after their own first exposure, and keep only users whose second window has closed. Use whole weeks and an outcome that can happen in both.

- **Relative lift.** Use a ratio metric with the second window's total as the numerator and the first window's as the denominator. A difference between arms means that the relative lift changed.
- **Absolute lift.** Use each user's change as an ARPU outcome. Ignore `relative_lift`, whose baseline is the control's change and is close to 0. A constant relative lift on a falling baseline also shows up here, so prefer the ratio.

See Sadeghi et al. (2022) and the [same-user query](https://github.com/ioyard/docs/blob/main/abwise/sql.md#same-users-for-a-novelty-check).

#### Comparing first-exposure cohorts

This design asks whether the lift depends on when users joined. Stratify by week of first exposure, with the same outcome window for every user, and read `stratified.interactions`. It cannot see a lift that fades with each user's exposure, because every cohort is measured over its own first window. Cohorts also hold different users: frequent visitors arrive first.

## Cluster-randomized tests

When accounts, households or stores are randomized, analysing their members as independent units understates the standard error. Use one row per cluster and the ratio metric: the cluster's outcome total over its member count.

- **Variance.** The delta-method variance across clusters equals the cluster-robust variance of each arm's member-level mean, with the factor $G/(G-1)$ for $G$ clusters.
- **Few clusters reject too often** (Cameron & Miller 2015), and there is no further small-sample correction. In simulations with similar cluster sizes, a 5% test rejected a true null 11% of the time with 5 clusters per arm and 6% with 20.
- **`few_clusters`** is raised when an arm's effective number of clusters, $(\sum d)^2/\sum d^2$ over cluster sizes $d$ (Kish 1965), is below 20. Unequal sizes lower it (Carter, Schnepel & Steigerwald 2017). Read a p-value near `alpha` as weaker evidence than it looks.

## Difference-in-differences for geo and switchback panels

`abwise did` fits two-way fixed effects, `y = unit + period + tau * treated`, on a balanced panel. `effect.estimate` is $\tau$ per unit-period, with every unit weighted equally.

- **One planned read.** The p-value and interval hold for one analysis at an end date fixed in advance. Treat interim runs as descriptive.
- **Standard errors.** Clustered by unit with the CR2 correction and Bell-McCaffrey degrees of freedom (Pustejovsky & Tipton 2018). Errors may be correlated over time within a unit. Units must be independent of each other.
- **Few units.** `few_clusters` is raised below 4 degrees of freedom or, with common timing, when a group has fewer than 5 units. The test is then conservative, or liberal if the smaller group is much noisier.
- **Switchback assumptions.** The effect must not carry over into later periods. If it can, drop a washout window from each period before you aggregate.
- **Negative weights.** When the effect differs between units or periods, the estimate is a weighted average that need not match the average effect on treated cells. `negative_weights` means that even the sign can be wrong. Its absence does not make the estimate safe.
- **Pre-trend check.** With common timing, it compares pre-period slopes between the groups and, with enough periods and units, jointly tests that the gap is constant. **Passing does not prove parallel trends** (Roth 2022). `minimum_detectable_slope` is the linear trend that the slope test detects 80% of the time. Compare `effect_bias_at_minimum_detectable_slope`, the bias that such a trend would cause, with the estimate. Neither covers a jump or a trend that starts at launch.
- **Leave one unit out** (MacKinnon, Nielsen & Webb 2023). `influential_unit` means that dropping one unit overturns the conclusion. It often marks a result close to the threshold, not an outlier.

### Staggered rollouts

`abwise did` rejects units that launch at different times, because two-way fixed effects can be badly biased there. Analyse one cohort at a time against the never-treated units (Callaway & Sant'Anna 2021).

- **Every unit is treated in the end.** Use the last cohort as the comparison group and drop every period from its launch onward. This assumes that it does not react before launch.
- **A rollback.** Code `treated` as 1 from the switch-off onward and compare with units that stay on. The estimate is the effect of switching off, and assumes that the original effect had settled.
- **A cohort of one unit** cannot be analysed here, because no cluster-robust standard error exists. Use synthetic control or a placebo test.
- **Combined estimate.** Weight each `effect.estimate` by its `panel.n_treated_observations`.
- **Do not combine the standard errors.** The cohorts share controls, so their estimates are positively correlated and the usual formula is too small. In simulations with no effect it gave 10% to 19% false positives. Report each cohort with its own interval, and the combined estimate without one.

### One market randomized over time

With one market, or several on one shared schedule, no unit is untreated while another is treated, so `abwise did` rejects the panel. If time windows were randomized, analyse the windows as units with `analyze`: one row per window, as a window mean or as a ratio of totals. Combine markets that share a schedule into one row. Or use `did` with days as units and the clock window as the period.

This is valid only under these conditions (Bojinov, Simchi-Levi & Zhao 2023):

- **Each window's arm was drawn independently** with one fixed probability. Strict on/off alternation confounds the treatment with any pattern of the same period.
- **Rows are the randomized windows.** Orders, users or hours inside a window are not independent units. In simulation, orders as units gave 47% false positives.
- **No windows are dropped** based on the arm of a neighbouring window.
- **Carryover is shorter than a window.** Otherwise the estimate is closer to the effect of treating one window than to the effect of launching, and nothing flags it. If carryover ends early in the next window, remove the start of every window.
- **CUPED covariates come from the clock,** such as hour of day. The treatment can change the orders in a window, so they are not a valid covariate.

## Quantile metrics

A quantile metric compares the arms' sample $p$-quantiles under `fixed`.

- **Estimate.** Linear interpolation between order statistics (Hyndman-Fan type 7, as in NumPy and `percentile_cont`).
- **Standard error.** With $L = \lfloor np - z\sqrt{np(1-p)}\rfloor$, $U = \lceil np + z\sqrt{np(1-p)}\rceil$ and $z = 1.96$, each arm has $SE = (X_{(U)} - X_{(L)})/(2z)$, from the distribution-free interval in Deng, Knoblich & Lu (2018, section 4.2). Liu et al. (2019) use an adaptive bandwidth. The difference has standard error $\sqrt{SE_c^2 + SE_t^2}$.
- **Minimum size.** Both ranks must fall inside the sample: at least 8 values per arm for the median, 35 for p90, 73 for p95 and 381 for p99.
- **Ties.** Rounded values break the density assumption, so each arm's bracket needs at least 7 distinct values when it has ties. Pass finer-grained values for large samples.
- **One value per randomized unit.** Several page loads from one user are correlated, and the interval would be too narrow.
- **Keep units that never reach the event.** For time to an event, dropping them compares only the users who acted, which the treatment can change. Code them all as one time beyond the window, and choose a quantile far enough below each arm's share of users who acted. The result must not depend on the coded value.

## CUPED and CUPAC variance reduction

CUPED (Deng et al. 2013) adjusts each arm's mean with covariates $X$ measured before assignment:

$$\bar Y_k^{adj} = \bar Y_k - \hat\theta_k^\top(\bar X_k - \bar X_{pool})$$

- **One slope per arm.** $\hat\theta_k$ is the within-arm regression slope, so the lifts equal the arm coefficients of the fully interacted regression (Lin 2013). This is asymptotically never less precise than the unadjusted difference for any split. One slope pooled over the arms can be less precise (Freedman 2008).
- **Variance.** $v_t/n_t + v_c/n_c + d^\top\hat\Sigma_X d/N$, where $v_k$ is the residual variance and $d = \hat\theta_t - \hat\theta_c$. The last term is the chance shift of $\bar X_{pool}$. Without it, the interval would target this sample rather than the population.
- **Degrees of freedom.** Each arm's residual variance is scaled by $(n_k - 1)/(n_k - 1 - r_k)$ for slope rank $r_k$. Intervals are still somewhat narrow when $r_k$ is not small next to $n_k$. Use `--cuped-folds` then, which fits the slopes out of fold.
- **`variance_reduction_pct`** is the realized fall in the variance of the lift. It can be negative. It is not the within-arm $R^2$.
- **Balance check.** A z-test for one covariate and Hotelling's $T^2$ with Krishnamoorthy-Yu (2004) degrees of freedom for several. `covariate_imbalance` is raised at `p < 0.001`.
- **CUPAC** (Tang et al. 2020) uses a model's prediction as the covariate. Train it only on data independent of assignment.
- **Blank covariates.** `--cuped-missing indicator` fills blanks with 0 and adds a missingness indicator (Zhao & Ding 2024). As with any estimated slope, the lift is consistent but not exactly unbiased in small samples.

### Covariate leakage check

A covariate measured after assignment carries the treatment effect. Adjusting for it moves the lift toward 0 inside an interval that is far too narrow.

`covariate_leakage_suspected` is raised when a covariate copies the outcome on every non-blank row, or when the covariates leave at most 1% of the outcome's variance:

$$\sum_k RSS_k\frac{n_k - 1}{n_k - 1 - r_k} \le 0.01\sum_k S_{YY,k}$$

- **No flag does not mean safe.** The check measures explained variance, not timing. A leaked covariate that explains less than 99% passes.
- **A real pre-period covariate can trip it** when the metric barely moves, such as an account balance. Analyse the change from the pre-period value instead, without the covariate.

## Numerical precision

- **Units.** An explicit `sequential_tau`, an absolute cutoff and a Normal-Inverse-Gamma prior are in the metric's unit. Rescale them with the data.
- **Sums lose small spreads.** In aggregated input, `sum_squares - sum^2 / n` cancels when values are far from 0 compared with their spread. If the lost variance could matter, `abwise` rejects the input. Pass row-level data, or subtract one constant from every revenue value before you aggregate. For a ratio only row-level data helps, because subtracting a constant changes the ratio.
- **Zero variance in both arms** makes the difference exact, so the p-value is 0 or 1.

## References

- Bojinov, I., Simchi-Levi, D., & Zhao, J. (2023). [Design and analysis of switchback experiments](https://arxiv.org/abs/2009.00148).
- Callaway, B., & Sant'Anna, P. (2021). [Difference-in-differences with multiple time periods](https://arxiv.org/abs/1803.09015).
- Deng, A., Knoblich, U., & Lu, J. (2018). Applying the delta method in metric analytics. KDD '18.
- Fabijan, A., et al. (2019). Diagnosing sample ratio mismatch in online controlled experiments. KDD '19.
- Jennison, C., & Turnbull, B. (2000). Group sequential methods with applications to clinical trials.
- Kohavi, R., Tang, D., & Xu, Y. (2020). Trustworthy online controlled experiments.
- Liu, M., et al. (2019). [Large-scale online experimentation with quantile metrics](https://arxiv.org/abs/1903.08762).
- Sadeghi, S., et al. (2022). [Novelty and primacy: a long-term estimator for online experiments](https://arxiv.org/abs/2102.12893).

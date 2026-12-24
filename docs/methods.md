# Statistical methods

This page lists the estimator, guarantee, and key interpretation caveats for each `abwise` output. For CLI flags and output fields, run `abwise <command> --help` and `abwise schema --all`. For simulated false-positive rates, coverage, and power, see [Validation](validation.md).

Notation: arm $k$ has $n_k$ randomized units, $c$ is control, $t$ is a treatment, and $m$ is the number of treatments. The absolute lift is $D = \hat\theta_t - \hat\theta_c$.

## Fixed-horizon tests

`fixed` is valid for a single analysis at a pre-planned sample size.

- **Conversion rate.** Two-proportion z-test with pooled variance and a Newcombe hybrid score interval. If any expected cell in the 2x2 table is below 5, `abwise` switches the p-value to Fisher's exact test and raises `sparse_conversions`.
- **ARPU.** Welch's t-test and interval with Welch-Satterthwaite degrees of freedom.
- **Ratio.** z-test on the difference in ratios of totals with delta-method variance (Deng, Knoblich & Lu 2018).
- **Quantile.** See [Quantile metrics](#quantile-metrics).

**On a sparse table, rely on `significant` or `p_value`, not the interval.** The reported intervals do not invert Fisher's exact test, so an interval can exclude 0 when Fisher's test is not significant, or contain 0 when it is.

## Sequential test (mSPRT)

`sequential` runs the mixture sequential probability ratio test (Johari et al. 2017) on $D$ with standard error $s$. Under a $N(0, \tau^2)$ mixing distribution, the e-value is

$$E = \sqrt{\frac{s^2}{s^2 + \tau^2}} \exp\left(\frac{\tau^2 D^2}{2 s^2 (s^2 + \tau^2)}\right)$$

The always-valid p-value is `raw_p_value = min(1, 1/E)`. The always-valid interval contains every difference not rejected at `alpha_per_comparison`.

- **Guarantee.** Under the null, $E$ is a nonnegative martingale. By Ville's inequality, the probability of crossing $1/\alpha$ at any look is at most $\alpha$, regardless of peeking cadence or stopping rule.
- **Asymptotic approximation.** The bound is exact for a normal statistic with known variance and a pre-fixed `sequential_tau`. Because `abwise` plugs in the estimated variance, the guarantee holds once each arm has enough data for stable variance estimates.
- **Standard error.** For `conversion_rate`, $s$ is the maximum of the Laplace-smoothed pooled standard error (prevents variance collapse at 0 or 1 events) and the unpooled Agresti-Caffo standard error (preserves interval coverage). This slows detection slightly when the smaller arm has the lower conversion rate.
- **Default `sequential_tau`.** Set to 10% of the mean absolute rate or value across the two arms. Conversion-rate guardrails floor tau at `0.01 * sqrt(p * (1 - p))`, where `p` is the average rate, to keep rare-event regressions detectable. Power peaks when tau is close to the true absolute lift.

## Sequential looks (`--state`)

Each look must analyze the **cumulative** data of one experiment under fixed settings. `--state` stores the look history and checks consistency across looks.

- **Pinned default tau.** Because the default tau depends on the data, it is pinned at the first look with enough events to set it. `stale_sequential_tau` means the pinned default differs from the current data's default by more than 10x. The test remains valid, but loses power.
- **Pinned `--winsorize` cap.** The cap is pinned at the first look with a usable cap because changing the cap redefines the metric. A cap pinned on a very small first look can clip far more than the intended share of later rows.
- **Stopping rule.** Under `none`, `bonferroni`, and `holm`, `significant` uses the running maximum $\max_{s \le t} E_s$, which Ville's inequality bounds at $\alpha$. Once a threshold is crossed, it stays crossed, so `significant` can be `true` even if the current look's `e_value` drops below `e_threshold`. If the lift changes sign after a crossing, or when using `bh` or `ebh` with two or more treatments, the verdict uses only the current look's e-value.
- **Running interval.** Intersecting the always-valid intervals across looks preserves coverage if each unit's outcome is fixed once counted. `running_interval_inconsistent` means the intersection is empty or excludes the current lift. Quote the current look's `ci_low` and `ci_high`, and check for open outcome windows, fading lifts, or changing user mix.
- **Excluded looks.** Looks that failed SRM and forced looks never contribute to cumulative evidence.
- **Guardrails.** A guardrail regression detected at an earlier look stays `regressed` at all later looks, even if later data looks inconclusive. Blocking a harmful launch is the higher-cost error, and the always-valid bound covers every look.

Assign each unit a fixed outcome window and include it only after that window closes ([Choosing the outcome window](https://github.com/ioyard/docs/blob/main/abwise/sql.md#choosing-the-outcome-window)).

### When traffic ramps during the test

Never pool phases across a mid-test change in arm split (Kohavi, Tang & Xu 2020, chapters 3 and 15). Because most control units come from before the split change and most treatment units from after it, any time trend appears as treatment lift under every method, including `sequential`. Passing the blended split as `--expected-split` silences SRM without removing the bias.

Ramp the share of total traffic entering the experiment while keeping the split between arms fixed. If the split must change, start a fresh `--state` file at the final split using only units first exposed after the change. To analyze a finished ramp test, run one `fixed` analysis stratified by phase, with each phase's own expected split (`strata[].expected_split`, or an `expected_share` column whose values add up to 1 or 100 in each phase), and read `stratified.overall`. The pooled estimates are then null, and `--recommend` decides on `stratified.overall`.

### The estimate at an early stop

Stopping as soon as a test crosses a boundary selects for looks where sampling noise pushed the estimate upward. Intervals keep their coverage guarantee, but the point lift overstates the true magnitude on average for both wins and losses. In tests planned for 80% power, early stops average roughly 1.4x the true lift under `sequential` at default tau, and 1.37x (O'Brien-Fleming) or 1.47x (Pocock) across 5 group-sequential looks. Underpowered tests exaggerate more.

Always report the interval alongside the lift. Taking one additional look after crossing typically moves the point estimate closer to the true lift because the new units were not selected for a high estimate.

### When earlier outcomes are restated

Carried evidence assumes counted outcomes do not change. Refunds, bot filtering, or deduplication that rewrite earlier rows break this assumption, and `abwise` cannot detect it if cumulative totals still grow.

Count each user only after their refund window closes. After a restatement, start a new `--state` file on the cleaned cumulative totals and pass the old file's `sequential_tau` via `--sequential-tau`. Because each e-value depends only on cumulative totals, the fresh ledger stays valid at `alpha`.

Group-sequential boundaries depend on every look taken, so replay all earlier looks in order on cleaned data into a new `--state` file. Bayesian state files carry no evidence across looks.

### Stopping one arm

Under `sequential` and `group-sequential`, you can stop a treatment arm and keep testing the remaining arms.

- The stopped arm stays in the multiple-comparison family. Each remaining arm keeps its original $\alpha/m$ cutoff, so stopping one arm never inflates false positives on the others. No alpha is recycled.
- Keep the remaining arms at their existing relative proportions, including control. Changing proportions creates a [traffic ramp](#when-traffic-ramps-during-the-test).
- `srm_since_stop` checks only users gained after the stop, catching assignment problems that pooled totals would hide.
- `bh` and `ebh` control error only within a single look and do not support stopping one arm.

## Group-sequential tests

`group-sequential` controls error across a small number of scheduled looks up to a pre-fixed maximum sample size. For 5 equally spaced looks at `alpha` 0.05 and 80% power, maximum sample size increases by 2.5% over `fixed` under O'Brien-Fleming spending and by 21% under Pocock spending.

- **Boundaries.** Lan & DeMets (1983) alpha spending at information fraction $t$, spending $\alpha/2$ per side:
  - `obrien-fleming`: $\alpha(t) = 2\left(2 - 2\Phi(z_{1-\alpha/4}/\sqrt{t})\right)$
  - `pocock`: $\alpha(t) = \alpha \log(1 + (e - 1)t)$

  Boundary $c_k$ at look $k$ solves $P(|Z_j| < c_j \text{ for } j < k,\ |Z_k| \ge c_k) = \alpha(t_k) - \alpha(t_{k-1})$ under the null via recursive integration (Armitage, McPherson & Rowe 1969; Jennison & Turnbull 2000, chapter 19). Looks do not need to be equally spaced or fixed in count ahead of time.
- **Information fraction.** Defined as $1/(1/n_c + 1/n_t)$ divided by its value at `--max-n-total` using `--planned-split`, or the first look's split without it. A planned split keeps alpha for the planned final look when the split changes, but does not remove the [bias from pooling across a split change](#when-traffic-ramps-during-the-test). Because it counts units, it assumes equal per-unit variance across arms. Keep arm splits constant for ARPU and ratio metrics, where unequal variances under a changing split can push error above `alpha`.
- **Final look.** Reaching the maximum sample size spends all remaining alpha. `alpha_spent_before_final_look` means a comparison reached its planned information early, leaving zero alpha for later looks.
- **New units required per look.** Additional outcomes from already-counted users add no unit information. For cohorts fully enrolled at launch, use `sequential`.
- **Statistic.** $z = D/s$, using the sequential standard error for conversion rates and the unpooled standard error for other metrics.
- **p-value.** Smallest repeated p-value so far (Jennison & Turnbull 2000, section 9.1): the smallest `alpha` whose spending boundaries would have rejected.
- **Verdict.** The test rejects at the first crossing and never reverses on later looks. The verdict direction is the sign of $z$ at that crossing, even if a later estimate points the other way. The one exception is a later crossing as a loss, which overrides an earlier gain in the report and the recommendation. This adds no false alarm, because the boundaries bound the chance of any crossing at any look.
- **Recommendation.** With `--recommend`, a treatment ships when it crossed as an improvement, never crossed as a loss, and this look's estimate still favors it. `do_not_ship` comes at the final look, once every undecided treatment has spent its alpha, or when the interval rules out a meaningful lift ([ROPE gating](#minimum-meaningful-lift-rope-gating)). Only a crossing can ship, so acting on it at any look keeps the chance of a false ship at `alpha / 2` or below (across all treatments under `bonferroni`), even if you continue past a `do_not_ship`.
- **Interval.** Repeated confidence interval $D \pm c_k s$ (Jennison & Turnbull 2000, chapter 9), giving simultaneous coverage of at least `1 - alpha_per_comparison` across all looks.
- **Large-sample assumption.** Boundaries are asymptotic. On heavy-tailed revenue with small arms, simulated false positives reached 17% at `alpha` 0.05 (compared to 10% for a `fixed` Welch test). When `heavy_tailed_revenue` fires, use larger arms or cap outcomes with a pre-committed `--winsorize` quantile.

### Guardrails and secondary metrics beside a group-sequential test

`group-sequential` analyzes the primary metric only. Run guardrails and secondary metrics under `sequential` on the same cumulative totals with a separate `--state` file.

- Take the primary verdict only from the group-sequential run. Allowing either run to declare a win gives the primary metric a second chance at a false positive.
- Do not split `alpha` between runs. Guardrails can only block a launch, so they cannot add false wins. With $g$ guardrails, the probability of at least one false block can reach roughly $g\alpha$.

## Bayesian priors and ROPE

All pairwise and joint summaries come from a single matrix of posterior draws so every reported quantity is mutually consistent. Credible intervals are equal-tailed at level `1 - alpha`.

- **Conversion rate.** `Beta(a + conversions, b + visitors - conversions)`, defaulting to `Beta(1, 1)`.
- **ARPU and CUPED metrics.** Conjugate Normal-Inverse-Gamma update using arm mean $\bar x$ and within-arm sum of squared deviations $SS$:

  $$\kappa_n = \kappa_0 + n, \quad \mu_n = \frac{\kappa_0\mu_0 + n\bar x}{\kappa_n}, \quad \alpha_n = \alpha_0 + \frac n2, \quad \beta_n = \beta_0 + \frac{SS}2 + \frac{\kappa_0 n(\bar x - \mu_0)^2}{2\kappa_n}$$

  The posterior arm mean follows a Student-t distribution with $2\alpha_n$ degrees of freedom, location $\mu_n$, and scale $\sqrt{\beta_n/(\alpha_n\kappa_n)}$. The default Jeffreys reference prior $p(\mu, \sigma^2) \propto 1/\sigma^2$ yields $t_{n-1}(\bar x, s/\sqrt n)$ and is scale-invariant.
- **Ratio.** Delta-method normal approximation. Custom priors are not supported.
- **Joint summaries.** `multi_arm_expected_loss` is $E[\max_j\theta_j - \theta_i]$ across control and all treatments.
- **Observed vs posterior values.** `absolute_lift` and `relative_lift` always report raw sample lifts, while intervals and probabilities incorporate the prior. Under a strong prior, the posterior interval can exclude the observed lift.
- **`prior_outweighs_data`.** A prior acts like `a + b` or $\kappa_0$ pseudo-visitors per arm (and per stratum in stratified runs). This flag fires when the prior's pseudo-count exceeds an arm's actual visitor count.
- **Monte Carlo error.** Results near a decision threshold can flip across random seeds. Increase `--samples` and fix `--random-seed`.

### Building a prior from past experiments

Base priors on the variation of true arm rates across comparable past experiments, not raw visitor totals from one period (a 500,000-visitor period would add 500,000 pseudo-visitors to every arm).

For past control rates with mean $r$ and standard deviation $s$, compute $M = r(1-r)/s^2 - 1$ and set `Beta(r * M, (1 - r) * M)`. For example, rates averaging 5% with SD 0.345 percentage points give roughly `Beta(200, 3800)`. When past experiments were small, subtract their average sampling variance $r(1-r)/n$ from $s^2$ first. For revenue, set $\kappa_0$ to within-arm visitor variance divided by the variance of true arm means.

## How often a reported probability wins

`probability_beats_control` is a posterior probability under a nearly flat prior on the lift. It is not the empirical win rate among experiments that cross a threshold, because a flat prior does not shrink noisy estimates toward zero.

If true lifts across experiments follow $N(0, \tau^2)$ and an experiment's lift has standard error $\sigma$, a run with reported probability $p$ truly beats control with probability

$$\Phi\left(\frac{\Phi^{-1}(p)}{\sqrt{1 + \sigma^2 / \tau^2}}\right)$$

| σ/τ | Reported 0.80 | Reported 0.90 | Reported 0.95 | Reported 0.97 | Reported 0.99 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.724 | 0.818 | 0.878 | 0.908 | 0.950 |
| 2 | 0.647 | 0.717 | 0.769 | 0.800 | 0.851 |
| 4 | 0.581 | 0.622 | 0.655 | 0.676 | 0.714 |

Recover $\sigma$ by dividing the 95% interval half-width by 1.96. Estimate $\tau^2$ as the variance of past measured lifts minus their mean squared standard error (raw variance of measured lifts overstates $\tau$).

Larger samples reduce $\sigma$. At 80% planned power for a lift equal to $\tau$, a 0.95 posterior probability corresponds to roughly a 94% true win rate. Adding a ROPE also improves calibration. Raising `--prob-threshold` alone helps little when $\sigma/\tau > 1$, and custom priors apply per arm rather than directly to the lift. See [Validation](validation.md#reliability-of-the-probability-of-beating-control) for simulation checks.

## Expected-loss thresholds

`expected_loss` is $E[\max(\theta_c - \theta_t, 0)]$ in metric units, with the difference reversed under `--primary-direction decrease`.

A Bayesian ship decision requires `expected_loss` at or below the cutoff. When multiple treatments pass pairwise thresholds, the winner's regret against control and all other passing treatments must also stay at or below the cutoff, so two nearly tied leaders wait until one pulls ahead.

- **Absolute cutoff.** Default for `conversion_rate` is `0.001`. On rare events, `expected_loss_scale_mismatch` fires when `0.001` exceeds half the control rate.
- **Relative cutoff.** Default for `arpu` and `ratio` is `0.01` times the observed control value. Scaling once by observed control avoids divergence when individual posterior draws of control pass near 0.
- **Control near 0.** Relative cutoffs are undefined at control 0 (`relative_expected_loss_undefined`) and noisy when the control interval includes 0. Use an absolute cutoff instead.

## Repeated Bayesian looks

The posterior remains a valid summary of the current data at any look, but default decision thresholds do not control error under repeated peeking. In an A/A simulation with 28 daily looks, deciding once on day 28 shipped 5.3% of null changes, while stopping at the first look crossing thresholds shipped 21.2%.

Optional stopping preserves Bayesian calibration only when the prior matches the true effect distribution (Rouder 2014; Deng, Lu & Chen 2016), which flat default priors do not (de Heide & Grünwald 2021). Decide once at a planned sample size, or use `sequential` for interim looks. `bayesian_repeated_looks` flags a second distinct look when `--state` is used.

## Planned sample size

`fixed` and `bayesian` are designed for one decision. `--planned-n-total` flags reads before the planned size (`before_planned_sample`) and reads more than 10% past it (`past_planned_sample`) without changing estimates, intervals, or p-values.

Late reads matter because re-reading after a non-significant first check adds a second chance at a false positive. Under the null, checking at $N$ and again at $1.1N$ raises a 5% error rate to 6.4%, and checking again at $1.25N$ raises it to 7.1%.

## Relative-lift intervals

`relative_lift` is $D/|C|$, where $C$ is the observed, unadjusted control mean. It is `null` when $C = 0$.

- **Bayesian.** Equal-tailed quantiles of the posterior ratio draws.
- **Fixed conversion rate without CUPED.** Koopman (1984) score interval for $p_t/p_c$, minus 1, with constrained MLE rates (Miettinen & Nurminen 1985) and no $N/(N-1)$ factor. It excludes 0 if and only if the pooled z-test rejects.
- **All other `fixed` metrics and `sequential`.** Fieller (1954) interval containing every $r$ satisfying $|D - rC| \le q\,SE(D - rC)$, where

  $$\mathrm{Var}(D - rC) = \mathrm{Var}(D) - 2r\,\mathrm{Cov}(D, C) + r^2\,\mathrm{Var}(C)$$

  Here $q$ is the normal quantile for ratios and quantiles, Welch's t quantile at the minimum degrees of freedom over $r$ for ARPU and CUPED (conservative in small samples), and the always-valid radius divided by $SE(D)$ for `sequential` (making relative intervals anytime-valid too).
- **`null` bounds.** Fieller intervals are bounded only when $|C| > q\,SE(C)$. When the control mean is not statistically distinct from 0, bounds are `null`. Score intervals are `null` only when control has zero conversions.
- **CUPED.** CUPED reduces variance in $D$ but not in $C$, so the relative interval can be substantially wider than the absolute interval divided by $C$.

## Which test produced each p-value

The `test` field identifies the two-sided test behind `p_value`, `raw_p_value`, and `significant`.

| `test` | Rows | Procedure | Reference |
|---|---|---|---|
| `pooled_z` | `fixed` `conversion_rate` | Two-proportion z-test, pooled variance | `statsmodels` `proportions_ztest` |
| `fisher_exact` | `fixed` `conversion_rate`, expected cell below 5 | Fisher's exact test | `scipy.stats.fisher_exact` |
| `welch_t` | `fixed` `arpu`, and `fixed` with CUPED | Welch's t-test | `scipy.stats.ttest_ind_from_stats(equal_var=False)` |
| `delta_z` | `fixed` `ratio` | z-test, delta-method variance | `scipy.stats.norm.sf` |
| `quantile_z` | `fixed` `quantile` | z-test, order-statistic variance | `scipy.stats.norm.sf` |
| `msprt` | `sequential` | mSPRT, `min(1, 1/e_value)` | Closed form |
| `group_sequential_z` | `group-sequential` | Smallest repeated p-value so far | Multivariate normal integral |
| `stratified_pooled_z` | `stratified.overall`, `fixed` `conversion_rate` | Cochran-Mantel-Haenszel variance on weighted lift | `scipy.stats.norm.sf` |
| `stratified_fisher_exact` | `stratified.overall`, `fixed` `conversion_rate`, sparse strata | Exact Cochran-Mantel-Haenszel test | Convolved `scipy.stats.hypergeom` |
| `stratified_welch_t` | `stratified.overall`, `fixed` `arpu` | t-test on weighted lift, Welch-Satterthwaite df | `scipy.stats.t.sf` |
| `stratified_delta_z` | `stratified.overall`, `fixed` `ratio` | z-test on combined ratio estimator | `scipy.stats.norm.sf` |
| `stratified_msprt` | `stratified.overall`, `sequential` | mSPRT on weighted lift | Closed form |

`test` is `null` whenever `p_value` is `null`, including all Bayesian rows. Margin verdicts from guardrails or non-inferiority checks use separate procedures and are not named in `test`.

## Multiple comparisons

`correction` controls error across the $m$ treatment-versus-control comparisons of one metric.

| `correction` | Controls at `alpha` | Adjusted `p_value` |
|---|---|---|
| `bonferroni` (default) | Family-wise error rate | `min(1, m * p)` |
| `holm` | Family-wise error rate | Step-down running maximum of `(m - k + 1) * p_(k)` |
| `bh` | False discovery rate | Step-up running minimum of `m * p_(k) / k` |
| `ebh` | False discovery rate | e-BH (Wang & Ramdas 2022) on e-values, `sequential` only |
| `none` | Per-comparison error rate | `p` |

- **Dependence.** Under `fixed`, `bh` requires independent or positively dependent p-values (typical for arms sharing one control). Under `sequential`, `bh` and `ebh` match and hold under arbitrary dependence.
- **Staggered decisions across looks.** All corrections hold for decisions taken together at the stopping look. Only `bonferroni` and `holm` remain valid if you act on one arm now and another at a later look.
- **Intervals stay Bonferroni.** Under `holm`, `bh`, and `ebh`, intervals remain at `alpha / m` because those step procedures lack matching intervals, so a significant comparison can still have an interval containing 0.
- **Secondary metrics.** Each metric is its own family by default (10 independent null metrics with one treatment give roughly a 40% chance of at least one false positive under `fixed`). Setting `secondary_correction: "bh"` controls FDR across all secondary metrics and treatments together.
- **Guardrails and Bayesian runs.** Guardrails never apply `correction`, and Bayesian outputs have no frequentist correction.

## One-sided level of each verdict

Directional verdicts use one bound of an interval, so their error rate is one-sided. The levels below apply under `bonferroni` and `none`.

| Verdict | One-sided level |
|---|---|
| `significant`, as a gain or a loss | `alpha_per_comparison / 2` |
| `rope_status`, at each interval bound | `alpha_per_comparison / 2` |
| `non_inferiority.non_inferior` on the primary metric | `alpha_per_comparison / 2` |
| Guardrail `regressed` or `non_inferior` | `alpha` (uncorrected) |
| `stratified.regressions` across $S$ strata | `alpha_per_comparison / (2 * S)` |

A primary metric and a guardrail on identical data and margins can disagree because the primary metric is tested at half the one-sided level. For TOST equivalence at the conventional 5% level (Schuirmann 1987; Lakens 2017), pass `--alpha 0.10` (noting that this also sets the run's other tests to 10%).

## Minimum meaningful lift (ROPE gating)

A statistically significant lift can still be too small to matter. A region of practical equivalence (ROPE) `[low, high]` defines negligible lifts. Under `--primary-direction decrease`, the roles of `low` and `high` swap.

| `rope_status` | Interval position | Meaning |
|---|---|---|
| `above_rope` | Entirely above `high` | Meaningful lift |
| `inconclusive` | Extends above `high`, but not entirely | Meaningful lift remains possible |
| `equivalent` | Entirely inside `[low, high]` | No meaningful change |
| `futile` | Entirely below `high`, extending below `low` | No meaningful lift; a loss remains possible |
| `below_rope` | Entirely below `low` | Meaningful loss |
| `undefined` | Missing interval | For example, relative ROPE with control 0 |

**A ship verdict does not guarantee the entire interval clears the ROPE.** Shipping checks the method's significance rule against 0 plus a point estimate at or above `high` (`probability_above_rope >= 0.5` for `bayesian`), so `rope_status` can still be `inconclusive`. Require `above_rope` if full interval clearance is needed.

"Not significant" never means "no effect". Report the confidence interval as the range of plausible lifts. To check whether a test was adequately powered, compute power at the pre-planned MDE, not the observed lift (post-hoc power merely restates the p-value; Hoenig & Heisey 2001).

### What the upper bound costs in power

A true lift equal to the ROPE upper bound ships at most roughly 50% of the time at any single look, regardless of sample size, because the sample estimate falls below the true value half the time. Setting the ROPE bound equal to the planned MDE therefore drops 80% planned power to about 50%.

A bound costs no power when it sits at or below the smallest lift that can reach significance (`abwise power --power 0.5`). At 80% planned power, that threshold is roughly 0.70 of the MDE for `fixed` and 0.80 for `sequential` at default tau. If the ROPE bound is fixed by business requirements, plan for an MDE around 1.4x the bound (`fixed`) or 1.3x (`sequential`).

## Non-inferiority margin

`--non-inferiority-margin M` tests whether a treatment is no more than a relative fraction $M$ worse than control. A treatment is non-inferior when `relative_ci_low > -M` (or `relative_ci_high < M` under `--primary-direction decrease`).

- **Level.** One-sided `alpha_per_comparison / 2`. For fixed conversion rates, the verdict matches `statsmodels`'s score test of $p_t/p_c$ against $1 - M$.
- **Non-inferior is not a winner.** A treatment can be both non-inferior and significantly worse than control by an amount smaller than $M$.
- **Sequential error.** Under known normal variance, the always-valid error across all looks is bounded by $a/(1-a)$ where $a = \text{alpha\_per\_comparison}/2$ (2.56% at defaults). Uneven splits with very small early arms can exceed this bound; wait for roughly 300 users in the smaller arm for conversion tests, and more for heavy-tailed revenue.

## Statistical guardrails

Each statistical guardrail tests one metric per treatment against a relative margin $r$ (`max_relative_change`), one-sided at `alpha`. For `direction: "decrease"` with a positive control:

| Method | `regressed` | `non_inferior` |
|---|---|---|
| `fixed`, `sequential` | Lower bound of $\theta_t - (1 + r)\theta_c > 0$, and harm is also shown at every smaller margin including 0 | Upper bound of $\theta_t - (1 + r)\theta_c < 0$ |
| `bayesian` | $P(\theta_t - \theta_c > r\lvert\theta_c\rvert) \ge 1 - \alpha$ | $P(\theta_t - \theta_c \ge r\lvert\theta_c\rvert) \le \alpha$ |

All other cases are `inconclusive`. Signs reverse for `direction: "increase"`.

- **Passing a harm test does not prove safety.** The default `test: "harm"` passes unless a regression is statistically proven, so underpowered guardrails pass. Use `test: "non_inferiority"` to require proof that regression is ruled out (FDA 2016).
- **Control variance is included.** The contrast $\theta_t - (1 + r)\theta_c$ accounts for sampling error in the control mean; comparing $D$ directly to $r\hat\theta_c$ treats control as exact and passes too often near the margin.
- **Procedures.** `fixed` uses the Miettinen-Nurminen score test for conversion rates, Welch's t with Satterthwaite df for ARPU, and z-tests for ratios and quantiles. `sequential` uses mSPRT at `2 * alpha`, with Agresti-Caffo variance for conversion rates (Agresti & Caffo 2000; Price & Bonett 2004).
- **Sparse conversion tables** never return `non_inferior` under `fixed` or `sequential` because score intervals are unreliable at very low event counts.
- **Sequential error.** Under known normal variance, each one-sided error across all looks is at most $\alpha/(1-\alpha)$ (0.053 at `alpha` 0.05). Extreme rates, uneven splits, or hundreds of looks can exceed it.
- **No multiplicity correction.** Missing a real harm is the costly guardrail error, and multiplicity correction reduces sensitivity (Schultzberg, Ankargren & Frånberg 2024). With $m$ treatments, the chance of at least one false guardrail failure rises toward $m\alpha$.

## Standalone SRM check

The sample ratio mismatch (SRM) check compares observed visitor counts against expected allocation weights. It fails at `p < 0.001` overall, or `p < 0.001 / S` within each of $S$ strata. When strata ran at different splits $\pi_s$, the overall check treats each stratum as its own draw: it expects $\sum_s N_s\pi_s$ visitors per arm and tests the shortfall $d$ with $d^\top V^{-1} d$ on $k - 1$ degrees of freedom, where $V = \sum_s N_s(\mathrm{diag}(\pi_s) - \pi_s\pi_s^\top)$ with one arm left out. When an arm expects under 1,000 visitors at one of the splits, the same statistic gets a Monte Carlo p-value.

- **Large counts.** Chi-square goodness-of-fit test.
- **Small arms (expected count below 1,000 in any arm).** Exact binomial test for two arms. For three or more arms, a seeded Monte Carlo chi-square test with the Besag-Clifford (1991) p-value stopping after 1,000 exceedances or 1,000,000 draws (minimum p-value roughly `1e-6`).

**A failed SRM check invalidates every lift estimate.** Missing users often differ systematically from observed users, so reweighting counts preserves the bias. Diagnose and fix the root cause (split changes, re-bucketing, arm crashes, asymmetric bot filtering, or post-assignment filters; Fabijan et al. 2019), then re-check SRM.

## Export checks by day (`abwise inspect`)

These checks count units by day of first exposure, not rows, so an event-level file gives the same answer as a user-level one. None of them changes an `analyze` result.

### Split by day

The check cuts the $D$ days into phases that each hold one steady split. It takes the run of consecutive days whose split differs most from the other days (largest likelihood-ratio statistic over runs and arms), and cuts there if the two-sided Fisher exact $p \le 0.001/m$. Here $m = \left(\frac{D(D+1)}{2} - 1\right)k'$ counts every run and every arm tested in it ($k' = 1$ for two arms, otherwise the number of arms). Each piece is then searched again, and neighbouring phases that do not differ at the same cutoff are joined.

- **Error rate.** Bonferroni over all runs, so a steady split is cut in at most 0.1% of tests. In simulations it was at most 0.04%.
- **`clean_steps` or `irregular`.** Steps are clean when no arm's share goes both up and down between phases. A planned ramp does this, and so does a bug that starts mid-test and stays.
- **Not covered.** A split that is wrong by the same amount every day. That is the [SRM check](#standalone-srm-check).

### Partial last day

The last day's units $L$ are compared with an earlier day's units $U$, under the hypothesis that the last day has half the usual volume: $L \mid L + U \sim \mathrm{Bin}\left(L + U, \frac{r}{1 + r}\right)$ with $r = 0.5t$. The day is flagged when the one-sided $p \le 0.0005$ for either comparison:

- the quietest of the 7 days before, with $t = 1$;
- with 14 days or more, the same weekday a week earlier, with $t$ the steepest week-on-week fall over the 6 days since (at most 1).

Both date columns are checked. A short last day in `event_at=` is flagged only if units were still first exposed on that day or later. Otherwise it is `not_checked`, because events also run out once enrollment ends.

Counts are treated as Poisson. Real volumes vary more, and the factor of one half absorbs that: with day-to-day noise of 30%, 0.5% of complete days were flagged in simulations. Before 14 days, a weekday that is a quarter loaded can pass, because a quiet weekend day looks the same.

### One-arm outcome collapse

Flags days on which one arm's share of units with a nonzero outcome nearly vanishes while the other arms' does not. An arm-day is flagged when all of these hold, with $m$ the number of arm-days tested, over all units and within each stratum:

- **Against its own other days.** One-sided Fisher exact $p \le 0.001/m$.
- **Against the other arms that day.** One-sided binomial $p \le 0.001/m$ for the arm's share of the day's $T$ units with an outcome, $X \mid T \sim \mathrm{Bin}\left(T, \frac{n_a r_a}{n_a r_a + n_o r_o}\right)$, where $n$ counts that day's units and $r_a$, $r_o$ are the rates of the arm and of the other arms on all other days. A weekday that moves every arm alike, or a lasting lift, does not raise the flag.
- **Size.** The rate is at most 20% of what either comparison predicts, and at most 20% of the other arms' rate that day.

An arm that converts later than the others, such as after a free trial, is also flagged on the most recent days, because its users have not had time to convert.

An arm-day where zero outcomes would not pass both tests is not checked. Partial drops, collapses in every arm at once, and an arm broken for the whole test are out of reach.

## A/A validation (`--aa`)

`--aa` verifies randomization on pre-period or true A/A traffic by checking SRM, unit integrity, covariate balance, and metric differences across arms.

- **Level.** The primary metric uses the chosen method's rule (under `bayesian`, `probability_beats_control` at or beyond `1 - alpha / (2m)` or `alpha / (2m)`). Secondary metrics and statistical guardrails are tested two-sided at `alpha / K` across all $K$ comparisons. A healthy single-treatment run therefore fails up to roughly `2 * alpha` of the time; skewed revenue on uneven splits or few clusters raises that rate under `fixed` and `bayesian`.
- **Rare events on uneven splits.** Under `bayesian`, one or two events can fail a healthy run because the flat prior carries more relative weight in the smaller arm. Prefer `fixed` or `sequential` for rare-event A/A checks.

`--aa-resamples N` permutes rows into arms $N$ times, reruns the analysis, and reports how often unadjusted p-values fall at or below `alpha` (using $2\min(P, 1 - P)$ for Bayesian `probability_beats_control`).

- **Rows must match the randomization unit.** Permuting member rows in a cluster-randomized test can pass even when true false positives are several times `alpha`. Aggregate to [one row per cluster](#cluster-randomized-tests) first.
- **`calibration`.** `inflated` uses a one-sided exact binomial test at 0.025, Holm-corrected across treatments. `consistent` means no inflation was detected, not proof that the error rate equals `alpha`.
- **`p_values_too_small`** runs a one-sided Kolmogorov-Smirnov test against Uniform(0, 1). Discrete conversion p-values can trigger it even when calibrated, so inspect `p_value_quantiles` at your target `alpha`.
- **Single-look calibration only.** Each resample runs one look and does not validate sequential stopping rules.

## Stratified analysis and interaction tests

`stratified.overall` computes lifts within each stratum and combines them using population weights $w_s = N_s / N$:

$$\hat\Delta = \sum_s w_s\hat\Delta_s, \qquad \widehat{\mathrm{Var}}(\hat\Delta) = \sum_s w_s^2\,\widehat{\mathrm{Var}}(\hat\Delta_s)$$

Unlike pooled `comparisons`, the stratified estimate is unbiased when arm proportions vary across strata.

Under `sequential`, a split that changes between strata makes the bound over repeated looks approximate, because the weights $w_s$ move as a stratum grows. In a simulated normal model with 150 looks per phase at `alpha` 0.05, null ramps to 50% stayed at or below 3.3%, but a change from 50% to 99% reached 6.5%.

- **Fixed conversion rate.** Cochran-Mantel-Haenszel variance $\bar p_s(1 - \bar p_s)\frac{N_s}{N_s - 1}(1/n_{c,s} + 1/n_{t,s})$, switching to the exact conditional CMH test when Mantel-Fleiss sparsity triggers. Intervals use Newcombe's method over stratified Wilson intervals (Yan & Su 2010).
- **Ratio.** Combined ratio estimator $\left(\sum_s w_s\bar X_{s,a}\right)/\left(\sum_s w_s\bar D_{s,a}\right)$ with stratified delta-method variance.
- **Bayesian.** Independent posteriors drawn per stratum and combined draw by draw with weights $w_s$.
- **Pairwise interactions.** Computes $\hat\Delta_b - \hat\Delta_a$ with summed variances for every stratum pair, applying `correction` across pairs. Bayesian contrasts report unadjusted intervals while `subgroup_interaction_detected` uses Bonferroni-adjusted intervals.
- **Omnibus test (`fixed` only).** Cochran's $Q = \sum_s(\hat\Delta_s - \bar\Delta_{IVW})^2/\widehat{\mathrm{Var}}(\hat\Delta_s)$ tested against $\chi^2_{S'-1}$ across the $S'$ strata with nonzero variance.

### Caveats for subgroup analysis

- **Never compare subgroup p-values.** A significant result in one stratum and a non-significant result in another is not evidence of a difference between strata (Gelman & Stern 2006). Use `stratified.interactions`.
- **Interactions are tested on the absolute scale.** Identical relative lifts on different baselines will trigger an absolute interaction. Inspect each stratum's `relative_lift` before concluding the relative effect differs.
- **Per-stratum verdicts are uncorrected.** With 8 null strata, roughly 34% of `fixed` runs show at least one significant stratum by chance.
- **Pre-specify strata.** Exploratory subgroup searches require honest sample splitting (Wager & Athey 2018).
- **Low power.** Interaction tests have substantially less power than main-effect tests, so a non-significant interaction is weak evidence of homogeneity.

### Checking for a novelty effect

Two designs test distinct hypotheses. Neither proves *why* a lift changed.

#### Following the same users

Tests whether the lift fades as individual users adapt to the change. Measure every user over two equal, closed post-exposure windows (whole weeks, using a repeatable outcome).

- **Relative lift.** Run a `ratio` metric with week-2 total as numerator and week-1 total as denominator. A significant difference between arms indicates changing relative lift.
- **Absolute lift.** Run `arpu` on each user's change (week 2 minus week 1) and ignore `relative_lift` (its control baseline sits near 0). Because a constant relative lift on a declining baseline also shifts absolute lift, prefer the ratio test.

See Sadeghi et al. (2022) and the [same-user query](https://github.com/ioyard/docs/blob/main/abwise/sql.md#same-users-for-a-novelty-check).

#### Comparing first-exposure cohorts

Tests whether lift depends on when users joined. Stratify by first-exposure week over an identical closed post-exposure window and read `stratified.interactions`. This design cannot detect per-user fade because every cohort is measured over its own initial window. Early cohorts also differ in user mix because frequent visitors enroll first.

## Cluster-randomized tests

When whole accounts, households, or stores are randomized, analyzing individual members understates standard errors. Aggregate to one row per cluster and use a `ratio` metric (cluster outcome total over cluster member count).

- **Variance.** Delta-method variance across clusters equals the cluster-robust variance of the member-level arm mean, scaled by $G/(G-1)$ for $G$ clusters.
- **Small cluster counts inflate false positives** (Cameron & Miller 2015), with no small-sample correction applied. In equal-size simulations, a 5% test rejected 11% of true nulls at 5 clusters per arm and 6% at 20 clusters per arm.
- **`few_clusters`** fires when either arm's effective cluster count $(\sum d)^2/\sum d^2$ over cluster sizes $d$ (Kish 1965) is below 20. Unequal cluster sizes reduce effective count (Carter, Schnepel & Steigerwald 2017); treat p-values near `alpha` cautiously.

## Difference-in-differences for geo and switchback panels

`abwise did` fits two-way fixed effects, `y = unit + period + tau * treated`, on a balanced panel. `effect.estimate` is $\tau$ per unit-period with equal weight per unit.

- **Single planned read.** P-values and intervals hold only for one pre-committed end date. Treat interim runs as descriptive.
- **Standard errors.** Unit-clustered CR2 standard errors with Bell-McCaffrey degrees of freedom (Pustejovsky & Tipton 2018). Within-unit serial correlation is allowed; units must be independent.
- **Few units.** `few_clusters` fires below 4 degrees of freedom or when a common-timing group has fewer than 5 units, where tests become conservative (or liberal if the smaller group has higher variance).
- **Switchback carryover.** Treatment effects must not spill into subsequent periods. Trim a washout window from the start of each period before aggregating if carryover is possible.
- **Negative weights.** Under heterogeneous effects across units or periods, two-way fixed effects can assign negative weights to treated cells. `negative_weights` warns that even the sign can flip, though heterogeneous effects can bias estimates even without the flag.
- **Pre-trend check.** Under common timing, compares pre-period slopes between groups and (with enough periods and units) jointly tests a constant gap. **Passing never proves parallel trends** (Roth 2022). Compare `effect_bias_at_minimum_detectable_slope` (the bias from a linear trend detected 80% of the time) with `effect.estimate`. Neither diagnostic detects sudden shocks or trends starting at launch.
- **Leave-one-out check** (MacKinnon, Nielsen & Webb 2023). `influential_unit` means dropping a single unit flips significance, which often indicates a borderline estimate rather than a data outlier.

### Staggered rollouts

Two-way fixed effects can be severely biased when units launch at different times. With `--comparison-group`, `abwise did` instead estimates Callaway & Sant'Anna (2021) group-time effects without covariates. For cohort $g$ (first treated in period $g$) in period $t \ge g$,

$$\widehat{ATT}(g,t) = \overline{(y_t - y_{g-1})}_{g} - \overline{(y_t - y_{g-1})}_{C(g,t)}$$

`cohorts[].estimate` averages these over $t$, and `effect.estimate` averages them over all treated unit-periods with a comparison unit. Cohort sizes are treated as fixed.

- **Comparison group.** $C(g,t)$ is the never-treated units, or with `not-yet-treated` every unit still untreated in $t$. The choice is an identifying assumption, so choose it before seeing results. `not-yet-treated` has more controls but also needs launch dates not to be set by how a unit was already trending.
- **No early reaction.** Both groups need units not to react before their own launch, because the last period before launch is the baseline. An early reaction can hide a real effect, and the pre-trend check can miss it. If units could react early, for example to an announcement, code `treated = 1` from that date.
- **All units eventually treated.** Under `not-yet-treated`, the last cohort is only a comparison, and periods from its launch onward are left out (`treated_cells_not_estimated`).
- **Standard error.** Each estimate is a contrast of cohort means, so each unit enters once however many cohorts it is a control for. The variance is CR2 clustered by unit on the cohort-by-period regression. Degrees of freedom are the smaller of Welch's and a Satterthwaite value using one covariance pooled over cohorts.
- **Few never-treated units.** In simulations with 55 to 74 units and 2 to 5 never-treated, 95% intervals covered 94% to 100% on average, and 92% in the worst case, where the never-treated units were twice as noisy as the rest. With 2 never-treated units instead of 5, the median interval was 3 to 5 times wider under `never-treated` and 2 to 4 times wider under `not-yet-treated`. False positives reached 10% when a group of 2 units was 3 times noisier than the rest; `few_clusters` fires for any group under 5 units.
- **Groups of one.** A cohort or never-treated group of one unit is rejected. Borrowing its variance from other cohorts gave up to 50% false positives when that unit was 3 times noisier.
- **Pre-trend check.** Tests linear slopes only: the weighted average gap and, with Bonferroni, each cohort's own gap. Each slope gap uses the comparison units of the effect it checks, weighted by distance from the base period, so `effect_bias_at_minimum_detectable_slope` allows for later launchers leaving the comparison group.
- **Staggered rollbacks** are not combined. Analyze one switch-off cohort at a time against never-treated units, keeping the original coding. If controls stay treated instead, code `treated = 1` from switch-off onward: the sign reverses, and the estimate assumes the original effect had stabilized.

### One market randomized over time

When one market (or several markets on one shared schedule) has no simultaneous untreated units, `abwise did` rejects the panel. If time blocks were randomized, run `abwise analyze` with one row per randomized block (as a block mean or ratio of totals, combining shared-schedule markets into one row), or run `abwise did` with days as units and clock windows as periods.

Validity requires these conditions (Bojinov, Simchi-Levi & Zhao 2023):

- **Independent randomization per block** with fixed probability. Strict alternating on/off schedules confound treatment with periodic trends.
- **Rows equal randomized blocks.** Analyzing orders, users, or sub-block hours as independent rows severely inflates false positives (47% in simulation using orders).
- **No selective dropping** of blocks based on neighboring assignments.
- **Carryover shorter than one block.** Otherwise estimates reflect single-block effects rather than launch effects without raising any flag. Trim washout from the start of every block if carryover is brief.
- **Clock-only CUPED covariates** (such as hour of day). Outcome-affected covariates like order volume introduce bias.

## Quantile metrics

Compares sample $p$-quantiles across arms under `fixed`.

- **Estimate.** Hyndman-Fan type 7 linear interpolation between order statistics (matching NumPy and SQL `percentile_cont`).
- **Standard error.** With $L = \lfloor np - z\sqrt{np(1-p)}\rfloor$, $U = \lceil np + z\sqrt{np(1-p)}\rceil$, and $z = 1.96$, each arm's standard error is $SE = (X_{(U)} - X_{(L)})/(2z)$ from the distribution-free interval in Deng, Knoblich & Lu (2018, section 4.2; Liu et al. 2019 use an adaptive bandwidth). Difference SE is $\sqrt{SE_c^2 + SE_t^2}$.
- **Minimum sample size.** Both ranks must lie inside the sample: at least 8 units per arm for p50, 35 for p90, 73 for p95, and 381 for p99.
- **Ties.** Coarse rounding breaks the local density assumption, so each arm's bracket requires at least 7 distinct values when ties exist.
- **One value per randomized unit.** Multiple events per user (such as page loads) are correlated and make intervals too narrow.
- **Retain non-actors.** For time-to-event metrics, dropping users who never act biases the lift whenever treatment changes the action rate. Code all non-actors to a single value past the window end, pick a quantile well below each arm's action share, and verify results do not change under a larger coded value.

## CUPED and CUPAC variance reduction

CUPED (Deng et al. 2013) adjusts each arm's mean using pre-experiment covariates $X$:

$$\bar Y_k^{adj} = \bar Y_k - \hat\theta_k^\top(\bar X_k - \bar X_{pool})$$

- **Separate slope per arm.** Fitting $\hat\theta_k$ within each arm matches fully interacted regression (Lin 2013) and is asymptotically never less precise than the unadjusted estimator for any arm split. A single pooled slope can increase variance under unequal splits (Freedman 2008).
- **Variance.** $v_t/n_t + v_c/n_c + d^\top\hat\Sigma_X d/N$, where $v_k$ is within-arm residual variance and $d = \hat\theta_t - \hat\theta_c$. The final term accounts for sampling variability in $\bar X_{pool}$ so intervals target the population effect rather than the observed sample.
- **Degrees of freedom.** Residual variance scales by $(n_k - 1)/(n_k - 1 - r_k)$ for slope rank $r_k$. When $r_k$ is large relative to $n_k$, use `--cuped-folds` to fit slopes out of fold.
- **`variance_reduction_pct`** reports realized lift-variance reduction (which can be negative), not within-arm $R^2$.
- **Balance check.** Uses a z-test for one covariate and Hotelling's $T^2$ with Krishnamoorthy-Yu (2004) degrees of freedom for multiple covariates, raising `covariate_imbalance` at `p < 0.001`.
- **CUPAC** (Tang et al. 2020) uses a model's prediction as the covariate; train the model strictly on pre-assignment data.
- **Missing covariates.** `--cuped-missing indicator` imputes blanks with 0 and adds a missingness indicator (Zhao & Ding 2024).

### Covariate leakage check

A post-assignment covariate absorbs treatment effect, pulling the estimated lift toward 0 inside an artificially narrow interval.

`covariate_leakage_suspected` fires when a covariate equals the outcome on every non-blank row, or when covariates leave at most 1% residual outcome variance:

$$\sum_k RSS_k\frac{n_k - 1}{n_k - 1 - r_k} \le 0.01\sum_k S_{YY,k}$$

- **Passing does not prove safety.** The check inspects explained variance, not timestamp ordering; a leaked covariate explaining less than 99% passes.
- **False alarms on sticky metrics.** A legitimate pre-period metric that barely changes (such as account balance) can trip the check. Analyze the per-user change from pre-period instead, without a covariate.

## Numerical precision

- **Units.** Explicit `sequential_tau`, absolute expected-loss cutoffs, and Normal-Inverse-Gamma priors use the metric's units and must be rescaled alongside the data.
- **Variance cancellation in aggregated sums.** Computing `sum_squares - sum^2 / n` loses precision when values sit far from 0 relative to their spread. When precision loss could distort variance, `abwise` rejects the input: pass row-level data, or subtract a shared constant from all revenue values before aggregating (and pass `--sequential-tau` under `sequential`, because shifting revenue changes the default tau). For ratios, pass row-level data because shifting values alters the ratio.
- **Zero variance in both arms.** Exact differences produce a p-value of 0 (if arms differ) or 1 (if equal).

## References

- Bojinov, I., Simchi-Levi, D., & Zhao, J. (2023). [Design and analysis of switchback experiments](https://arxiv.org/abs/2009.00148).
- Callaway, B., & Sant'Anna, P. (2021). [Difference-in-differences with multiple time periods](https://arxiv.org/abs/1803.09015).
- Deng, A., Knoblich, U., & Lu, J. (2018). Applying the delta method in metric analytics. KDD '18.
- Fabijan, A., et al. (2019). Diagnosing sample ratio mismatch in online controlled experiments. KDD '19.
- Jennison, C., & Turnbull, B. (2000). Group sequential methods with applications to clinical trials.
- Kohavi, R., Tang, D., & Xu, Y. (2020). Trustworthy online controlled experiments.
- Liu, M., et al. (2019). [Large-scale online experimentation with quantile metrics](https://arxiv.org/abs/1903.08762).
- Sadeghi, S., et al. (2022). [Novelty and primacy: a long-term estimator for online experiments](https://arxiv.org/abs/2102.12893).

# Reference SQL

A portable ANSI SQL query that turns raw exposure and event tables into `abwise`'s aggregated CSV input for `arpu` and `conversion_rate`, plus an optional CUPED variant for JSON input. For a full dbt → S3 → LangGraph → `abwise` automation walkthrough using these SQL patterns, see the [end-to-end pipeline example](pipeline-example.md).

## Expected tables

The queries below assume two warehouse tables:

- `exposures(user_id, variant, exposed_at)` — raw assignment or exposure logs for one experiment. A user may appear more than once (duplicate exposure rows) or in more than one variant (mixed-variant contamination). Filter to a single experiment in `clean_units` if your table stores multiple experiments.
- `orders(user_id, revenue, ordered_at)` — raw outcome events. A user may have zero, one, or many orders.

## Aggregated CSV query

This query outputs `abwise`'s 5-column positional aggregated CSV layout (`name, visitors, conversions, revenue_sum, revenue_sum_squares`; see [Aggregated input](inputs.md#aggregated-input-one-row-per-variant)). The same CSV works for both `arpu` (default) and `conversion_rate` (with `--primary-metric conversion_rate`).

```sql
WITH clean_units AS (
    -- One row per randomization unit (user_id).
    -- GROUP BY collapses duplicate exposure rows in the same variant.
    -- HAVING COUNT(DISTINCT variant) = 1 excludes units exposed to multiple variants.
    SELECT
        user_id,
        MIN(variant) AS variant,
        MIN(exposed_at) AS first_exposed_at
    FROM exposures
    GROUP BY user_id
    HAVING COUNT(DISTINCT variant) = 1
),
unit_metrics AS (
    -- Roll up events to one row per unit BEFORE computing sums of squares.
    -- LEFT JOIN + COALESCE keeps exposed users with zero orders in the denominator
    -- with 0 conversions and 0.0 revenue.
    SELECT
        u.user_id,
        u.variant,
        CASE WHEN COUNT(o.user_id) > 0 THEN 1 ELSE 0 END AS converted,
        COALESCE(SUM(o.revenue), 0.0) AS unit_revenue
    FROM clean_units u
    LEFT JOIN orders o
        ON o.user_id = u.user_id
        AND o.ordered_at >= u.first_exposed_at
    GROUP BY u.user_id, u.variant
),
variant_aggregates AS (
    -- Aggregate per-unit metrics into abwise's positional CSV columns.
    SELECT
        variant AS name,
        COUNT(*) AS visitors,
        SUM(converted) AS conversions,
        SUM(unit_revenue) AS revenue_sum,
        SUM(unit_revenue * unit_revenue) AS revenue_sum_squares
    FROM unit_metrics
    GROUP BY variant
)
SELECT
    name,
    visitors,
    conversions,
    revenue_sum,
    revenue_sum_squares
FROM variant_aggregates
ORDER BY
    CASE WHEN name = 'control' THEN 0 ELSE 1 END,
    name;
```

Without an `is_control` column, `abwise` treats the first row as control. The `ORDER BY` places `'control'` first; if your control arm has another name, either adjust the `ORDER BY` or append a last column `CASE WHEN name = 'baseline' THEN 1 ELSE 0 END AS is_control`. A SQL boolean works too: `abwise` reads `psql`'s and Redshift's `t`/`f` like `true`/`false`. Keep the column free of `NULL`, which is an error.

The outcome window here is open-ended: every order after a unit's first exposure counts. To stop counting at a fixed date, add `AND o.ordered_at < <experiment_end>` to the `LEFT JOIN ... ON` condition, never to `WHERE`. If you look more than once, or orders arrive days after exposure, use a [fixed window per unit](#choosing-the-outcome-window) instead. An order whose `revenue` is `NULL` still counts as a conversion and adds `0` revenue; filter such orders in the `ON` condition if they are not real purchases.

### Choosing the outcome window

The outcome window decides which orders count for each unit. Choose it before the first look and keep it for the whole test. abwise sees only the totals, so it may not notice a window that changed.

| Situation | Window |
|---|---|
| You read the test once, at the planned end, and outcomes arrive soon after exposure | Open-ended, or cut at the experiment's end |
| You look repeatedly (`--state`) | A fixed window per unit, counting only units whose window has closed |
| Outcomes arrive late, or the treatment may change when they arrive | The same, with a window long enough to cover the delay seen in past data |

For a fixed window per unit, replace `unit_metrics` in the query above with this:

```sql
unit_metrics AS (
    -- <window>:   the time each unit is given to convert, e.g. INTERVAL '14 days'
    -- <data_end>: the time up to which orders are complete, e.g. TIMESTAMP '2026-03-01'
    SELECT
        u.user_id,
        u.variant,
        CASE WHEN COUNT(o.user_id) > 0 THEN 1 ELSE 0 END AS converted,
        COALESCE(SUM(o.revenue), 0.0) AS unit_revenue
    FROM clean_units u
    LEFT JOIN orders o
        ON o.user_id = u.user_id
        AND o.ordered_at >= u.first_exposed_at
        AND o.ordered_at < u.first_exposed_at + <window>
    -- Keep only units whose window closed before the data ends.
    WHERE u.first_exposed_at < <data_end> - <window>
    GROUP BY u.user_id, u.variant
),
```

Interval syntax differs between warehouses. abwise does not model censoring. Leave out a unit whose window is still open; do not count it as a non-converter.

**Repeated looks.** With an open-ended window, a unit's value can still change after a look has counted it. Each look then estimates a different quantity, and the [running interval](methods.md#sequential-looks---state) across looks is not an interval for any one of them; abwise adds `running_interval_inconsistent` to `risk_flags` once it is empty or excludes the look's own estimate. With a fixed window, a counted unit's value is final, unless [refunds rewrite it](#common-traps). Later looks only add units, so the counts pass the `--state` checks.

**Late outcomes.** A treatment that only makes people convert sooner can look like a large win. In this example, 60,000 users per arm enter evenly over 14 days, and 10% of each arm eventually converts. The delay is exponential, with a mean of 5 days in control and 2.5 days in treatment. The counts are the expected ones, analysed with `--method fixed --primary-metric conversion_rate`:

| Window | Read on day | Users per arm | Control | Treatment | Relative lift | p |
|---|---|---|---|---|---|---|
| Open-ended | 14 | 60,000 | 6.64% | 8.22% | +23.8% | 1e-25 |
| Open-ended | 21 | 60,000 | 9.17% | 9.89% | +7.9% | 2e-05 |
| 7 days | 14 | 30,000 | 7.54% | 9.39% | +24.6% | 3e-16 |
| 7 days | 21 | 60,000 | 7.54% | 9.39% | +24.6% | 7e-31 |
| 14 days | 28 | 60,000 | 9.39% | 9.96% | +6.1% | 0.0008 |
| 28 days | 42 | 60,000 | 9.96% | 10.00% | +0.4% | 0.83 |

The 7-day window gives the same lift on both read dates, while the open-ended lift falls. But that window still measures "sooner", not "more". Only a window that covers nearly all of the delay shows that the treatment brings no extra conversions. Choose it from past users who were observed for much longer than the window you are considering. If you cannot wait that long, report a short window as what it is: conversion within 7 days.

A fixed window has four consequences:

- **`visitors` counts only units whose window has closed**, so the SRM check covers only those. To catch an assignment problem sooner, run [`abwise srm`](methods.md#standalone-srm-check) on all exposed units.
- **The final read comes one window after enrolment ends.** `abwise duration` [does not add this wait](duration.md#outcome-windows).
- **The baseline for `abwise duration` must use the same window.** A 7-day conversion rate is lower than the eventual one, so the same relative lift needs more users.
- **You give up some data.** On the same day, an open-ended read counts every unit and order that the fixed window leaves out. If the lift is the same at every delay, the open-ended read usually has more power on that day.

Further reading: Spotify Engineering (2023), "Bringing sequential testing to experiments with longitudinal data (part 1): the peeking problem 2.0".

### Cohorts for a novelty check

To compare the lift across first-exposure cohorts (see [Checking for a novelty effect](methods.md#checking-for-a-novelty-effect)), every unit needs the same per-unit window, and only units whose window has closed count. Replace everything after `clean_units` in the query above with this, which returns one row per cohort and variant:

```sql
unit_metrics AS (
    SELECT
        u.user_id,
        u.variant,
        DATE_TRUNC('week', u.first_exposed_at) AS exposure_week,
        CASE WHEN COUNT(o.user_id) > 0 THEN 1 ELSE 0 END AS converted
    FROM clean_units u
    LEFT JOIN orders o
        ON o.user_id = u.user_id
        AND o.ordered_at >= u.first_exposed_at
        AND o.ordered_at < u.first_exposed_at + INTERVAL '7 days'
    -- Keep only units whose 7-day window closed before the data ends.
    WHERE u.first_exposed_at < <data_end> - INTERVAL '7 days'
    GROUP BY u.user_id, u.variant, DATE_TRUNC('week', u.first_exposed_at)
)
SELECT
    exposure_week,
    variant,
    COUNT(*) AS visitors,
    SUM(converted) AS conversions
FROM unit_metrics
GROUP BY exposure_week, variant
ORDER BY exposure_week, CASE WHEN variant = 'control' THEN 0 ELSE 1 END;
```

The `WHERE` filters units, not orders, so it is safe here; the window on orders stays in the `ON` condition. `DATE_TRUNC` and interval syntax differ between warehouses. For a test shorter than three weeks, truncate to `'day'` instead so there are enough cohorts to compare. Pass the result to `abwise analyze` with `--method fixed --stratum-column exposure_week`.

### Same users for a novelty check

To check whether the lift fades as each user gets used to the change (see [Following the same users](methods.md#following-the-same-users)), measure every unit over two equal windows after its first exposure. Replace everything after `clean_units` in the first query with this, which returns one row per user:

```sql
unit_windows AS (
    SELECT
        u.user_id,
        u.variant,
        COUNT(CASE WHEN o.ordered_at < u.first_exposed_at + INTERVAL '7 days' THEN 1 END) AS orders_w1,
        COUNT(CASE WHEN o.ordered_at >= u.first_exposed_at + INTERVAL '7 days' THEN 1 END) AS orders_w2
    FROM clean_units u
    LEFT JOIN orders o
        ON o.user_id = u.user_id
        AND o.ordered_at >= u.first_exposed_at
        AND o.ordered_at < u.first_exposed_at + INTERVAL '14 days'
    -- Keep only units whose second window closed before the data ends.
    WHERE u.first_exposed_at < <data_end> - INTERVAL '14 days'
    GROUP BY u.user_id, u.variant
)
SELECT
    user_id,
    variant,
    orders_w1,
    orders_w2,
    orders_w2 - orders_w1 AS orders_change
FROM unit_windows;
```

For revenue, replace each `COUNT(CASE WHEN ... THEN 1 END)` with `SUM(CASE WHEN ... THEN COALESCE(o.revenue, 0) ELSE 0 END)`. Users with no orders stay in as zeros.

## Piping CSV into `abwise analyze`

Pipe the query's CSV output (including the header row) straight into `abwise analyze --input - --input-format csv`:

<!-- docs-test: skip -->
```bash
# ARPU (default for the 5-column layout)
psql "$DATABASE_URL" --csv -f query.sql \
  | abwise analyze --input - --input-format csv --method sequential

# Conversion rate from the same 5-column query
psql "$DATABASE_URL" --csv -f query.sql \
  | abwise analyze --input - --input-format csv --primary-metric conversion_rate --method sequential

# SQLite (with CSV headers)
sqlite3 -header -csv experiment.db < query.sql \
  | abwise analyze --input - --input-format csv --method sequential

# DuckDB
duckdb -csv experiment.duckdb < query.sql \
  | abwise analyze --input - --input-format csv --method sequential
```

## Optional CUPED variant

For [CUPED variance reduction](inputs.md#json-input) on `arpu` or `conversion_rate`, add a strictly pre-experiment covariate `X` (for example, each user's revenue before `first_exposed_at`) and compute the per-variant sums `covariate_sum`, `covariate_sum_squares` and a cross-product with the outcome. The outcome differs by metric, so the query returns both cross-products: use `revenue_covariate_sum` (revenue × X) as `outcome_covariate_sum` for `arpu`, and `conversion_covariate_sum` (converted × X) for `conversion_rate`. Using the wrong one silently miscalculates the adjustment. If `X` sits on a large constant offset (a timestamp, say), subtract the same fixed constant from it in every arm before summing: sums of squares cannot hold [a small spread on a large offset](methods.md#cuped-and-cupac-variance-reduction).

```sql
WITH clean_units AS (
    SELECT
        user_id,
        MIN(variant) AS variant,
        MIN(exposed_at) AS first_exposed_at
    FROM exposures
    GROUP BY user_id
    HAVING COUNT(DISTINCT variant) = 1
),
unit_metrics AS (
    -- Split orders strictly at first_exposed_at using conditional aggregation
    -- on a single LEFT JOIN to avoid join fan-out:
    --   ordered_at <  first_exposed_at -> pre-experiment covariate X
    --   ordered_at >= first_exposed_at -> post-exposure outcome Y
    -- Consider bounding both: a fixed lookback for X (e.g. 28 days) and a fixed
    -- outcome window for Y, added to the LEFT JOIN ON condition.
    SELECT
        u.user_id,
        u.variant,
        CASE
            WHEN SUM(CASE WHEN o.ordered_at >= u.first_exposed_at THEN 1 ELSE 0 END) > 0
            THEN 1 ELSE 0
        END AS converted,
        COALESCE(
            SUM(CASE WHEN o.ordered_at >= u.first_exposed_at THEN o.revenue ELSE 0.0 END),
            0.0
        ) AS unit_revenue,
        COALESCE(
            SUM(CASE WHEN o.ordered_at < u.first_exposed_at THEN o.revenue ELSE 0.0 END),
            0.0
        ) AS covariate
    FROM clean_units u
    LEFT JOIN orders o
        ON o.user_id = u.user_id
    GROUP BY u.user_id, u.variant
),
variant_aggregates AS (
    SELECT
        variant AS name,
        COUNT(*) AS visitors,
        SUM(converted) AS conversions,
        SUM(unit_revenue) AS revenue_sum,
        SUM(unit_revenue * unit_revenue) AS revenue_sum_squares,
        SUM(covariate) AS covariate_sum,
        SUM(covariate * covariate) AS covariate_sum_squares,
        -- outcome_covariate_sum for primary_metric = "arpu":
        SUM(unit_revenue * covariate) AS revenue_covariate_sum,
        -- outcome_covariate_sum for primary_metric = "conversion_rate":
        SUM(converted * covariate) AS conversion_covariate_sum
    FROM unit_metrics
    GROUP BY variant
)
SELECT
    name,
    visitors,
    conversions,
    revenue_sum,
    revenue_sum_squares,
    covariate_sum,
    covariate_sum_squares,
    revenue_covariate_sum,
    conversion_covariate_sum
FROM variant_aggregates
ORDER BY
    CASE WHEN name = 'control' THEN 0 ELSE 1 END,
    name;
```

Aggregated CUPED requires **JSON** input (for row-level CSV/XLSX input, pass `--covariate-column` instead; see [Inputs](inputs.md#json-input)). Map each row returned by the query to an entry in `variants`, setting `outcome_covariate_sum` from `revenue_covariate_sum` for `arpu` (as below) or from `conversion_covariate_sum` for `conversion_rate`:

```json
{
  "experiment_name": "checkout_v2",
  "method": "sequential",
  "primary_metric": "arpu",
  "variants": [
    {
      "name": "control",
      "is_control": true,
      "visitors": 10000,
      "conversions": 550,
      "revenue_sum": 22000.0,
      "revenue_sum_squares": 150000.0,
      "covariate_sum": 19500.0,
      "covariate_sum_squares": 132000.0,
      "outcome_covariate_sum": 98000.0
    },
    {
      "name": "treatment",
      "is_control": false,
      "visitors": 10000,
      "conversions": 590,
      "revenue_sum": 23600.0,
      "revenue_sum_squares": 164000.0,
      "covariate_sum": 19620.0,
      "covariate_sum_squares": 133100.0,
      "outcome_covariate_sum": 103400.0
    }
  ]
}
```

## Common traps

- **`INNER JOIN` drops non-purchasers.** Joining `exposures` to `orders` with `INNER JOIN` (or filtering on `orders` columns in `WHERE` instead of `LEFT JOIN ... ON`) discards every exposed user with zero orders. That turns ARPU into average revenue per purchaser (closer to AOV), breaks visitor counts, and corrupts the SRM check whenever conversion rates differ between arms.
- **Event-level sums of squares are wrong.** Squaring individual order amounts before rolling up to one row per unit computes $\sum_j r_j^2$ instead of $(\sum_j r_j)^2$. For a user with multiple orders $r_1, r_2$, dropping the cross-term $2 r_1 r_2$ underestimates variance and produces intervals that are too narrow. Always aggregate per unit in `unit_metrics` before squaring.
- **Counting sessions as units when users were randomized.** A query that sets `visitors` to sessions and `conversions` to sessions with a click treats each session as an independent trial. A user's sessions are correlated, so the `conversion_rate` interval is too narrow, and A/A tests can come out significant three or more times as often as `alpha` allows. Aggregate per user instead, with sessions and clicked sessions per `user_id`, and analyse with `--primary-metric ratio`. The `ratio` metric's delta-method variance accounts for that correlation.
- **Duplicate or mixed-variant exposures.** Raw exposure logs often record multiple rows for the same user, which inflates `visitors` if not deduplicated. Users exposed to more than one variant break randomization independence and should be excluded with `HAVING COUNT(DISTINCT variant) = 1` (investigate assignment logging if the excluded share is large).
- **Refunds that rewrite earlier orders.** With `--state`, a refund to a user already counted at an earlier look can leave a `ship_<variant>` the cleaned data no longer supports, so include users only once their refund window has closed (see [When earlier outcomes are restated](methods.md#when-earlier-outcomes-are-restated)).

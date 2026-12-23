# Planning duration and power

Read this before running `abwise duration` or `abwise power`.

- `duration --input` takes one scenario (one CSV/XLSX data row or one JSON object) and exits 1 on several, so run it once per scenario to compare them.
- With an input file, `duration` exits 1 for a missing method or required assumption. It also exits 1 when the file alone sets both fields of a pair or a setting the method does not use. The same mistakes in flags exit 2.
- When planning a CUPED-adjusted experiment, pass `--cuped-r-squared R2` (estimated from historical pre/post data, in `[0, 1)`) to scale variance by `1 - R2`. A `cuped_r_squared` in `./pyproject.toml` `[tool.abwise]` applies unless the flag or an `--input` file sets it: when `config_source` is not `null` and `assumptions.cuped_r_squared` is set, say the plan assumes that R2, or rerun with `--no-config`.
- `duration` and `power` read `method` and `cuped_r_squared` from `[tool.abwise]`, not `alpha` or `expected_split`. When `config_unused` is not `[]`, the plan did not use those config values: pass `--alpha` or `--expected-split` to use them, or tell the user the plan differs from `analyze`.
- State the effect as `--relative-mde` or, for a target in metric units (+0.2 pp) or a baseline of 0, `--absolute-mde`.
- For a non-inferiority test (`analyze --non-inferiority-margin M`), plan with `--method fixed --relative-mde -M`: conservative (slightly more users than needed) until `duration` and `power` plan for a margin directly.
- For an `arpu` plan, take `--baseline-cv` and `--baseline-mean` from the control's `arpu_tail_diagnostics.per_variant_cv` and `per_variant_mean` in `analyze --validate-only` on row-level past data covering a window as long as the planned test. Pass the same `--winsorize` the test will use. Aggregated input reports only the CV.
- Schedule `recommended_days` from `duration`, not `estimated_days`: it rounds up to whole weeks so every day of the week is sampled equally.
- A `sequential` plan's `n_per_variant` is where at least `--power` of tests at the MDE have crossed, not a latest end date. Agree how a flat test ends before it starts: `analyze --recommend --relative-rope <MDE>` (`--rope` for an absolute MDE; a ship then also needs an estimate of at least the MDE) plus a fixed last day.
- When whole clusters are randomized, pass `--icc` and `--cluster-size` (plus `--cluster-size-cv` for unequal sizes) to multiply variance by the design effect, and read `clustering.clusters_by_variant`.
- Frequentist `duration` (`fixed`, `sequential`, `group-sequential`) and `power` (`fixed`, `sequential`) require `--power` strictly above `alpha_per_comparison = alpha / (n_variants - 1)` (exit 1 otherwise).
- Bayesian `duration` rejects `--prob-threshold` outside the open interval (0, 1), `--assurance-target` outside (0, 0.998] (4,800 simulated experiments per day cannot show more), `--max-days` above 36,500, and an MDE that lowers the treatment (it plans only for a treatment it would ship) with exit 1, and never plans fewer than 2 visitors per arm; `estimated_days: null` can mean `--max-days` is too short for that.

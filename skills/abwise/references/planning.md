# Planning duration and power

Read this before running `abwise duration` or `abwise power`.

- **One scenario per `duration --input`:** pass one CSV/XLSX row or JSON object per call; run once per scenario to compare options.
- **Config scope:** `duration` and `power` read only `method` and `cuped_r_squared` from `[tool.abwise]`, ignoring `alpha` and `expected_split` (listed in `config_unused`). Always inspect `config_source` and `config_unused`, or pass `--no-config`.
- **Whole-week schedules:** schedule `recommended_days`, not `estimated_days`, so every day of the week is sampled equally.
- **ARPU baselines:** estimate `--baseline-mean` and `--baseline-cv` from `arpu_tail_diagnostics.per_variant_mean` and `per_variant_cv` in `abwise analyze <past_data.csv> --method <method> --validate-only` on row-level historical data covering the same window length, using the same `--winsorize` cap.
- **Non-inferiority planning:** until `duration` and `power` accept a margin directly, plan with the same `--method` (`fixed` or `sequential`) and `--relative-mde -M` (`M` for a lower-is-better metric). This is slightly conservative.
- **Sequential end condition:** `n_per_variant` is where at least `--power` of tests at the MDE cross, not a hard stop date. Agree on a ROPE plus a fixed last day before launch so flat tests end cleanly.
- **ROPE power cost:** a ROPE bound equal to the planned MDE ships a true MDE-sized lift only about half the time at any single look. To preserve planned power, set the bound at most to the MDE returned by `abwise power --power 0.5` at the planned `--n-per-variant`, or plan for an MDE about 1.4x the bound (`fixed`) or 1.3x (`sequential`).
- **Sequential tau outside 10% to 20% relative MDE:** the default tau fits relative MDEs around 10% to 20%. Far outside that range (for example a 1% MDE, where default tau inflates plans ~35%), pass `--sequential-tau` near `diagnostics.absolute_delta` to `duration` and pass that same value to every `analyze` look.
- **Cluster-randomized plans:** pass `--icc`, `--cluster-size` (and `--cluster-size-cv` for unequal clusters) and schedule from `clustering.clusters_by_variant`.
- **Post-hoc power:** never run `abwise power` with the observed lift to judge whether an inconclusive test was underpowered. Pass the pre-planned MDE instead.
- **Bayesian `estimated_days: null`:** check whether `--max-days` is too short for the assurance target (and note Bayesian planning requires `--primary-direction decrease` when planning for a drop).

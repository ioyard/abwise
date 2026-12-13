# Preparing inputs

Read this for XLSX workbooks, piped stdin, CSV that will not parse, raw warehouse tables, aggregated sums that `analyze` rejects, or a table analysed without `--primary-metric`.

- **XLSX workbooks:** when more than one sheet has data (hidden sheets and notes tabs included), `analyze`, `did` and `duration --input` exit 1 and list the names. Pass `--sheet` with the one the user means; ask if the names do not settle it.
- **Piped stdin:** pass `-` (`abwise analyze - --method sequential`, `abwise duration -`, `abwise srm -`); stdin is read only when `-` is given, and `analyze` and `duration` auto-detect JSON vs CSV (`srm` reads only JSON; for a CSV or XLSX file pass `--visitors` or run `analyze --validate-only`, which runs the same SRM check).
- **CSV must be UTF-8 and comma-separated:** UTF-16 or Windows-1252 files, `;` or tab delimiters, `#` comment lines and a title or `sep=,` line above the header exit 1 with a message naming the problem; re-save as "CSV UTF-8 (Comma delimited)". JSON input must be UTF-8 too; Windows PowerShell 5.1's `>` writes UTF-16, so use `Out-File -Encoding utf8`.
- **Raw warehouse tables:** deduplicate exposures, `LEFT JOIN` to retain zero-outcome units, and aggregate per unit before squaring `revenue_sum_squares`.
- **Rejected ARPU sums:** If `analyze` rejects ARPU sums because `revenue_sum_squares` cannot resolve the variance (revenue far from zero with a small spread, or the same nonzero price for every user in both arms), pass the row-level export instead.
- **Rejected ratio sums:** If `analyze` rejects ratio sums because they cannot resolve the variance (numerators and denominators far from zero with a small spread), pass the row-level export (one row per unit with its numerator and denominator) instead; subtracting a constant changes the ratio.
- **Metric chosen from the table:** without `--primary-metric`, a CSV or XLSX table with revenue sums or outcomes other than 0/1 is analysed as `arpu`, not `conversion_rate`. Pass `--primary-metric` in pipelines, and check `analysis_settings.input_interpretation.primary_metric_source` (`requested` or `inferred`) before reporting the metric.

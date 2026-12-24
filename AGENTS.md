# Agent Notes

`abwise` is a statistical analysis and planning CLI (Python 3.11+, Click, NumPy) for sequential (mSPRT), group-sequential, fixed-horizon, and Bayesian A/B/n experiments plus geo/switchback difference-in-differences (`did`), built for AI agents and pipelines first and usable by humans.

## Before you write code for an issue

Other agents and contributors work here at the same time. If the issue has an assignee, a `Claiming:` comment, or an open PR that references it, it is taken: stop and report back. Otherwise assign yourself (`gh issue edit <n> --add-assignee @me`) and comment `Claiming: <scope>` before your first edit.

## Scope & Product Philosophy

- **Analysis tool first:** `abwise analyze` returns statistical estimates (`comparisons`, `bayesian_arms`), data-quality checks (`srm`, `guardrails`, top-level `risk_flags`), and `secondary_metrics`.
- **Opt-in recommendations:** Automated ship/wait/rollback `recommendation` output is off by default across all methods (`bayesian`, `sequential`, `group-sequential`, `fixed`) and only produced when callers opt in via `--recommend` or `decision_policy.enabled = true`.
- **The caller chooses the method:** the method decides what every number means, so abwise must not choose it silently. `analyze` exits 2 when no method is given. Do not add new defaults that change what a number means. When unsure, point users to `sequential`, which stays valid at any look cadence.
- **Every number says what it is:** intervals carry their level, and decision evidence says whether it is a posterior probability, a p-value, an e-value or a rule. One `--alpha` sets the level for every method.
- **Two kinds of flags:** flags meaning assignment, data or validity is broken (`srm_detected`, `stratum_srm_detected`, `covariate_imbalance`, `covariate_leakage_suspected`, `duplicate_units`, `cross_arm_units`, `blank_outcome_imbalance`, `state_mismatch`, `control_inferred`) gate `--recommend` to `investigate_data_quality` in every method and (except `state_mismatch`, since `--state` cannot combine with `--aa`, and `control_inferred`, since a null holds whichever arm is the control) fail `--aa`. Diagnostic flags (heavy tails, subgroup interaction, blank unit ids, balanced blank outcomes, peeking, repeated Bayesian looks, few clusters) inform but never gate.
- **Honest or nothing:** when abwise cannot compute a number honestly, it exits with a clear error or reports `null` with a `null_reason` or a risk flag. A plausible-looking wrong number, a requested adjustment that silently does nothing, and a raw Python traceback are all bugs.
- **Features earn their place:** a feature ships because people running A/B tests need it, not because the method is interesting. Out of scope: web UI, hosted dashboards, warehouse connectors, experiment assignment and feature flagging.
- **Fewer combinations:** when a new option does not fit a method or option combination, reject that combination with a clear error instead of wiring the option everywhere. Fixes to existing methods merge ahead of new methods, metric types and flags; new-feature PRs stay open until their turn.
- **Lean runtime:** runtime dependencies are `click`, `numpy` and lazily imported `openpyxl`. `scipy` and `statsmodels` are test references only, and `pandas` stays out.

## Project map

- `abwise/cli.py` — Click CLI entry point: the `abwise` group, `analyze`, `srm`, `inspect`, `did`, `doctor`, `schema`, `example-input`, and the atomic `--output`/`--report` writes every command uses
- `abwise/cli_config.py`, `abwise/cli_planning.py` — CLI help sections, option parsers, `[tool.abwise]` config loading from `pyproject.toml`, and payload loading; the `duration` and `power` commands. Keep everything `abwise/cli*.py` imports at module level free of numpy, openpyxl, and the engine (`tests/test_cli_startup.py`)
- `abwise/engine.py` — Analysis orchestration (`analyze`, `validate_analysis_input`, CUPED, settings); re-exports the public names of the modules below
- `abwise/parsing.py` — Payload parsing and input validation (`parse_payload`, `validate_input`, `compute_input_hash`, `effective_correction`)
- `abwise/comparison.py`, `abwise/frequentist.py`, `abwise/bayesian.py` — Shared comparison-row helpers (relative lift, zero control); sequential mSPRT, fixed-horizon, SRM, and corrections; Bayesian posteriors and draw summaries
- `abwise/group_sequential.py` — Lan-DeMets alpha-spending group-sequential boundaries, repeated p-values, and `--state` look history
- `abwise/stratified.py`, `abwise/decision.py`, `abwise/aa_resampling.py` — Stratified subgroup analysis and interaction tests; metric comparisons, guardrails, secondary metrics, A/A checks, opt-in recommendations, and `--aa-resamples` calibration
- `abwise/inspection.py`, `abwise/outcome_collapse.py`, `abwise/inspection_schema.py` — `abwise inspect`: checks on a raw export, with no method and no inference
- `abwise/planning.py`, `abwise/power.py` — Sample size, duration, achieved power, and minimum detectable effect planning
- `abwise/stats.py`, `abwise/models.py` — Statistical primitives, multiple-comparison corrections, and typed data models
- `abwise/state.py` — Sequential `--state` look tracking, monotonicity/config checks, and running confidence intervals
- `abwise/bayesian_looks.py` — Bayesian `--state` look ledger behind the `bayesian_repeated_looks` flag
- `abwise/did.py`, `abwise/did_staggered.py`, `abwise/did_schema.py` — `abwise did`: difference-in-differences on balanced geo and switchback panels, and staggered rollouts
- `abwise/connectors.py`, `abwise/table.py`, `abwise/jsonio.py` — JSON/CSV/XLSX/stdin ingestion, `--columns` mapping, row-level aggregation, and strict JSON parsing
- `abwise/reporting.py`, `abwise/schemas.py` — Markdown report rendering and Draft 2020-12 JSON Schemas
- `tests/` — Unit, property, reference-implementation (`scipy`/`statsmodels`), schema, and docs guardrail tests
- `docs/` — Reference documentation and `docs/logo.svg`
- `skills/` — Operational agent skill (`skills/abwise/SKILL.md` and `skills/abwise/references/`)
- `changes/` — Towncrier changelog fragments (see `changes/README.md`)

<important if="you need to run commands to test, lint, render docs, or check the environment">

Always use `uv` for Python commands.

| Command | What it does |
|---|---|
| `uv sync` | Install dependencies (default groups include `test` + `lint`) |
| `make test` (`uv run pytest -n auto`) | Full test suite in parallel (includes `-m slow` simulations, matching CI) |
| `make test-fast` (`uv run pytest -m "not slow" -n auto`) | Fast test suite in parallel (matches the pre-push hook) |
| `make lint` | Runs `uv run ruff check .`, `uv run ruff format --check .`, and `uv run ty check` |
| `uv run abwise doctor --strict` | Environment self-check |
| `make demo` | Run bundled example demos |
| `make changelog-check` | Verify a `changes/` fragment exists when `abwise/` changed vs `origin/main` |
| `uv run pre-commit install --hook-type pre-commit --hook-type pre-push` | Install git hooks once from the main checkout only (git shares hooks across worktrees; never run from a worktree) |
</important>

<important if="you are branching, committing, pushing, or working in parallel worktrees">
- Other agents work here in parallel: use your own worktree and leave the main checkout clean on `main`.
- Run `git status` before branching and `git show --stat HEAD` before pushing (a stale index can silently revert others' work).
- Never skip git hooks with `--no-verify`.
- Open a draft PR with your first commit, and warn other T3 threads before merging a breaking change.
- `main` merges through GitHub's merge queue. Maintainers queue a reviewed PR with `gh pr merge <pr> --match-head-commit <reviewed-sha>`, which refuses if the PR changed since review. The queue sets the merge method, so pass no `--squash`. The queue tests each PR on top of main and the PRs ahead of it, squash-merges it if CI passes, and drops it otherwise. A PR does not need "Update branch" first.
- Keep edits to `abwise/cli.py`, `abwise/engine.py`, and `abwise/schemas.py` small.
</important>

<important if="you are modifying statistical formulas, priors, sequential tests, or numerical edge cases">
- Statistics changes get an independent review in a fresh context (not the session that wrote them), checked against `scipy`, `statsmodels`, or a closed-form reference.
</important>

<important if="you change CLI commands, options, output fields, examples, or the package version">
- Put flag behaviour, valid combinations, input shapes, and output field descriptions in `--help`, `abwise/schemas.py`, and error messages first. Update `README.md`, `docs/`, or `skills/abwise/` only where a fact's single home changed.
- Prove the change on the real CLI, before and after, with `.agents/skills/verify-abwise/SKILL.md`.
- `tests/test_docs.py` (also a pre-commit hook) fails on options without `help`, documented commands that no longer run, broken links, a stale install line, or drifted README demo output.
</important>

<important if="you are writing or editing docs, skills, docstrings, or code comments">
- Default to delete. If prose warns about a quirk in our own code or CLI, fix the code, type, error message, schema, or test instead of documenting around it.
- One home per fact. Never repeat `--help`, `abwise schema`, or error messages in markdown. Default to zero new markdown prose on a PR unless a change alters how a caller invokes a command or interprets a result.
- Code comments survive only for license headers, live external quirks, statistical citations, parameterizations, numerical-stability choices, pedantic or style-only lint suppressions (never to hide a bug or safety check), or issue links for constraints code cannot express. Delete narration, banners, commented-out code, PR history, and internal-code warnings.
- Docstrings stay short and functional on statistical primitives and public entry points. Skip docstrings on obvious internal helpers.
- `skills/abwise/` holds operational judgement only (workflow order, method choice, data-quality gates, sharp edges the CLI cannot enforce). Keep `SKILL.md` and its references lean, with no `--help` repetition, field tables, or version history.
- Keep `README.md`, `docs/stability.md`, `docs/validation.md`, and concise formulas, guarantees, and genuine interpretation caveats in `docs/methods.md`. Put human tutorials, worked examples, and integration guides outside this repo.
</important>

<important if="you are opening or reviewing a PR">
- Contributions and ideas are welcome at any stage. One issue per PR. A PR that settles an open design question (an issue labelled `needs-decision`) stays open until the maintainer decides on the issue.
- Reviews check correctness and fit with the Scope section above, and say when a PR should wait rather than close.
- The maintainers, `Fabio-RibeiroB` and `willgosnold`, may review and merge any PR, including each other's. An agent merges only a PR its maintainer asked it to merge, pinned to the reviewed commit as above.
- PRs run CI on GitHub; read `gh pr checks <n>` instead of running the full suite locally, and focus local checks on real-CLI scenarios.
- On statistics PRs with a `CHANGES REQUESTED` review, wait for an explicit re-`APPROVE` before merging.
- Rebase only when a PR has merge conflicts; the merge queue syncs behind-`main` PRs automatically.
</important>

<important if="you are preparing a PR that changes abwise/ or user-facing behavior">
- Never edit `CHANGELOG.md` in a feature PR. Add a fragment `changes/<issue>.<type>.md` (or `changes/+<slug>.<type>.md` without an issue) where `<type>` is `added`, `changed`, `fixed`, `removed`, or `docs`; see `changes/README.md`.
- CI requires a fragment whenever `abwise/` changes (`make changelog-check`). For internal-only changes, add the `no-changelog` PR label or set `SKIP_CHANGELOG=1` locally.
</important>

<important if="you are writing issues, changelog fragments, release notes, or roadmap and process docs">
- Write for a user deciding whether to upgrade: what changed and what they must do about it. Release notes and fragments carry facts only; plans, release-stage labels, issue counts and slogans stay out.
- File issues and edit roadmap or process docs only when the maintainer asks. Report audit findings and follow-up ideas as one list in your reply or PR description, for the maintainer to pick from.
</important>

<important if="you are cutting a release or tagging a new version">
1. Batch merged PRs into one release and run a docs and skill drift audit against real CLI behaviour (`README.md`, `docs/`, `skills/abwise/`, schemas).
2. Bump `version` in `pyproject.toml`, run `uv lock`, then `uv run towncrier build --version X.Y.Z --yes` to move `changes/` fragments into `CHANGELOG.md`.
3. Above the generated sections, write a short summary that lists only the behaviour changes users must act on when upgrading.
4. Merge to `main`. The maintainer decides when to tag, then pushes a matching tag: `git tag vX.Y.Z && git push origin vX.Y.Z`.
5. `.github/workflows/release.yml` checks the tag matches the version, tests, builds, smoke-tests the wheel, publishes to PyPI (trusted publishing, environment `pypi`), and creates the GitHub release from the changelog section.
6. Pre-releases: use a PEP 440 version such as `0.5.0a1` or `1.0.0rc1` and tag `v0.5.0a1`. The workflow marks the GitHub release as a pre-release; `pip install abwise` ignores it unless `--pre` is passed.
</important>

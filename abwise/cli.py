"""Click CLI entry point: the ``abwise`` group, ``analyze``, ``srm``, ``did``, and utility commands."""

from __future__ import annotations

import functools
import json
import math
import os
import re
import shutil
import stat
import sys
import time
from collections.abc import Container, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import click

from .cli_config import (
    _OUT_OF_MEMORY,
    BAYES,
    EXAMPLE_INPUTS,
    FIXED_SEQ,
    GROUP_SEQ,
    IO,
    METHOD,
    RECS,
    ROBUST,
    SEQ,
    VR,
    SectionedCommand,
    _cli_stratum_flag,
    _load_analysis_payload,
    _load_project_config,
    _option,
    _parse_expected_split_option,
    _parse_planned_split_option,
    _parse_prior_beta_option,
    _parse_prior_nig_option,
    _parse_rope_option,
    _quantile_decision_error,
    _read_reason,
    _read_stdin,
    _reject_aa_under_group_sequential,
    _require_input,
    _resolve_input,
    _validate_analyze_method_flags,
    _validate_sheet_option,
    config_error_message,
    load_metrics_file,
    load_srm_json,
)
from .cli_config import HELP_SECTIONS as HELP_SECTIONS
from .cli_config import SectionedOption as SectionedOption
from .cli_planning import duration, power
from .models import MAX_UNMAPPED_COLUMNS, SCHEMA_VERSION, VariantInput
from .schemas import SCHEMA_NAMES, get_all_schemas, get_schema
from .state import LookHistory

ANALYZE_EPILOG = """\b
Examples:
  abwise analyze experiment.csv --method sequential
  abwise analyze --input experiment.csv --method sequential
  abwise analyze experiment.csv --method fixed
  abwise analyze experiment.csv --method fixed --correction holm
  abwise analyze day3.csv --method sequential --state checkout.state.json --experiment-name checkout
  abwise analyze day3.csv --method group-sequential --state gs.state.json --max-n-total 20000
  abwise analyze experiment.csv --method sequential --expected-split 0.9,0.1
  abwise analyze experiment.xlsx --method sequential --sheet Results
  abwise analyze export.csv --method sequential --columns variant=arm,visitors=users,conversions=orders
  abwise analyze experiment.csv --method bayesian --recommend --prob-threshold 0.9 --max-expected-loss 0.005
  abwise analyze experiment.json --method sequential --report report.md
  abwise analyze experiment.csv --method sequential --text
  abwise example-input | abwise analyze - --method bayesian
  cat experiment.csv | abwise analyze - --method sequential
"""


def _default_to_one_blas_thread() -> None:
    """Cap NumPy's BLAS at one thread, unless the user set a count. BLAS reads these when it loads."""
    names = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",  # macOS Accelerate
    )
    if not any(name in os.environ for name in names):
        os.environ.update(dict.fromkeys(names, "1"))


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_text(path: str, content: str) -> None:
    _write_outputs([(path, content)])


def _write_outputs(
    writes: list[tuple[str, str]],
    guard: AbstractContextManager[None] | None = None,
    *,
    atomic: Container[str] = (),
) -> None:
    """Write each ``(path, content)`` pair, all or none, where ``'-'`` means stdout.

    Non-regular targets such as ``/dev/null`` are written in place, unless listed in ``atomic``.
    """
    staged: list[tuple[str, Path, Path]] = []
    in_place: list[tuple[str, Path, str]] = []
    to_stdout: list[str] = []
    try:
        for path, content in writes:
            # A lone surrogate (from a JSON "\ud800" escape) is not valid UTF-8.
            content = content.encode("utf-8", "backslashreplace").decode("utf-8")
            if path == "-":
                to_stdout.append(content)
                continue
            out = Path(path)
            target = Path(os.path.realpath(out)) if out.is_symlink() else out
            if target.is_dir():
                # Windows reports opening a directory for writing as "Permission denied".
                raise click.ClickException(f"Could not write {path}: Is a directory")
            tmp = (
                None
                if target.exists() and not target.is_file()
                else _stage(path, target, content, in_place_ok=path not in atomic)
            )
            if tmp is None:
                in_place.append((path, target, content))
            else:
                staged.append((path, tmp, target))
        with guard or nullcontext():
            for content in to_stdout:
                _write_stdout(content, nl=False)
            for path, target, content in in_place:
                with _write_errors(path):
                    target.write_text(content, encoding="utf-8")
            _commit(staged)
    finally:
        for _, tmp, _ in staged:
            tmp.unlink(missing_ok=True)


def _commit(staged: list[tuple[str, Path, Path]]) -> None:
    backups: list[Path] = []
    done: list[tuple[Path, Path | None]] = []
    try:
        for path, tmp, target in staged:
            with _write_errors(path):
                backup = _backup(target)
                if backup is not None:
                    backups.append(backup)
                _replace(tmp, target)
            done.append((target, backup))
    except BaseException:
        for target, backup in reversed(done):
            with suppress(OSError):
                if backup is None:
                    target.unlink(missing_ok=True)
                else:
                    os.replace(backup, target)
        raise
    finally:
        for backup in backups:
            backup.unlink(missing_ok=True)


def _backup(target: Path) -> Path | None:
    if not target.exists():
        return None
    backup = target.with_name(f".{target.name[:_STAGED_NAME_KEPT_CHARS]}.{os.urandom(4).hex()}.bak")
    try:
        os.link(target, backup)
    except OSError:
        try:
            shutil.copy2(target, backup)
        except BaseException:
            backup.unlink(missing_ok=True)
            raise
    return backup


_NAME_MAX_BYTES = 255
_MAX_UTF8_CHAR_BYTES = 4
_STAGED_NAME_KEPT_CHARS = (_NAME_MAX_BYTES - len("..00000000.tmp")) // _MAX_UTF8_CHAR_BYTES

# Windows denies a replace while another process holds the target open, as an antivirus scan
# or the search indexer briefly does with a file just written. Retry for about a second.
_REPLACE_RETRY_DELAYS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4)


def _replace(tmp: Path, target: Path) -> None:
    for delay in _REPLACE_RETRY_DELAYS if sys.platform == "win32" else ():
        try:
            os.replace(tmp, target)
            return
        except PermissionError:
            time.sleep(delay)
    os.replace(tmp, target)


def _reject_path_clashes(paths: list[tuple[str, str | None]], *, reads_config: bool) -> None:
    named = [(flag, path) for flag, path in paths if path and path != "-"]
    if reads_config and Path("pyproject.toml").is_file():
        named.append(("./pyproject.toml", "pyproject.toml"))
    for i, (flag, path) in enumerate(named):
        if os.path.exists(path) and not os.path.isfile(path):
            continue
        for other_flag, other in named[:i]:
            same = os.path.realpath(path) == os.path.realpath(other) or (
                os.path.exists(path) and os.path.exists(other) and os.path.samefile(path, other)
            )
            if same:
                raise click.UsageError(
                    f"{other_flag} and {flag} must be different files (both are {path})."
                )


def _stage(path: str, target: Path, content: str, *, in_place_ok: bool) -> Path | None:
    with _write_errors(path):
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            mode = stat.S_IMODE(target.stat().st_mode)
        except FileNotFoundError:
            mode = None
        # Renaming over a file needs only a writable directory, so honour the file's own mode.
        if mode is not None and not os.access(target, os.W_OK):
            raise click.ClickException(
                f"Could not write {path}: the file is read-only. Nothing was written."
            )
        tmp = target.with_name(
            f".{target.name[:_STAGED_NAME_KEPT_CHARS]}.{os.urandom(4).hex()}.tmp"
        )
        try:
            with open(tmp, "x", encoding="utf-8") as fh:
                fh.write(content)
                fh.flush()
                os.fsync(fh.fileno())
            if mode is not None:
                os.chmod(tmp, mode)
        except PermissionError:
            tmp.unlink(missing_ok=True)
            if mode is None:
                raise
            if not in_place_ok:
                raise click.ClickException(
                    f"Could not write {path}: its directory does not allow a temporary file, so "
                    "it cannot be replaced atomically. Nothing was written."
                ) from None
            return None
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    return tmp


def _discard_failed_stdout() -> None:
    """Point stdout's file descriptor at the null device so Python's exit flush cannot fail."""
    try:
        if sys.stdout is None or sys.stdout is not sys.__stdout__:
            return
        fd = sys.stdout.fileno()
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, fd)
        finally:
            os.close(devnull)
    except (OSError, ValueError, AttributeError):
        pass


def _write_stdout(message: str, *, nl: bool = True) -> None:
    if sys.stdout is None:
        raise click.ClickException("Could not write stdout: stdout is closed")
    try:
        click.echo(message, nl=nl)
    except (OSError, ValueError) as exc:
        _discard_failed_stdout()
        reason = "stdout is closed" if isinstance(exc, ValueError) else exc.strerror or str(exc)
        raise click.ClickException(f"Could not write stdout: {reason}") from exc


@contextmanager
def _write_errors(path: str) -> Iterator[None]:
    try:
        yield
    except FileExistsError as exc:
        # mkdir(exist_ok=True) raises this only when a parent on the path is a file.
        reason = f"{exc.filename} is not a directory"
        raise click.ClickException(f"Could not write {path}: {reason}") from exc
    except OSError as exc:
        raise click.ClickException(f"Could not write {path}: {exc.strerror or exc}") from exc


def _emit_analysis(
    result,
    output_path: str | None,
    report_path: str | None,
    history: LookHistory | None = None,
    state_json: str | None = None,
    text: bool = False,
    looks_before_cap: list[int] | None = None,
) -> None:
    from .reporting import build_markdown_report

    if text:
        writes = [("-", build_markdown_report(result, looks_before_cap))]
    else:
        writes = [(output_path or "-", json.dumps(result.to_dict(), indent=2) + "\n")]
    if report_path:
        writes.append((report_path, build_markdown_report(result, looks_before_cap)))
    if history is not None:
        assert state_json is not None
        writes.append((history.path, state_json))
    if history is None:
        _write_outputs(writes)
    else:
        _write_outputs(writes, history.unchanged(), atomic={history.path})


def _reject_report_on_json_stdout(output_path: str | None, report_path: str | None) -> None:
    if report_path == "-" and (not output_path or output_path == "-"):
        raise click.UsageError(
            "--report '-' writes Markdown to stdout, which would collide with JSON output. "
            "Pass --text to print only the report, or --output FILE to write the JSON to a file."
        )


def _reject_text_conflicts(
    text: bool, output_path: str | None, report_path: str | None, validate_only: bool
) -> None:
    if not text:
        return
    if output_path is not None:
        raise click.UsageError(
            "--text prints the report instead of JSON, so it cannot be combined with --output. "
            "Pass --output FILE --report - to write the JSON to a file and print the report."
        )
    if report_path is not None:
        raise click.UsageError("--text already prints the report; drop --report.")
    if validate_only:
        raise click.UsageError("--text cannot be combined with --validate-only.")


_MIN_DEPENDENCIES: tuple[tuple[str, str], ...] = (
    ("click", ">=8.2"),
    ("numpy", ">=1.25.2"),
    ("openpyxl", ">=3.1.0"),
)


# PEP 440, Appendix B.
_PEP440_VERSION = re.compile(
    r"""
    v?
    (?:(?P<epoch>[0-9]+)!)?
    (?P<release>[0-9]+(?:\.[0-9]+)*)
    (?P<pre>[-_\.]?(?:a|b|c|rc|alpha|beta|pre|preview)[-_\.]?[0-9]*)?
    (?P<post>(?:-[0-9]+)|(?:[-_\.]?(?:post|rev|r)[-_\.]?[0-9]*))?
    (?P<dev>[-_\.]?dev[-_\.]?[0-9]*)?
    (?:\+[a-z0-9]+(?:[-_\.][a-z0-9]+)*)?
    """,
    re.VERBOSE | re.IGNORECASE,
)


def _version_meets_minimum(installed: str, minimum: str) -> bool:
    match = _PEP440_VERSION.fullmatch(installed.strip())
    if match is None:
        return False
    key = (int(match["epoch"] or 0), *(int(p) for p in match["release"].split(".")))
    floor = (0, *(int(p) for p in minimum.removeprefix(">=").strip().split(".")))
    width = max(len(key), len(floor))
    key, floor = key + (0,) * (width - len(key)), floor + (0,) * (width - len(floor))
    if key != floor:
        return key > floor
    # At the minimum's release, a pre-release or a bare dev release sorts below it.
    return match["pre"] is None and (match["dev"] is None or match["post"] is not None)


def run_doctor() -> dict:
    import importlib.metadata

    checks = []

    py_ok = sys.version_info >= (3, 11)
    checks.append(
        {
            "name": "python_version",
            "passed": py_ok,
            "detail": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "required": ">=3.11",
        }
    )

    for dep, required in _MIN_DEPENDENCIES:
        try:
            version = importlib.metadata.version(dep)
            checks.append(
                {
                    "name": f"dependency_{dep}",
                    "passed": _version_meets_minimum(version, required),
                    "detail": version,
                    "required": required,
                }
            )
        except importlib.metadata.PackageNotFoundError:
            checks.append(
                {
                    "name": f"dependency_{dep}",
                    "passed": False,
                    "detail": "not installed",
                    "required": required,
                }
            )

    all_passed = all(c["passed"] for c in checks)
    return {"ok": all_passed, "checks": checks}


CLI_EPILOG = """\b
Exit codes:
  0  Success, whatever the result: a failed SRM or A/A check and any
     risk_flags still exit 0, so read the JSON.
  1  Invalid data, settings (such as --alpha 2) or --state file, or an
     output that cannot be written. Also a failed 'doctor --strict' check.
  2  Invalid invocation: an option or value the parser rejects, a missing
     input path, no method for 'analyze', flags that conflict or do not
     apply, or --columns that do not fit the file.

'abwise schema analyze-output' describes every output field and risk flag.
"""


@click.group(epilog=CLI_EPILOG)
@click.version_option(package_name="abwise", prog_name="abwise")
def cli() -> None:
    """The A/B testing maths toolkit for agents: analysis, power, sample size and data-quality checks.

    Sequential (mSPRT), group-sequential, fixed-horizon and Bayesian methods, with JSON in and
    JSON out.
    """


cli.add_command(duration)
cli.add_command(power)


def _stripped_label(value: str | None, flag: str) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        raise click.ClickException(f"{flag} must be a non-empty string.")
    return stripped


@cli.command(cls=SectionedCommand, epilog=ANALYZE_EPILOG)
@click.argument(
    "input_arg",
    metavar="[INPUT]",
    required=False,
    type=click.Path(exists=True, dir_okay=False, allow_dash=True),
)
@_option(
    IO,
    "--input",
    "input_opt",
    required=False,
    default=None,
    type=click.Path(exists=True, dir_okay=False, allow_dash=True),
    help="Input .json/.csv/.xlsx/.xlsm file, or '-' for stdin (alias for INPUT).",
)
@_option(
    IO,
    "--input-format",
    type=click.Choice(["json", "csv"]),
    default=None,
    help="Input format for stdin (auto-detected if omitted) or to override file extension.",
)
@_option(
    IO,
    "--sheet",
    required=False,
    default=None,
    help="Excel sheet name for .xlsx/.xlsm input; required when more than one sheet has data.",
)
@_option(
    IO,
    "--columns",
    "columns",
    default=None,
    help=(
        "Map CSV/XLSX headers as role=header,... (e.g. 'variant=arm,outcome=revenue'). For an "
        "aggregated table whose traffic split changed between strata, such as ramp phases, map "
        "expected_share= to each arm's planned share in that stratum, adding up to 1 or 100."
    ),
)
@_option(
    IO,
    "--control",
    metavar="NAME",
    default=None,
    help=(
        "Name of the control arm, when the input has no is_control. "
        "[default: the arm named 'control', else the first, which --recommend does not act on]"
    ),
)
@_option(
    IO,
    "--metrics",
    "metrics_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help=(
        "JSON file with 'guardrails' and 'secondary_metrics' lists, for row-level CSV/XLSX input "
        "with --columns. Entries take the fields of the JSON input (see 'abwise schema "
        "analyze-input'), with \"column\": HEADER in place of 'variants', or 'numerator_column' "
        "and 'denominator_column' for a ratio. Blank cells are skipped per metric; CUPED, "
        "winsorization and strata apply to the primary metric only. The same lists work in "
        "[tool.abwise]; a list in FILE replaces the one there."
    ),
)
@_option(
    IO,
    "--experiment-name",
    required=False,
    default=None,
    help="Experiment name override (JSON, CSV/XLSX, or stdin).",
)
@_option(
    IO,
    "--look-id",
    type=str,
    default=None,
    help=(
        "Caller-supplied look label (e.g. 'day-2'); flags 'fixed_horizon_peeking' with "
        "--method fixed unless --planned-n-total is set."
    ),
)
@_option(
    METHOD,
    "--method",
    type=click.Choice(["bayesian", "sequential", "fixed", "group-sequential"]),
    default=None,
    help=(
        "Statistical method; required unless the input JSON or [tool.abwise] sets "
        "'method' ('group-sequential' needs --state)."
    ),
)
@_option(
    METHOD,
    "--primary-metric",
    type=click.Choice(["conversion_rate", "arpu", "ratio", "quantile"]),
    default=None,
    help=(
        "Primary metric ('quantile': row-level, --quantile, --method fixed). "
        "[default: inferred from the input: arpu for revenue columns or non-0/1 row-level "
        "outcomes, ratio for ratio columns, otherwise conversion_rate]"
    ),
)
@_option(
    METHOD,
    "--primary-direction",
    type=click.Choice(["increase", "decrease"]),
    default=None,
    help=(
        "Which way the primary metric improves: 'decrease' for churn, refunds or delivery time. "
        "Never guessed from the metric. "
        "[default: increase]"
    ),
)
@_option(
    METHOD,
    "--quantile",
    type=float,
    default=None,
    help="Quantile in (0, 1) for --primary-metric quantile (e.g. 0.95 for p95).",
)
@_option(
    METHOD,
    "--planned-n-total",
    type=click.IntRange(min=2),
    default=None,
    help=(
        "Fixed and bayesian only: planned total visitors across arms (n_total from 'abwise "
        "duration'). Below it, --recommend keeps collecting; more than 10% past it is flagged."
    ),
)
@_option(
    METHOD,
    "--validate-only",
    "validate_only",
    is_flag=True,
    help=(
        "Run input validation and data-quality checks only (no inference; does not write --state). "
        "For a raw export with dates or several rows per unit, run 'abwise inspect' first."
    ),
)
@_option(
    METHOD,
    "--aa",
    "aa",
    is_flag=True,
    help="Run A/A pre-period checks (SRM, balance, null preservation; disables --recommend).",
)
@_option(
    METHOD,
    "--aa-resamples",
    "aa_resamples",
    type=int,
    default=None,
    help="Random reassignments (100 to 10,000) for row-level --aa calibration (uses --random-seed).",
)
@_option(
    ROBUST,
    "--winsorize",
    type=float,
    default=None,
    help="Upper quantile cap in (0.5, 1.0) for row-level ARPU only (e.g. 0.99).",
)
@_option(
    ROBUST,
    "--winsorize-covariates",
    "winsorize_covariates",
    is_flag=True,
    default=None,
    help="Also cap each non-binary CUPED covariate at the --winsorize quantile.",
)
@_option(
    ROBUST,
    "--bootstrap-samples",
    type=int,
    default=None,
    help=(
        "Optional percentile bootstrap resample count (>= 100) for row-level ARPU CI cross-check."
    ),
)
@_option(
    VR,
    "--covariate-column",
    type=str,
    default=None,
    help=(
        "CUPED covariate name(s) or 1-based index(es), comma-separated "
        "(row-level conversion_rate/arpu CSV/XLSX)."
    ),
)
@_option(
    VR,
    "--cuped-folds",
    type=int,
    default=None,
    help="Cross-fitting folds (>= 2) for row-level CUPED (requires --covariate-column).",
)
@_option(
    VR,
    "--cuped-missing",
    type=click.Choice(["error", "indicator"]),
    default=None,
    help="Blank covariates: 'error' or 'indicator' (0-fill + flag). [default: error]",
)
@_option(
    RECS,
    "--recommend/--no-recommend",
    "recommend",
    default=None,
    help="Enable or disable ship/wait/rollback recommendations. [default: off]",
)
@_option(
    RECS,
    "--prob-threshold",
    type=float,
    default=None,
    help="Bayesian prob-to-win threshold (implies --recommend). [default: 0.95]",
)
@_option(
    RECS,
    "--max-expected-loss",
    type=float,
    default=None,
    help=(
        "Bayesian expected-loss limit, in metric units "
        "(implies --recommend; not with --max-relative-expected-loss). "
        "Default: 0.001 for conversion_rate; arpu/ratio default to "
        "--max-relative-expected-loss 0.01."
    ),
)
@_option(
    RECS,
    "--max-relative-expected-loss",
    type=float,
    default=None,
    help=(
        "Bayesian expected-loss limit as fraction of |control|, e.g. 0.01 "
        "(implies --recommend; not with --max-expected-loss). "
        "Default: 0.01 for arpu and ratio."
    ),
)
@_option(
    RECS,
    "--rope",
    type=str,
    default=None,
    help=(
        "Region of Practical Equivalence (ROPE) on absolute lift, in metric units: 'HALF' for "
        "[-HALF, HALF] (e.g. '0.005') or 'LOW,HIGH' (e.g. '--rope=-0.005,0.005'). Reports "
        "rope_status per comparison; with --recommend a ship also needs the lift to clear HIGH "
        "(LOW with --primary-direction decrease, where LOW must be below 0)."
    ),
)
@_option(
    RECS,
    "--relative-rope",
    type=str,
    default=None,
    help=(
        "ROPE on relative lift, as a fraction of the control (e.g. '0.02' for +/-2%, or "
        "'--relative-rope=-0.01,0.02'); the minimum meaningful lift is HIGH (LOW with "
        "--primary-direction decrease). Not with --rope."
    ),
)
@_option(
    METHOD,
    "--alpha",
    type=float,
    default=None,
    help="Significance level; Bayesian credible intervals are 1 - alpha. [default: 0.05]",
)
@_option(
    FIXED_SEQ,
    "--correction",
    type=click.Choice(["none", "bonferroni", "holm", "bh", "ebh"]),
    default=None,
    help=(
        "Multiplicity correction ('ebh' sequential only; Bayesian accepts 'none' only). "
        "[default: bonferroni]"
    ),
)
@_option(
    FIXED_SEQ,
    "--non-inferiority-margin",
    type=float,
    default=None,
    help=(
        "Fixed and sequential: relative non-inferiority margin, a fraction of the control (e.g. 0.02 "
        "for 2%). A treatment passes when its relative interval's lower bound is above "
        "-MARGIN, or its upper bound below MARGIN with --primary-direction decrease (one-sided at "
        "alpha_per_comparison / 2). Not with holm, bh, ebh, strata or a ROPE."
    ),
)
@_option(
    SEQ,
    "--sequential-tau",
    type=float,
    default=None,
    help="mSPRT mixing scale (sequential only; default: 10% of mean arm rate/ARPU).",
)
@_option(
    SEQ,
    "--state",
    "state_path",
    default=None,
    type=click.Path(dir_okay=False, allow_dash=False),
    help=(
        "Look-history JSON for sequential, group-sequential, or explicit bayesian runs. "
        "See docs/methods.md."
    ),
)
@_option(
    SEQ,
    "--stopped-arm",
    "stopped_arms",
    multiple=True,
    metavar="NAME",
    help=(
        "Treatment switched off mid-test (repeatable; sequential or group-sequential with "
        "--state). Leave its row out: --state keeps its last look, and the others are tested on "
        "in a family of the original size."
    ),
)
@_option(
    GROUP_SEQ,
    "--max-n-total",
    "max_n_total",
    type=click.IntRange(min=2),
    default=None,
    help=(
        "Planned total visitors across arms (n_total from 'abwise duration --method "
        "group-sequential'); required at look 1, then saved in --state."
    ),
)
@_option(
    GROUP_SEQ,
    "--planned-split",
    default=None,
    metavar="NAME=WEIGHT,...",
    help=(
        "Traffic split --max-n-total was planned at, e.g. 'control=0.5,treatment=0.5'; pass it at "
        "look 1 of a test whose split will change, then it is saved in --state. [default: the "
        "first look's split]"
    ),
)
@_option(
    GROUP_SEQ,
    "--spending",
    type=click.Choice(["obrien-fleming", "pocock"]),
    default=None,
    help="Alpha-spending function, fixed at look 1. [default: obrien-fleming]",
)
@_option(
    SEQ,
    "--force",
    "force",
    is_flag=True,
    help=(
        "Record a look --state rejects (any sequential mismatch, or a Bayesian visitor "
        "decrease), flagged 'state_mismatch'. Requires --state."
    ),
)
@_option(
    BAYES,
    "--samples",
    type=int,
    default=None,
    help="Bayesian posterior draws (>= 1000). [default: 50000]",
)
@_option(
    BAYES,
    "--random-seed",
    type=int,
    default=None,
    help=(
        "Random seed override for Bayesian sampling, ARPU bootstrap, or cross-fitted CUPED. "
        "[default: 7]"
    ),
)
@_option(
    BAYES,
    "--prior-beta",
    type=str,
    default=None,
    help="Bayesian conversion_rate Beta prior as 'ALPHA,BETA' (not with --prior-nig). [default: 1,1]",
)
@_option(
    BAYES,
    "--prior-nig",
    type=str,
    default=None,
    help="Bayesian ARPU/CUPED NIG prior as 'MU0,KAPPA0,ALPHA0,BETA0' (not with --prior-beta).",
)
@_option(
    METHOD,
    "--expected-split",
    type=str,
    default=None,
    help=(
        "Expected SRM traffic weights. Prefer names for uneven splits: 'control=0.9,v1=0.1'. "
        "Positional '0.9,0.1' is read in this order: row-level CSV/XLSX, control first, then "
        "treatments by first appearance; JSON, the 'variants' order; aggregated CSV/XLSX, row "
        "order. [default: equal]"
    ),
)
@_option(
    METHOD,
    "--stratum-column",
    type=str,
    default=None,
    help="Subgroup column name or 1-based index for stratified CSV/XLSX analysis.",
)
@_option(
    IO,
    "--no-config",
    "no_config",
    is_flag=True,
    help="Ignore [tool.abwise] defaults in ./pyproject.toml.",
)
@_option(
    IO,
    "--output",
    "output_path",
    required=False,
    type=click.Path(allow_dash=True),
    help="Path to output JSON. If omitted or '-', writes to stdout.",
)
@_option(
    IO,
    "--report",
    "report_path",
    required=False,
    type=click.Path(allow_dash=True),
    help="Markdown report path, or '-' for stdout (requires --output FILE for the JSON).",
)
@_option(IO, "--text", is_flag=True, help="Print the Markdown report to stdout instead of JSON.")
def analyze(
    input_arg: str | None,
    input_opt: str | None,
    input_format: str | None,
    sheet: str | None,
    columns: str | None,
    control: str | None,
    metrics_path: str | None,
    experiment_name: str | None,
    look_id: str | None,
    method: str | None,
    primary_metric: str | None,
    primary_direction: str | None,
    quantile: float | None,
    validate_only: bool,
    aa: bool,
    aa_resamples: int | None,
    winsorize: float | None,
    winsorize_covariates: bool | None,
    bootstrap_samples: int | None,
    covariate_column: str | None,
    cuped_folds: int | None,
    cuped_missing: str | None,
    recommend: bool | None,
    prob_threshold: float | None,
    max_expected_loss: float | None,
    max_relative_expected_loss: float | None,
    alpha: float | None,
    correction: str | None,
    non_inferiority_margin: float | None,
    planned_n_total: int | None,
    sequential_tau: float | None,
    state_path: str | None,
    stopped_arms: tuple[str, ...],
    max_n_total: int | None,
    planned_split: str | None,
    spending: str | None,
    force: bool,
    samples: int | None,
    random_seed: int | None,
    prior_beta: str | None,
    prior_nig: str | None,
    rope: str | None,
    relative_rope: str | None,
    expected_split: str | None,
    stratum_column: str | None,
    no_config: bool,
    output_path: str | None,
    report_path: str | None,
    text: bool,
) -> None:
    """Analyze JSON, CSV, XLSX, or stdin experiment input."""
    from .connectors import UsageOptionError
    from .engine import analyze as run_analysis
    from .engine import parse_payload

    experiment_name = _stripped_label(experiment_name, "--experiment-name")
    look_id = _stripped_label(look_id, "--look-id")
    control = _stripped_label(control, "--control")

    if validate_only and aa:
        raise click.UsageError("--validate-only cannot be combined with --aa.")
    if validate_only and report_path is not None:
        raise click.UsageError("--validate-only cannot be combined with --report.")
    if validate_only:
        wants_recommendation = [
            flag
            for flag, given in (
                ("--recommend", recommend is True),
                ("--prob-threshold", prob_threshold is not None),
                ("--max-expected-loss", max_expected_loss is not None),
                ("--max-relative-expected-loss", max_relative_expected_loss is not None),
            )
            if given
        ]
        if wants_recommendation:
            raise click.UsageError(
                f"--validate-only cannot be combined with {', '.join(wants_recommendation)}: "
                "it runs no inference, so it makes no recommendation."
            )
    if aa:
        if method == "group-sequential":
            _reject_aa_under_group_sequential(f"--method {method}")
        aa_conflicts: list[str] = []
        if state_path is not None:
            aa_conflicts.append("--state")
        if force:
            aa_conflicts.append("--force")
        if recommend is not None:
            aa_conflicts.append("--recommend" if recommend else "--no-recommend")
        if prob_threshold is not None:
            aa_conflicts.append("--prob-threshold")
        if max_expected_loss is not None:
            aa_conflicts.append("--max-expected-loss")
        if max_relative_expected_loss is not None:
            aa_conflicts.append("--max-relative-expected-loss")
        if aa_conflicts:
            raise click.UsageError(f"--aa cannot be combined with {', '.join(aa_conflicts)}.")
    if aa_resamples is not None:
        if not aa:
            raise click.UsageError("--aa-resamples requires --aa.")
        if not 100 <= aa_resamples <= 10_000:
            raise click.ClickException("--aa-resamples must be an integer from 100 to 10,000.")
        for flag, value in (
            ("--bootstrap-samples", bootstrap_samples),
            ("--stratum-column", stratum_column),
        ):
            if value is not None:
                raise click.UsageError(f"--aa-resamples cannot be combined with {flag}.")

    if stratum_column is not None:
        strat_conflicts: list[str] = []
        if state_path is not None:
            strat_conflicts.append("--state")
        if covariate_column is not None:
            strat_conflicts.append("--covariate-column")
        if cuped_folds is not None:
            strat_conflicts.append("--cuped-folds")
        if winsorize is not None:
            strat_conflicts.append("--winsorize")
        if bootstrap_samples is not None:
            strat_conflicts.append("--bootstrap-samples")
        if strat_conflicts:
            raise click.UsageError(
                f"--stratum-column cannot be combined with {', '.join(strat_conflicts)}."
            )

    _reject_text_conflicts(text, output_path, report_path, validate_only)
    _reject_report_on_json_stdout(output_path, report_path)
    if state_path == "-":
        raise click.UsageError(
            "--state needs a file path: abwise reads the look history from it and saves the "
            "new look back, so '-' (stdin/stdout) cannot hold it."
        )
    if stopped_arms and state_path is None:
        raise click.UsageError(
            "--stopped-arm needs --state PATH, the file that holds the arm's last look."
        )
    if force and state_path is None:
        raise click.UsageError("--force overrides --state checks, so it requires --state PATH.")
    input_path = _require_input(input_arg, input_opt, "cat data.csv | abwise analyze -")
    _reject_path_clashes(
        [
            ("INPUT", input_path),
            ("--metrics", metrics_path),
            ("--state", state_path),
            ("--output", output_path),
            ("--report", report_path),
        ],
        reads_config=not no_config,
    )
    _validate_sheet_option(input_path, input_format, sheet)

    if winsorize is not None and (not math.isfinite(winsorize) or not (0.5 < winsorize < 1.0)):
        raise click.ClickException(
            "--winsorize must be a finite quantile strictly between 0.5 and 1.0 (e.g. 0.99)."
        )
    if quantile is not None and (not math.isfinite(quantile) or not (0.0 < quantile < 1.0)):
        raise click.ClickException("--quantile must be strictly between 0 and 1 (e.g. 0.95).")
    if bootstrap_samples is not None and bootstrap_samples < 100:
        raise click.ClickException("--bootstrap-samples must be an integer >= 100.")
    if cuped_folds is not None and cuped_folds < 2:
        raise click.ClickException("--cuped-folds must be an integer >= 2.")

    if max_expected_loss is not None and max_relative_expected_loss is not None:
        raise click.UsageError(
            "Specify either --max-expected-loss or --max-relative-expected-loss, not both."
        )
    if prior_beta is not None and prior_nig is not None:
        raise click.UsageError("Specify either --prior-beta or --prior-nig, not both.")

    parsed_priors = None
    if prior_beta is not None:
        try:
            parsed_priors = _parse_prior_beta_option(prior_beta)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
    elif prior_nig is not None:
        try:
            parsed_priors = _parse_prior_nig_option(prior_nig)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc

    if rope is not None and relative_rope is not None:
        raise click.UsageError("Specify either --rope or --relative-rope, not both.")
    parsed_rope: list[float] | None = None
    if rope is not None:
        try:
            parsed_rope = _parse_rope_option(rope)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
    parsed_relative_rope: list[float] | None = None
    if relative_rope is not None:
        try:
            parsed_relative_rope = _parse_rope_option(relative_rope, flag="--relative-rope")
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc

    decision_policy = None
    if (
        recommend is not None
        or prob_threshold is not None
        or max_expected_loss is not None
        or max_relative_expected_loss is not None
    ):
        decision_policy = {
            "enabled": True if recommend is None else recommend,
            "bayes_prob_beats_control": prob_threshold,
            "max_expected_loss": max_expected_loss,
            "max_relative_expected_loss": max_relative_expected_loss,
        }

    parsed_expected_split = None
    if expected_split is not None:
        try:
            parsed_expected_split = _parse_expected_split_option(expected_split)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
    parsed_planned_split = None
    if planned_split is not None:
        try:
            parsed_planned_split = _parse_planned_split_option(planned_split)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc

    defaults = {
        "experiment_name": experiment_name,
        "look_id": look_id,
        "method": method,
        "primary_metric": primary_metric,
        "primary_direction": primary_direction,
        "quantile": quantile,
        "winsorize": winsorize,
        "winsorize_covariates": winsorize_covariates or None,
        "bootstrap_samples": bootstrap_samples,
        "covariate_column": covariate_column,
        "cuped_folds": cuped_folds,
        "cuped_missing": cuped_missing,
        "stratum_column": stratum_column,
        "columns": columns,
        "decision_policy": decision_policy,
        "alpha": alpha,
        "correction": correction,
        "sequential_tau": sequential_tau,
        "samples": samples,
        "random_seed": random_seed,
        "priors": parsed_priors,
        "rope": parsed_rope,
        "relative_rope": parsed_relative_rope,
        "non_inferiority_margin": non_inferiority_margin,
        "planned_n_total": planned_n_total,
        "stopped_arms": list(stopped_arms) or None,
        "expected_split": parsed_expected_split,
        **(load_metrics_file(metrics_path) if metrics_path is not None else {}),
    }

    config_payload, config_source = _load_project_config(use_config=not no_config)
    effective_bootstrap_samples = (
        bootstrap_samples
        if bootstrap_samples is not None
        else config_payload.get("bootstrap_samples")
    )
    effective_cuped_folds = (
        cuped_folds if cuped_folds is not None else config_payload.get("cuped_folds")
    )

    def check_method_flags(
        effective_method: str, method_source: str, strata_source: str | None
    ) -> None:
        _validate_analyze_method_flags(
            effective_method=effective_method,
            method_source=method_source,
            aa=aa,
            sequential_tau=sequential_tau,
            prob_threshold=prob_threshold,
            max_expected_loss=max_expected_loss,
            max_relative_expected_loss=max_relative_expected_loss,
            samples=samples,
            random_seed=random_seed,
            bootstrap_samples=effective_bootstrap_samples,
            cuped_folds=effective_cuped_folds,
            correction=correction,
            state_path=state_path,
            prior_beta=prior_beta,
            prior_nig=prior_nig,
            aa_resamples=aa_resamples,
            max_n_total=max_n_total,
            planned_split=planned_split,
            spending=spending,
            validate_only=validate_only,
            force=force,
            recommend=recommend,
            rope=rope,
            relative_rope=relative_rope,
            non_inferiority_margin=non_inferiority_margin,
            planned_n_total=planned_n_total,
            primary_metric=primary_metric,
            primary_direction=primary_direction,
            strata_source=strata_source,
        )

    stratum_flag = _cli_stratum_flag(stratum_column, columns)
    if method is not None:
        check_method_flags(method, f"--method {method}", stratum_flag)
        if non_inferiority_margin is not None:
            from .parsing import non_inferiority_conflict

            conflict = non_inferiority_conflict(
                method=method,
                correction=correction or "bonferroni",
                strata=stratum_flag,
                rope=rope is not None or relative_rope is not None,
                cli=True,
            )
            if conflict is not None:
                raise click.UsageError(conflict)
    blame = functools.partial(
        config_error_message, config=config_payload, flags=defaults, config_source=config_source
    )
    if aa_resamples is not None and config_payload.get("bootstrap_samples") is not None:
        raise click.UsageError(
            "--aa-resamples cannot be combined with bootstrap_samples in [tool.abwise] in "
            f"{config_source}: remove it there or pass --no-config."
        )

    state_errors: list[ValueError] = []

    @functools.cache
    def load_history(effective_method: str) -> LookHistory:
        assert state_path is not None
        if state_errors:
            raise state_errors[0]
        target = os.path.realpath(state_path) if os.path.islink(state_path) else state_path
        folder = os.path.dirname(target) or "."
        if not os.path.isdir(folder):
            raise ValueError(
                f"Could not use state file {state_path}: directory {folder} does not exist."
            )
        if effective_method == "group-sequential":
            from .group_sequential import GroupSequentialHistory

            return GroupSequentialHistory.open(
                state_path,
                max_n_total=max_n_total,
                spending=spending,
                planned_split=parsed_planned_split,
            )
        if effective_method == "bayesian":
            from .bayesian_looks import BayesianLookHistory

            return BayesianLookHistory.load(state_path)
        return LookHistory.load(state_path)

    def winsorize_cap(effective_method: str, quantile: float) -> tuple[float | None, int | None]:
        if state_path is None or effective_method not in ("sequential", "group-sequential"):
            return None, None
        try:
            return load_history(effective_method).winsorize_cap(quantile)
        except ValueError as exc:
            state_errors.append(exc)
            return None, None

    try:
        input_payload, table_source = _load_analysis_payload(
            input_path=input_path,
            input_format=input_format,
            sheet=sheet,
            defaults=defaults,
            config_payload=config_payload,
            config_source=config_source,
            control=control,
            winsorize_cap=winsorize_cap,
            metrics_path=metrics_path,
        )
    except UsageOptionError as exc:
        raise click.UsageError(blame(str(exc)) or str(exc)) from exc
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        source = "stdin" if input_path == "-" else input_path
        raise click.ClickException(
            blame(str(exc)) or f"Could not read {source}: {_read_reason(exc)}"
        ) from exc
    except MemoryError as exc:
        raise click.ClickException(_OUT_OF_MEMORY) from exc

    unmapped_columns: list[str] | None = None
    unmapped_column_count: int | None = None
    if table_source is not None:
        from .table import Table

        table = table_source[0]
        assert isinstance(table, Table)
        unmapped_columns = list(table.unread[:MAX_UNMAPPED_COLUMNS])
        unmapped_column_count = len(table.unread)

    if aa_resamples is not None and table_source is None:
        raise click.UsageError(
            "--aa-resamples needs row-level CSV, XLSX, or stdin input, not JSON."
        )
    if state_path is not None and input_payload.get("strata"):
        raise click.UsageError("Stratified analysis cannot be combined with --state.")

    effective_method = str(input_payload["method"])
    if method is not None:
        method_source = f"--method {method}"
    elif config_payload.get("method") == effective_method:
        method_source = f'method = "{effective_method}" in [tool.abwise]'
    else:
        source = "stdin" if input_path == "-" else input_path
        method_source = f'"method": "{effective_method}" in the input {source}'
    strata_source: str | None = None
    invocation_strata: str | None = None
    if not input_payload.get("strata"):
        pass
    elif stratum_flag is not None:
        strata_source = invocation_strata = stratum_flag
    elif table_source is None:
        strata_source = invocation_strata = "JSON 'strata'"
    else:
        strata_source = "strata from [tool.abwise]"
    check_method_flags(effective_method, method_source, invocation_strata)
    config_quantile = config_payload.get("quantile")
    quantile_from_config = (
        quantile is None
        and config_quantile is not None
        and input_payload.get("quantile") == config_quantile
    )
    if (quantile is not None or quantile_from_config) and input_payload.get(
        "primary_metric"
    ) != "quantile":
        conflict = (
            "--quantile only applies with --primary-metric quantile, not primary metric "
            f"{input_payload.get('primary_metric') or 'conversion_rate'}."
        )
        raise click.UsageError(blame(conflict, merged_input=input_payload) or conflict)
    if primary_metric == "quantile" and input_payload.get("quantile") is None:
        raise click.UsageError(
            "--primary-metric quantile needs --quantile, the level in (0, 1) (0.95 for a p95, "
            "0.5 for the median)."
        )
    direction = input_payload.get("primary_direction")
    if input_payload.get("primary_metric") == "quantile":
        cli_q_flags = [
            flag
            for flag, active in (
                ("--non-inferiority-margin", non_inferiority_margin is not None),
                ("--rope", rope is not None),
                ("--relative-rope", relative_rope is not None),
                ("--recommend", recommend is True),
            )
            if active
        ]
        if cli_q_flags:
            raise click.UsageError(_quantile_decision_error(cli_q_flags, direction))
        for key in ("non_inferiority_margin", "rope", "relative_rope"):
            if (
                key in config_payload
                and defaults.get(key) is None
                and input_payload.get(key) == config_payload[key]
            ):
                raise click.UsageError(
                    f"{_quantile_decision_error([key], direction)} "
                    f"This {key} is set in [tool.abwise] in {config_source}: "
                    "remove it there or pass --no-config."
                )
        config_policy = config_payload.get("decision_policy")
        merged_policy = input_payload.get("decision_policy")
        if (
            recommend is None
            and isinstance(config_policy, dict)
            and config_policy.get("enabled", True) is True
            and isinstance(merged_policy, dict)
            and merged_policy.get("enabled", True) is True
        ):
            raise click.UsageError(
                f"{_quantile_decision_error(['decision_policy.enabled'], direction)} "
                f"This decision_policy.enabled is set in [tool.abwise] in {config_source}: "
                "remove it there, pass --no-recommend, or pass --no-config."
            )
    for flag, bounds in (("--rope", parsed_rope), ("--relative-rope", parsed_relative_rope)):
        if bounds is None:
            continue
        from .parsing import rope_bounds_error

        problem = rope_bounds_error(*bounds, name=flag, lower_is_better=direction == "decrease")
        if problem is not None:
            raise click.ClickException(problem)
    if input_payload.get("stopped_arms"):
        from .parsing import stopped_arms_conflict

        conflict = stopped_arms_conflict(
            method=effective_method,
            correction=str(input_payload.get("correction") or "bonferroni"),
            cli=bool(stopped_arms),
        )
        if conflict is not None:
            raise click.UsageError(blame(conflict, merged_input=input_payload) or conflict)
    if input_payload.get("non_inferiority_margin") is not None:
        from .parsing import non_inferiority_conflict

        conflict = non_inferiority_conflict(
            method=effective_method,
            correction=str(input_payload.get("correction") or "bonferroni"),
            strata=strata_source,
            rope=input_payload.get("rope") is not None
            or input_payload.get("relative_rope") is not None,
            cli=non_inferiority_margin is not None,
        )
        if conflict is not None:
            raise click.UsageError(blame(conflict, merged_input=input_payload) or conflict)

    try:
        if aa_resamples is not None:
            from .aa_resampling import split_resample_seed

            input_payload, aa_seed = split_resample_seed(
                input_payload, config_payload.get("random_seed")
            )
        inp = parse_payload(input_payload)
        if validate_only:
            from .engine import validate_analysis_input, validate_input

            validate_input(inp)
            history = None
            if state_path is not None:
                from .engine import effective_correction

                history = load_history(effective_method)
                history.check(inp, correction=effective_correction(inp), force=force)
            validation = validate_analysis_input(inp, history=history)
            validation["config_source"] = config_source
            validation["run_at"] = _utc_now_iso()
            validation["unmapped_columns"] = unmapped_columns
            validation["unmapped_column_count"] = unmapped_column_count
            _write_text(output_path or "-", json.dumps(validation, indent=2) + "\n")
            return
        looks_before_cap = None
        if state_path is None:
            result = run_analysis(inp, aa_mode=aa)
            history = state_json = None
            if aa_resamples is not None:
                from .aa_resampling import attach_aa_resampling

                assert table_source is not None
                rows, build = table_source
                attach_aa_resampling(
                    result,
                    inp,
                    rows,
                    lambda table, seed: run_analysis(
                        parse_payload(
                            split_resample_seed(
                                {**build(table, tail_diagnostics=False), "random_seed": seed}
                            )[0]
                        ),
                        aa_mode=True,
                    ),
                    resamples=aa_resamples,
                    seed=aa_seed,
                )
        else:
            from .engine import effective_correction, validate_input

            history = load_history(effective_method)
            validate_input(inp)
            history.check(inp, correction=effective_correction(inp), force=force)
            result = run_analysis(inp, history=history)
            looks_before_cap = history.looks_before_cap()
            if history.replayed:
                history = state_json = None
            else:
                state_json = history.record(inp, result, correction=effective_correction(inp))
        result.analysis_settings.config_source = config_source
        result.analysis_settings.run_at = _utc_now_iso()
        result.unmapped_columns = unmapped_columns
        result.unmapped_column_count = unmapped_column_count
        _emit_analysis(
            result,
            output_path,
            report_path,
            history,
            state_json,
            text=text,
            looks_before_cap=looks_before_cap,
        )
    except UsageOptionError as exc:
        raise click.UsageError(blame(str(exc), merged_input=input_payload) or str(exc)) from exc
    except ValueError as exc:
        advise = not getattr(exc, "names_its_own_fix", False)
        blamed = blame(str(exc), merged_input=input_payload, advise=advise)
        raise click.ClickException(blamed or str(exc)) from exc
    except MemoryError as exc:
        raise click.ClickException(_OUT_OF_MEMORY) from exc


@cli.command()
@click.option("--strict", is_flag=True, help="Exit non-zero if any check fails.")
@click.option("--text", is_flag=True, help="Print human-readable text instead of JSON.")
def doctor(strict: bool, text: bool) -> None:
    """Check the environment and dependencies (JSON by default)."""
    result = run_doctor()
    if text:
        status = "OK" if result["ok"] else "FAIL"
        _write_stdout(f"Doctor status: {status}")
        for check in result["checks"]:
            icon = "PASS" if check["passed"] else "FAIL"
            _write_stdout(
                f"- {icon} {check['name']}: {check['detail']} (required {check['required']})"
            )
    else:
        from . import __version__

        versions = {"schema_version": SCHEMA_VERSION, "abwise_version": __version__}
        _write_stdout(json.dumps({**versions, **result}, indent=2))
    if strict and not result["ok"]:
        raise SystemExit(1)


SRM_EPILOG = """\b
Examples:
  abwise srm --visitors 50000,48500
  abwise srm --visitors 90400,9600 --expected-split 90,10
  abwise srm --visitors control=50000,treatment=48500
  echo '{"visitors": [50000, 48500]}' | abwise srm -
"""


_SRM_OUT_OF_MEMORY = "Ran out of memory. Pass fewer visitor counts or a smaller --input file."


@cli.command(epilog=SRM_EPILOG)
@click.argument(
    "input_arg",
    metavar="[INPUT]",
    required=False,
    type=click.Path(exists=True, dir_okay=False, allow_dash=True),
)
@click.option(
    "--visitors",
    type=str,
    default=None,
    help=(
        "Visitors per arm, as comma-separated counts in assignment order (e.g. '50000,48500') "
        "or name=count pairs (e.g. 'control=50000,treatment=48500')."
    ),
)
@click.option(
    "--expected-split",
    type=str,
    default=None,
    help=(
        "Expected traffic split weights, parsed like 'analyze --expected-split' (e.g. '90,10' "
        "or 'control=0.9,treatment=0.1'). [default: equal split]"
    ),
)
@click.option(
    "--input",
    "input_opt",
    type=click.Path(exists=True, dir_okay=False, allow_dash=True),
    default=None,
    help="JSON file or '-' for stdin with 'visitors' and optional 'expected_split' fields "
    "(alias for INPUT).",
)
@click.option(
    "--output",
    "output_path",
    type=click.Path(allow_dash=True),
    default=None,
    help="Path to output JSON. If omitted or '-', writes to stdout.",
)
def srm(
    input_arg: str | None,
    visitors: str | None,
    expected_split: str | None,
    input_opt: str | None,
    output_path: str | None,
) -> None:
    """Check visitor counts for a sample ratio mismatch (SRM).

    This is the same SRM check that analyze runs.
    """
    from . import __version__
    from .connectors import build_srm_request_from_dict, parse_visitor_counts
    from .engine import evaluate_srm

    input_path = _resolve_input(input_arg, input_opt)
    if (visitors is None) == (input_path is None):
        raise click.UsageError("Give exactly one of --visitors or INPUT (or --input).")
    _reject_path_clashes([("INPUT", input_path), ("--output", output_path)], reads_config=False)
    try:
        split = _parse_expected_split_option(expected_split) if expected_split is not None else None
        if visitors is not None:
            counts = parse_visitor_counts(visitors)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    if input_path is not None:
        try:
            request = build_srm_request_from_dict(load_srm_json(input_path))
        except (OSError, ValueError) as exc:
            source = "stdin" if input_path == "-" else input_path
            raise click.ClickException(f"Could not read {source}: {_read_reason(exc)}") from exc
        except MemoryError as exc:
            raise click.ClickException(_SRM_OUT_OF_MEMORY) from exc
        counts = request["visitors"]
        if split is None:
            split = request["expected_split"]

    try:
        if isinstance(split, dict) and isinstance(counts, list):
            raise ValueError(
                "A name=weight expected split needs named visitor counts (name=count)."
            )
        named = counts.items() if isinstance(counts, dict) else enumerate(counts, 1)
        arms = [VariantInput(name=str(name), visitors=n) for name, n in named]
        result = evaluate_srm(arms, expected_split=split)
        if isinstance(counts, list):
            result.variants = None
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    except MemoryError as exc:
        raise click.ClickException(_SRM_OUT_OF_MEMORY) from exc
    versions = {"schema_version": SCHEMA_VERSION, "abwise_version": __version__}
    rendered = json.dumps({**versions, **asdict(result)}, indent=2)
    _write_text(output_path or "-", rendered + "\n")


INSPECT_EPILOG = """\b
Examples:
  abwise inspect rows.csv
  abwise inspect events.csv --columns unit=user_id,variant=arm,exposed_at=first_seen,event_at=order_ts,outcome=revenue,stratum=platform
  abwise inspect export.xlsx --sheet Rows --output checks.json
  cat rows.csv | abwise inspect -
"""


@cli.command("inspect", epilog=INSPECT_EPILOG)
@click.argument(
    "input_arg",
    metavar="[INPUT]",
    required=False,
    type=click.Path(exists=True, dir_okay=False, allow_dash=True),
)
@click.option(
    "--input",
    "input_opt",
    default=None,
    type=click.Path(exists=True, dir_okay=False, allow_dash=True),
    help="CSV/XLSX file, or '-' for CSV on stdin (alias for INPUT).",
)
@click.option(
    "--columns",
    default=None,
    help=(
        "Map headers to roles as role=header,... unit: the randomized unit's id. variant: the arm. "
        "exposed_at: when the unit was first exposed. event_at: when the row's event happened. "
        "outcome: the metric's value. stratum: a segment such as platform. Dates are 2026-03-01, a "
        "timestamp that starts with one, or a day number. A check whose role is not mapped is "
        "not_checked. [default: headers with a well-known name, listed under 'columns']"
    ),
)
@click.option(
    "--sheet", default=None, help="Excel sheet name; required when more than one sheet has data."
)
@click.option(
    "--output",
    "output_path",
    type=click.Path(allow_dash=True),
    default=None,
    help="Path to output JSON. If omitted or '-', writes to stdout.",
)
def inspect_command(
    input_arg: str | None,
    input_opt: str | None,
    columns: str | None,
    sheet: str | None,
    output_path: str | None,
) -> None:
    """Check a raw export for data problems before any analysis.

    Reads one row per unit, per unit and day, or per event, and needs no method. Each check is
    pass, warn, fail or not_checked, with evidence and a fix. The exit code is 0 whatever they
    find. 'abwise schema inspect-output' describes them.
    """
    from .connectors import (
        looks_aggregated,
        parse_column_mapping,
        read_csv_text,
        read_table,
        suggested_export_columns,
    )
    from .inspection import ROLES, inspect_export
    from .table import Table, UsageOptionError

    input_path = _require_input(input_arg, input_opt, "cat rows.csv | abwise inspect -")
    _reject_path_clashes([("INPUT", input_path), ("--output", output_path)], reads_config=False)
    _validate_sheet_option(input_path, None, sheet)
    try:
        roles = None if columns is None else parse_column_mapping(columns, valid_roles=tuple(ROLES))
        rows = read_csv_text(_read_stdin()) if input_path == "-" else read_table(input_path, sheet)
        if roles is None:
            headers = [h.strip() for h in rows.columns] if isinstance(rows, Table) else []
            if looks_aggregated(headers):
                raise ValueError(
                    "the headers name totals per arm, not rows per unit or event. Run abwise "
                    "analyze on totals, or map a row-level file with --columns."
                )
            roles = suggested_export_columns(headers)
            if headers and not roles:
                raise UsageOptionError(
                    "No header was recognised. Map them with --columns role=header,... Roles: "
                    f"{', '.join(ROLES)}. Headers: {', '.join(headers)}."
                )
        result = inspect_export(rows, roles)
    except UsageOptionError as exc:
        raise click.UsageError(str(exc)) from exc
    except (OSError, ValueError) as exc:
        source = "stdin" if input_path == "-" else input_path
        raise click.ClickException(f"Could not inspect {source}: {exc}") from exc
    except MemoryError as exc:
        raise click.ClickException(
            "Ran out of memory. Pass a file with fewer rows, such as a sample of units."
        ) from exc
    _write_text(output_path or "-", json.dumps(result, indent=2, allow_nan=False) + "\n")


DID_EPILOG = """\b
Examples:
  abwise did examples/geo_panel.csv --columns unit=region,period=week,outcome=sales,treated=live
  abwise did panel.xlsx --sheet Panel --output result.json
  abwise did panel.csv --validate-only
  abwise did rollout.csv --comparison-group not-yet-treated
  abwise did panel.csv --output did.json --report did.md
  abwise did panel.csv --text
  cat panel.csv | abwise did -
"""


@cli.command(epilog=DID_EPILOG)
@click.argument(
    "input_arg",
    metavar="[INPUT]",
    required=False,
    type=click.Path(exists=True, dir_okay=False, allow_dash=True),
)
@click.option(
    "--input",
    "input_opt",
    default=None,
    type=click.Path(exists=True, dir_okay=False, allow_dash=True),
    help="Panel CSV/XLSX file, or '-' for CSV on stdin (alias for INPUT).",
)
@click.option(
    "--columns",
    type=str,
    default=None,
    help=(
        "Map headers to the roles unit, period, outcome and treated, as role=header,... "
        "[default: columns with those names]"
    ),
)
@click.option(
    "--sheet", default=None, help="Excel sheet name; required when more than one sheet has data."
)
@click.option("--alpha", type=float, default=0.05, show_default=True, help="Significance level.")
@click.option(
    "--comparison-group",
    type=click.Choice(["never-treated", "not-yet-treated"]),
    default=None,
    help=(
        "Staggered rollouts only, and required for them: the units each launch cohort is assumed "
        "to have moved in parallel with. 'never-treated' uses units that never launch. "
        "'not-yet-treated' uses those plus units that launch later, until they do. Both assume "
        "that no unit reacts before its own launch."
    ),
)
@click.option(
    "--validate-only",
    is_flag=True,
    help="Check the panel and run pre-flight diagnostics without estimating the effect.",
)
@click.option(
    "--output",
    "output_path",
    type=click.Path(allow_dash=True),
    default=None,
    help="Path to output JSON. If omitted or '-', writes to stdout.",
)
@click.option(
    "--report",
    "report_path",
    type=click.Path(allow_dash=True),
    default=None,
    help=(
        "Optional path to output Markdown report, or '-' for stdout "
        "(requires --output FILE for the JSON)."
    ),
)
@click.option("--text", is_flag=True, help="Print the Markdown report to stdout instead of JSON.")
def did(
    input_arg: str | None,
    input_opt: str | None,
    columns: str | None,
    sheet: str | None,
    alpha: float,
    comparison_group: str | None,
    validate_only: bool,
    output_path: str | None,
    report_path: str | None,
    text: bool,
) -> None:
    """Difference-in-differences for geo and switchback panels.

    The input has one row per unit and period. The p-value and interval hold for one
    analysis at an end date fixed before launch: treat interim runs as descriptive.
    """
    _default_to_one_blas_thread()
    from .connectors import ColumnMapping, parse_column_mapping, read_csv_text, read_table
    from .did import (
        PANEL_ROLES,
        analyze_panel,
        build_panel,
        explain_missing_headers,
        validate_panel,
    )
    from .reporting import render_did_report
    from .table import HeadersNotFound, UsageOptionError

    if validate_only and report_path is not None:
        raise click.UsageError("--validate-only cannot be combined with --report.")
    _reject_text_conflicts(text, output_path, report_path, validate_only)
    _reject_report_on_json_stdout(output_path, report_path)
    input_path = _require_input(input_arg, input_opt, "cat panel.csv | abwise did -")
    _reject_path_clashes(
        [("INPUT", input_path), ("--output", output_path), ("--report", report_path)],
        reads_config=False,
    )
    _validate_sheet_option(input_path, None, sheet)
    if not 0.0 < alpha < 1.0:
        raise click.ClickException(f"--alpha must be between 0 and 1, got {alpha}.")
    try:
        given = {} if columns is None else parse_column_mapping(columns, valid_roles=PANEL_ROLES)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    headers = {role: given.get(role, role) for role in PANEL_ROLES}
    if len(set(headers.values())) != len(headers):
        raise click.UsageError("--columns maps two roles to the same header.")
    mapping = ColumnMapping(roles=headers, shape="panel", primary_metric=None)

    try:
        if input_path == "-":
            rows = read_csv_text(_read_stdin(), mapping)
        else:
            rows = read_table(input_path, sheet, mapping)
        run = validate_panel if validate_only else analyze_panel
        result = run(build_panel(rows, headers), alpha=alpha, comparison_group=comparison_group)
    except HeadersNotFound as exc:
        raise click.UsageError(explain_missing_headers(exc, list(given))) from exc
    except UsageOptionError as exc:
        raise click.UsageError(str(exc)) from exc
    except (OSError, ValueError) as exc:
        source = "stdin" if input_path == "-" else input_path
        raise click.ClickException(f"Could not analyse {source}: {exc}") from exc
    except MemoryError as exc:
        raise click.ClickException(
            "Ran out of memory. Pass a panel with fewer units or periods."
        ) from exc
    if text:
        writes = [("-", render_did_report(result))]
    else:
        writes = [(output_path or "-", json.dumps(result, indent=2, allow_nan=False) + "\n")]
    if report_path:
        writes.append((report_path, render_did_report(result)))
    _write_outputs(writes)


EXAMPLE_INPUT_EPILOG = """\b
Examples:
  abwise example-input | abwise analyze -
  abwise example-input duration | abwise duration -
  abwise example-input srm | abwise srm -
  abwise example-input did | abwise did -
"""


@cli.command("example-input", epilog=EXAMPLE_INPUT_EPILOG)
@click.argument(
    "target", required=False, default="analyze", type=click.Choice(list(EXAMPLE_INPUTS))
)
def example_input(target: str) -> None:
    """Print a starter input for TARGET, ready to pipe into it.

    TARGET defaults to analyze. JSON for analyze, duration and srm, and a CSV panel for did.
    """
    _write_stdout(EXAMPLE_INPUTS[target])


SCHEMA_EPILOG = (
    "\b\nExamples:\n"
    + "".join(f"  abwise schema {name}\n" for name in SCHEMA_NAMES)
    + "  abwise schema --all\n"
    + "  abwise schema analyze-input --output analyze-input.schema.json\n"
)


@cli.command(epilog=SCHEMA_EPILOG)
@click.argument("target", required=False, type=click.Choice(list(SCHEMA_NAMES)))
@click.option(
    "--all",
    "show_all",
    is_flag=True,
    help="Emit all input and output JSON Schemas in a single object.",
)
@click.option(
    "--output",
    "output_path",
    required=False,
    type=click.Path(allow_dash=True),
    help="Path to write JSON Schema output. If omitted or '-', writes to stdout.",
)
def schema(target: str | None, show_all: bool, output_path: str | None) -> None:
    """Print JSON Schema (Draft 2020-12) for inputs and outputs."""
    if show_all and target is not None:
        raise click.UsageError("Specify either a schema target or --all, not both.")
    if not show_all and target is None:
        names = ", ".join(SCHEMA_NAMES)
        raise click.UsageError(f"Specify a schema target ({names}) or pass --all.")

    payload = get_all_schemas() if show_all else get_schema(target or "")
    rendered = json.dumps(payload, indent=2)
    if output_path:
        _write_text(output_path, rendered + "\n")
    else:
        _write_stdout(rendered)


if __name__ == "__main__":
    cli()

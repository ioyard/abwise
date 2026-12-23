"""Look-by-look state for sequential (mSPRT) analyses: ``abwise analyze --state PATH``.

The mSPRT's always-valid guarantee assumes every look re-analyzes the *cumulative* data of one
experiment with one fixed test. A state file makes that checkable between runs: the first look
records the experiment's configuration, and every look is appended to its history. A later look
that drops data (a count goes down) or changes the test (tau, alpha, correction, metric, the
variant set) is rejected unless forced, and a forced look is recorded with what it broke.

The history also carries each treatment's running maximum e-value, ``max_{s <= t} E_s``, over
the looks not recorded with ``--force``. By
Ville's inequality the mSPRT crosses ``1/alpha`` at *any* look with probability at most
``alpha`` under the null, so a rejection may stand from the look it first happened: for the
corrections that keep that guarantee across looks (``none``, ``bonferroni``, ``holm``) the
verdict is decided on the running maximum (see docs/methods.md).

Each look records its ``input_hash``, so a retried look is recognised: a run that repeats the last
look replays it without recording it again (see ``LookHistory._rewind_if_replay``).

The module is light (standard library only) so ``abwise schema`` can import it.
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from .jsonio import loads_json

if TYPE_CHECKING:
    from .models import AnalysisInput, AnalysisResult, ComparisonResult, GuardrailInput

STATE_SCHEMA_VERSION = "1"

PRIMARY_DIRECTION = "primary_direction"
# A file written before the direction was recorded (issue #618) read a higher metric as better.
UNRECORDED_DIRECTION = "increase"
# The treatments switched off mid-test, each with the last look that has it (issue #627). Absent
# until one is, so other files stay as earlier releases wrote them.
STOPPED_ARMS = "stopped_arms"

# Corrections whose error guarantee covers rejections accumulated across looks, so a crossed
# threshold may stay crossed. bh and ebh control the FDR of one look's rejections only, unless
# there is one treatment: they then reject exactly when bonferroni does (see stopping_rule).
STICKY_CORRECTIONS = frozenset({"none", "bonferroni", "holm"})

INTERVALS_DO_NOT_OVERLAP = "the looks' intervals do not overlap"

# Per-arm totals recorded in each look's ``arms`` snapshot, by metric.
COUNT_FIELDS: dict[str, tuple[str, ...]] = {
    "conversion_rate": ("visitors", "conversions"),
    "arpu": ("visitors", "revenue_sum"),
    "ratio": ("visitors", "numerator_sum", "denominator_sum"),
}

# Per-arm counts that may never go down between looks, by metric. Signed or restatable sums
# (revenue_sum, numerator_sum, denominator_sum) are still recorded in ``arms``, but can
# legitimately decrease when refunds or negative observations arrive (issue #542).
MONOTONE_COUNT_FIELDS: dict[str, tuple[str, ...]] = {
    "conversion_rate": ("visitors", "conversions"),
    "arpu": ("visitors",),
    "ratio": ("visitors",),
}

_CONFIG_FIELDS = (
    "experiment_name",
    "primary_metric",
    "alpha",
    "correction",
    "control_variant",
    "cuped",
)
_REQUIRED = (
    "state_schema_version",
    *_CONFIG_FIELDS,
    "treatments",
    "sequential_tau",
    "sequential_tau_explicit",
    "created_at",
    "looks",
)
_OPTIONAL = (
    "cuped_settings",
    "winsorization",
    "non_inferiority_margin",
    PRIMARY_DIRECTION,
    STOPPED_ARMS,
)
_CUPED_SETTINGS_FIELDS = ("covariates", "n_covariates", "folds", "seed")
_WINSORIZATION_FIELDS = ("quantile", "covariates")
# Absent in files written before the cap was recorded (issue #501); null until a look sets it.
_WINSORIZATION_CAP_FIELDS = ("cap", "cap_look")
_LOOK_FIELDS = (
    "look_number",
    "timestamp",
    "forced",
    "mismatches",
    "arms",
    "comparisons",
    "recommendation_action",
)
# Absent in looks written before each was recorded.
_LOOK_OPTIONAL = (
    "srm_passed",
    "srm_p_value",
    "srm_since_stop_p_value",
    "look_id",
    "input_hash",
    "abwise_version",
)
_INPUT_HASH = re.compile(r"sha256:[0-9a-f]{64}")
# Only a sequential state file tracks statistical guardrails (issue #484); absent in files
# written before.
_GUARDRAILS = "guardrails"

_ARM_FIELDS = {"visitors", "conversions", "revenue_sum", "numerator_sum", "denominator_sum"}
_COUNT_ARM_FIELDS = {"visitors", "conversions"}  # whole numbers of units
_CORRECTIONS = ("none", "bonferroni", "holm", "bh", "ebh")  # stats.CORRECTIONS, kept light
_COMPARISON_NUMBERS = {
    "e_value",
    "running_max_e_value",
    "absolute_lift",
    "sequential_tau",
}
_COMPARISON_INTERVAL = {"ci_low", "ci_high", "running_ci_low", "running_ci_high"}  # or null
# p_value and significant are both null for an ARPU arm with fewer than 2 visitors (#243).
_COMPARISON_FIELDS = {*_COMPARISON_NUMBERS, *_COMPARISON_INTERVAL, "p_value", "significant"}
# Numbers or null; absent in looks written before they were recorded (issue #494).
_RELATIVE_INTERVAL = {"relative_ci_low", "relative_ci_high"}

# What defines a statistical guardrail's test: a look that changes any of these, or adds or
# drops a guardrail, does not continue the recorded one (issue #484).
_GUARDRAIL_DEFINITION_FIELDS = (
    "metric",
    "direction",
    "max_relative_change",
    "test",
    "explicit_sequential_tau",
)
_GUARDRAIL_TESTS = ("harm", "non_inferiority")  # models.GUARDRAIL_TESTS, kept light
_GUARDRAIL_COMPARISON_FIELDS = {
    "sequential_tau",
    "e_value",
    "absolute_lift",
    "regressed",
    "non_inferior",
    "outcome",
}
_GUARDRAIL_OUTCOMES = ("regressed", "non_inferior", "inconclusive")

# A pinned default tau more than this factor away from the current look's default, either way,
# is flagged stale_sequential_tau.
STALE_TAU_RATIO = 10.0


@contextmanager
def _locked(path: str) -> Iterator[None]:
    """Hold an exclusive advisory lock on ``.<name>.lock`` beside the file ``path`` names.

    A symlinked ``path`` is followed, as the write follows it, so every route to one state file
    takes the same lock. The lock file stays: deleting it would let a run waiting on the old
    file race a new one. A lock file that cannot be opened (another user's, say) means no lock,
    and the unchanged check alone guards the write. A read-only directory never gets this far:
    the write cannot stage its temporary file there.
    """
    real = os.path.realpath(path)
    lock_path = os.path.join(os.path.dirname(real), f".{os.path.basename(real)[:100]}.lock")
    try:
        fh = open(lock_path, "a+b")  # noqa: SIM115 -- closed below, after the lock is released
    except OSError:
        fh = None
    if fh is None:
        yield
        return
    with fh:
        if sys.platform == "win32":
            import msvcrt

            fh.seek(0)
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            except OSError as exc:  # LK_LOCK gives up after about 10 s of retries
                raise StateError(
                    f"State file {path} is locked by another run; nothing was written. "
                    "Re-run this look."
                ) from exc
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh, fcntl.LOCK_EX)
            yield  # closing the file releases the lock


class StateError(ValueError):
    """A state file that cannot be used, or a look that breaks it (exit code 1)."""


def name_hint(recorded: str) -> str:
    return (
        "CSV and XLSX inputs are named after the file; "
        f"pass --experiment-name {shlex.quote(recorded)}"
    )


class TauPins:
    """Each treatment's mSPRT tau: pinned at earlier looks, and the one this look used.

    A treatment's tau is pinned at its first look, unless that look's default came from data
    with no signal (both means 0, a conversion tau at its floor, or sparse conversions with an
    expected 2x2 cell below 5; see ``engine._default_tau_is_pinnable``) or from a
    ``--winsorize`` cap too low to keep (``RowWinsorization.cap``). That default is
    recomputed at each look until it can be pinned. An explicit ``--sequential-tau`` is always
    pinned, and remembered as explicit.

    A default pinned early can drift far from the default the data gives later, when the rates
    turn out much higher or lower than at the first look. ``stale`` names the treatments whose
    pinned default is more than ``STALE_TAU_RATIO`` times off this look's, either way.
    """

    def __init__(self, pinned: dict[str, float | None], explicit: list[str]) -> None:
        self._pinned = dict(pinned)
        self._explicit = set(explicit)
        self.used: dict[str, float] = {}
        self.pin: dict[str, bool] = {}
        self.explicit_now: dict[str, bool] = {}
        self.defaults: dict[str, float | None] = {}

    def pinned(self, treatment: str) -> float | None:
        return self._pinned.get(treatment)

    def use(
        self, treatment: str, tau: float, *, pin: bool, explicit: bool, default: float | None
    ) -> None:
        """Record the tau this look used for ``treatment``.

        ``pin``: whether it is fixed for later looks. ``explicit``: whether this look passed
        ``--sequential-tau``. ``default``: this look's own default tau, or None when the data is
        too sparse to set one from.
        """
        self.used[treatment] = tau
        self.pin[treatment] = pin
        self.explicit_now[treatment] = explicit
        self.defaults[treatment] = default

    def pinned_explicitly(self, treatment: str) -> bool:
        """Whether the tau pinned after this look was chosen: some look passed it as ``--sequential-tau``.

        A look that passes the pinned value marks it chosen. One that passes a different value
        (only possible with ``--force``) leaves the pin as it was, chosen or not.
        """
        if treatment in self._explicit:
            return True
        pinned = self._pinned.get(treatment)
        passed = self.explicit_now.get(treatment, False)
        return passed and (pinned is None or self.used.get(treatment) == pinned)

    def stale(self) -> list[str]:
        """Treatments whose pinned *default* tau is far from this look's default."""
        out = []
        for treatment in self.used:
            pinned, default = self._pinned.get(treatment), self.defaults.get(treatment)
            if (
                pinned is None
                or default is None
                or default <= 0
                or treatment in self._explicit
                or self.explicit_now[treatment]
            ):
                continue
            if max(pinned / default, default / pinned) > STALE_TAU_RATIO:
                out.append(treatment)
        return out


def treatments_mismatch(recorded: Iterable[str], inp: AnalysisInput) -> str | None:
    """How this look's treatment arms differ from the ``recorded`` ones, or None."""
    before = set(recorded)
    now = {v.name for v in inp.variants if not v.is_control}
    if now == before:
        return None
    return f"treatments: {sorted(before)} in the state file, {sorted(now)} now"


def direction_mismatch(data: dict[str, Any], inp: AnalysisInput) -> str | None:
    """How this look's primary direction differs from the state file's, or None."""
    before = data.get(PRIMARY_DIRECTION, UNRECORDED_DIRECTION)
    if inp.primary_direction == before:
        return None
    return f"{PRIMARY_DIRECTION}: {before!r} in the state file, {inp.primary_direction!r} now"


def direction_problem(data: dict[str, Any]) -> str | None:
    """What is wrong with a state file's primary direction, or None (or absent)."""
    if data.get(PRIMARY_DIRECTION, UNRECORDED_DIRECTION) in ("increase", "decrease"):
        return None
    return f"{PRIMARY_DIRECTION} must be 'increase' or 'decrease'."


class LookHistory:
    """The recorded looks of one sequential experiment, read from (and written to) ``path``.

    Use: ``load`` the file, ``check`` this look against it, pass the history to
    ``engine.analyze`` (which asks for ``sequential_taus``, ``decision_e_values`` and
    ``settings``), then ``record`` the result and write the returned JSON to ``path`` inside
    ``unchanged()``.
    """

    # The file's text as ``load`` read it; None when it did not exist (the first look).
    _read_text: str | None = None
    # Whether this run repeats a recorded look and so must not be recorded, set by ``check``.
    replayed = False

    def __init__(self, path: str, data: dict[str, Any] | None) -> None:
        self.path = path
        self._data = data
        self.mismatches: list[str] = []
        self.forced = False
        self._taus = (
            TauPins({}, [])
            if data is None
            else TauPins(data["sequential_tau"], data["sequential_tau_explicit"])
        )
        # Statistical guardrails (issue #484): their recorded definitions (None at the first
        # look, and in files written before guardrails were tracked), this look's tau pins
        # per guardrail, and this look's verdicts per guardrail and treatment.
        self._guardrails: dict[str, Any] | None = None if data is None else data.get("guardrails")
        self._guardrail_taus: dict[str, TauPins] = {}
        self._guardrail_verdicts: dict[str, dict[str, dict[str, Any]]] = {}

    @classmethod
    def load(cls, path: str) -> LookHistory:
        """Read ``path``; a missing file is an empty history (the first look)."""
        try:
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
        except FileNotFoundError:
            return cls(path, None)
        except (OSError, UnicodeDecodeError) as exc:
            reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else exc
            raise StateError(f"Could not read state file {path}: {reason}") from exc
        try:
            data = loads_json(text)
        except json.JSONDecodeError as exc:
            raise StateError(f"Could not read state file {path}: not valid JSON ({exc}).") from exc
        except ValueError as exc:
            raise StateError(f"Could not read state file {path}: {exc}") from exc
        cls._validate_data(data, path)
        history = cls(path, _with_stripped_names(data))
        history._read_text = text
        return history

    @contextmanager
    def unchanged(self) -> Iterator[None]:
        """Hold the state file's lock while the body writes, once ``path`` is checked unchanged.

        Raises ``StateError`` if ``path`` no longer holds what ``load`` read: another run
        recorded a look in the meantime, and writing this look's state would drop that one. The
        lock makes the check and the write one step, so two runs cannot both pass the check.
        """
        with _locked(self.path):
            self._check_unchanged()
            yield

    def _check_unchanged(self) -> None:
        try:
            with open(self.path, encoding="utf-8") as fh:
                now: str | None = fh.read()
        except FileNotFoundError:
            now = None
        except (OSError, UnicodeDecodeError):
            now = ""  # unreadable now: it changed, since load could read it (or it was missing)
        if now != self._read_text:
            raise StateError(
                f"State file {self.path} changed during this run (another run wrote to it), so "
                "nothing was written. Re-run this look."
            )

    @staticmethod
    def _validate_data(data: Any, path: str) -> None:
        _validate(data, path)

    @property
    def looks(self) -> list[dict[str, Any]]:
        return [] if self._data is None else self._data["looks"]

    @property
    def look_number(self) -> int:
        return len(self.looks) + 1

    @property
    def stopped(self) -> dict[str, int]:
        """Each stopped treatment and the last look that has it, once ``check`` has run."""
        return (self._data or {}).get(STOPPED_ARMS, {})

    def _stop_arms(self, inp: AnalysisInput) -> None:
        """Stop ``inp.stopped_arms`` at their last look; raise for a stop that cannot be.

        ``--force`` gets past none of these: a file cannot hold an arm as stopped and running.
        """
        names = list(dict.fromkeys([*self.stopped, *inp.stopped_arms]))
        if not names:
            return
        if self._data is None:
            raise StateError(
                f"Cannot stop {_quoted(names)}: {self.path} has no earlier look to stop it at. "
                "Leave an arm you do not want to test out of the first look."
            )
        if self._data["control_variant"] in names:
            raise StateError(
                f"Cannot stop {self._data['control_variant']!r}: it is the control, which every "
                "treatment is compared with. End the test instead."
            )
        unknown = [name for name in names if name not in self._data["treatments"]]
        if unknown:
            raise StateError(
                f"Cannot stop {_quoted(unknown)}: the treatments in {self.path} are "
                f"{_quoted(self._data['treatments'])}."
            )
        if len(names) == len(self._data["treatments"]):
            raise StateError(
                f"Stopping every treatment leaves nothing to test: the verdicts are in {self.path}."
            )
        last = {
            name: max(k["look_number"] for k in self.looks if name in k["comparisons"])
            for name in names
        }
        back = [v.name for v in inp.variants if v.name in names]
        if back:
            self._reject_stale(inp, self._count_mismatches(inp, self.looks[-1:]))
            raise StateError(
                f"This look has data for {_quoted(back)}, stopped after look "
                f"{', '.join(str(last[name]) for name in back)} of {self.path}. A stopped arm "
                "keeps the result of its last look and cannot come back: leave out its row."
            )
        self._data = {**self._data, STOPPED_ARMS: last}

    def _running_treatments(self) -> list[str]:
        assert self._data is not None
        return [name for name in self._data["treatments"] if name not in self.stopped]

    def visitors_at_last_stop(self) -> dict[str, int] | None:
        """Visitors per arm at the look after which an arm was last stopped; None without one."""
        if not self.stopped:
            return None
        look = self.looks[max(self.stopped.values()) - 1]
        return {arm: counts["visitors"] for arm, counts in look["arms"].items()}

    def stopped_results(self) -> list[dict[str, Any]]:
        """The output's ``stopped_arms``: each stopped arm's comparison as its last look had it."""
        assert self._data is not None
        out = []
        for name, number in self.stopped.items():
            look = self.looks[number - 1]
            control = self._data["control_variant"]
            out.append(
                {
                    "treatment": name,
                    "control": control,
                    "last_look": number,
                    "timestamp": look["timestamp"],
                    "srm_passed": look.get("srm_passed"),
                    "arms": {arm: dict(look["arms"][arm]) for arm in (control, name)},
                    "comparison": dict(look["comparisons"][name]),
                    "guardrails": {
                        guardrail: entry["comparisons"][name]["outcome"]
                        for guardrail, entry in look.get(_GUARDRAILS, {}).items()
                    },
                }
            )
        return out

    @property
    def compromised(self) -> bool:
        """Whether this look or an earlier one was forced past a mismatch."""
        return self.forced or any(look["forced"] for look in self.looks)

    def winsorize_cap(self, quantile: float) -> tuple[float | None, int | None]:
        """The recorded cap that ``--winsorize quantile`` reuses, and the look that set it.

        ``(None, None)``, a cap from this look's own data, when the file holds none for this
        quantile: no look has set one yet (see ``_record_cap``), the file was written before
        caps were recorded, or the look changes ``--winsorize`` (see ``_config_mismatches``).
        """
        settings = (self._data or {}).get("winsorization") or {}
        if settings.get("quantile") != quantile:
            return None, None
        return settings.get("cap"), settings.get("cap_look")

    def _had_another_cap(self, look: dict[str, Any]) -> bool:
        """Whether earlier ``look`` was before the kept cap, and so tested another metric.

        While no cap is kept, every look has its own. False in files that never keep one.
        """
        settings = (self._data or {}).get("winsorization") or {}
        if "cap" not in settings:
            return False
        return look["look_number"] < (settings["cap_look"] or self.look_number)

    def looks_before_cap(self) -> list[int] | None:
        """The earlier looks left out because they came before the kept ``--winsorize`` cap.

        None when the file never leaves a look out for its cap: look 1 set it, or the file was
        written before caps were recorded.
        """
        settings = (self._data or {}).get("winsorization") or {}
        if self._data is not None and ("cap" not in settings or settings["cap_look"] == 1):
            return None
        return [look["look_number"] for look in self.looks if self._had_another_cap(look)]

    def _record_cap(self, data: dict[str, Any], inp: AnalysisInput, result: AnalysisResult) -> None:
        """Keep this look's cap for later looks, in ``data``, if none is kept yet.

        A look whose cap is not fit to keep (``RowWinsorization.cap`` is None) or that was forced
        leaves it to the next. A file from before caps were recorded has no ``cap`` and gets none.
        """
        settings = data.get("winsorization")
        if self.forced or not settings or settings.get("cap", 0) is not None:
            return
        assert inp.winsorization is not None  # else this look is a mismatch, and forced
        if inp.winsorization.cap is None:
            return
        data["winsorization"] = {
            **settings,
            "cap": inp.winsorization.cap,
            "cap_look": self.look_number,
        }
        block = result.analysis_settings.input_interpretation["winsorization"]
        block["cap_look"] = self.look_number

    def _recorded_look(self, inp: AnalysisInput) -> dict[str, Any] | None:
        """The latest recorded look with ``inp``'s ``input_hash``, or None."""
        from .parsing import compute_input_hash

        current = compute_input_hash(inp)
        return next((look for look in self.looks[::-1] if look.get("input_hash") == current), None)

    def _rewind_if_replay(
        self, inp: AnalysisInput, mismatches: Callable[[], list[str]]
    ) -> dict[str, Any] | None:
        """The last recorded look when this run repeats it, else None.

        A repeat has that look's ``input_hash`` and, since the hash leaves out some settings the
        file records (``--winsorize``), the same ``mismatches`` with the looks before it. That
        look is dropped from the history in memory, so analyzing ``inp`` gives its result again;
        the caller must not write the state.
        """
        if self._data is None or self._recorded_look(inp) is not self.looks[-1]:
            return None
        data = self._data
        *older, last = self.looks
        self._data = {**data, "looks": older}
        if mismatches() == last.get("mismatches", []):
            self.replayed = True
            return last
        self._data = data
        return None

    def _reject_stale(self, inp: AnalysisInput, fell: list[str], *, advice: str = "") -> None:
        """Raise ``StateError`` when ``inp`` is an older look and counts ``fell`` since the last."""
        look = self._recorded_look(inp) if fell else None
        if look is None:
            return
        label = f" (look_id {look['look_id']!r})" if look.get("look_id") else ""
        listed = "\n".join(f"  - {item}" for item in fell)
        raise StateError(
            f"This input is identical to look {look['look_number']}{label} in {self.path}, but "
            f"counts were higher at the last look (look {self.looks[-1]['look_number']}):\n"
            f"{listed}\n"
            f"An older file was probably passed: pass the latest cumulative data.{advice}"
        )

    def _changed_arms_advice(self, inp: AnalysisInput) -> str:
        """How to go on when this look's treatments are not the recorded ones, else ""."""
        assert self._data is not None
        running = self._running_treatments()
        if not treatments_mismatch(running, inp):
            return ""
        arms = {v.name for v in inp.variants}
        if self._data["control_variant"] in arms and arms < set(self.looks[0]["arms"]):
            flags = " ".join(
                f"--stopped-arm {shlex.quote(name)}" for name in running if name not in arms
            )
            how = (
                f'pass {flags} to keep testing the others (see "Stopping one arm" in '
                "docs/methods.md)."
                if self._data["correction"] in STICKY_CORRECTIONS
                else 'see "Stopping one arm" in docs/methods.md.'
            )
            return f" If you stopped an arm, {how}"
        return (
            " Keep the recorded arms and their names at every look. To test other arms, start a "
            "new experiment with its own state file."
        )

    def _reject_turned_direction(
        self, inp: AnalysisInput, mismatches: list[str], *, test: str, route: str
    ) -> None:
        """Raise when this look turns the direction round, which ``--force`` cannot record.

        The test itself is two-sided and does not depend on it, but a file holds one direction, so
        every later look would be refused too.
        """
        assert self._data is not None
        if direction_mismatch(self._data, inp) is None:
            return
        listed = "\n".join(f"  - {m}" for m in mismatches)
        before = self._data.get(PRIMARY_DIRECTION, UNRECORDED_DIRECTION)
        raise StateError(
            f"This look does not continue the {test} in {self.path}:\n{listed}\n"
            "A state file keeps the primary direction of its first look, and --force cannot "
            f"change it. To continue this file, use --primary-direction {before}. {route}"
        )

    def check(self, inp: AnalysisInput, *, correction: str, force: bool) -> None:
        """Compare this look with the recorded ones; raise ``StateError`` on a mismatch.

        With ``force`` the mismatches are kept (``mismatches``, ``forced``) instead, to be
        recorded with the look and flagged ``state_mismatch``. A replay of a forced look needs no
        ``force``: its mismatches are already recorded.
        """
        self._stop_arms(inp)
        if self._data is None:
            return

        def find_mismatches() -> list[str]:
            return (
                self._config_mismatches(inp, correction)
                + self._count_mismatches(inp)
                + self._guardrail_mismatches(inp)
            )

        replay = self._rewind_if_replay(inp, find_mismatches)
        if replay is not None:
            self.mismatches, self.forced = list(replay["mismatches"]), replay["forced"]
            return
        mismatches = find_mismatches()
        self._reject_turned_direction(
            inp,
            mismatches,
            test="sequential experiment",
            route=f"If {inp.primary_direction} is right, start a new state file, with this file's "
            "sequential_tau as --sequential-tau.",
        )
        if mismatches and not force:
            listed = "\n".join(f"  - {m}" for m in mismatches)
            only_renamed = all(m.startswith("experiment_name:") for m in mismatches)
            force_advice = self._changed_arms_advice(inp) or (
                ""
                if only_renamed
                else " Pass --force to record the look anyway (flagged state_mismatch)."
            )
            if self._count_mismatches(inp):
                force_advice += (
                    " If bot filtering or deduplication lowered the counts, start a new state file "
                    "instead, with this file's sequential_tau as --sequential-tau."
                )
            fell = self._count_mismatches(inp, self.looks[-1:])
            self._reject_stale(inp, fell, advice=force_advice)
            raise StateError(
                f"This look does not continue the sequential experiment in {self.path} "
                f"(look {self.look_number}):\n{listed}\n"
                "Every look must re-analyze the cumulative data of the same experiment with "
                f"the same settings, or the always-valid error guarantee no longer holds.{force_advice}"
            )
        self.mismatches = mismatches
        self.forced = bool(mismatches)

    def _config_mismatches(self, inp: AnalysisInput, correction: str) -> list[str]:
        assert self._data is not None
        control = next(v.name for v in inp.variants if v.is_control)
        now = {
            "experiment_name": inp.experiment_name,
            "primary_metric": inp.primary_metric,
            "alpha": inp.alpha,
            "correction": correction,
            "control_variant": control,
            "cuped": _uses_cuped(inp),
        }
        out = []
        for field in _CONFIG_FIELDS:
            before = self._data[field]
            if now[field] != before:
                hint = f" ({name_hint(before)})" if field == "experiment_name" else ""
                out.append(f"{field}: {before!r} in the state file, {now[field]!r} now{hint}")
        # Absent in files written without CUPED, or before these settings were recorded.
        before, current = self._data.get("cuped_settings"), _cuped_settings(inp)
        if before is not None and current is not None:
            added = _new_missing_indicators(before, current, inp)
            if _cuped_changed(before, _without_covariates(current, added)):
                out.append(f"cuped_settings: {before!r} in the state file, {current!r} now")
        if "winsorization" in self._data:
            before, current = self._data["winsorization"], _winsorization(inp)
            recorded, now_used = _describe_winsorization(before), _describe_winsorization(current)
            if recorded != now_used:
                out.append(f"winsorization: {recorded} in the state file, {now_used} now")
        turned = direction_mismatch(self._data, inp)
        if turned:
            out.append(turned)
        # Absent in files written before it was recorded: the next look records it.
        if "non_inferiority_margin" in self._data:
            before, current = self._data["non_inferiority_margin"], inp.non_inferiority_margin
            if before != current:
                out.append(
                    f"non_inferiority_margin: {_describe_margin(before)} in the state file, "
                    f"{_describe_margin(current)} now"
                )
        treatments = [v.name for v in inp.variants if not v.is_control]
        changed = treatments_mismatch(self._running_treatments(), inp)
        if changed:
            out.append(changed)
        if inp.sequential_tau is not None:
            for name, pinned in self._data["sequential_tau"].items():
                if name in treatments and pinned is not None and pinned != inp.sequential_tau:
                    out.append(
                        f"sequential_tau: {pinned!r} for {name} at earlier looks, "
                        f"{inp.sequential_tau!r} now"
                    )
        return out

    def _count_mismatches(
        self, inp: AnalysisInput, looks: list[dict[str, Any]] | None = None
    ) -> list[str]:
        """Counts below their maximum over ``looks`` (default: all of them, forced ones included).

        Against the maximum rather than the last look, so a forced look with lower counts
        (one day's export, say) does not lower the bar for the looks after it.
        """
        out = []
        for variant in inp.variants:
            for field in MONOTONE_COUNT_FIELDS.get(inp.primary_metric, ("visitors",)):
                earlier = [
                    look["arms"][variant.name][field]
                    for look in (self.looks if looks is None else looks)
                    if field in look["arms"].get(variant.name, {})
                ]
                old, new = max(earlier, default=None), _count(variant, field)
                if old is not None and new < old:
                    out.append(
                        f"{field} for {variant.name} decreased from {old!r} to {new!r} "
                        "(looks must use cumulative totals, not one period's data)"
                    )
        return out

    def sequential_taus(self) -> TauPins:
        """Each treatment's tau from earlier looks, so a data-dependent default stays fixed.

        The engine records in the returned ``TauPins`` the tau it uses for each treatment.
        """
        return self._taus

    def _guardrail_mismatches(self, inp: AnalysisInput) -> list[str]:
        """Statistical guardrails added, dropped or redefined since the first look, and
        guardrail counts below their maximum over the earlier looks (issue #484).

        Not checked against a file written before guardrails were tracked: its first look
        under this release records them.
        """
        if self._guardrails is None:
            return []
        now = {item.name: guardrail_definition(item) for item in _statistical_guardrails(inp)}
        out = []
        for name in sorted(set(self._guardrails) - set(now)):
            out.append(f"guardrail {name!r}: in the state file, not in this look")
        for name in sorted(set(now) - set(self._guardrails)):
            out.append(
                f"guardrail {name!r}: not in the state file (a guardrail cannot be added mid-test)"
            )
        for name in sorted(set(now) & set(self._guardrails)):
            before = self._guardrails[name]
            for field in _GUARDRAIL_DEFINITION_FIELDS:
                if before[field] != now[name][field]:
                    out.append(
                        f"guardrail {name!r} {field}: {before[field]!r} in the state file, "
                        f"{now[name][field]!r} now"
                    )
        for item in _statistical_guardrails(inp):
            assert item.variants is not None and item.metric is not None
            for variant in item.variants:
                for field in MONOTONE_COUNT_FIELDS.get(item.metric, ("visitors",)):
                    earlier = [
                        look["guardrails"][item.name]["arms"][variant.name][field]
                        for look in self.looks
                        if field
                        in look.get("guardrails", {})
                        .get(item.name, {})
                        .get("arms", {})
                        .get(variant.name, {})
                    ]
                    old, new = max(earlier, default=None), _count(variant, field)
                    if old is not None and new < old:
                        out.append(
                            f"guardrail {item.name!r}: {field} for {variant.name} decreased "
                            f"from {old!r} to {new!r} (looks must use cumulative totals, not "
                            "one period's data)"
                        )
        return out

    def _guardrail_continues(self, item: GuardrailInput) -> bool:
        """Whether ``item`` is the guardrail the state file recorded under its name."""
        recorded = (self._guardrails or {}).get(item.name)
        return recorded is not None and all(
            recorded[field] == value for field, value in guardrail_definition(item).items()
        )

    def guardrail_taus(self, item: GuardrailInput) -> TauPins:
        """The statistical guardrail ``item``'s mSPRT tau per treatment, pinned as the primary
        metric's is (see ``TauPins``); the engine records in it the tau each treatment used.

        A guardrail redefined since the first look (a forced look) starts from no pins.
        """
        pins = self._guardrail_taus.get(item.name)
        if pins is None:
            recorded = (self._guardrails or {}).get(item.name)
            pinned = {}
            if recorded is not None and self._guardrail_continues(item):
                pinned = recorded["sequential_tau"]
            pins = TauPins(pinned, [])
            self._guardrail_taus[item.name] = pins
        return pins

    def decide_guardrail(
        self,
        item: GuardrailInput,
        treatment: str,
        *,
        regressed: bool,
        non_inferior: bool,
        beyond_margin: bool,
    ) -> tuple[int | None, int | None]:
        """The looks a statistical guardrail's regression and non-inferiority stand from.

        ``regressed`` and ``non_inferior`` are this look's own verdicts for ``treatment``, and
        ``beyond_margin`` whether this look's estimate lies beyond the margin in the harm
        direction. Returns ``(regressed_look, non_inferior_look)``, each None when not shown.

        The earlier looks counted are those that ran the same test, as for the primary metric
        (``_counted_looks``): not forced, SRM passed, the same guardrail definition and tau. A
        bound of a confidence sequence crossed at any of them stays crossed (Ville's
        inequality), so a regression shown at one stands at every later look: the guardrail
        errs towards blocking. Non-inferiority shown at one stands too, unless this look's
        estimate is beyond the margin, the primary metric's sign-change rule; a regression
        overrides it.
        """
        pins = self.guardrail_taus(item)
        tau = pins.used.get(treatment)
        counted = (
            [
                (look["look_number"], look["guardrails"][item.name]["comparisons"][treatment])
                for look in self.looks
                if not look["forced"]
                and not _srm_failed(look)
                and treatment
                in look.get("guardrails", {}).get(item.name, {}).get("comparisons", {})
                and look["guardrails"][item.name]["comparisons"][treatment]["sequential_tau"] == tau
            ]
            if self._guardrail_continues(item)
            else []
        )
        regressed_look = next((n for n, r in counted if r["regressed"]), None)
        if regressed_look is None and regressed:
            regressed_look = self.look_number
        non_inferior_look = None
        if regressed_look is None:
            non_inferior_look = self._non_inferior_look(
                [n for n, r in counted if r["non_inferior"]], non_inferior, beyond_margin
            )
        self._guardrail_verdicts.setdefault(item.name, {})[treatment] = {
            "regressed": regressed,
            "non_inferior": non_inferior,
            "regressed_look": regressed_look,
            "non_inferior_look": non_inferior_look,
        }
        return regressed_look, non_inferior_look

    def _non_inferior_look(
        self, shown_at: list[int], shown_now: bool, beyond_margin: bool
    ) -> int | None:
        """The look non-inferiority stands from: the first of the earlier looks ``shown_at``,
        unless this look's estimate is ``beyond_margin``, where only this look counts."""
        if shown_at and not beyond_margin:
            return shown_at[0]
        return self.look_number if shown_now else None

    def decide_non_inferiority(
        self, comparisons: list[ComparisonResult], margin: float, *, lower_is_better: bool = False
    ) -> None:
        """Let the primary metric's non-inferiority stand across looks, as a guardrail's does
        (``decide_guardrail``), over the looks ``_counted_looks`` counts (issue #494).

        A verdict that stands from an earlier look is reported with that look's bound. Once a
        counted look's whole relative interval was beyond the margin, no earlier verdict
        stands and each look is decided on its own bound: unlike a guardrail's regression,
        that loss does not block a later look that shows non-inferiority itself. A look
        forced to another margin continues no earlier verdict.
        """
        continues = self._data is not None and self._data.get("non_inferiority_margin") == margin
        # Times ``sign``, a loss is below 0 and the margin is ``-margin`` in both directions.
        sign, deciding, far = 1.0, "relative_ci_low", "relative_ci_high"
        if lower_is_better:
            sign, deciding, far = -1.0, far, deciding
        for comp in comparisons:
            verdict = comp.non_inferiority
            assert verdict is not None
            counted = self._counted_looks(comp.treatment) if continues else []
            ends = [record.get(far) for _, record in counted]
            if any(end is not None and sign * end < -margin for end in ends):
                counted = []
            bounds = {
                number: record[deciding]
                for number, record in counted
                if record.get(deciding) is not None
            }
            look = self._non_inferior_look(
                [number for number, bound in bounds.items() if sign * bound > -margin],
                verdict.non_inferior is True,
                comp.relative_lift is None or sign * comp.relative_lift < -margin,
            )
            verdict.non_inferior_look = look
            if look in bounds:
                verdict.deciding_bound = bounds[look]
                verdict.non_inferior, verdict.null_reason = True, None

    def _guardrail_settings(self) -> dict[str, dict[str, dict[str, Any]]]:
        out: dict[str, dict[str, dict[str, Any]]] = {}
        for name, verdicts in self._guardrail_verdicts.items():
            pins = self._guardrail_taus[name]
            out[name] = {
                treatment: {
                    "sequential_tau": pins.used[treatment],
                    "sequential_tau_pinned": pins.pin[treatment],
                    "default_sequential_tau": pins.defaults[treatment],
                    "look_outcome": _outcome(v["regressed"], v["non_inferior"]),
                    "outcome": _outcome(
                        v["regressed_look"] is not None, v["non_inferior_look"] is not None
                    ),
                    "regressed_look": v["regressed_look"],
                    "non_inferior_look": v["non_inferior_look"],
                }
                for treatment, v in verdicts.items()
            }
        return out

    def stopping_rule(self, correction: str, treatments: int) -> str:
        """``running_max`` when a threshold crossed at an earlier look may stay crossed.

        Under a sticky correction, and under bh or ebh with one treatment: with ``m = 1`` both
        reject when ``e >= 1/alpha`` (``p <= alpha``), the same test as bonferroni, and their
        FDR is its family-wise error rate.
        """
        sticky = correction in STICKY_CORRECTIONS or treatments == 1
        return "running_max" if sticky else "current_look"

    def _counted_looks(self, treatment: str) -> list[tuple[int, dict[str, Any]]]:
        """``(look_number, record)`` of the earlier looks of ``treatment`` this look builds on.

        Those that ran the same test as this look: not forced (their data broke the test's
        assumptions, so their evidence must not keep a later verdict significant), not failed
        on SRM (broken assignment at an earlier look must not decide a later verdict), and
        with the tau this look uses. Once tau is pinned that is every unforced, SRM-passing
        look; looks from before a default tau could be pinned (see ``TauPins``), or before the
        ``--winsorize`` cap was kept, ran another test and are left out.
        """
        tau = (
            self.looks[self.stopped[treatment] - 1]["comparisons"][treatment]["sequential_tau"]
            if treatment in self.stopped
            else self._taus.used.get(treatment)
        )
        return [
            (look["look_number"], look["comparisons"][treatment])
            for look in self.looks
            if not look["forced"]
            and not _srm_failed(look)
            and not self._had_another_cap(look)
            and treatment in look["comparisons"]
            and look["comparisons"][treatment]["sequential_tau"] == tau
        ]

    def _running_max(self, comp: ComparisonResult) -> tuple[float, int, int]:
        """The running max e-value of ``comp``'s treatment, the look it was reached at, and
        the sign of that look's ``absolute_lift``."""
        best, at = float(comp.e_value or 0.0), self.look_number
        sign = _sign(comp.absolute_lift)
        for number, record in self._counted_looks(comp.treatment):
            if record["e_value"] > best:
                best, at, sign = record["e_value"], number, _sign(record["absolute_lift"])
        return best, at, sign

    def running_max_e_values(self, comparisons: list[ComparisonResult]) -> dict[str, float]:
        """``max_{s <= t} E_s`` per treatment over the counted earlier looks and this one."""
        return {comp.treatment: self._running_max(comp)[0] for comp in comparisons}

    def running_intervals(self, comparisons: list[ComparisonResult]) -> dict[str, dict[str, Any]]:
        """Per treatment, the intersection of the always-valid intervals of the counted looks.

        With tau and alpha fixed, the looks' intervals form one confidence sequence, which
        covers the true difference at every look at once, so its running intersection has
        the same coverage. An unbounded interval adds nothing. ``intersect_intervals`` says
        when the bounds are null.
        """
        return {
            comp.treatment: intersect_intervals(
                [
                    *((r["ci_low"], r["ci_high"]) for _, r in self._counted_looks(comp.treatment)),
                    (comp.ci_low, comp.ci_high),
                ]
            )
            for comp in comparisons
        }

    def decision_e_values(
        self, comparisons: list[ComparisonResult], correction: str
    ) -> dict[str, float] | None:
        """The e-values to decide this look on, or None to decide on this look's own.

        Under a sticky stopping rule, each treatment's running maximum: a threshold crossed at
        an earlier look stays crossed. Not once the estimate has changed sign since the first
        significant look, or since the look the running max came from (which may not have been
        significant: under holm a threshold can fall at a later look when another treatment
        crosses), where this look's e-value is used instead (never less conservative).
        """
        if self.stopping_rule(correction, len(comparisons)) != "running_max":
            return None
        out = {}
        for comp in comparisons:
            best, _, best_sign = self._running_max(comp)
            sign = _sign(comp.absolute_lift)
            direction = self._first_significant_direction(comp.treatment)
            flipped = sign != best_sign or (direction is not None and sign != direction)
            out[comp.treatment] = float(comp.e_value or 0.0) if flipped else best
        return out

    def stopped_e_values(self) -> list[float]:
        """The e-value each stopped arm keeps in the family, by the rule of ``decision_e_values``.

        Holm's threshold for the others depends on it. 0 when no look of the arm counts.
        """
        out = []
        for name in self.stopped:
            records = [record for _, record in self._counted_looks(name)]
            if not records:
                out.append(0.0)
                continue
            best = max(records, key=lambda record: record["e_value"])
            sign = _sign(records[-1]["absolute_lift"])
            direction = self._first_significant_direction(name)
            flipped = sign != _sign(best["absolute_lift"]) or direction not in (None, sign)
            out.append((records[-1] if flipped else best)["e_value"])
        return out

    def _first_significant_direction(self, treatment: str) -> int | None:
        for _, comp in self._counted_looks(treatment):
            if comp["significant"]:
                return _sign(comp["absolute_lift"])
        return None

    def srm_failed_looks(self, *, srm_passed: bool = True) -> list[int]:
        """1-indexed look numbers whose SRM check failed, including this look if it did."""
        failed = [look["look_number"] for look in self.looks if _srm_failed(look)]
        if not srm_passed:
            failed.append(self.look_number)
        return failed

    def settings(
        self,
        comparisons: list[ComparisonResult],
        *,
        correction: str,
        decision_e_values: dict[str, float] | None,
        srm_passed: bool = True,
    ) -> dict[str, Any]:
        """The ``analysis_settings.sequential_state`` object for this look.

        ``decision_e_values`` as ``decision_e_values`` returned it (None: this look's own).
        """
        sequential_taus = self._taus
        decided = decision_e_values or {c.treatment: float(c.e_value or 0.0) for c in comparisons}
        return {
            "look_number": self.look_number,
            "previous_looks": [dict(look) for look in self.looks],
            "stopping_rule": self.stopping_rule(correction, len(comparisons)),
            "sequential_tau": {c.treatment: sequential_taus.used[c.treatment] for c in comparisons},
            "sequential_tau_pinned": {
                c.treatment: sequential_taus.pin[c.treatment] for c in comparisons
            },
            "default_sequential_tau": {
                c.treatment: sequential_taus.defaults[c.treatment] for c in comparisons
            },
            "stale_sequential_tau": sequential_taus.stale(),
            "running_max_e_values": self.running_max_e_values(comparisons),
            "running_max_look_numbers": {c.treatment: self._running_max(c)[1] for c in comparisons},
            "decision_e_values": {c.treatment: decided[c.treatment] for c in comparisons},
            "running_intervals": self.running_intervals(comparisons),
            "srm_failed_looks": self.srm_failed_looks(srm_passed=srm_passed),
            "guardrails": self._guardrail_settings(),
            "forced": self.forced,
            "mismatches": list(self.mismatches),
        }

    def _record_missing_indicators(self, data: dict[str, Any], inp: AnalysisInput) -> None:
        """Record this look's CUPED settings in ``data`` when it added a missing indicator.

        A later look without that indicator is then a mismatch.
        """
        before, settings = data.get("cuped_settings"), _cuped_settings(inp)
        if (
            not self.forced
            and before is not None
            and settings is not None
            and _new_missing_indicators(before, settings, inp)
        ):
            data["cuped_settings"] = settings

    def record(
        self,
        inp: AnalysisInput,
        result: AnalysisResult,
        *,
        correction: str,
        now: datetime | None = None,
    ) -> str:
        """The state file's new content: the history with ``result`` appended as a look."""
        seq = result.analysis_settings.sequential_state
        if seq is None:
            raise ValueError("record() needs a result analyzed with this history.")
        stamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        data: dict[str, Any]
        if self._data is None:
            data = {
                "state_schema_version": STATE_SCHEMA_VERSION,
                "experiment_name": inp.experiment_name,
                "primary_metric": inp.primary_metric,
                PRIMARY_DIRECTION: inp.primary_direction,
                "alpha": inp.alpha,
                "correction": correction,
                "control_variant": result.control_variant,
                "cuped": _uses_cuped(inp),
                "winsorization": _winsorization(inp),
                "treatments": [c.treatment for c in result.comparisons],
                "sequential_tau": {},
                "sequential_tau_explicit": [],
                "created_at": stamp,
                "looks": [],
            }
            settings = _cuped_settings(inp)
            if settings is not None:
                data["cuped_settings"] = settings
        else:
            data = {**self._data, "looks": list(self.looks)}
            self._record_missing_indicators(data, inp)
        # A pinned tau is kept; one still unpinned (null) takes this look's when it is pinnable.
        # A treatment added by a forced look gets its own.
        taus = dict(data["sequential_tau"])
        for name, tau in seq["sequential_tau"].items():
            if taus.get(name) is None:
                taus[name] = tau if seq["sequential_tau_pinned"][name] else None
        data["sequential_tau"] = taus
        data["sequential_tau_explicit"] = sorted(
            name for name in taus if taus[name] is not None and self._taus.pinned_explicitly(name)
        )
        data["guardrails"] = self._recorded_guardrails(data.get("guardrails"), inp)
        data.setdefault("non_inferiority_margin", inp.non_inferiority_margin)
        self._record_cap(data, inp, result)
        fields = COUNT_FIELDS.get(inp.primary_metric, ("visitors",))
        running = seq["running_max_e_values"]
        intervals = seq["running_intervals"]
        data["looks"].append(
            {
                "look_number": self.look_number,
                "timestamp": stamp,
                "forced": self.forced,
                "mismatches": list(self.mismatches),
                **srm_record(result),
                "look_id": result.analysis_settings.look_id,
                "input_hash": result.analysis_settings.input_hash,
                "abwise_version": result.analysis_settings.abwise_version,
                "arms": {v.name: {f: _count(v, f) for f in fields} for v in inp.variants},
                "comparisons": {
                    c.treatment: {
                        "e_value": c.e_value,
                        "running_max_e_value": running[c.treatment],
                        "p_value": c.p_value,
                        "significant": c.significant,
                        "absolute_lift": c.absolute_lift,
                        "sequential_tau": seq["sequential_tau"][c.treatment],
                        "ci_low": c.ci_low,
                        "ci_high": c.ci_high,
                        "running_ci_low": intervals[c.treatment]["ci_low"],
                        "running_ci_high": intervals[c.treatment]["ci_high"],
                        "relative_ci_low": c.relative_ci_low,
                        "relative_ci_high": c.relative_ci_high,
                    }
                    for c in result.comparisons
                },
                "recommendation_action": (
                    result.recommendation.action if result.recommendation is not None else None
                ),
                "guardrails": self._look_guardrails(inp, result),
            }
        )
        # Never write a file the loader (and the schema) would reject at the next look.
        _validate(data, self.path)
        return json.dumps(data, indent=2) + "\n"

    def _recorded_guardrails(
        self, recorded: dict[str, Any] | None, inp: AnalysisInput
    ) -> dict[str, Any]:
        """The state file's guardrail definitions and pinned taus after this look.

        The first look (or the first under this release, for a file written before guardrails
        were tracked) records this look's statistical guardrails. Later looks keep them, as a
        forced look keeps the recorded configuration, and pin a tau still unpinned.
        """
        if recorded is None:
            recorded = {
                item.name: {**guardrail_definition(item), "sequential_tau": {}}
                for item in _statistical_guardrails(inp)
            }
        out = {name: dict(entry) for name, entry in recorded.items()}
        for item in _statistical_guardrails(inp):
            pins = self._guardrail_taus.get(item.name)
            if pins is None or item.name not in out:
                continue
            entry = out[item.name]
            if any(entry[k] != v for k, v in guardrail_definition(item).items()):
                continue
            taus = dict(entry["sequential_tau"])
            for treatment, tau in pins.used.items():
                if taus.get(treatment) is None:
                    taus[treatment] = tau if pins.pin[treatment] else None
            entry["sequential_tau"] = taus
        return out

    def _look_guardrails(self, inp: AnalysisInput, result: AnalysisResult) -> dict[str, Any]:
        """This look's statistical guardrails: cumulative counts per arm, and per treatment
        the tau, e-value and estimate, this look's own verdicts and the decided outcome."""
        decided = {(g.name, g.variant): g for g in result.guardrails if g.mode == "statistical"}
        out: dict[str, Any] = {}
        for item in _statistical_guardrails(inp):
            assert item.variants is not None and item.metric is not None
            verdicts = self._guardrail_verdicts.get(item.name, {})
            fields = COUNT_FIELDS.get(item.metric, ("visitors",))
            comparisons = {}
            for treatment, v in verdicts.items():
                g = decided[(item.name, treatment)]
                assert g.comparison is not None
                comparisons[treatment] = {
                    "sequential_tau": g.comparison.sequential_tau,
                    "e_value": g.comparison.e_value,
                    "absolute_lift": g.comparison.absolute_lift,
                    "regressed": v["regressed"],
                    "non_inferior": v["non_inferior"],
                    "outcome": g.outcome,
                }
            out[item.name] = {
                "arms": {v.name: {f: _count(v, f) for f in fields} for v in item.variants},
                "comparisons": comparisons,
            }
        return out


def intersect_intervals(
    intervals: Iterable[tuple[float | None, float | None]],
) -> dict[str, Any]:
    """One ``running_intervals`` entry: the intersection of the looks' intervals.

    The bounds are null, with a ``null_reason``, when no look has an interval or when the
    intervals do not overlap (the lift changed between looks, or a miss by chance).
    """
    bounded = [(lo, hi) for lo, hi in intervals if lo is not None and hi is not None]
    if not bounded:
        return {"ci_low": None, "ci_high": None, "null_reason": "no look has an interval yet"}
    low, high = max(lo for lo, _ in bounded), min(hi for _, hi in bounded)
    if low > high:
        return {"ci_low": None, "ci_high": None, "null_reason": INTERVALS_DO_NOT_OVERLAP}
    return {"ci_low": low, "ci_high": high, "null_reason": None}


def inconsistent_running_intervals(
    comparisons: list[ComparisonResult], running_intervals: dict[str, dict[str, Any]]
) -> list[str]:
    """The treatments whose running interval is empty or excludes this look's estimate."""
    out = []
    for comp in comparisons:
        entry = running_intervals[comp.treatment]
        low, high = entry["ci_low"], entry["ci_high"]
        if low is None or high is None:
            inconsistent = entry["null_reason"] == INTERVALS_DO_NOT_OVERLAP
        else:
            inconsistent = not low <= comp.absolute_lift <= high
        if inconsistent:
            out.append(comp.treatment)
    return out


def guardrail_definition(item: GuardrailInput) -> dict[str, Any]:
    """What defines a statistical guardrail's test across looks (issue #484)."""
    return {
        "metric": item.metric,
        "direction": item.direction.lower().strip(),
        "max_relative_change": item.max_relative_change,
        "test": item.test or "harm",
        "explicit_sequential_tau": item.sequential_tau,
    }


def srm_record(result: AnalysisResult) -> dict[str, Any]:
    """A recorded look's SRM fields."""
    since = result.srm_since_stop
    return {
        "srm_passed": result.failed_srm is None,
        "srm_p_value": result.srm.p_value,
        **({} if since is None else {"srm_since_stop_p_value": since.p_value}),
    }


def _quoted(names: Iterable[str]) -> str:
    return ", ".join(map(repr, names))


def _statistical_guardrails(inp: AnalysisInput) -> list[GuardrailInput]:
    return [item for item in inp.guardrails if item.variants is not None]


def _outcome(regressed: bool, non_inferior: bool) -> str:
    return "regressed" if regressed else "non_inferior" if non_inferior else "inconclusive"


def _with_stripped_names(data: dict[str, Any]) -> dict[str, Any]:
    """A validated ledger with its variant names read as the parser now reads input names.

    0.8.0 recorded names with their surrounding whitespace; input names are now stripped
    (``table.variant_name``, which would import numpy here). A ledger in which two names would
    merge keeps them as recorded.
    """
    clashed = False

    def keyed(names: dict[str, Any]) -> dict[str, Any]:
        nonlocal clashed
        out = {name.strip(): value for name, value in names.items()}
        clashed = clashed or len(out) != len(names)
        return out

    out = dict(data)
    if "control_variant" in out:
        out["control_variant"] = out["control_variant"].strip()
    if "treatments" in out:
        out["treatments"] = list(keyed(dict.fromkeys(out["treatments"])))
    if "sequential_tau" in out:
        out["sequential_tau"] = keyed(out["sequential_tau"])
        out["sequential_tau_explicit"] = [n.strip() for n in out["sequential_tau_explicit"]]
    out["looks"] = [
        {k: keyed(v) if k in ("arms", "comparisons", "visitors") else v for k, v in look.items()}
        for look in out["looks"]
    ]
    return data if clashed else out


def _count(variant: Any, field: str) -> int | float:
    value = getattr(variant, field)
    if field in ("visitors", "conversions"):
        return int(value)
    return float(value or 0.0)


def _uses_cuped(inp: AnalysisInput) -> bool:
    """Whether the look carries CUPED covariates (``engine._has_cuped``, kept light)."""
    return any(
        v.covariate_sum is not None
        or v.covariate_sum_squares is not None
        or v.outcome_covariate_sum is not None
        or v.covariate_sums is not None
        or v.covariate_gram is not None
        or v.outcome_covariate_sums is not None
        for v in inp.variants
    )


def _cuped_settings(inp: AnalysisInput) -> dict[str, Any] | None:
    """What defines the CUPED adjustment: the covariates and any cross-fitting; None without CUPED."""
    if not _uses_cuped(inp):
        return None
    count = max(len(v.covariate_sums or [None]) for v in inp.variants)
    cross_fit = inp.cross_fit_cuped
    names = inp.covariate_names
    if cross_fit is not None:
        covariates = cross_fit.diagnostics["covariates"]
        names = [c["name"] for c in covariates]
        count = len(covariates)
    elif names is None:
        header = inp.input_interpretation.get("column_roles", {}).get("covariate")
        names = None if header is None else [header]
    return {
        "covariates": None if names is None else list(names),
        "n_covariates": count,
        "folds": None if cross_fit is None else cross_fit.folds,
        "seed": None if cross_fit is None else cross_fit.seed,
    }


def _winsorization(inp: AnalysisInput) -> dict[str, Any] | None:
    applied = inp.winsorization
    if applied is None:
        return None
    return {
        "quantile": applied.quantile,
        "covariates": applied.covariates,
        "cap": None,
        "cap_look": None,
    }


def _describe_winsorization(settings: dict[str, Any] | None) -> str:
    if settings is None:
        return "no --winsorize"
    covariates = " --winsorize-covariates" if settings["covariates"] else ""
    return f"--winsorize {settings['quantile']}{covariates}"


def _describe_margin(margin: float | None) -> str:
    return "no margin" if margin is None else repr(margin)


def _cap_is_valid(cap: Any, look: Any) -> bool:
    if cap is None or look is None:
        return cap is look
    return _is_number(cap) and _is_int(look) and look >= 1


def _winsorization_problem(data: dict[str, Any]) -> str | None:
    settings = data.get("winsorization")
    if settings is None:
        return None
    if (
        not isinstance(settings, dict)
        or set(settings)
        not in (
            set(_WINSORIZATION_FIELDS),
            {*_WINSORIZATION_FIELDS, *_WINSORIZATION_CAP_FIELDS},
        )
        or not _is_number(settings["quantile"])
        or not 0.5 < settings["quantile"] < 1
        or not isinstance(settings["covariates"], bool)
        or not _cap_is_valid(settings.get("cap"), settings.get("cap_look"))
    ):
        return (
            "winsorization must be null or an object with a quantile between 0.5 and 1, "
            "covariates true or false, optionally with a cap and the cap_look that set it (or "
            "both null)."
        )
    looks = data.get("looks")
    if isinstance(looks, list) and (settings.get("cap_look") or 0) > len(looks):
        return f"winsorization.cap_look is {settings['cap_look']}, but it has {len(looks)} look(s)."
    return None


def _cuped_changed(before: dict[str, Any], current: dict[str, Any]) -> bool:
    """Whether two looks' CUPED settings differ; unnamed covariates (JSON input) match any name."""
    unnamed = before["covariates"] is None or current["covariates"] is None
    keys = [k for k in _CUPED_SETTINGS_FIELDS if not (unnamed and k == "covariates")]
    return any(before[k] != current[k] for k in keys)


def _new_missing_indicators(
    before: dict[str, Any], current: dict[str, Any], inp: AnalysisInput
) -> set[str]:
    """The ``--cuped-missing`` indicators this look adds to the covariates the state file lists.

    A covariate gets its ``<column>_missing`` indicator at the first look with a blank in it.
    Earlier looks had none (a blank fails without the option and adds the indicator with
    it), so there the indicator would have been a constant 0, which CUPED gives no weight:
    theta and the adjusted means are the ones the earlier looks would have had with it. Only
    the variance's small-sample factor (N - K) / (N - K - rank) moves, by about 1 / (N - K).
    """
    missing = inp.input_interpretation.get("cuped_missing")
    if missing is None or before["covariates"] is None or current["covariates"] is None:
        return set()
    generated = {c["indicator"] for c in missing["covariates"].values()} - {None}
    return generated - set(before["covariates"])


def _without_covariates(settings: dict[str, Any], names: set[str]) -> dict[str, Any]:
    if not names:
        return settings
    kept = [c for c in settings["covariates"] if c not in names]
    return {**settings, "covariates": kept, "n_covariates": settings["n_covariates"] - len(names)}


def _sign(value: float) -> int:
    return (value > 0) - (value < 0)


def require_ledger(data: Any, path: str) -> None:
    if not isinstance(data, dict):
        raise StateError(
            f"State file {path} is not an abwise state file: it must hold a JSON object."
        )
    if "state_schema_version" not in data:
        raise StateError(
            f"State file {path} is not an abwise state file (no state_schema_version); "
            "delete it to start a new ledger, or pass the right file."
        )


def _validate(data: Any, path: str) -> None:
    """Raise ``StateError`` unless ``data`` has the shape this module reads and echoes."""

    def fail(msg: str) -> StateError:
        return StateError(f"State file {path} is not a usable abwise state file: {msg}")

    require_ledger(data, path)
    version = data.get("state_schema_version")
    if version != STATE_SCHEMA_VERSION:
        raise fail(
            f"unsupported state_schema_version {version!r} (this abwise reads "
            f"{STATE_SCHEMA_VERSION!r})."
        )
    if data.get("method") in ("group-sequential", "bayesian"):
        method = data["method"]
        raise fail(f"it records a {method} test; analyze it with --method {method}.")
    missing = [k for k in _REQUIRED if k not in data]
    if missing:
        raise fail(f"missing field(s) {', '.join(missing)}.")
    extra = sorted(set(data) - {*_REQUIRED, *_OPTIONAL, _GUARDRAILS})
    if extra:
        raise fail(f"unknown field(s) {', '.join(extra)}.")
    for key in ("experiment_name", "control_variant"):
        if not isinstance(data[key], str):
            raise fail(f"{key} must be a string.")
    if not isinstance(data["primary_metric"], str) or data["primary_metric"] not in COUNT_FIELDS:
        raise fail(f"primary_metric must be one of {', '.join(COUNT_FIELDS)}.")
    if data["correction"] not in _CORRECTIONS:
        raise fail(f"correction must be one of {', '.join(_CORRECTIONS)}.")
    if not _is_number(data["alpha"]) or not 0 < data["alpha"] < 1:
        raise fail("alpha must be a number between 0 and 1.")
    if not isinstance(data["cuped"], bool):
        raise fail("cuped must be true or false.")
    settings = data.get("cuped_settings")
    if settings is not None and (
        not isinstance(settings, dict) or set(settings) != set(_CUPED_SETTINGS_FIELDS)
    ):
        raise fail(f"cuped_settings must have exactly {', '.join(_CUPED_SETTINGS_FIELDS)}.")
    winsorization = _winsorization_problem(data)
    if winsorization:
        raise fail(winsorization)
    direction = direction_problem(data)
    if direction:
        raise fail(direction)
    margin = data.get("non_inferiority_margin")
    if margin is not None and not (_is_number(margin) and 0 < margin < 1):
        raise fail("non_inferiority_margin must be null or a number between 0 and 1.")
    if not _is_str_list(data["treatments"]) or not data["treatments"]:
        raise fail("treatments must be a non-empty list of variant names.")
    taus: Any = data["sequential_tau"]
    if not isinstance(taus, dict) or not all(
        t is None or (_is_number(t) and t > 0) for t in taus.values()
    ):
        raise fail(
            "sequential_tau must map treatments to positive numbers (or null while unpinned)."
        )
    explicit: Any = data["sequential_tau_explicit"]
    if not _is_str_list(explicit) or any(taus.get(name) is None for name in explicit):
        raise fail(
            "sequential_tau_explicit must list treatments whose sequential_tau is pinned "
            "(a number)."
        )
    guardrails = _guardrails_problem(data.get("guardrails"))
    if guardrails:
        raise fail(guardrails)
    looks: Any = data["looks"]
    if not isinstance(looks, list) or not looks:
        raise fail("looks must be a non-empty list.")
    for i, look in enumerate(looks):
        problem = _look_problem(look, i + 1)
        if problem:
            raise fail(f"looks[{i}]{problem}")
    stopped = stopped_arms_problem(data)
    if stopped:
        raise fail(stopped)
    # Every treatment has a tau entry (null while unpinned), and no other variant does: the
    # treatments of the first look, plus any a forced look added.
    compared = set(data["treatments"]).union(*(look["comparisons"] for look in looks))
    if set(taus) != compared:
        raise fail(
            f"sequential_tau must have an entry for exactly the treatments compared at any "
            f"look ({', '.join(sorted(compared))}), not {', '.join(sorted(taus)) or 'none'}."
        )
    # A pinned tau came from a look that ran with it, and every unforced look after that one
    # reused it: only a forced look may change tau. Which look pinned it is not recorded, and
    # an earlier look that did not pin may share its value: a default too sparse to pin, or one
    # an explicit --sequential-tau later repeats (#401). So the pin is placed at the latest look
    # that ran with it, and only an unforced look with another tau after that one is wrong.
    for name, pinned in taus.items():
        if pinned is None:
            continue
        ran: list[tuple[int, float, bool]] = [
            (i, look["comparisons"][name]["sequential_tau"], look["forced"])
            for i, look in enumerate(data["looks"])
            if name in look["comparisons"]
        ]
        matching = [i for i, tau, _ in ran if tau == pinned]
        if not matching:
            raise fail(f"sequential_tau {pinned!r} for {name} is not the tau of any look.")
        for i, tau, forced in ran:
            if i > matching[-1] and not forced and tau != pinned:
                raise fail(
                    f"looks[{i}].comparisons.{name}.sequential_tau is {tau!r}, but the look is "
                    f"not forced and {name}'s tau is pinned at {pinned!r}, which "
                    f"looks[{matching[-1]}] last ran with."
                )


def _guardrails_problem(guardrails: Any) -> str | None:
    """What is wrong with the state file's ``guardrails`` definitions, or None (or absent)."""
    if guardrails is None:
        return None
    message = (
        "guardrails must map each statistical guardrail's name to its metric, direction, "
        "max_relative_change, test, explicit_sequential_tau (a positive number or null) and "
        "sequential_tau (treatments to positive numbers, or null while unpinned)."
    )
    if not isinstance(guardrails, dict):
        return message
    for entry in guardrails.values():
        if (
            not isinstance(entry, dict)
            or set(entry) != {*_GUARDRAIL_DEFINITION_FIELDS, "sequential_tau"}
            or not isinstance(entry["metric"], str)
            or entry["direction"] not in ("increase", "decrease")
            or not _is_number(entry["max_relative_change"])
            or entry["test"] not in _GUARDRAIL_TESTS
            or not (
                entry["explicit_sequential_tau"] is None
                or (
                    _is_number(entry["explicit_sequential_tau"])
                    and entry["explicit_sequential_tau"] > 0
                )
            )
            or not isinstance(entry["sequential_tau"], dict)
            or not all(
                t is None or (_is_number(t) and t > 0) for t in entry["sequential_tau"].values()
            )
        ):
            return message
    return None


def _look_guardrails_problem(look: dict[str, Any]) -> str | None:
    """What is wrong with one look's ``guardrails`` record, or None (or absent)."""
    if "guardrails" not in look:
        return None
    message = (
        ".guardrails must map each guardrail to its arms (cumulative counts) and comparisons "
        f"(per treatment: numeric sequential_tau, e_value and absolute_lift, regressed and "
        f"non_inferior true or false, and outcome one of {', '.join(_GUARDRAIL_OUTCOMES)})."
    )
    guardrails = look["guardrails"]
    if not isinstance(guardrails, dict):
        return message
    for entry in guardrails.values():
        if (
            not isinstance(entry, dict)
            or set(entry) != {"arms", "comparisons"}
            or not isinstance(entry["arms"], dict)
            or not all(
                isinstance(counts, dict)
                and "visitors" in counts
                and set(counts) <= _ARM_FIELDS
                and all(
                    _is_int(v) and v >= 0 if k in _COUNT_ARM_FIELDS else _is_number(v)
                    for k, v in counts.items()
                )
                for counts in entry["arms"].values()
            )
            or not isinstance(entry["comparisons"], dict)
            or not all(
                isinstance(comp, dict)
                and set(comp) == _GUARDRAIL_COMPARISON_FIELDS
                and all(_is_number(comp[k]) for k in ("sequential_tau", "e_value", "absolute_lift"))
                and comp["sequential_tau"] >= 0
                and comp["e_value"] >= 0
                and isinstance(comp["regressed"], bool)
                and isinstance(comp["non_inferior"], bool)
                and comp["outcome"] in _GUARDRAIL_OUTCOMES
                for comp in entry["comparisons"].values()
            )
        ):
            return message
    return None


def _srm_failed(look: dict[str, Any]) -> bool:
    """Whether a recorded look failed SRM (older state files without the field did not)."""
    return look.get("srm_passed") is False


def _srm_fields_problem(look: dict[str, Any]) -> str | None:
    if "srm_passed" in look and not isinstance(look["srm_passed"], bool):
        return ".srm_passed must be true or false."
    for field in ("srm_p_value", "srm_since_stop_p_value"):
        if field in look and (not _is_number(look[field]) or not 0 <= look[field] <= 1):
            return f".{field} must be a number in [0, 1]."
    return None


def stopped_arms_problem(data: dict[str, Any]) -> str | None:
    """What is wrong with a state file's ``stopped_arms``, or None (or absent).

    Called once every look is known to be valid.
    """
    if STOPPED_ARMS not in data:
        return None
    stopped: Any = data[STOPPED_ARMS]
    if (
        not isinstance(stopped, dict)
        or not 0 < len(stopped) < len(data["treatments"])
        or not set(stopped) <= set(data["treatments"])
        or not all(
            _is_int(last)
            and last
            == max((k["look_number"] for k in data["looks"] if name in k["comparisons"]), default=0)
            and last < len(data["looks"])
            for name, last in stopped.items()
        )
    ):
        return (
            f"{STOPPED_ARMS} must map some, not all, of the treatments to the last look that has "
            "each, with a later look after it."
        )
    return None


def _identity_problem(look: dict[str, Any]) -> str | None:
    look_id = look.get("look_id")
    if look_id is not None and (not isinstance(look_id, str) or not look_id):
        return ".look_id must be a non-empty string or null."
    if "input_hash" in look and (
        not isinstance(look["input_hash"], str) or not _INPUT_HASH.fullmatch(look["input_hash"])
    ):
        return ".input_hash must be 'sha256:' followed by 64 hex digits."
    if "abwise_version" in look and (
        not isinstance(look["abwise_version"], str) or not look["abwise_version"]
    ):
        return ".abwise_version must be a non-empty string."
    return None


def _look_problem(look: Any, number: int) -> str | None:
    """What is wrong with one recorded look, or None."""
    if not isinstance(look, dict):
        return " must be an object."
    missing = [k for k in _LOOK_FIELDS if k not in look]
    if missing:
        return f" is missing field(s) {', '.join(missing)}."
    extra = sorted(set(look) - {*_LOOK_FIELDS, *_LOOK_OPTIONAL, _GUARDRAILS})
    if extra:
        return f" has unknown field(s) {', '.join(extra)}."
    if not _is_int(look["look_number"]) or look["look_number"] != number:
        return f".look_number must be {number}."
    if not isinstance(look["timestamp"], str):
        return ".timestamp must be a string."
    if not isinstance(look["forced"], bool):
        return ".forced must be true or false."
    if not _is_str_list(look["mismatches"]):
        return ".mismatches must be a list of strings."
    problem = _srm_fields_problem(look) or _identity_problem(look) or _look_guardrails_problem(look)
    if problem:
        return problem
    action = look["recommendation_action"]
    if action is not None and not isinstance(action, str):
        return ".recommendation_action must be a string or null."
    arms: Any = look["arms"]
    if not isinstance(arms, dict):
        return ".arms must be an object."
    for arm, counts in arms.items():
        if (
            not isinstance(counts, dict)
            or "visitors" not in counts
            or not set(counts) <= _ARM_FIELDS
            or not all(
                _is_int(v) and v >= 0 if k in _COUNT_ARM_FIELDS else _is_number(v)
                for k, v in counts.items()
            )
        ):
            return (
                f".arms.{arm} must map visitors (and conversions) to whole numbers >= 0, "
                "and revenue_sum, numerator_sum or denominator_sum to numbers."
            )
    comparisons: Any = look["comparisons"]
    if not isinstance(comparisons, dict):
        return ".comparisons must be an object."
    if not set(comparisons) <= set(arms) or len(comparisons) != len(arms) - 1:
        return ".comparisons must have an entry for every arm in .arms but the control."
    for name, comp in comparisons.items():
        if (
            not isinstance(comp, dict)
            or set(comp) - _RELATIVE_INTERVAL != _COMPARISON_FIELDS
            or not (
                (comp["p_value"] is None and comp["significant"] is None)
                or (
                    _is_number(comp["p_value"])
                    and 0 <= comp["p_value"] <= 1
                    and isinstance(comp["significant"], bool)
                )
            )
            or not all(_is_number(comp[k]) for k in _COMPARISON_NUMBERS)
            or not all(comp[k] is None or _is_number(comp[k]) for k in _COMPARISON_INTERVAL)
            or not all(comp.get(k) is None or _is_number(comp[k]) for k in _RELATIVE_INTERVAL)
            or comp["sequential_tau"] < 0
            or comp["e_value"] < 0
            or comp["running_max_e_value"] < 0
        ):
            return (
                f".comparisons.{name} must hold numeric {', '.join(sorted(_COMPARISON_NUMBERS))} "
                "(e-values and sequential_tau >= 0), "
                f"{', '.join(sorted(_COMPARISON_INTERVAL))} (and any "
                f"{', '.join(sorted(_RELATIVE_INTERVAL))}) as numbers or null, and p_value in "
                "[0, 1] with significant true or false, or both null."
            )
        if comp["running_max_e_value"] < comp["e_value"]:
            return f".comparisons.{name}.running_max_e_value must be at least its e_value."
    return None


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — replay the served scorer against recorded decisions
"""Replay the scorer the server builds against a recorded decision baseline.

This is a change detector, not an accuracy measure. Its records were written
for this repository; their decisions are today's behaviour, faults included.
A change to a weight, a threshold, a heuristic signal, the combination math
or the profile's defaults moves a recorded decision or score, and fails
``tests/test_scorer_decision_replay.py``. A deliberate change is then a
reviewed baseline update::

    python -m benchmarks.scorer_decision_replay           # print changes, exit 1 if any
    python -m benchmarks.scorer_decision_replay --write   # print changes, then write

Two modes are replayed, each with the configuration the server builds:

``nli``
    The server's default configuration (:meth:`DirectorConfig.from_env` with no
    ``DIRECTOR_*`` variable set), with ``DIRECTOR_SCORER_BACKEND`` naming a
    registered stub backend that returns each record's recorded NLI divergence.
    No model is loaded.
``heuristic``
    The ``fast`` profile with ``DIRECTOR_SCORER_BACKEND=deberta``: the Python
    heuristic scorer, with no NLI model and no native kernel.

Both modes run the Python implementations: while replaying, the optional
``backfire_kernel`` accelerators the heuristics would call are switched off, so
an installed kernel cannot change a recorded decision. Neither mode covers the
native ``rust`` scorer that the ``auto`` backend picks when ``backfire_kernel``
is installed, nor the accelerators; they have their own parity tests.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from director_ai.core import GroundTruthStore, text_overlap
from director_ai.core.config import DirectorConfig
from director_ai.core.scoring import _divergence
from director_ai.core.scoring.backends import ScorerBackend, register_backend
from director_ai.core.scoring.scorer import CoherenceScorer

BASELINE_PATH = Path(__file__).with_name("scorer_decision_baseline.json")
"""The recorded baseline, next to this module."""

SCHEMA = "director.scorer_decision_baseline.v1"
"""The baseline's schema identifier."""

CASES = (
    "supported",
    "contradicted",
    "numeric_mismatch",
    "no_context",
    "empty_response",
    "near_threshold_above",
    "near_threshold_below",
    "multi_fact",
)
"""Every case the records must cover, each at least ``MIN_RECORDS_PER_CASE`` times."""

MIN_RECORDS_PER_CASE = 3
"""The fewest records each case may have."""

MODES = ("nli", "heuristic")
"""The replayed scoring paths."""

STUB_BACKEND = "decision-replay-stub"
"""The registry name of the stub NLI backend."""

SCORE_PLACES = 6
"""Decimal places a recorded score keeps."""


@dataclass(frozen=True)
class Record:
    """One authored input: what the scorer reads, and the stub's NLI answers.

    Attributes
    ----------
    record_id : str
        A stable identifier.
    case : str
        One of :data:`CASES`.
    prompt : str
        The prompt reviewed.
    response : str
        The response reviewed.
    facts : Mapping[str, str]
        Ground-truth facts loaded into the store, key to text.
    nli_rules : tuple[tuple[str, float], ...]
        In mode ``nli``, the first rule whose text the premise contains gives
        the divergence.
    nli_default : float
        The divergence when no rule matches.
    """

    record_id: str
    case: str
    prompt: str
    response: str
    facts: Mapping[str, str]
    nli_rules: tuple[tuple[str, float], ...]
    nli_default: float

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> Record:
        """Build a record from its baseline entry.

        Parameters
        ----------
        payload : Mapping[str, object]
            One entry of the baseline's ``records``.

        Returns
        -------
        Record
            The record.

        Raises
        ------
        ValueError
            If a field is missing or of the wrong type, or the case is unknown.
        """
        try:
            facts = payload["facts"]
            rules = payload["nli_rules"]
            default = payload["nli_default"]
            fields = (
                payload["id"],
                payload["case"],
                payload["prompt"],
                payload["response"],
            )
        except KeyError as exc:
            raise ValueError(f"record missing {exc.args[0]!r}") from exc
        if not all(isinstance(field, str) for field in fields):
            raise ValueError(
                f"record {payload.get('id')!r}: text fields must be strings"
            )
        record_id, case, prompt, response = (str(field) for field in fields)
        if case not in CASES:
            raise ValueError(f"record {record_id!r}: unknown case {case!r}")
        if not isinstance(facts, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in facts.items()
        ):
            raise ValueError(f"record {record_id!r}: facts must map strings to strings")
        if not isinstance(rules, list) or not isinstance(default, (int, float)):
            raise ValueError(f"record {record_id!r}: bad NLI rules or default")
        parsed: list[tuple[str, float]] = []
        for rule in rules:
            if (
                not isinstance(rule, list)
                or len(rule) != 2
                or not isinstance(rule[0], str)
                or not isinstance(rule[1], (int, float))
            ):
                raise ValueError(f"record {record_id!r}: bad NLI rule {rule!r}")
            parsed.append((rule[0], float(rule[1])))
        return cls(
            record_id=record_id,
            case=case,
            prompt=prompt,
            response=response,
            facts=dict(facts),
            nli_rules=tuple(parsed),
            nli_default=float(default),
        )


class ReplayNLIBackend(ScorerBackend):
    """The stub NLI backend: the active record's recorded divergences, never a model."""

    active: ClassVar[Record | None] = None
    """The record being reviewed; set by :func:`replay`."""

    calls: ClassVar[int] = 0
    """How many times any instance has scored, for the tests."""

    def __init__(self, **kwargs: object) -> None:
        """Accept and ignore the registry's construction options."""

    def score(self, premise: str, hypothesis: str) -> float:
        """Return the active record's divergence for ``premise``.

        Parameters
        ----------
        premise : str
            The premise the scorer passes.
        hypothesis : str
            The hypothesis the scorer passes; unused.

        Returns
        -------
        float
            The first matching rule's divergence, else the record's default.

        Raises
        ------
        RuntimeError
            If no record is active.
        """
        record = ReplayNLIBackend.active
        if record is None:
            raise RuntimeError("the replay stub scored outside a replay")
        ReplayNLIBackend.calls += 1
        for text, divergence in record.nli_rules:
            if text in premise:
                return divergence
        return record.nli_default

    def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Score each pair with :meth:`score`.

        Parameters
        ----------
        pairs : list[tuple[str, str]]
            Premise and hypothesis pairs.

        Returns
        -------
        list[float]
            One divergence per pair.
        """
        return [self.score(premise, hypothesis) for premise, hypothesis in pairs]


register_backend(STUB_BACKEND, ReplayNLIBackend)


@contextmanager
def _environment(variables: Mapping[str, str]) -> Iterator[None]:
    """Run with no ``DIRECTOR_*`` variable but ``variables``, then restore."""
    saved = {
        name: value
        for name, value in os.environ.items()
        if name.startswith("DIRECTOR_")
    }
    for name in saved:
        del os.environ[name]
    os.environ.update(variables)
    try:
        yield
    finally:
        for name in [name for name in os.environ if name.startswith("DIRECTOR_")]:
            del os.environ[name]
        os.environ.update(saved)


ACCELERATORS = (
    (_divergence, "rust_heuristic_factual_divergence"),
    (_divergence, "rust_heuristic_logical_divergence"),
    (text_overlap, "rust_word_overlap"),
)
"""The optional native accelerators the replay switches off."""


@contextmanager
def python_only() -> Iterator[None]:
    """Run with every optional native accelerator switched off, then restore them."""
    saved = [(module, name, getattr(module, name)) for module, name in ACCELERATORS]
    for module, name, _ in saved:
        setattr(module, name, None)
    try:
        yield
    finally:
        for module, name, value in saved:
            setattr(module, name, value)


def served_config(mode: str) -> DirectorConfig:
    """Return the configuration the server builds for ``mode``.

    Parameters
    ----------
    mode : str
        One of :data:`MODES`.

    Returns
    -------
    DirectorConfig
        ``nli``: the default server configuration with the stub backend;
        ``heuristic``: the ``fast`` profile with the Python backend.

    Raises
    ------
    ValueError
        If the mode is unknown.
    """
    if mode == "nli":
        with _environment({"DIRECTOR_SCORER_BACKEND": STUB_BACKEND}):
            return DirectorConfig.from_env()
    if mode == "heuristic":
        with _environment({"DIRECTOR_SCORER_BACKEND": "deberta"}):
            return DirectorConfig.from_profile("fast", with_environment=True)
    raise ValueError(f"unknown mode {mode!r}")


def _scorer(config: DirectorConfig, mode: str, record: Record) -> CoherenceScorer:
    """Build the served scorer over the record's facts, and check its backend."""
    store = GroundTruthStore()
    for key, text in record.facts.items():
        store.add(key, text)
    scorer = config.build_scorer(store)
    if scorer._rust_scorer is not None:
        raise RuntimeError("the replay must not use the native scorer")
    if mode == "nli":
        nli = scorer._nli
        if nli is None or not isinstance(nli._custom_backend, ReplayNLIBackend):
            raise RuntimeError("mode 'nli' must score through the replay stub only")
    elif scorer._nli is not None:
        raise RuntimeError("mode 'heuristic' must not have an NLI scorer")
    return scorer


def config_fingerprint(mode: str) -> dict[str, object]:
    """Return the configuration values a recorded decision depends on.

    Parameters
    ----------
    mode : str
        One of :data:`MODES`.

    Returns
    -------
    dict[str, object]
        The profile, backend, NLI switch, threshold, soft limit and the scorer's
        weights.
    """
    config = served_config(mode)
    scorer = config.build_scorer(GroundTruthStore())
    return {
        "profile": config.profile,
        "scorer_backend": config.scorer_backend,
        "use_nli": config.use_nli,
        "coherence_threshold": config.coherence_threshold,
        "soft_limit": config.soft_limit,
        "w_logic": scorer.W_LOGIC,
        "w_fact": scorer.W_FACT,
    }


def replay(
    records: Sequence[Record],
    mode: str,
    weights: tuple[float, float] | None = None,
) -> dict[str, dict[str, object]]:
    """Review every record with the served scorer of ``mode``.

    Parameters
    ----------
    records : Sequence[Record]
        The records.
    mode : str
        One of :data:`MODES`.
    weights : tuple[float, float] | None
        ``(w_logic, w_fact)`` to set on each scorer instead of its own, for
        the tests that show which mode the weights move.

    Returns
    -------
    dict[str, dict[str, object]]
        Per record id: ``approved`` and ``score`` (rounded to
        :data:`SCORE_PLACES`), or the ``error`` type a review raised.
    """
    config = served_config(mode)
    decisions: dict[str, dict[str, object]] = {}
    with python_only():
        _replay_into(decisions, config, records, mode, weights)
    return decisions


def _replay_into(
    decisions: dict[str, dict[str, object]],
    config: DirectorConfig,
    records: Sequence[Record],
    mode: str,
    weights: tuple[float, float] | None,
) -> None:
    """Review each record into ``decisions``; see :func:`replay`."""
    for record in records:
        scorer = _scorer(config, mode, record)
        if weights is not None:
            scorer.W_LOGIC, scorer.W_FACT = weights
        ReplayNLIBackend.active = record
        try:
            approved, score = scorer.review(record.prompt, record.response)
        except (ValueError, RuntimeError) as exc:
            decisions[record.record_id] = {"error": type(exc).__name__}
        else:
            decisions[record.record_id] = {
                "approved": bool(approved),
                "score": round(float(score.score), SCORE_PLACES),
            }
        finally:
            ReplayNLIBackend.active = None


def load_baseline(path: Path = BASELINE_PATH) -> dict[str, object]:
    """Read the baseline, refusing a missing, empty or malformed one.

    Parameters
    ----------
    path : Path
        The baseline file.

    Returns
    -------
    dict[str, object]
        The baseline.

    Raises
    ------
    FileNotFoundError
        If the file is missing.
    ValueError
        If it has another schema, no records, or a mode without decisions.
    """
    if not path.is_file():
        raise FileNotFoundError(f"scorer decision baseline missing: {path}")
    baseline = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(baseline, dict) or baseline.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not a {SCHEMA} baseline")
    records = baseline.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path} has no records")
    modes = baseline.get("modes")
    if not isinstance(modes, dict) or set(modes) != set(MODES):
        raise ValueError(f"{path} must record exactly the modes {MODES}")
    return baseline


def records_of(baseline: Mapping[str, object]) -> list[Record]:
    """Return the baseline's records.

    Parameters
    ----------
    baseline : Mapping[str, object]
        A baseline from :func:`load_baseline`.

    Returns
    -------
    list[Record]
        Its records, in order.

    Raises
    ------
    ValueError
        If a record is malformed or an id repeats.
    """
    raw = baseline["records"]
    if not isinstance(raw, list):
        raise ValueError("records must be a list")
    records = [Record.from_dict(entry) for entry in raw]
    ids = [record.record_id for record in records]
    if len(set(ids)) != len(ids):
        raise ValueError("record ids must be unique")
    return records


def current_modes(records: Sequence[Record]) -> dict[str, dict[str, object]]:
    """Replay every mode now: each mode's configuration and decisions.

    Parameters
    ----------
    records : Sequence[Record]
        The records.

    Returns
    -------
    dict[str, dict[str, object]]
        Per mode: ``config`` (:func:`config_fingerprint`) and ``decisions``
        (:func:`replay`).
    """
    return {
        mode: {"config": config_fingerprint(mode), "decisions": replay(records, mode)}
        for mode in MODES
    }


def changes(recorded: Mapping[str, object], current: Mapping[str, object]) -> list[str]:
    """Describe every difference between recorded and current modes.

    Parameters
    ----------
    recorded : Mapping[str, object]
        The baseline's ``modes``.
    current : Mapping[str, object]
        :func:`current_modes`' result.

    Returns
    -------
    list[str]
        One line per changed configuration value or decision; empty when none.
    """
    lines: list[str] = []
    for mode in MODES:
        old = recorded.get(mode)
        new = current.get(mode)
        old = old if isinstance(old, dict) else {}
        new = new if isinstance(new, dict) else {}
        for part in ("config", "decisions"):
            before = old.get(part)
            after = new.get(part)
            before = before if isinstance(before, dict) else {}
            after = after if isinstance(after, dict) else {}
            for key in sorted(set(before) | set(after)):
                if before.get(key) != after.get(key):
                    lines.append(
                        f"{mode} {part} {key}: {before.get(key)!r} -> {after.get(key)!r}"
                    )
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Print how today's decisions differ from the baseline; write it on request.

    Parameters
    ----------
    argv : Sequence[str] | None
        Command-line arguments; ``--write`` and ``--baseline PATH``.

    Returns
    -------
    int
        0 when nothing changed or the baseline was written; 1 when something
        changed and ``--write`` was not given.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="write the new baseline")
    parser.add_argument("--baseline", type=Path, default=BASELINE_PATH)
    args = parser.parse_args(argv)
    path: Path = args.baseline
    baseline = load_baseline(path)
    current = current_modes(records_of(baseline))
    recorded = baseline["modes"]
    diff = changes(recorded if isinstance(recorded, dict) else {}, current)
    for line in diff:
        print(line)
    if not diff:
        print("no change")
        return 0
    if not args.write:
        print(
            f"{len(diff)} changes; rerun with --write to record them", file=sys.stderr
        )
        return 1
    path.write_text(
        json.dumps({**baseline, "modes": current}, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

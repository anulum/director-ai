# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — the served scorer still makes every recorded decision
"""The served scorer still makes every recorded decision, in both modes.

The regression suite's "pipeline consistency" check never called the scorer: it
applied a local 0.46 to 55 cached scores and passed when the file was missing.
This replay builds the scorer the server builds, reviews authored records, and
compares each decision and score with the recorded baseline. It is a change
detector: a moved weight, threshold, heuristic signal or default fails it, and
a deliberate change is a reviewed regeneration. It loads no model and makes no
network call.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import pytest

import director_ai.core.scoring.nli as nli_module
from benchmarks.scorer_decision_replay import (
    ACCELERATORS,
    BASELINE_PATH,
    CASES,
    MIN_RECORDS_PER_CASE,
    MODES,
    ReplayNLIBackend,
    _scorer,
    changes,
    config_fingerprint,
    load_baseline,
    main,
    records_of,
    replay,
    served_config,
)


@pytest.fixture(autouse=True)
def _offline_and_no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forbid the network, and make any model load fail the test."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the replay must not load an NLI model")

    monkeypatch.setattr(nli_module, "_load_nli_model", refuse)


def _modes() -> dict[str, dict[str, object]]:
    """Return the baseline's recorded modes."""
    modes = load_baseline()["modes"]
    assert isinstance(modes, dict)
    return modes


def _decisions(mode: str) -> dict[str, object]:
    """Return the recorded decisions of ``mode``."""
    decisions = _modes()[mode]["decisions"]
    assert isinstance(decisions, dict)
    return decisions


# ── the baseline file ────────────────────────────────────────────────────


def test_the_baseline_states_its_provenance_and_purpose() -> None:
    """Authored for this repository, copied from no dataset, a change detector."""
    baseline = load_baseline()
    provenance = str(baseline["provenance"])
    purpose = str(baseline["purpose"])
    assert "written for this repository" in provenance
    assert "Apache-2.0" in provenance
    assert "copied from no dataset" in provenance
    assert "AggreFact" in provenance
    assert "change detector" in purpose
    assert "not an accuracy measure" in purpose


def test_every_case_is_named_and_covered_at_least_three_times() -> None:
    """The header names every case, and each has at least three records."""
    baseline = load_baseline()
    cases = baseline["cases"]
    assert isinstance(cases, dict)
    assert tuple(cases) == CASES
    counts = Counter(record.case for record in records_of(baseline))
    assert set(counts) == set(CASES)
    assert min(counts.values()) >= MIN_RECORDS_PER_CASE, counts


def test_near_threshold_records_sit_near_it_in_mode_nli() -> None:
    """Each near-threshold record scores within 0.1 of the server threshold, on its side.

    Above it every record is approved. Below it most are rejected, but not all:
    the meta-classifier sets the gate per input (``W_FACT + W_LOGIC * t`` for its
    predicted NLI threshold ``t``), so one record below the server threshold can
    pass a lower gate. At least three below it must be rejected.
    """
    threshold = config_fingerprint("nli")["coherence_threshold"]
    assert isinstance(threshold, float)
    decisions = _decisions("nli")
    rejected_below = 0
    for record in records_of(load_baseline()):
        if not record.case.startswith("near_threshold"):
            continue
        decision = decisions[record.record_id]
        assert isinstance(decision, dict)
        score = decision["score"]
        assert isinstance(score, float)
        assert abs(score - threshold) <= 0.1, record.record_id
        above = record.case == "near_threshold_above"
        assert (score > threshold) is above, record.record_id
        if above:
            assert decision["approved"] is True, record.record_id
        elif decision["approved"] is False:
            rejected_below += 1
    assert rejected_below >= MIN_RECORDS_PER_CASE


def test_a_missing_or_empty_baseline_fails(tmp_path: Path) -> None:
    """There is no skip: a missing file or one without records is an error."""
    with pytest.raises(FileNotFoundError):
        load_baseline(tmp_path / "absent.json")
    empty = tmp_path / "empty.json"
    payload = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    empty.write_text(json.dumps({**payload, "records": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="no records"):
        load_baseline(empty)


# ── the change detector ──────────────────────────────────────────────────


@pytest.mark.parametrize("mode", MODES)
def test_the_served_scorer_makes_every_recorded_decision(mode: str) -> None:
    """Today's configuration and decisions equal the recorded ones."""
    recorded = _modes()[mode]
    assert recorded["config"] == config_fingerprint(mode)
    assert replay(records_of(load_baseline()), mode) == recorded["decisions"]


def test_mode_nli_is_the_server_default_through_the_stub_only() -> None:
    """Mode ``nli`` is the default configuration, and the stub does the scoring."""
    config = served_config("nli")
    assert (config.profile, config.use_nli, config.coherence_threshold) == (
        "default",
        True,
        0.6,
    )
    before = ReplayNLIBackend.calls
    replay(records_of(load_baseline())[:3], "nli")
    assert ReplayNLIBackend.calls > before


def test_mode_heuristic_is_the_fast_profile_without_nli() -> None:
    """Mode ``heuristic`` is the ``fast`` profile on the Python backend."""
    config = served_config("heuristic")
    assert (config.profile, config.use_nli, config.scorer_backend) == (
        "fast",
        False,
        "deberta",
    )
    before = ReplayNLIBackend.calls
    replay(records_of(load_baseline())[:3], "heuristic")
    assert ReplayNLIBackend.calls == before


def test_no_native_accelerator_runs_and_each_is_restored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An installed kernel cannot change a mode: its accelerators are off while replaying."""

    def trap(*args: object) -> float:
        raise AssertionError("a native accelerator ran during the replay")

    for module, name in ACCELERATORS:
        monkeypatch.setattr(module, name, trap)
    records = records_of(load_baseline())
    for mode in MODES:
        assert replay(records, mode) == _decisions(mode)
    assert all(getattr(module, name) is trap for module, name in ACCELERATORS)


def test_each_mode_refuses_a_scorer_of_the_other_path() -> None:
    """A heuristic scorer in mode ``nli``, or an NLI one in mode ``heuristic``, is refused."""
    record = records_of(load_baseline())[0]
    with pytest.raises(RuntimeError, match="replay stub only"):
        _scorer(served_config("heuristic"), "nli", record)
    with pytest.raises(RuntimeError, match="must not have an NLI scorer"):
        _scorer(served_config("nli"), "heuristic", record)


def _scores(decisions: Mapping[str, object]) -> dict[str, object]:
    """Return each record's score, or its error."""
    scores: dict[str, object] = {}
    for key, value in decisions.items():
        assert isinstance(value, dict)
        scores[key] = value.get("score", value.get("error"))
    return scores


GATE_FLIPS = (
    "empty_response-01",
    "empty_response-03",
    "near_threshold_below-01",
    "near_threshold_below-02",
    "near_threshold_below-03",
    "near_threshold_below-04",
    "near_threshold_below-05",
    "near_threshold_below-06",
    "no_context-02",
    "numeric_mismatch-03",
    "numeric_mismatch-06",
)
"""The records whose approval flips under the weights (0.9, 0.1), frozen today."""


def test_the_weights_leave_mode_nli_scores_unchanged() -> None:
    """Frozen today: on the NLI path both divergences agree, so the weights cancel."""
    records = records_of(load_baseline())
    assert _scores(replay(records, "nli", weights=(0.6, 0.4))) == _scores(
        replay(records, "nli", weights=(0.9, 0.1))
    )


def test_the_weights_move_mode_nli_only_through_the_gate() -> None:
    """The gate converts the meta-classifier's threshold with the weights, so approvals move."""
    records = records_of(load_baseline())
    moved = replay(records, "nli", weights=(0.9, 0.1))
    recorded = _decisions("nli")
    flipped = tuple(sorted(key for key in recorded if moved[key] != recorded[key]))
    assert flipped == GATE_FLIPS
    assert _scores(moved) == _scores(recorded)
    assert all(moved[key]["approved"] is True for key in flipped)


def test_the_weights_move_mode_heuristic() -> None:
    """On the heuristic path the weights move recorded scores."""
    records = records_of(load_baseline())
    assert replay(records, "heuristic", weights=(0.9, 0.1)) != _decisions("heuristic")


# ── regeneration ─────────────────────────────────────────────────────────


def _copy_baseline(tmp_path: Path, nudge: bool) -> Path:
    """Copy the baseline, moving one recorded score by 0.5 when ``nudge``."""
    payload = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    if nudge:
        first = payload["records"][0]["id"]
        payload["modes"]["nli"]["decisions"][first]["score"] += 0.5
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def test_an_unchanged_baseline_reports_no_change(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With nothing moved, the tool says so and succeeds."""
    path = _copy_baseline(tmp_path, nudge=False)
    assert main(["--baseline", str(path)]) == 0
    assert "no change" in capsys.readouterr().out


def test_a_change_is_printed_and_not_written_without_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The changed record is printed, the file is left alone, and the tool fails."""
    path = _copy_baseline(tmp_path, nudge=True)
    before = path.read_text(encoding="utf-8")
    first = records_of(load_baseline())[0].record_id
    assert main(["--baseline", str(path)]) == 1
    assert f"nli decisions {first}:" in capsys.readouterr().out
    assert path.read_text(encoding="utf-8") == before


def test_write_prints_the_change_then_records_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--write`` prints the change before writing; afterwards nothing differs."""
    path = _copy_baseline(tmp_path, nudge=True)
    first = records_of(load_baseline())[0].record_id
    assert main(["--baseline", str(path), "--write"]) == 0
    out = capsys.readouterr().out
    assert out.index(f"nli decisions {first}:") < out.index("wrote")
    assert main(["--baseline", str(path)]) == 0


def test_changes_names_a_moved_config_value() -> None:
    """A changed configuration value is reported by name."""
    recorded = _modes()
    moved = json.loads(json.dumps(recorded))
    moved["nli"]["config"]["coherence_threshold"] = 0.7
    assert changes(recorded, moved) == ["nli config coherence_threshold: 0.6 -> 0.7"]

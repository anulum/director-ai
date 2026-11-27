# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — no workstation paths as defaults, and clear refusals instead
"""Defaults name no workstation path; an unset location is reported or refused.

The recall ledger, the RAGTruth diagnostic scripts, the token evaluator, the
competitor benchmark and the pre-push hook used one workstation's absolute
paths as defaults. These are the witnesses of the ruling on that row: the
ledger reports ``absent`` (nothing configured) apart from ``0 entries`` (an
empty file) (LP-W1); each script refuses with a message naming the variable or
the option when its location is unset (LP-W2); and no tracked file other than
the owner-gated run records carries such a path.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.competitor_latency_bench import time_guardrails_ai, time_nemo
from director_ai.core.calibration.adaptive_conformal import AdaptiveConformalPredictor
from director_ai.core.calibration.miscoverage import MiscoverageMonitor
from director_ai.core.calibration.recall_ledger import (
    DEFAULT_LEDGER_PATH,
    LEDGER_PATH_ENV,
    cold_start_from_ledger,
    default_ledger_path,
)

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR_ENV = "DIRECTOR_RAGTRUTH_RUN_DIR"
# The run records' recorded paths are the owner's to scrub (ruling §3).
OWNER_GATED = frozenset(
    {
        "benchmarks/results/competitor_guard_latency.json",
        "benchmarks/results/contradiction_holdout_finetuned.json",
        "benchmarks/results/ragtruth_token_detector_results.json",
        "benchmarks/results/streaming_contradiction_halt_finetuned.json",
    }
)


def _ledger_state() -> str:
    """Cold-start a fresh predictor and monitor; return the ledger state reported."""
    summary = cold_start_from_ledger(
        AdaptiveConformalPredictor(coverage=0.9, gamma=0.1, min_samples=2),
        MiscoverageMonitor(target_alpha=0.1, min_samples=2),
    )
    return summary.ledger


def _query_line(event_id: str) -> str:
    """Return one ledger query line."""
    return json.dumps(
        {
            "kind": "query",
            "event_id": event_id,
            "ts": 1.0,
            "by": "remanentia",
            "query": f"q-{event_id}",
            "top_k": 3,
            "project": "director-ai",
            "returned_ids": ["semantic:doc1"],
            "found": True,
            "score": 0.8,
            "abstained": False,
        }
    )


def test_the_ledger_has_no_built_in_location(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the variable unset there is no path, and the ledger reads as absent."""
    monkeypatch.delenv(LEDGER_PATH_ENV, raising=False)

    assert DEFAULT_LEDGER_PATH is None
    assert default_ledger_path() is None
    assert _ledger_state() == "absent"


def test_an_empty_ledger_is_not_an_absent_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An existing empty file reads as 0 entries; a missing one as missing."""
    empty = tmp_path / "recall.jsonl"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv(LEDGER_PATH_ENV, str(empty))
    assert _ledger_state() == "0 entries"

    monkeypatch.setenv(LEDGER_PATH_ENV, str(tmp_path / "not-written-yet.jsonl"))
    assert _ledger_state() == "missing"

    two = tmp_path / "two.jsonl"
    two.write_text(
        _query_line("e1") + "\n" + _query_line("e2") + "\n", encoding="utf-8"
    )
    monkeypatch.setenv(LEDGER_PATH_ENV, str(two))
    assert _ledger_state() == "2 entries"


def _run_without(script: str, *variables: str) -> subprocess.CompletedProcess[str]:
    """Run ``script`` with no arguments and ``variables`` removed from the environment."""
    env = {key: value for key, value in os.environ.items() if key not in variables}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    return subprocess.run(
        [sys.executable, str(ROOT / script)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )


@pytest.mark.parametrize(
    ("script", "option"),
    [
        ("training/ragtruth_annotation_review.py", "--candidates"),
        ("training/ragtruth_context_router_probe.py", "--calibration-cache"),
        ("training/ragtruth_fp_audit.py", "--cache"),
        ("training/ragtruth_fp_noise_audit.py", "--cache"),
        ("training/ragtruth_reranker_probe.py", "--cache"),
    ],
)
def test_each_ragtruth_script_refuses_an_unset_run_directory(
    script: str, option: str
) -> None:
    """Exit status 2, naming the missing option and the run-directory variable."""
    done = _run_without(script, RUN_DIR_ENV)

    assert done.returncode == 2, done.stderr
    assert option in done.stderr
    assert RUN_DIR_ENV in done.stderr


def test_the_token_evaluator_refuses_unset_locations() -> None:
    """Without MODEL_DIR and CACHE the evaluator exits before loading anything."""
    done = _run_without("training/eval_ragtruth_token.py", "MODEL_DIR", "CACHE")

    assert done.returncode == 1, done.stderr
    assert "MODEL_DIR and CACHE" in done.stderr


def test_the_competitor_benchmark_reports_an_unconfigured_venv() -> None:
    """With no competitor Python, each competitor stage says how to configure it."""
    for stage in (time_guardrails_ai(1, None), time_nemo(1, None)):
        assert stage["available"] is False
        reason = stage["reason"]
        assert isinstance(reason, str)
        assert "DIRECTOR_COMPETITOR_PYTHON" in reason


def test_the_pre_push_hook_honours_python_then_falls_back_to_python3() -> None:
    """The hook takes $PYTHON first and never names a workstation interpreter."""
    hook = (ROOT / ".githooks" / "pre-push").read_text(encoding="utf-8")

    assert 'if [ -n "${PYTHON:-}" ]; then' in hook
    assert 'PYTHON="python3"' in hook


def test_no_tracked_file_carries_a_workstation_path() -> None:
    """Only the owner-gated run records and this scan's guard may name one."""
    markers = ("/media/" + "anulum/", "/home/" + "anulum/")
    listed = (
        subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
        )
        .stdout.decode("utf-8")
        .split("\0")
    )
    allowed = OWNER_GATED | {"tests/test_wasm_ci_contracts.py"}
    offenders = []
    for name in filter(None, listed):
        path = ROOT / name
        if name in allowed or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if any(marker in text for marker in markers):
            offenders.append(name)

    assert offenders == []

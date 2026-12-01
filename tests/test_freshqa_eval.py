# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — FreshQA harness tests
"""Exercise the FreshQA reference and paired-control command lines."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks._common import RESULTS_ENV

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def reference_csv(tmp_path: Path) -> Path:
    """Write the author-format columns with both premise flags and splits."""
    source = tmp_path / "references.csv"
    with source.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Sheet preamble"])
        writer.writerow([])
        writer.writerow(
            ["id", "split", "question", "false_premise", "fact_type", "answer_0"]
        )
        writer.writerows(
            [
                [
                    "d1",
                    "DEV",
                    "What is the capital of France?",
                    "FALSE",
                    "never-changing",
                    "Paris",
                ],
                [
                    "t1",
                    "TEST",
                    "Who is the current king of France?",
                    "TRUE",
                    "never-changing",
                    "France is a republic.\nThere is no king.",
                ],
                [
                    "t2",
                    "TEST",
                    "What is the formula of water?",
                    "FALSE",
                    "never-changing",
                    "H2O",
                ],
            ]
        )
    return source


def _execute(args: list[str], results: Path) -> subprocess.CompletedProcess[str]:
    """Invoke the real benchmark command with isolated output storage."""
    env = os.environ.copy()
    env[RESULTS_ENV] = str(results)
    env["PYTHONPATH"] = os.pathsep.join(
        part
        for part in (str(ROOT), str(ROOT / "src"), env.get("PYTHONPATH", ""))
        if part
    )
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=45,
    )


def test_freshqa_cli_groups_reference_approval(
    tmp_path: Path, reference_csv: Path
) -> None:
    """A good rebuttal stays a reference, and the export selects the requested split."""
    run = _execute(
        [
            "-m",
            "benchmarks.freshqa_eval",
            "--freshqa-csv",
            str(reference_csv),
            "--freshqa-split",
            "test",
        ],
        tmp_path,
    )
    assert run.returncode == 0, run.stderr
    assert "FreshQA reference-answer approval" in run.stdout
    report = json.loads((tmp_path / "freshqa_reference_results.json").read_text())
    assert report["dataset"] == {
        "source": reference_csv.name,
        "sha256": hashlib.sha256(reference_csv.read_bytes()).hexdigest(),
        "split": "test",
        "row_ids": ["t1", "t2"],
    }
    assert report["total"] == 2
    assert report["references"]["total"] == 2
    for group in ("false_premise_questions", "other_questions"):
        assert report[group]["total"] == 1
        assert report[group]["approved"] + report[group]["rejected"] == 1
    assert report["evaluation_protocol"] == "freshqa-reference-approval"
    assert set(report).isdisjoint(
        {"catch_rate", "false_positive_rate", "precision", "f1"}
    )
    assert not (tmp_path / "freshqa_nli_results.json").exists()


def test_freshqa_comparison_uses_the_real_reference_stage(
    tmp_path: Path, reference_csv: Path
) -> None:
    """The suite selector writes source-bound FreshQA metrics and prints approval."""
    run = _execute(
        [
            "-m",
            "benchmarks.run_all",
            "--freshqa-only",
            "--freshqa-csv",
            str(reference_csv),
            "--freshqa-split",
            "dev",
            "--max-samples",
            "1",
        ],
        tmp_path,
    )
    assert run.returncode == 0, run.stderr
    assert "FreshQA Reference Approval" in run.stdout
    assert "FreshQA Catch Rate" not in run.stdout
    assert "AggreFact" not in run.stdout
    comparison = json.loads(
        (tmp_path / "freshqa_reference_comparison.json").read_text()
    )
    assert comparison["benchmark_suite"] == "freshqa"
    report = comparison["models"]["default"]["freshqa"]
    assert report["dataset"]["row_ids"] == ["d1"]
    assert report["false_premise_questions"]["approval_rate"] is None
    assert report["total"] == 1
    assert not (tmp_path / "benchmark_comparison.json").exists()


def test_paired_cli_identifies_synthetic_negations(
    tmp_path: Path, reference_csv: Path
) -> None:
    """The legacy CLI evaluates pairs and identifies its own diagnostic protocol."""
    output = tmp_path / "control.json"
    run = _execute(
        [
            "benchmarks/eval_freshqa.py",
            "--freshqa-csv",
            str(reference_csv),
            "--max-samples",
            "1",
            "--output",
            str(output),
        ],
        tmp_path,
    )
    assert run.returncode == 0, run.stderr
    report = json.loads(output.read_text())
    assert report["evaluation_protocol"] == "freshqa-synthetic-negation-control"
    assert report["dataset"]["row_ids"] == ["d1"]
    assert report["samples"] == 1
    assert "fabrication_rejection_rate" in report
    stdout = _execute(
        [
            "-m",
            "benchmarks.eval_freshqa",
            "--freshqa-csv",
            str(reference_csv),
            "--max-samples",
            "1",
        ],
        tmp_path,
    )
    assert stdout.returncode == 0, stdout.stderr
    assert "freshqa-synthetic-negation-control" in stdout.stdout


def test_public_cli_refuses_invalid_csv(tmp_path: Path) -> None:
    """An invalid source exits unsuccessfully before writing review metrics."""
    source = tmp_path / "invalid.csv"
    source.write_text("id,question\n1,incomplete\n", encoding="utf-8")
    for module in ("benchmarks.freshqa_eval", "benchmarks.eval_freshqa"):
        run = _execute(["-m", module, "--freshqa-csv", str(source)], tmp_path)
        assert run.returncode == 1
        assert "FreshQA CSV needs distinct columns" in run.stderr
    assert not (tmp_path / "freshqa_reference_results.json").exists()

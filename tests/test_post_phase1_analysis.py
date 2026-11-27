# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — the Phase-1 ensemble analysis runs as a package module
"""The Phase-1 ensemble analysis runs as ``python -m benchmarks.post_phase1_analysis``.

It imported its helpers by bare name (``from _analysis_common import ...``),
which resolves only when ``benchmarks/`` itself is on ``sys.path``, and it
configured the root logger on import. It now imports
``benchmarks._analysis_common`` and configures logging in ``main``. These tests
run ``--help`` from the repository root without ``PYTHONPATH``, import the
module in a fresh interpreter, and run ``main`` on two small judge files with a
single score judge, which needs no logistic-regression fusion.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

LABELS = [1, 0, 1, 0, 1, 0, 1, 0]
DATASETS = ["a", "a", "a", "a", "b", "b", "b", "b"]


def _without_pythonpath() -> dict[str, str]:
    """Return the environment without ``PYTHONPATH``."""
    return {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}


def main(argv: Sequence[str]) -> None:
    """Run the analysis in-process.

    The module is imported here rather than at collection, so a broken import
    fails each test that runs it instead of stopping the whole file.
    """
    module = importlib.import_module("benchmarks.post_phase1_analysis")
    module.main(argv)


def _judge(path: Path, **fields: object) -> Path:
    """Write a judge JSON with the shared labels and datasets."""
    path.write_text(
        json.dumps({"labels": LABELS, "datasets_per_sample": DATASETS, **fields}),
        encoding="utf-8",
    )
    return path


def test_help_runs_as_a_package_module() -> None:
    """``--help`` works from the root as ``python -m``, without PYTHONPATH."""
    done = subprocess.run(
        [sys.executable, "-m", "benchmarks.post_phase1_analysis", "--help"],
        cwd=ROOT,
        env=_without_pythonpath(),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.startswith("usage:"), done.stdout[:300]


def test_importing_configures_no_logging() -> None:
    """A fresh interpreter that imports the module has no root handler."""
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            "import logging, benchmarks.post_phase1_analysis; "
            "print(len(logging.getLogger().handlers))",
        ],
        cwd=ROOT,
        env=_without_pythonpath(),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "0"


def test_one_score_judge_and_a_champion_are_reported(tmp_path: Path) -> None:
    """Per-judge balanced accuracies, the invalid count and the champion line."""
    scores = _judge(
        tmp_path / "scores.json",
        model="org/score-judge",
        scores=[0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, None],
    )
    champion = _judge(
        tmp_path / "champion.json",
        model="routed-champion",
        predictions=[1, 0, 1, 0, 1, 0, 0, 0],
    )
    output = tmp_path / "out" / "report.json"

    main(
        [
            "--score-judges",
            str(scores),
            "--routed-champion",
            str(champion),
            "--output",
            str(output),
        ]
    )

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["n_samples"] == 8
    assert report["score_judges"] == ["score-judge"]
    assert report["binary_judges"] == []
    judge = report["individual"]["score-judge"]
    assert judge["ba_t05"] == 1.0
    assert judge["ba_optimal_global"] == 1.0
    assert judge["per_dataset_avg_balanced_accuracy"] == 1.0
    assert judge["n_invalid"] == 1
    assert report["pairwise_pearson"] == {}
    assert report["fusion"] == {
        "routed_champion_reference": {"name": "routed-champion", "ba": 0.875}
    }


def test_judges_that_disagree_on_labels_are_refused(tmp_path: Path) -> None:
    """A binary judge with other labels stops the analysis before any fusion."""
    scores = _judge(tmp_path / "scores.json", scores=[0.9] * 8)
    other = tmp_path / "other.json"
    other.write_text(
        json.dumps(
            {"labels": [0] * 8, "datasets_per_sample": DATASETS, "predictions": [0] * 8}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="label mismatch"):
        main(
            [
                "--score-judges",
                str(scores),
                "--binary-judges",
                str(other),
                "--output",
                str(tmp_path / "out.json"),
            ]
        )
    assert not (tmp_path / "out.json").exists()

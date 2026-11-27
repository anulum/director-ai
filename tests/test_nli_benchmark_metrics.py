# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — the NLI benchmarks' metrics, counted without scikit-learn
"""The NLI benchmarks' per-class metrics are counted, not imported.

``NLIMetrics`` computed precision, recall and F1 through a lazy scikit-learn
import, a benchmark-only dependency the core test environment lacks, so the
FEVER tests that build an artefact were skipped there. The metrics are now
counted directly, with scikit-learn's ``labels=[0, 1, 2]`` semantics: a
prediction outside the labels is a false negative for its true class, and an
undefined ratio is 0.0. An empty or uneven run is refused, as before.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks import _common
from benchmarks._common import NLIMetrics, save_results

# entailment: tp 1, fp 1, fn 1; neutral: tp 1, fp 1, fn 1 (the -1); contradiction: tp 2, fp 0, fn 1
Y_TRUE = [0, 0, 1, 1, 2, 2, 2]
Y_PRED = [0, 1, 1, -1, 2, 0, 2]


def _metrics(y_true: list[int], y_pred: list[int]) -> NLIMetrics:
    """Return metrics over the given labels and predictions."""
    metrics = NLIMetrics()
    metrics.y_true = list(y_true)
    metrics.y_pred = list(y_pred)
    return metrics


def test_per_class_metrics_are_counted() -> None:
    """Precision, recall and F1 follow from the counts."""
    metrics = _metrics(Y_TRUE, Y_PRED)
    assert metrics.f1_per_class() == pytest.approx(
        {"entailment": 0.5, "neutral": 0.5, "contradiction": 0.8}
    )
    pr = metrics.precision_recall_per_class()
    assert pr["entailment"] == pytest.approx({"precision": 0.5, "recall": 0.5})
    assert pr["neutral"] == pytest.approx({"precision": 0.5, "recall": 0.5})
    assert pr["contradiction"] == pytest.approx({"precision": 1.0, "recall": 2 / 3})
    assert metrics.macro_f1() == pytest.approx(0.6)


def test_an_undefined_ratio_is_zero() -> None:
    """A class never predicted, or never present, scores 0.0, not an error."""
    metrics = _metrics([0, 1], [0, 0])
    pr = metrics.precision_recall_per_class()
    assert pr["neutral"] == {"precision": 0.0, "recall": 0.0}
    assert pr["contradiction"] == {"precision": 0.0, "recall": 0.0}
    assert metrics.f1_per_class()["contradiction"] == 0.0


@pytest.mark.parametrize(
    ("y_true", "y_pred"), [([], []), ([0, 1], [0])], ids=["empty", "uneven"]
)
def test_an_empty_or_uneven_run_is_refused(
    y_true: list[int], y_pred: list[int]
) -> None:
    """No predictions, or a length mismatch, is a ValueError."""
    with pytest.raises(ValueError):
        _metrics(y_true, y_pred).f1_per_class()


def test_to_dict_rounds_the_counted_metrics() -> None:
    """The report carries the counted metrics, rounded to four places."""
    report = _metrics(Y_TRUE, Y_PRED).to_dict()
    assert report["total"] == 7
    assert report["macro_f1"] == 0.6
    per_class = report["per_class"]
    assert isinstance(per_class, dict)
    assert per_class["contradiction"] == {"f1": 0.8, "precision": 1.0, "recall": 0.6667}


def test_save_results_writes_any_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Results are written as JSON with a trailing newline."""
    monkeypatch.setattr(_common, "RESULTS_DIR", tmp_path)
    path = save_results({"benchmark": "MNLI", "matched": {"accuracy": 0.9}}, "out.json")
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert json.loads(text) == {"benchmark": "MNLI", "matched": {"accuracy": 0.9}}

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — the AggreFact benchmark's command line runs every mode it offers
"""``python -m benchmarks.aggrefact_eval --agg-sweep`` reaches the sweep it names.

The command line passed ``scorer_template`` to ``sweep_aggregation``, which
takes no template: the production NLIScorer it uses has its own input format.
Because ``--scorer-template`` defaults to ``auto``, every ``--agg-sweep`` run
stopped with a ``TypeError`` before scoring anything. The command line is now
``main(argv)``, and the sweep is called with its own parameters. These tests
replace the sweep, which needs the gated dataset and a model, with a stand-in of
the same signature, and keep the saved results out of the repository.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks import aggrefact_eval
from benchmarks.aggrefact_metrics import AggreFactMetrics

SEPARABLE = {"RAGTruth": [(1, 0.9), (0, 0.1), (1, 0.8), (0, 0.2)]}
"""Four scored pairs a threshold just above 0.2 separates perfectly."""


def test_the_cached_sweep_returns_one_threshold_or_one_per_dataset() -> None:
    """A global sweep gives a float, a per-dataset sweep a mapping, both at 0.21."""
    global_threshold, global_metrics = aggrefact_eval.sweep_on_cached(SEPARABLE)
    per_dataset, per_dataset_metrics = aggrefact_eval.sweep_on_cached(
        SEPARABLE, per_dataset=True
    )
    assert global_threshold == pytest.approx(0.21)
    assert per_dataset == {"RAGTruth": pytest.approx(0.21)}
    assert global_metrics.per_dataset["RAGTruth"]["balanced_acc"] == 1.0
    assert per_dataset_metrics.per_dataset_thresholds == per_dataset


def test_the_aggregation_sweep_runs_from_the_command_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--agg-sweep`` calls the sweep with its own parameters and saves the best."""
    calls: list[tuple[int | None, str | None]] = []
    saved: list[tuple[dict[str, object], str]] = []

    def sweep_aggregation(
        max_samples: int | None = None,
        model_name: str | None = None,
    ) -> dict[str, tuple[float, AggreFactMetrics]]:
        """Record the call and return two strategies' cached sweeps."""
        calls.append((max_samples, model_name))
        return {
            "max": aggrefact_eval.sweep_on_cached(SEPARABLE),
            "mean": aggrefact_eval.sweep_on_cached(
                {"RAGTruth": [(1, 0.4), (0, 0.6), (1, 0.8), (0, 0.2)]}
            ),
        }

    def save_results(data: dict[str, object], filename: str) -> None:
        """Record what would be saved."""
        saved.append((data, filename))

    monkeypatch.setattr(aggrefact_eval, "sweep_aggregation", sweep_aggregation)
    monkeypatch.setattr(aggrefact_eval, "save_results", save_results)

    aggrefact_eval.main(["8", "--agg-sweep"])

    assert calls == [(8, None)]
    out = capsys.readouterr().out
    assert "Aggregation Strategy Comparison" in out
    assert "best: max" in out
    assert [filename for _, filename in saved] == ["aggrefact_default.json"]
    assert saved[0][0]["benchmark"] == "LLM-AggreFact"


def test_a_mode_that_saves_its_own_output_saves_nothing_more(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--save-scores`` writes its own file, so no second result file is saved."""
    saved: list[str] = []
    scores = tmp_path / "scores.json"

    def score_and_save(out: str, **kwargs: object) -> Path:
        """Write a minimal score file where the real one would go."""
        scores.write_text(
            json.dumps({"global_balanced_accuracy": 0.75}), encoding="utf-8"
        )
        return scores

    def save_results(data: dict[str, object], filename: str) -> None:
        """Record what would be saved."""
        saved.append(filename)

    monkeypatch.setattr(aggrefact_eval, "score_and_save", score_and_save)
    monkeypatch.setattr(aggrefact_eval, "save_results", save_results)

    aggrefact_eval.main(["--save-scores", str(scores)])

    assert (
        "Global Balanced Accuracy (per-dataset optimal): 75.00%"
        in capsys.readouterr().out
    )
    assert saved == []

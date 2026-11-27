# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
"""Tests for ``benchmarks.competitor_aggrefact``.

Covers:

* ``HHEMBackend`` — mocked AutoModelForSequenceClassification, score output.
* ``MiniCheckBackend`` — mocked Roberta classifier, softmax output.
* ``BACKENDS`` registry — correct class mappings.
* ``main()`` — mocked backend + datasets, JSON schema, threshold cut,
  per-dataset metrics, exception path.
* ``load_jsonl_dataset`` — a label that is neither a number nor a string is
  refused with the row number.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from benchmarks.competitor_aggrefact import (
    BACKENDS,
    HHEMBackend,
    MiniCheckBackend,
    _report_float,
    load_jsonl_dataset,
)

torch = pytest.importorskip("torch", reason="torch required for competitor backends")
# The CLI tests patch ``transformers.AutoTokenizer`` /
# ``transformers.AutoModelForSequenceClassification``; ``patch`` imports the
# target module, so transformers must be importable even though its classes are
# mocked. Skip cleanly on the base CI job, which ships without the NLI extra.
pytest.importorskip("transformers", reason="transformers required to patch backends")

pytestmark = pytest.mark.usefixtures("_ensure_datasets_stub")


Row = dict[str, object]


class MockDataset:
    """A list of rows with the slice of the ``datasets.Dataset`` API ``main`` uses."""

    def __init__(self, rows: list[Row]) -> None:
        self._rows = rows

    def select(self, indices: list[int]) -> MockDataset:
        """Return the rows at ``indices``."""
        return MockDataset([self._rows[i] for i in indices])

    def __len__(self) -> int:
        """Return the number of rows."""
        return len(self._rows)

    def __iter__(self) -> Iterator[Row]:
        """Iterate over the rows."""
        return iter(self._rows)

    def __getitem__(self, idx: int) -> Row:
        """Return the row at ``idx``."""
        return self._rows[idx]


def _toy_dataset() -> MockDataset:
    """Return four rows across two datasets."""
    return MockDataset(
        [
            {"doc": "ctx", "claim": "c1", "label": 1, "dataset": "AggreFact-CNN"},
            {"doc": "ctx", "claim": "c2", "label": 0, "dataset": "AggreFact-CNN"},
            {"doc": "ctx", "claim": "c3", "label": 1, "dataset": "RAGTruth"},
            {"doc": "ctx", "claim": "c4", "label": 0, "dataset": "RAGTruth"},
        ]
    )


# ── BACKENDS registry ───────────────────────────────────────────────────


class TestBackendsRegistry:
    """The model-id to backend registry."""

    def test_contains_expected_keys(self) -> None:
        """Both public classifiers are registered."""
        assert "vectara/hallucination_evaluation_model" in BACKENDS
        assert "lytang/MiniCheck-Roberta-Large" in BACKENDS

    def test_hhem_maps_correctly(self) -> None:
        """The Vectara model id builds an HHEM backend."""
        assert BACKENDS["vectara/hallucination_evaluation_model"] is HHEMBackend

    def test_minicheck_maps_correctly(self) -> None:
        """The MiniCheck model id builds a MiniCheck backend."""
        assert BACKENDS["lytang/MiniCheck-Roberta-Large"] is MiniCheckBackend


# ── JSONL rows ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("label", [None, [1], {"value": 1}])
def test_a_label_of_another_type_is_refused_with_its_row(
    tmp_path: Path, label: object
) -> None:
    """A label that is neither a number nor a string names its row."""
    path = tmp_path / "rows.jsonl"
    good = {"doc": "ctx", "claim": "c1", "label": 1, "dataset": "RAGTruth"}
    bad = {"doc": "ctx", "claim": "c2", "label": label, "dataset": "RAGTruth"}
    path.write_text(json.dumps(good) + "\n" + json.dumps(bad) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="row 2 label must be 0 or 1"):
        load_jsonl_dataset(path)


def test_numeric_and_string_labels_still_load(tmp_path: Path) -> None:
    """Integer, float and string labels convert as before."""
    path = tmp_path / "rows.jsonl"
    rows = [
        {"doc": "ctx", "claim": f"c{i}", "label": label, "dataset": "RAGTruth"}
        for i, label in enumerate([1, 0.0, "1"])
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    assert [row["label"] for row in load_jsonl_dataset(path)] == [1, 0, 1]


@pytest.mark.parametrize("value", ["0.9", None, True])
def test_a_result_field_that_is_not_a_number_is_refused(value: object) -> None:
    """The summary reads numbers only; anything else is a TypeError naming the field."""
    with pytest.raises(TypeError, match="'global_balanced_accuracy'"):
        _report_float({"global_balanced_accuracy": value}, "global_balanced_accuracy")


def test_a_numeric_result_field_reads_as_a_float() -> None:
    """An int or a float reads back as a float."""
    assert _report_float({"a": 1, "b": 0.25}, "a") == 1.0
    assert _report_float({"a": 1, "b": 0.25}, "b") == 0.25


# ── main() CLI ──────────────────────────────────────────────────────────


def _mock_hhem_backend() -> tuple[MagicMock, MagicMock]:
    """Mock HHEMBackend that returns a fixed score."""
    mock_tokenizer = MagicMock()
    mock_model = MagicMock()
    mock_model.device = "cpu"
    # Simulate logits → sigmoid → 0.8
    logits = torch.tensor([[1.386]])  # sigmoid(1.386) ≈ 0.8
    mock_model.return_value = MagicMock(logits=logits)

    return mock_tokenizer, mock_model


class TestMainCli:
    """``main`` end to end with mocked models and a toy dataset."""

    def _run_main(
        self,
        tmp_path: Path,
        model_id: str = "vectara/hallucination_evaluation_model",
    ) -> dict[str, object]:
        """Run ``main`` over the toy dataset and return its JSON result."""
        out_file = tmp_path / "comp_result.json"

        mock_tok, mock_model = _mock_hhem_backend()

        with (
            patch(
                "sys.argv",
                [
                    "prog",
                    "--model",
                    model_id,
                    "--revision",
                    "0123456789abcdef0123456789abcdef01234567",
                    "--max-samples",
                    "4",
                    "--output",
                    str(out_file),
                    "--log-every",
                    "2",
                ],
            ),
            patch("transformers.AutoTokenizer") as tok_cls,
            patch("transformers.AutoModelForSequenceClassification") as model_cls,
            patch("datasets.load_dataset", return_value=_toy_dataset()),
        ):
            tok_cls.from_pretrained.return_value = mock_tok
            model_cls.from_pretrained.return_value = mock_model
            from benchmarks.competitor_aggrefact import main

            main()

        result: dict[str, object] = json.loads(out_file.read_text())
        return result

    def test_schema_completeness(self, tmp_path: Path) -> None:
        """Every documented key is in the result."""
        r = self._run_main(tmp_path)
        for key in (
            "model",
            "backend",
            "samples",
            "global_balanced_accuracy",
            "per_dataset",
            "scores",
            "predictions",
            "labels",
            "datasets_per_sample",
            "threshold",
            "unknown_predictions",
            "total_time_seconds",
            "p50_latency_ms",
            "p99_latency_ms",
        ):
            assert key in r, f"missing {key!r}"

    def test_samples_count(self, tmp_path: Path) -> None:
        """All four samples are scored."""
        r = self._run_main(tmp_path)
        assert r["samples"] == 4

    def test_backend_is_classifier(self, tmp_path: Path) -> None:
        """The backend is recorded as a transformers classifier."""
        r = self._run_main(tmp_path)
        assert r["backend"] == "transformers-classifier"

    def test_per_dataset_present(self, tmp_path: Path) -> None:
        """Both datasets get their own metrics."""
        per_dataset = self._run_main(tmp_path)["per_dataset"]
        assert isinstance(per_dataset, dict)
        assert "AggreFact-CNN" in per_dataset
        assert "RAGTruth" in per_dataset

    def test_model_name_stored(self, tmp_path: Path) -> None:
        """The model id is recorded."""
        r = self._run_main(tmp_path)
        assert r["model"] == "vectara/hallucination_evaluation_model"

    def test_threshold_stored(self, tmp_path: Path) -> None:
        """The default threshold 0.5 is recorded."""
        r = self._run_main(tmp_path)
        assert r["threshold"] == 0.5  # default

    def test_scores_are_floats(self, tmp_path: Path) -> None:
        """Every recorded score is a float."""
        scores = self._run_main(tmp_path)["scores"]
        assert isinstance(scores, list)
        for s in scores:
            assert isinstance(s, float)

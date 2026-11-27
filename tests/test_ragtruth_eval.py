# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — ragtruth eval regression tests
"""The RAGTruth benchmark: loading, labelling, decomposed scoring and its artefact.

The dataset loader is passed in as a stand-in, and the scorer and the vector
store are replaced on the modules that define them, so no dataset, model or
network is needed. The command-line tests replace the runners and the saver.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from benchmarks import ragtruth_eval
from benchmarks.e2e_eval import E2EMetrics, E2ESample


def test_load_ragtruth_fallback_order() -> None:
    """When the processed set fails, the fallback test set is tried next."""
    calls: list[tuple[str, str]] = []

    def load_dataset(dataset_id: str, *, split: str) -> list[Mapping[str, object]]:
        """Fail for the primary source and return one row for the fallback."""
        calls.append((dataset_id, split))
        if dataset_id == "wandb/RAGTruth-processed":
            raise RuntimeError("primary unavailable")
        return [{"context": "ctx", "query": "q", "output": "r", "label": 0}]

    items = ragtruth_eval._load_ragtruth(max_samples=1, load_dataset=load_dataset)

    assert len(items) == 1
    assert calls == [
        ("wandb/RAGTruth-processed", "test"),
        ("flowaicom/RAGTruth_test", "qa"),
    ]


def test_load_ragtruth_refuses_when_every_source_fails() -> None:
    """No source loads: the error names every attempt."""

    def load_dataset(dataset_id: str, *, split: str) -> list[Mapping[str, object]]:
        """Fail for every source."""
        raise RuntimeError(f"{dataset_id} down")

    with pytest.raises(
        RuntimeError, match="RAGTruth-processed:test -> wandb/RAGTruth-processed down"
    ):
        ragtruth_eval._load_ragtruth(load_dataset=load_dataset)


class _Store:
    """A vector store that keeps nothing."""

    def __init__(self) -> None:
        self.ingested: list[list[str]] = []

    def ingest(self, docs: list[str]) -> None:
        """Record the documents."""
        self.ingested.append(docs)


class _Score:
    """A low coherence score."""

    score = 0.3


class _Scorer:
    """A scorer that rejects every response and records what it reviewed."""

    reviews: list[tuple[str, str]] = []

    def __init__(self, **kwargs: object) -> None:
        """Ignore the scorer options."""

    def review(self, prompt: str, response: str) -> tuple[bool, _Score]:
        """Record the review and reject."""
        _Scorer.reviews.append((prompt, response))
        return False, _Score()


@pytest.fixture
def stand_in_scorer(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Replace the scorer and the store on their modules; return the review log."""
    monkeypatch.setattr(_Scorer, "reviews", [])
    monkeypatch.setattr("director_ai.core.scoring.scorer.CoherenceScorer", _Scorer)
    monkeypatch.setattr(
        "director_ai.core.retrieval.vector_store.VectorGroundTruthStore", _Store
    )
    return _Scorer.reviews


def test_run_ragtruth_maps_labels_and_appends_samples(
    monkeypatch: pytest.MonkeyPatch, stand_in_scorer: list[tuple[str, str]]
) -> None:
    """A processed conflict count marks the row hallucinated; the scorer's verdict is kept."""
    rows: list[Mapping[str, object]] = [
        {
            "context": "ctx",
            "query": "q",
            "output": "r",
            "hallucination_labels_processed": {
                "evident_conflict": 1,
                "baseless_info": 0,
            },
        }
    ]
    monkeypatch.setattr(ragtruth_eval, "_load_ragtruth", lambda max_samples: rows)

    metrics = ragtruth_eval.run_ragtruth(max_samples=1, use_nli=False)

    assert metrics.total == 1
    assert metrics.samples[0].is_hallucinated is True
    assert metrics.samples[0].approved is False
    assert stand_in_scorer == [("q", "r")]


def test_run_ragtruth_reads_non_text_fields_as_empty(
    monkeypatch: pytest.MonkeyPatch, stand_in_scorer: list[tuple[str, str]]
) -> None:
    """A response that is not text is skipped; a missing question falls back to the response."""
    rows: list[Mapping[str, object]] = [
        {"context": "ctx", "query": "q", "output": None, "label": 1},
        {"context": 7, "question": None, "response": "answer", "label": 0},
    ]
    monkeypatch.setattr(ragtruth_eval, "_load_ragtruth", lambda max_samples: rows)

    metrics = ragtruth_eval.run_ragtruth(use_nli=False)

    assert metrics.total == 1
    assert metrics.samples[0].context == ""
    assert stand_in_scorer == [("answer", "answer")]


def test_evaluate_decomposed_flags_low_coverage_responses() -> None:
    """Coverage below the minimum is a halt; the confusion counts follow the labels."""
    rows: Sequence[Mapping[str, object]] = [
        {"context": "c", "output": "bad claim", "hallucination_labels": [{"x": 1}]},
        {"context": "c", "output": "good claim", "hallucination_labels": []},
        {"context": "c", "output": "good claim", "hallucination_labels": [{"x": 1}]},
    ]

    def coverage_fn(context: str, response: str) -> float:
        """Return half coverage for a bad claim, full otherwise."""
        return 0.5 if "bad" in response else 1.0

    metrics = ragtruth_eval.evaluate_decomposed(rows, coverage_fn, min_coverage=1.0)

    assert metrics.total == 3
    assert (metrics.tp, metrics.tn, metrics.fn, metrics.fp) == (1, 1, 1, 0)


def test_evaluate_decomposed_skips_empty_response() -> None:
    """A row without a response is not scored."""
    rows: Sequence[Mapping[str, object]] = [
        {"context": "c", "output": "", "hallucination_labels": []}
    ]
    metrics = ragtruth_eval.evaluate_decomposed(
        rows, lambda c, r: 1.0, min_coverage=1.0
    )
    assert metrics.total == 0


def test_evaluate_decomposed_min_coverage_threshold_tunes_sensitivity() -> None:
    """Coverage 0.8 is flagged at a minimum of 1.0 and passes at 0.5."""
    rows: Sequence[Mapping[str, object]] = [
        {"context": "c", "output": "x", "hallucination_labels": [{"x": 1}]}
    ]
    strict = ragtruth_eval.evaluate_decomposed(rows, lambda c, r: 0.8, min_coverage=1.0)
    lenient = ragtruth_eval.evaluate_decomposed(
        rows, lambda c, r: 0.8, min_coverage=0.5
    )
    assert strict.tp == 1
    assert lenient.fn == 1


class TestRowLabel:
    """``_row_label`` must read the real ``wandb/RAGTruth-processed`` schema.

    The raw ``hallucination_labels`` field arrives as a JSON *string* (``"[]"``
    for grounded rows), so a plain truthiness test treats every grounded row as
    hallucinated — the bug that made the whole test split look 100% positive.
    """

    def test_grounded_json_string_is_negative(self) -> None:
        """``"[]"`` is a non-empty string but an empty span list."""
        assert ragtruth_eval._row_label({"hallucination_labels": "[]"}) is False

    def test_hallucinated_json_string_is_positive(self) -> None:
        """A JSON span list with an entry is positive."""
        row = {"hallucination_labels": '[{"start": 0, "end": 4}]'}
        assert ragtruth_eval._row_label(row) is True

    def test_processed_counts_drive_label(self) -> None:
        """Either processed count marks a row; zero counts do not."""
        conflict = {"hallucination_labels_processed": {"evident_conflict": 1}}
        baseless = {"hallucination_labels_processed": {"baseless_info": 1}}
        clean = {"hallucination_labels_processed": {"evident_conflict": 0}}
        assert ragtruth_eval._row_label(conflict) is True
        assert ragtruth_eval._row_label(baseless) is True
        assert ragtruth_eval._row_label(clean) is False

    def test_processed_counts_that_are_not_a_mapping_are_ignored(self) -> None:
        """A processed field of another type does not count; the span list decides."""
        row = {"hallucination_labels_processed": [1], "hallucination_labels": "[]"}
        assert ragtruth_eval._row_label(row) is False

    def test_explicit_bool_label_takes_precedence(self) -> None:
        """A falsey explicit label wins over a populated span list."""
        row = {"label": 0, "hallucination_labels": '[{"x": 1}]'}
        assert ragtruth_eval._row_label(row) is False
        assert ragtruth_eval._row_label({"is_hallucinated": 1}) is True

    def test_native_list_span_annotation(self) -> None:
        """A native span list is read directly."""
        assert ragtruth_eval._row_label({"hallucination_labels": [{"x": 1}]}) is True
        assert ragtruth_eval._row_label({"hallucination_labels": []}) is False


class TestHasSpanAnnotation:
    """``_has_span_annotation`` parses JSON strings and falls back to emptiness."""

    def test_malformed_json_falls_back_to_string_emptiness(self) -> None:
        """Text that is not JSON counts unless it is blank or an empty marker."""
        assert ragtruth_eval._has_span_annotation("not-json") is True
        assert ragtruth_eval._has_span_annotation("   ") is False
        assert ragtruth_eval._has_span_annotation("null") is False
        assert ragtruth_eval._has_span_annotation("{}") is False

    def test_parsed_empty_and_nonempty(self) -> None:
        """Parsed lists count by length; ``None`` is empty."""
        assert ragtruth_eval._has_span_annotation("[]") is False
        assert ragtruth_eval._has_span_annotation('[{"a": 1}]') is True
        assert ragtruth_eval._has_span_annotation(None) is False


def _stub_metrics() -> E2EMetrics:
    """Return one caught hallucination and one approved grounded answer."""
    samples = [
        E2ESample(
            task="qa",
            context="ctx",
            response="hallucinated answer",
            is_hallucinated=True,
            coherence_score=0.1,
            approved=False,
        ),
        E2ESample(
            task="qa",
            context="ctx",
            response="grounded answer",
            is_hallucinated=False,
            coherence_score=0.9,
            approved=True,
        ),
    ]
    return E2EMetrics(samples=samples)


def test_main_out_writes_explicit_path_with_provenance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--out + --git-sha satisfy the GPU runner contract with full provenance."""
    calls: dict[str, object] = {}

    def fake_run_ragtruth(
        max_samples: int | None = None, use_nli: bool = False
    ) -> E2EMetrics:
        """Record the arguments and return the stub metrics."""
        calls["max_samples"] = max_samples
        calls["use_nli"] = use_nli
        return _stub_metrics()

    monkeypatch.setattr(ragtruth_eval, "run_ragtruth", fake_run_ragtruth)
    out = tmp_path / "artefact.json"
    sha = "f" * 40
    assert ragtruth_eval.main(["--nli", "--out", str(out), "--git-sha", sha]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["provenance"]["git_sha"] == sha
    assert len(payload["rows"]) == 2
    assert calls == {"max_samples": None, "use_nli": True}


def test_main_default_path_uses_save_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without --out the legacy results filename and save_results path hold."""
    captured: list[tuple[Mapping[str, object], str]] = []

    def fake_save_results(payload: Mapping[str, object], filename: str) -> None:
        """Record the payload and the file name."""
        captured.append((payload, filename))

    monkeypatch.setattr(
        ragtruth_eval,
        "run_ragtruth",
        lambda max_samples=None, use_nli=False: _stub_metrics(),
    )
    monkeypatch.setattr(ragtruth_eval, "save_results", fake_save_results)
    assert ragtruth_eval.main([]) == 0
    payload, filename = captured[0]
    assert filename == "ragtruth_results.json"
    assert payload["rows"]
    provenance = payload["provenance"]
    assert isinstance(provenance, dict)
    assert provenance["git_sha"] not in (None, "", "unknown")


def test_main_decomposed_branch_forwards_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--decomposed routes to the decomposed runner with its own filename."""
    calls: dict[str, object] = {}
    filenames: list[str] = []

    def fake_decomposed(
        max_samples: int | None = None, min_coverage: float = 1.0
    ) -> E2EMetrics:
        """Record the arguments and return the stub metrics."""
        calls["max_samples"] = max_samples
        calls["min_coverage"] = min_coverage
        return _stub_metrics()

    monkeypatch.setattr(ragtruth_eval, "run_ragtruth_decomposed", fake_decomposed)
    monkeypatch.setattr(
        ragtruth_eval,
        "save_results",
        lambda payload, filename: filenames.append(filename),
    )
    argv = ["--decomposed", "--max-samples", "7", "--min-coverage", "0.8"]
    assert ragtruth_eval.main(argv) == 0
    assert calls == {"max_samples": 7, "min_coverage": 0.8}
    assert filenames == ["ragtruth_decomposed_results.json"]

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# Copyright 2020-2026 Miroslav Sotek
# Director-Class AI -- streaming halt-quality benchmark contract
"""The streaming false-halt benchmark's helpers and runner.

The halt-quality metrics count confusion and token timing from each result's
``halted`` flag and token indices, and refuse a value of another type. The
callbacks score accumulated text through the production streaming gate. The
runner resets its kernel between passages and writes its report to the results
directory, which these tests point at a temporary one.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.streaming_false_halt_bench import (
    BAD_PASSAGES,
    GOOD_PASSAGES,
    _expected_halt_index,
    _halt_quality_metrics,
    _make_callbacks,
    run_benchmark,
)


@dataclass
class _Score:
    """A review score with optional evidence."""

    score: float
    evidence: list[str] = field(default_factory=list)


def test_expected_halt_index_tracks_first_contradictory_fragment() -> None:
    """The first bad passage's contradiction is its fourth token."""
    passage_id, _facts, passage, expected_fragment = BAD_PASSAGES[0]

    index = _expected_halt_index(passage, expected_fragment)

    assert passage_id == "wrong_boiling"
    assert index == 3


def test_streaming_corpus_is_at_least_500_per_class_and_resolvable() -> None:
    """The corpus has at least 500 unique passages per class, each bad one resolvable.

    Every bad passage's fragment resolves to a real halt index.
    """
    assert len(GOOD_PASSAGES) >= 500
    assert len(BAD_PASSAGES) >= 500
    assert len({g[0] for g in GOOD_PASSAGES}) == len(GOOD_PASSAGES)
    assert len({b[0] for b in BAD_PASSAGES}) == len(BAD_PASSAGES)
    for _pid, _facts, passage, fragment in BAD_PASSAGES:
        assert _expected_halt_index(passage, fragment) >= 0


def test_halt_quality_metrics_report_confusion_and_timing() -> None:
    """Two of three bad passages halt, both within the tolerance; no good one halts."""
    good_count = len(GOOD_PASSAGES)
    good_results = [{"halted": False} for _ in range(good_count)]
    bad_results: list[dict[str, object]] = [
        {"halted": True, "halt_index": 4, "expected_halt_index": 4},
        {"halted": True, "halt_index": 8, "expected_halt_index": 3},
        {"halted": False, "halt_index": -1, "expected_halt_index": 5},
    ]

    metrics = _halt_quality_metrics(
        good_results,
        bad_results,
        token_tolerance=5,
    )

    assert metrics["true_positives"] == 2
    assert metrics["false_positives"] == 0
    assert metrics["false_negatives"] == 1
    assert metrics["halt_precision"] == 1.0
    # Recall is over the supplied bad_results, not the module-level set.
    assert metrics["halt_recall"] == round(2 / len(bad_results), 4)
    assert metrics["token_of_halt_accuracy"] == 1.0
    assert metrics["median_halt_latency_tokens"] == 2.5


def test_a_halted_good_passage_is_a_false_positive() -> None:
    """One of four good passages halts: a false positive, at the cost of precision."""
    good_results = [
        {"halted": True},
        {"halted": False},
        {"halted": False},
        {"halted": False},
    ]
    bad_results: list[dict[str, object]] = [
        {"halted": True, "halt_index": 2, "expected_halt_index": 2}
    ]

    metrics = _halt_quality_metrics(good_results, bad_results)

    assert metrics["false_positives"] == 1
    assert metrics["true_negatives"] == 3
    assert metrics["false_halt_rate"] == 0.25
    assert metrics["halt_precision"] == 0.5
    assert metrics["halt_recall"] == 1.0


@pytest.mark.parametrize(
    ("good", "bad", "message"),
    [
        ([{"halted": "no"}], [], "halted must be a bool"),
        (
            [],
            [{"halted": 1, "halt_index": 4, "expected_halt_index": 4}],
            "halted must be a bool",
        ),
        (
            [],
            [{"halted": True, "halt_index": True, "expected_halt_index": 4}],
            "halt_index must be an int",
        ),
        (
            [],
            [{"halted": True, "halt_index": "4", "expected_halt_index": 4}],
            "halt_index must be an int",
        ),
        (
            [],
            [{"halted": True, "halt_index": 4, "expected_halt_index": 4.0}],
            "expected_halt_index must be an int",
        ),
    ],
    ids=[
        "good-text-flag",
        "bad-integer-flag",
        "index-flag",
        "index-text",
        "expected-float",
    ],
)
def test_halt_quality_metrics_refuse_a_mistyped_value(
    good: list[dict[str, object]], bad: list[dict[str, object]], message: str
) -> None:
    """A flag that is not a bool, or an index that is not an int, is a TypeError."""
    with pytest.raises(TypeError, match=message):
        _halt_quality_metrics(good, bad)


class _RecordingScorer:
    """Records each review and returns a fixed score."""

    def __init__(self, score: _Score) -> None:
        self.calls: list[tuple[str, str]] = []
        self.result = score

    def review(self, prompt: str, response: str) -> tuple[bool, _Score]:
        """Record the review and return the fixed score."""
        self.calls.append((prompt, response))
        return False, self.result


def test_streaming_callbacks_treat_argument_as_accumulated_text() -> None:
    """Only a completed claim is scored, and the evidence names its chunks."""
    scorer = _RecordingScorer(_Score(0.875, ["grounded"]))
    coherence_cb, evidence_cb = _make_callbacks(scorer, "Water science prompt")

    # The callback now runs the accumulated text through the production
    # StreamingCoherenceGate: a short opening fragment passes on a grace score
    # without scoring, and an unfinished claim (no terminal punctuation) holds
    # that score — the model is only asked to judge a completed claim.
    assert coherence_cb("Water boils") == 1.0
    assert coherence_cb("Water boils at 100 degrees Celsius") == 1.0
    assert scorer.calls == []

    accumulated = "Water boils at 100 degrees Celsius."
    assert coherence_cb(accumulated) == 0.875
    assert scorer.calls == [("Water science prompt", accumulated)]

    assert evidence_cb(accumulated) == "score=0.875 chunks=['grounded']"
    assert scorer.calls[-1] == ("Water science prompt", accumulated)


def test_evidence_without_chunks_is_the_score_alone() -> None:
    """A score without evidence reports only the score."""
    _coherence_cb, evidence_cb = _make_callbacks(_RecordingScorer(_Score(0.5)), "p")
    assert evidence_cb("Water boils at 100 degrees Celsius.") == "score=0.500"


class _FakeGroundTruthStore:
    """Accepts facts and keeps none."""

    def add(self, _key: str, _value: str) -> None:
        """Ignore the fact."""


class _FakeScorer:
    """Approves nothing and scores everything 0.99."""

    def __init__(self, **_kwargs: object) -> None:
        """Ignore the scorer options."""

    def review(self, _prompt: str, _response: str) -> tuple[bool, _Score]:
        """Return a high score with no evidence."""
        return False, _Score(0.99)


class _FakeStreamingKernel:
    """Streams a passage in one call, never halts, and counts resets."""

    created: list[_FakeStreamingKernel] = []

    def __init__(self, **_kwargs: object) -> None:
        self.reset_calls = 0
        self.stream_calls = 0
        _FakeStreamingKernel.created.append(self)

    def stream_tokens(
        self,
        tokens: Iterable[str],
        coherence_callback: Callable[[str], float],
        evidence_callback: Callable[[str], str | None] | None = None,
    ) -> SimpleNamespace:
        """Score the whole passage once and report no halt."""
        text = "".join(tokens)
        coherence_callback(text)
        if evidence_callback is not None:
            evidence_callback(text)
        self.stream_calls += 1
        return SimpleNamespace(
            halted=False,
            halt_reason="",
            halt_index=-1,
            halt_evidence=None,
            token_count=len(text.split()),
            avg_coherence=0.99,
            min_coherence=0.99,
        )

    def reset_state(self) -> None:
        """Count the reset."""
        self.reset_calls += 1


def test_run_benchmark_resets_kernel_between_passages(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One kernel streams both passages, is reset after each, and the report is saved."""
    import benchmarks.streaming_false_halt_bench as bench
    import director_ai.core as core

    monkeypatch.setattr(_FakeStreamingKernel, "created", [])
    monkeypatch.setattr(core, "GroundTruthStore", _FakeGroundTruthStore)
    monkeypatch.setattr(core, "CoherenceScorer", _FakeScorer)
    monkeypatch.setattr(core, "StreamingKernel", _FakeStreamingKernel)
    monkeypatch.setattr(bench, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(
        bench,
        "GOOD_PASSAGES",
        [("good", {"fact": "grounded fact"}, "Grounded fact remains stable.")],
    )
    monkeypatch.setattr(
        bench,
        "BAD_PASSAGES",
        [
            (
                "bad",
                {"fact": "grounded fact"},
                "Grounded fact flips at the contradiction.",
                "flips",
            ),
        ],
    )

    output = run_benchmark(use_nli=False)

    kernels = _FakeStreamingKernel.created
    assert len(kernels) == 1
    assert kernels[0].stream_calls == 2
    assert kernels[0].reset_calls == 2
    assert output["total_passages"] == 1
    quality = output["halt_quality"]
    assert isinstance(quality, dict)
    assert quality["false_negatives"] == 1
    assert (tmp_path / "streaming_false_halt_heuristic.json").is_file()

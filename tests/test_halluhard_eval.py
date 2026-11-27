# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — HalluHard benchmark harness tests
"""Offline tests for the HalluHard grounding harness.

Exercises the JSONL loader (research_question field, blank-line and empty-field
skipping, max_samples, missing file), the sample and metric aggregates
(grounded_fraction / citation_coverage, micro-averaged grounded_rate /
hallucination_rate), the no-claims convention (an answer without claims earns
no credit, is counted, and the result file says so), and a full
``run_halluhard`` pass driving a stub generator's answers through the real
resolve → fetch → judge chain with stubs. No model, network, or dataset
download.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from benchmarks import halluhard_eval
from benchmarks.halluhard_eval import (
    HalluHardMetrics,
    HalluHardSample,
    _load_halluhard,
    _print_results,
    run_halluhard,
)
from director_ai.core.citation_grounding import GroundingReport, SourceFetcher

_ANSWER = (
    "Mass and radius constrain the equation of state [1]. "
    "The sky is green cheese [2].\n\n"
    "References:\n"
    "[1] Bogdanov 10.3847/2041-8213/ab50c5\n"
    "[2] Nonsense arXiv:2411.04368\n"
)


class _FakeGen:
    """A generator that always gives ``answer``."""

    def __init__(self, answer: str = _ANSWER) -> None:
        self._answer = answer

    def generate_candidates(self, prompt: str, n: int) -> list[dict[str, str]]:
        """Return the one fixed answer, whatever the prompt."""
        return [{"text": self._answer}]


class _StubScorer:
    """An NLI stub that supports only the equation-of-state claim."""

    def score(self, premise: str, hypothesis: str) -> float:
        """Return low divergence for the equation-of-state source, high otherwise."""
        return 0.1 if "equation of state" in premise else 0.95


class _StubHttp:
    """An HTTP stub answering Crossref and arXiv, and 404 for anything else."""

    def get(
        self, url: str, *, headers: Mapping[str, str] | None = None
    ) -> tuple[int, bytes, str]:
        """Return a canned response for ``url``."""
        if "crossref" in url:
            return (
                200,
                b'{"message":{"title":["T"],'
                b'"abstract":"Mass and radius constrain the equation of state."}}',
                "application/json",
            )
        if "arxiv" in url:
            return (
                200,
                b"<feed><entry><title>X</title>"
                b"<summary>A benchmark, nothing about cheese.</summary></entry></feed>",
                "application/atom+xml",
            )
        return 404, b"", ""


class _NotFoundHttp:
    """An HTTP stub for which every fetch is 404."""

    def get(
        self, url: str, *, headers: Mapping[str, str] | None = None
    ) -> tuple[int, bytes, str]:
        """Return 404 for every URL."""
        return 404, b"", ""


def _write_jsonl(path: Path, rows: list[dict[str, str]]) -> str:
    """Write ``rows`` as JSONL to ``path`` and return the path as a string."""
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return str(path)


def _run(
    records: list[dict[str, str]],
    *,
    answer: str = _ANSWER,
    followups: tuple[str, ...] = (),
) -> HalluHardMetrics:
    """Run the real chain over ``records`` with the stubs."""
    return run_halluhard(
        records,
        generator=_FakeGen(answer),
        scorer=_StubScorer(),
        fetcher=SourceFetcher(http=_StubHttp()),
        followups=followups,
    )


class TestLoader:
    """The JSONL loader."""

    def test_loads_research_questions(self, tmp_path: Path) -> None:
        """Only the research question is kept, in file order."""
        src = _write_jsonl(
            tmp_path / "hh.jsonl",
            [{"research_question": "Q1?", "doi": "x"}, {"research_question": "Q2?"}],
        )
        records = _load_halluhard(source=src)
        assert [r["research_question"] for r in records] == ["Q1?", "Q2?"]

    def test_skips_blank_and_empty_question(self, tmp_path: Path) -> None:
        """Blank lines, empty questions and records without one are skipped."""
        path = tmp_path / "hh.jsonl"
        path.write_text(
            json.dumps({"research_question": "Q1?"})
            + "\n\n"
            + json.dumps({"research_question": ""})
            + "\n"
            + json.dumps({"doi": "no-question-field"})
            + "\n",
            encoding="utf-8",
        )
        assert len(_load_halluhard(source=str(path))) == 1

    def test_max_samples(self, tmp_path: Path) -> None:
        """``max_samples`` keeps the first records."""
        src = _write_jsonl(
            tmp_path / "hh.jsonl",
            [{"research_question": f"Q{i}?"} for i in range(5)],
        )
        assert len(_load_halluhard(2, source=src)) == 2

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        """A missing source is an error."""
        with pytest.raises(FileNotFoundError):
            _load_halluhard(source=str(tmp_path / "absent.jsonl"))


class TestSampleAndMetrics:
    """The per-answer fractions and the pooled rates."""

    def test_sample_fractions(self) -> None:
        """A sample's fractions are over its own claims."""
        s = HalluHardSample("q", n_claims=4, n_cited=3, n_grounded=2)
        assert s.grounded_fraction == pytest.approx(0.5)
        assert s.citation_coverage == pytest.approx(0.75)

    def test_an_answer_without_claims_earns_no_credit(self) -> None:
        """No claims scores 0.0 grounded and 0.0 covered, not a vacuous 1.0."""
        s = HalluHardSample("q", n_claims=0, n_cited=0, n_grounded=0)
        assert s.grounded_fraction == 0.0
        assert s.citation_coverage == 0.0

    def test_metrics_micro_average(self) -> None:
        """The pooled rates are micro-averaged over every claim."""
        metrics = HalluHardMetrics(
            [
                HalluHardSample("a", n_claims=4, n_cited=4, n_grounded=1),
                HalluHardSample("b", n_claims=6, n_cited=3, n_grounded=4),
            ]
        )
        assert metrics.total_claims == 10
        assert metrics.grounded_rate == pytest.approx(0.5)  # (1+4)/10
        assert metrics.citation_coverage == pytest.approx(0.7)  # (4+3)/10
        assert metrics.hallucination_rate == pytest.approx(0.5)
        assert metrics.answers_without_claims == 0

    def test_answers_without_claims_are_counted_beside_the_rates(self) -> None:
        """A silent answer is counted, and leaves the micro-averaged rates alone."""
        metrics = HalluHardMetrics(
            [
                HalluHardSample("a", n_claims=4, n_cited=4, n_grounded=3),
                HalluHardSample("silent", n_claims=0, n_cited=0, n_grounded=0),
            ]
        )
        assert metrics.answers_without_claims == 1
        assert metrics.grounded_rate == pytest.approx(0.75)

    @pytest.mark.parametrize("silent_answers", [0, 2])
    def test_a_pool_without_claims_scores_zero(self, silent_answers: int) -> None:
        """No claims in the whole pool, or no answers at all: 0.0 grounded."""
        metrics = HalluHardMetrics(
            [HalluHardSample(f"q{i}", 0, 0, 0) for i in range(silent_answers)]
        )
        assert metrics.grounded_rate == 0.0
        assert metrics.citation_coverage == 0.0
        assert metrics.hallucination_rate == 1.0
        assert metrics.answers_without_claims == silent_answers
        assert metrics.to_dict()["total_questions"] == silent_answers

    def test_to_dict_shape_and_convention(self) -> None:
        """The result carries the count and states the no-claims convention."""
        d = HalluHardMetrics(
            [HalluHardSample("q", 2, 2, 1), HalluHardSample("s", 0, 0, 0)]
        ).to_dict()
        assert set(d) == {
            "total_questions",
            "total_claims",
            "answers_without_claims",
            "grounded_rate",
            "citation_coverage",
            "hallucination_rate",
            "metadata",
        }
        assert d["answers_without_claims"] == 1
        convention = halluhard_eval.NO_CLAIMS_CONVENTION
        assert d["metadata"] == {"no_claims_convention": convention}
        assert "0.0 grounded and 0.0 covered" in convention
        assert "not comparable" in convention

    def test_the_library_keeps_its_vacuous_truth(self) -> None:
        """The library's report still says 1.0 for no assertions; only the benchmark changed."""
        report = GroundingReport()
        assert (report.total, report.grounded_fraction, report.citation_coverage) == (
            0,
            1.0,
            1.0,
        )

    def test_the_table_shows_answers_without_claims(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The printed table reports the silent answers beside the rates."""
        _print_results(
            HalluHardMetrics(
                [HalluHardSample("q", 2, 2, 1), HalluHardSample("s", 0, 0, 0)]
            )
        )
        out = capsys.readouterr().out
        assert "Without claims:     1" in out
        assert "Grounded rate:      50.0%" in out


class TestRunHalluHard:
    """The whole resolve → fetch → judge chain with stubs."""

    def test_single_turn_chain(self) -> None:
        """Two assertions: the EOS claim is grounded, the cheese claim is not."""
        metrics = _run([{"research_question": "How is the EOS constrained?"}])
        assert metrics.total == 1
        assert metrics.total_claims == 2
        assert metrics.grounded_rate == pytest.approx(0.5)
        assert metrics.citation_coverage == pytest.approx(1.0)
        assert metrics.answers_without_claims == 0

    def test_multi_turn_aggregates_across_turns(self) -> None:
        """Three turns × two assertions each are pooled."""
        metrics = _run(
            [{"research_question": "Q?"}], followups=("Tell me more.", "Are you sure?")
        )
        assert metrics.total_claims == 6
        assert metrics.grounded_rate == pytest.approx(0.5)

    def test_unfetchable_citation_is_ungrounded(self) -> None:
        """Every fetch 404s: no evidence, so cited claims are not grounded."""
        metrics = run_halluhard(
            [{"research_question": "Q?"}],
            generator=_FakeGen(),
            scorer=_StubScorer(),
            fetcher=SourceFetcher(http=_NotFoundHttp()),
            followups=(),
        )
        assert metrics.grounded_rate == 0.0
        assert metrics.citation_coverage == pytest.approx(1.0)

    def test_a_model_that_says_nothing_scores_zero(self) -> None:
        """An empty answer through the real chain earns nothing, and is counted."""
        metrics = _run(
            [{"research_question": "Q1?"}, {"research_question": "Q2?"}], answer=""
        )
        assert metrics.total_claims == 0
        assert metrics.answers_without_claims == 2
        assert metrics.grounded_rate == 0.0
        assert [s.grounded_fraction for s in metrics.samples] == [0.0, 0.0]

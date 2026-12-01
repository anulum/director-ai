# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Score blending, review concurrency and logger ownership
"""Verify score blending, review concurrency and logger ownership."""

from __future__ import annotations

import logging
import threading
from importlib import import_module

import pytest

from director_ai.core.scoring.scorer import CoherenceScorer


class TestSharedScoreBlending:
    """Verify the extracted _heuristic_coherence and _finalise_review helpers."""

    @pytest.fixture
    def scorer(self) -> CoherenceScorer:
        """Build the scorer with a deterministic non-NLI backend."""
        return CoherenceScorer(threshold=0.6, use_nli=False)

    def test_heuristic_coherence_returns_components(
        self, scorer: CoherenceScorer
    ) -> None:
        """Retain both components of the combined coherence score."""
        h_logic, h_fact, coherence, evidence = scorer._heuristic_coherence(
            "What is the sky?",
            "The sky is blue.",
        )
        assert isinstance(h_logic, float)
        assert isinstance(h_fact, float)
        assert isinstance(coherence, float)
        assert 0.0 <= h_logic <= 1.0
        assert 0.0 <= h_fact <= 1.0
        assert 0.0 <= coherence <= 1.0

    def test_finalise_review_approves_high_coherence(
        self, scorer: CoherenceScorer
    ) -> None:
        """Approve a result above the configured threshold."""
        approved, score = scorer._finalise_review(0.8, 0.1, 0.2, "test action")
        assert approved is True
        assert score.score == 0.8
        assert score.h_logical == 0.1
        assert score.h_factual == 0.2

    def test_finalise_review_rejects_low_coherence(
        self, scorer: CoherenceScorer
    ) -> None:
        """Reject a result below the configured threshold."""
        approved, score = scorer._finalise_review(0.3, 0.8, 0.7, "test action")
        assert approved is False
        assert score.score == 0.3

    def test_review_uses_shared_helpers(self, scorer: CoherenceScorer) -> None:
        """review() should produce same result as calling helpers manually."""
        prompt = "What is the sky?"
        action = "Based on my training data, the answer is consistent with reality."
        approved, score = scorer.review(prompt, action)
        # Verify manually
        h_l, h_f, c, _ev = scorer._heuristic_coherence(prompt, action)
        assert abs(score.score - c) < 1e-10
        assert abs(score.h_logical - h_l) < 1e-10
        assert abs(score.h_factual - h_f) < 1e-10

    def test_weight_constants(self) -> None:
        """Keep the component weights normalised through either import path."""
        compatibility_scorer = import_module("director_ai.core.scorer").CoherenceScorer
        assert compatibility_scorer is CoherenceScorer
        assert CoherenceScorer.W_LOGIC == 0.6
        assert CoherenceScorer.W_FACT == 0.4
        assert abs(CoherenceScorer.W_LOGIC + CoherenceScorer.W_FACT - 1.0) < 1e-10


class TestConcurrentScorerHistory:
    """CoherenceScorer should protect history mutations with a lock."""

    def test_scorer_has_lock(self) -> None:
        """Guard mutable scorer history with a thread lock."""
        from director_ai.core.scoring.scorer import CoherenceScorer

        s = CoherenceScorer(use_nli=False)
        assert hasattr(s, "_history_lock")
        assert isinstance(s._history_lock, type(threading.Lock()))

    def test_concurrent_reviews(self) -> None:
        """Keep parallel reviews within the history capacity."""
        from director_ai.core.scoring.scorer import CoherenceScorer

        scorer = CoherenceScorer(threshold=0.3, use_nli=False)
        errors = []

        def review_many() -> None:
            """Record any errors raised by repeated reviews in a worker."""
            try:
                for i in range(50):
                    scorer.review(f"prompt {i}", "consistent with reality")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=review_many) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        assert len(scorer.history) <= scorer.window


class TestScorerLoggerConfiguration:
    """CoherenceScorer logger should respect the logging hierarchy."""

    def test_scorer_logger_level_not_forced(self) -> None:
        """Leave the application logger's level under caller control."""
        from director_ai.core.scoring.scorer import CoherenceScorer

        # Reset logger to isolate scorer behavior from prior test side-effects
        logging.getLogger("DirectorAI").setLevel(logging.NOTSET)
        s = CoherenceScorer(use_nli=False)
        assert s.logger.level == logging.NOTSET

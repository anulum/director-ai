# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — NLI model availability and score contracts
"""Verify NLI model availability and score contracts."""

from __future__ import annotations

import pytest


class TestNliModelAvailability:
    """NLI scorer should raise RuntimeError (not AssertionError) when model is None."""

    def test_nli_scorer_no_model_raises_runtime_error(self) -> None:
        """Report model absence when NLI has no fallback."""
        from director_ai.core.nli import NLIScorer

        scorer = NLIScorer(use_model=False)
        with pytest.raises(RuntimeError, match="NLI model not loaded"):
            scorer._model_score("premise", "hypothesis")

    def test_nli_scorer_heuristic_fallback(self) -> None:
        """Return a usable score when heuristics are enabled."""
        from director_ai.core.nli import NLIScorer

        scorer = NLIScorer(use_model=False)
        result = scorer.score("The sky is blue", "consistent with reality")
        assert 0.0 <= result <= 1.0

    def test_nli_scorer_batch(self) -> None:
        """Return one score for each supplied request."""
        from director_ai.core.nli import NLIScorer

        scorer = NLIScorer(use_model=False)
        results = scorer.score_batch(
            [
                ("a", "consistent with reality"),
                ("b", "opposite is true"),
            ],
        )
        assert len(results) == 2
        assert results[0] < results[1]

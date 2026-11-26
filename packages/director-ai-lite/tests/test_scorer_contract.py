# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Director-Lite injected scorer contract
"""An injected scorer is checked, and a broken score halts the stream."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from director_ai_lite import StreamGuard, guard

_FACTS = {"fr": "Paris is the capital of France."}


@dataclass(frozen=True)
class _Score:
    """A score object with a ``score``, like the full package's."""

    score: object


class _FixedScorer:
    """A scorer that gives every prefix the same score object."""

    def __init__(self, score: object) -> None:
        """Keep the score object returned by every review."""
        self._score = score

    def review(self, prompt: str, text: str) -> tuple[object, object]:
        """Return no decision and the fixed score object."""
        return None, self._score


class _NotCallable:
    """A scorer whose ``review`` is a plain attribute."""

    review = "not a method"


@pytest.mark.parametrize(
    "scorer",
    [object(), _NotCallable(), "scorer"],
    ids=["object", "not-callable", "string"],
)
def test_a_scorer_without_a_callable_review_is_refused_when_built(
    scorer: object,
) -> None:
    """The class and the one-call front door both check the scorer."""
    with pytest.raises(TypeError, match="callable review"):
        StreamGuard(_FACTS, scorer=scorer)
    with pytest.raises(TypeError, match="callable review"):
        guard(["Paris"], facts=_FACTS, scorer=scorer)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
    ids=["nan", "inf", "minus-inf"],
)
def test_a_non_finite_score_halts_the_stream(value: float) -> None:
    """A broken scorer halts at the first token instead of passing the stream."""
    result = guard(
        ["fully ", "grounded ", "Paris"],
        facts=_FACTS,
        scorer=_FixedScorer(_Score(value)),
    )

    assert result.halted is True
    assert result.halt_index == 0
    assert result.output == ""
    assert "non-finite coherence" in result.halt_reason


@pytest.mark.parametrize(
    "score",
    [_Score(True), _Score("0.9"), _Score(None), object()],
    ids=["bool", "numeric-string", "none", "no-score-attribute"],
)
def test_a_score_that_is_no_real_number_is_refused(score: object) -> None:
    """A score object without an int or float ``score`` raises ``TypeError``."""
    with pytest.raises(TypeError, match="score"):
        guard(["Paris"], facts=_FACTS, scorer=_FixedScorer(score))


@pytest.mark.parametrize(
    ("value", "halted"),
    [(1, False), (0.9, False), (0, True), (0.1, True)],
    ids=["int-high", "float-high", "int-low", "float-low"],
)
def test_a_real_score_is_compared_with_the_threshold(
    value: float, halted: bool
) -> None:
    """An int or a float score decides the halt against the threshold."""
    result = guard(["Paris"], facts=_FACTS, scorer=_FixedScorer(_Score(value)))

    assert result.halted is halted
    assert result.coherence_history == [float(value)]

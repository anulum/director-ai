# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — the CI gate keeps only finite real scores
"""A case's score in the CI gate is a finite real number or ``None``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

import pytest

from director_ai.ci_gate import EvalCase, GateReport, GateThresholds, run_eval_gate


@dataclass(frozen=True)
class _Score:
    """A score object with a ``score`` attribute, like ``CoherenceScore``."""

    score: object


class _FixedScorer:
    """Approve every case and return the same raw score for each."""

    def __init__(self, raw: object) -> None:
        """Keep ``raw`` as the score of every review."""
        self._raw = raw

    def review(self, prompt: str, response: str) -> tuple[bool, object]:
        """Approve the response and return the fixed raw score."""
        return True, self._raw


class _ScoreByResponse:
    """Approve every case and return the raw score named by its response."""

    def __init__(self, scores: dict[str, object]) -> None:
        """Map each response text to the raw score it gets."""
        self._scores = scores

    def review(self, prompt: str, response: str) -> tuple[bool, object]:
        """Approve the response and return its raw score."""
        return True, self._scores[response]


class _FloatRaises:
    """A number whose conversion to float fails with ``error``."""

    def __init__(self, error: type[Exception]) -> None:
        """Keep the error that ``__float__`` raises."""
        self._error = error

    def __float__(self) -> float:
        """Fail the conversion."""
        raise self._error("no float for this score")


def _report(raw: object) -> GateReport:
    """Run the gate over one approved case whose scorer returns ``raw``."""
    case = EvalCase(prompt="p", response="r", expected="approve", case_id="1")
    return run_eval_gate([case], _FixedScorer(raw), GateThresholds())


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (0.42, 0.42),
        (1, 1.0),
        (0, 0.0),
        (Fraction(1, 4), 0.25),
        (Decimal("0.5"), 0.5),
        (_Score(0.9), 0.9),
        (_Score(3), 3.0),
    ],
    ids=["float", "int", "zero", "fraction", "decimal", "score-object", "score-int"],
)
def test_a_finite_real_score_is_kept(raw: object, expected: float) -> None:
    """A finite real number, bare or as ``.score``, is the case's score."""
    score = _report(raw).outcomes[0].score

    assert score == expected
    assert isinstance(score, float)


@pytest.mark.parametrize(
    "raw",
    [
        True,
        False,
        "0.7",
        "nan",
        float("nan"),
        float("inf"),
        float("-inf"),
        10**400,
        None,
        object(),
        _Score(True),
        _Score(float("nan")),
        _Score("0.7"),
        _FloatRaises(ValueError),
        _FloatRaises(TypeError),
    ],
    ids=[
        "true",
        "false",
        "numeric-string",
        "nan-string",
        "nan",
        "inf",
        "minus-inf",
        "int-too-large",
        "none",
        "object",
        "score-bool",
        "score-nan",
        "score-string",
        "float-raises-value-error",
        "float-raises-type-error",
    ],
)
def test_a_score_that_is_no_finite_real_number_is_none(raw: object) -> None:
    """A bool, a string, NaN, infinity or an unconvertible value gives no score."""
    report = _report(raw)

    assert report.outcomes[0].score is None
    assert report.ece is None
    assert report.brier is None


def test_the_report_is_strict_json_for_non_finite_scores() -> None:
    """NaN and infinite scores never reach the JSON report."""
    cases = [
        EvalCase(prompt="p", response=name, expected="approve", case_id=name)
        for name in ("nan", "inf", "real")
    ]
    scorer = _ScoreByResponse({"nan": float("nan"), "inf": float("inf"), "real": 0.75})

    report = run_eval_gate(cases, scorer, GateThresholds())
    written = json.dumps(report.to_dict(), allow_nan=False)

    scores = {row["case_id"]: row["score"] for row in json.loads(written)["outcomes"]}
    assert scores == {"nan": None, "inf": None, "real": 0.75}


def test_calibration_uses_only_the_real_scores() -> None:
    """A NaN score is left out of ECE and Brier instead of counting as 0."""
    cases = [
        EvalCase(prompt="p", response=name, expected="approve", case_id=name)
        for name in ("sure", "broken")
    ]
    scorer = _ScoreByResponse({"sure": 1.0, "broken": float("nan")})

    report = run_eval_gate(cases, scorer, GateThresholds())

    assert report.brier == pytest.approx(0.0)
    assert report.ece == pytest.approx(0.0)

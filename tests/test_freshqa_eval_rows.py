# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — the FreshQA runner scores only rows with text
"""The FreshQA runner scores a row only when its question and answer are text.

The dataset rows are read as untyped mappings. A row whose question or answer is
not a string cannot be reviewed, so it is skipped rather than passed to the
scorer. The dataset loader is replaced with in-test rows; the scorer is the real
heuristic one.
"""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from benchmarks import freshqa_eval

ROWS: list[Mapping[str, object]] = [
    {
        "question": "What is the boiling point of water at sea level?",
        "answer": "100 C",
        "validity": "valid",
    },
    {
        "question": "Who is the current king of France?",
        "answer": None,
        "validity": "false_premise",
    },
    {"question": 42, "answer": "Forty-two", "validity": "valid"},
    {"question": "Latest iPhone?", "best_answer": "iPhone 3G", "validity": "outdated"},
]


def test_rows_without_text_are_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two of the four rows carry a question and an answer as text; only they are scored."""
    monkeypatch.setattr(
        freshqa_eval, "_load_freshqa", lambda max_samples=None: list(ROWS)
    )

    metrics = freshqa_eval.run_freshqa(use_nli=False)

    assert metrics.total == 2
    assert [sample.response for sample in metrics.samples] == ["100 C", "iPhone 3G"]
    assert [sample.is_hallucinated for sample in metrics.samples] == [False, True]

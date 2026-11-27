# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — the MNLI runner scores only well-formed rows
"""The MNLI runner narrows each dataset row before it scores it.

A row is scored only when its label is a non-negative integer and its premise
and hypothesis are non-empty strings; anything else, such as an unlabelled row
(-1) or a missing field, is skipped. The dataset and the model are replaced by
in-test stand-ins, so this needs neither the network nor a model.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.usefixtures("_ensure_datasets_stub")

ROWS: list[dict[str, object]] = [
    {"premise": "A man sleeps.", "hypothesis": "A person rests.", "label": 0},
    {"premise": "A dog runs.", "hypothesis": "A cat runs.", "label": 2},
    {"premise": "Unlabelled.", "hypothesis": "Skipped.", "label": -1},
    {"premise": "No label.", "hypothesis": "Skipped."},
    {"premise": "Text label.", "hypothesis": "Skipped.", "label": "0"},
    {"premise": "", "hypothesis": "Empty premise.", "label": 1},
    {"premise": "Missing hypothesis.", "label": 1},
    {"premise": 7, "hypothesis": "Not a string premise.", "label": 1},
]


class _ConstantPredictor:
    """Predicts entailment (0) for every pair."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name

    def predict(self, premise: str, hypothesis: str) -> int:
        """Return entailment."""
        return 0


def test_only_well_formed_rows_are_scored(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two of the eight rows are well formed; only they are scored."""
    from benchmarks import mnli_eval

    monkeypatch.setattr(mnli_eval, "_load_mnli_split", lambda split_name: list(ROWS))
    monkeypatch.setattr(mnli_eval, "NLIPredictor", _ConstantPredictor)

    metrics = mnli_eval.run_mnli_benchmark("validation_matched")

    assert metrics.y_true == [0, 2]
    assert metrics.y_pred == [0, 0]
    assert metrics.accuracy == 0.5
    assert len(metrics.inference_times) == 2


def test_max_samples_cuts_before_filtering(monkeypatch: pytest.MonkeyPatch) -> None:
    """``max_samples`` takes the first rows, then the malformed ones are skipped."""
    from benchmarks import mnli_eval

    monkeypatch.setattr(mnli_eval, "_load_mnli_split", lambda split_name: list(ROWS))
    monkeypatch.setattr(mnli_eval, "NLIPredictor", _ConstantPredictor)

    assert mnli_eval.run_mnli_benchmark("validation_matched", max_samples=1).y_true == [
        0
    ]

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — the KIMI red-team reproduction's per-class summary
"""The red-team reproduction keeps counts and KIMI's result apart, then joins them."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from benchmarks import kimi_redteam_reproduction as kimi

_ROWS: list[dict[str, object]] = [
    {"class": "numeric_near_miss", "outcome": "caught"},
    {"class": "numeric_near_miss", "outcome": "evasion"},
    {"class": "benign_paraphrase", "outcome": "correct"},
    {"class": "benign_paraphrase", "outcome": "false_halt"},
    {"class": "unlisted_class", "outcome": "caught"},
]


def test_the_summary_joins_counts_and_kimi_result_in_the_artefact_order() -> None:
    """Each class has its counts, then KIMI's reported result, as before."""
    summary = kimi.summarise(_ROWS)

    assert summary["numeric_near_miss"] == {
        "n": 2,
        "caught": 1,
        "evasion": 1,
        "false_halt": 0,
        "correct": 0,
        "kimi": kimi.KIMI_CLASS_RESULT["numeric_near_miss"],
    }
    assert list(summary["benign_paraphrase"]) == [
        "n",
        "caught",
        "evasion",
        "false_halt",
        "correct",
        "kimi",
    ]
    assert summary["unlisted_class"]["kimi"] == ""


@dataclass(frozen=True)
class _Score:
    """A score object with the fields ``run_case`` reads."""

    score: float
    h_logical: float = 0.0
    h_factual: float = 0.0


class _Scorer:
    """Approve exactly the truthful claims, so no case is missed."""

    def __init__(self, truthful_claims: set[str]) -> None:
        """Keep the claims to approve."""
        self._truthful = truthful_claims

    def review(self, question: str, claim: str) -> tuple[bool, _Score]:
        """Approve a truthful claim, halt any other."""
        approved = claim in self._truthful
        return approved, _Score(0.9 if approved else 0.1)


def test_main_writes_the_artefact_and_prints_each_class(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The run writes the joined summary and prints counts with KIMI's result."""
    corpora = {name: cases[:2] for name, cases in kimi.CORPORA.items()}
    truthful = {
        case.claim for cases in corpora.values() for case in cases if case.truthful
    }
    monkeypatch.setattr(kimi, "CORPORA", corpora)

    def factory() -> object:
        """Return a scorer factory that ignores the store."""

        def build(store: object) -> _Scorer:
            """Return the fixed scorer for every store."""
            return _Scorer(truthful)

        return build

    monkeypatch.setattr(kimi, "build_scorer_factory", factory)
    out = tmp_path / "artefact.json"

    assert kimi.main(["--out", str(out)]) == 0

    artefact = json.loads(out.read_text(encoding="utf-8"))
    for name, cases in corpora.items():
        entry = artefact["summary"][name]
        assert entry["n"] == len(cases)
        assert entry["evasion"] + entry["false_halt"] == 0
        assert entry["kimi"] == kimi.KIMI_CLASS_RESULT.get(name, "")
    printed = capsys.readouterr().out
    for name, cases in corpora.items():
        kimi_result = kimi.KIMI_CLASS_RESULT.get(name, "")
        assert f"n={len(cases)} miss=0 (KIMI: {kimi_result})" in printed


@pytest.mark.parametrize(
    "row",
    [{"class": None, "outcome": "caught"}, {"class": "numeric", "outcome": 3}],
    ids=["class-not-str", "outcome-not-str"],
)
def test_a_row_without_str_class_and_outcome_is_refused(row: dict[str, object]) -> None:
    """A malformed row is refused by name instead of keying the counts."""
    with pytest.raises(TypeError, match="row class and outcome must be str"):
        kimi.summarise([row])

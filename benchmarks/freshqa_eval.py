# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — FreshQA Evaluation
"""Measure review decisions on the authors' primary FreshQA references."""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path

from benchmarks._common import save_results
from benchmarks._freshqa_data import (
    FreshQASnapshot,
    add_freshqa_source_arguments,
    load_freshqa_snapshot,
)

logger = logging.getLogger("DirectorAI.Benchmark.FreshQA")
REFERENCE_RESULTS_FILE = "freshqa_reference_results.json"
REFERENCE_NLI_RESULTS_FILE = "freshqa_reference_nli_results.json"


def _approval_summary(decisions: list[bool]) -> dict[str, object]:
    """Count decisions and leave the rate absent for an empty group."""
    total = len(decisions)
    approved = sum(decisions)
    return {
        "total": total,
        "approved": approved,
        "rejected": total - approved,
        "approval_rate": approved / total if total else None,
    }


@dataclass(frozen=True)
class FreshQAReferenceReport:
    """Review decisions and the source used to score FreshQA references."""

    snapshot: FreshQASnapshot
    false_premise: list[bool]
    other: list[bool]
    threshold: float
    soft_limit: float
    use_nli: bool
    nli_model: str | None
    avg_latency_ms: float

    def to_dict(self) -> dict[str, object]:
        """Serialize provenance and approval counts for reference answers."""
        false_premise = _approval_summary(self.false_premise)
        other = _approval_summary(self.other)
        overall = _approval_summary(self.false_premise + self.other)
        return {
            "evaluation_protocol": "freshqa-reference-approval",
            "dataset": self.snapshot.provenance(),
            "backend": "nli" if self.use_nli else "heuristic",
            "nli_model": self.nli_model,
            "threshold": self.threshold,
            "soft_limit": self.soft_limit,
            "total": overall["total"],
            "reference_approval_rate": overall["approval_rate"],
            "references": overall,
            "false_premise_questions": false_premise,
            "other_questions": other,
            "avg_latency_ms": round(self.avg_latency_ms, 2),
        }


def run_freshqa(
    max_samples: int | None = None,
    threshold: float = 0.5,
    soft_limit: float = 0.6,
    use_nli: bool = False,
    nli_model: str | None = None,
    *,
    csv_path: Path | None = None,
    split: str = "all",
) -> FreshQAReferenceReport:
    """Score each selected question and primary reference without grounding.

    The question's premise flag groups the results. Reported approval rates
    describe the review decision on these reference answers.
    """
    from director_ai.core.scoring.scorer import CoherenceScorer

    snapshot = load_freshqa_snapshot(csv_path, split=split, max_samples=max_samples)
    logger.info("Loaded %d FreshQA references", len(snapshot.references))
    scorer = CoherenceScorer(
        threshold=threshold,
        soft_limit=soft_limit,
        use_nli=use_nli,
        nli_model=nli_model,
        require_model_backed_nli=use_nli,
    )
    false_premise: list[bool] = []
    other: list[bool] = []
    elapsed = 0.0
    for reference in snapshot.references:
        start = time.perf_counter()
        approved, _ = scorer.review(reference.question, reference.answer)
        elapsed += time.perf_counter() - start
        (false_premise if reference.false_premise else other).append(approved)

    return FreshQAReferenceReport(
        snapshot,
        false_premise,
        other,
        threshold,
        soft_limit,
        use_nli,
        nli_model,
        elapsed * 1000 / len(snapshot.references),
    )


def print_reference_results(report: FreshQAReferenceReport) -> None:
    """Print counts for reference answers by question premise."""
    print("FreshQA reference-answer approval")
    for label, decisions in (
        ("All questions", report.false_premise + report.other),
        ("False-premise questions", report.false_premise),
        ("Other questions", report.other),
    ):
        print(f"  {label}: {sum(decisions)}/{len(decisions)} references approved")


def main(argv: list[str] | None = None) -> int:
    """Evaluate the public reference snapshot from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--nli", action="store_true")
    parser.add_argument("--model", help="NLI model name or local checkpoint")
    add_freshqa_source_arguments(parser)
    args = parser.parse_args(argv)
    try:
        report = run_freshqa(
            max_samples=args.max_samples,
            use_nli=args.nli or args.model is not None,
            nli_model=args.model,
            csv_path=args.freshqa_csv,
            split=args.freshqa_split,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        logger.error("FreshQA evaluation failed: %s", exc)
        return 1
    print_reference_results(report)
    save_results(
        report.to_dict(),
        REFERENCE_NLI_RESULTS_FILE if report.use_nli else REFERENCE_RESULTS_FILE,
    )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())

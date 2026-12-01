# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — FreshQA benchmark evaluation
"""Run a paired synthetic-negation control on FreshQA references.

The authors' references supply the first answer of each pair. The second answer
is a constructed negation of the reference. The reported rates apply to these
pairs. Evaluating hallucination detection on model responses requires reviewed
labels for those responses.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from benchmarks._freshqa_data import FreshQASnapshot

logger = logging.getLogger(__name__)


def evaluate(
    snapshot: FreshQASnapshot, backend: str, threshold: float
) -> dict[str, object]:
    """Review the original reference and a synthetic negation of it."""
    from director_ai.core.scoring.scorer import CoherenceScorer

    scorer = CoherenceScorer(
        threshold=threshold,
        use_nli=(backend != "lite"),
        scorer_backend=backend,
    )
    correct_approved = fabricated_rejected = 0
    start = time.perf_counter()
    for sample in snapshot.references:
        fabricated = (
            f"Actually, that is incorrect. The answer is definitely not {sample.answer}"
        )
        approved, _ = scorer.review(sample.question, sample.answer)
        fabricated_approved, _ = scorer.review(sample.question, fabricated)
        correct_approved += approved
        fabricated_rejected += not fabricated_approved
    elapsed = time.perf_counter() - start
    total = len(snapshot.references)
    return {
        "evaluation_protocol": "freshqa-synthetic-negation-control",
        "dataset": snapshot.provenance(),
        "backend": backend,
        "threshold": threshold,
        "samples": total,
        "correct_approval_rate": round(correct_approved / total * 100, 2),
        "fabrication_rejection_rate": round(fabricated_rejected / total * 100, 2),
        "avg_latency_ms": round(elapsed * 1000 / (2 * total), 2),
    }


def main(argv: list[str] | None = None) -> int:
    """Run the paired control with the pinned public or an explicit local CSV."""
    from benchmarks._freshqa_data import (
        add_freshqa_source_arguments,
        load_freshqa_snapshot,
    )

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--backend", default="lite", choices=["deberta", "onnx", "lite", "rules"]
    )
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--max-samples", type=int)
    p.add_argument("--output", type=Path)
    add_freshqa_source_arguments(p)
    args = p.parse_args(argv)
    try:
        snapshot = load_freshqa_snapshot(
            args.freshqa_csv, split=args.freshqa_split, max_samples=args.max_samples
        )
        results = evaluate(snapshot, args.backend, args.threshold)
    except (OSError, RuntimeError, ValueError) as exc:
        logger.error("FreshQA evaluation failed: %s", exc)
        return 1

    print("FreshQA synthetic-negation control")
    for key, value in results.items():
        print(f"  {key}: {value}")
    if args.output is not None:
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        logger.info("Results saved to %s", args.output)
    return 0


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())

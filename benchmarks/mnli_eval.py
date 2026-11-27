# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — MNLI Benchmark (Held-Out NLI Regression Test)

"""Evaluate NLI model on MNLI validation sets (matched + mismatched).

MNLI was NOT in our fine-tuning dataset. This is a pure held-out
regression test: fine-tuning for hallucination detection should not
degrade general-purpose NLI performance.

Published baselines (DeBERTa-v3-base-mnli-fever-anli):
  matched: ~90.5% acc, mismatched: ~90.1% acc

Usage::

    python -m benchmarks.mnli_eval 500
    python -m benchmarks.mnli_eval --model training/output/deberta-v3-base-hallucination
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping

import pytest
from datasets import load_dataset

from benchmarks._common import (
    NLIMetrics,
    NLIPredictor,
    add_common_args,
    print_nli_metrics,
    save_results,
)

logger = logging.getLogger("DirectorAI.Benchmark.MNLI")

# MNLI uses string labels in HuggingFace datasets
_LABEL_MAP = {"entailment": 0, "neutral": 1, "contradiction": 2}


def _load_mnli_split(split_name: str) -> list[Mapping[str, object]]:
    """Load MNLI validation split from HuggingFace."""
    logger.info("Loading MNLI %s ...", split_name)
    ds = load_dataset("nyu-mll/multi_nli", split=split_name)
    return list(ds)


def run_mnli_benchmark(
    split: str = "validation_matched",
    max_samples: int | None = None,
    model_name: str | None = None,
) -> NLIMetrics:
    """Score the NLI model on an MNLI split and return its metrics.

    Rows without a premise, a hypothesis or a non-negative integer label are
    skipped.
    """
    predictor = NLIPredictor(model_name=model_name)
    rows = _load_mnli_split(split)
    if max_samples:
        rows = rows[:max_samples]

    metrics = NLIMetrics()
    for row in rows:
        premise = row.get("premise", "")
        hypothesis = row.get("hypothesis", "")
        label = row.get("label")
        if (
            not isinstance(label, int)
            or label < 0
            or not isinstance(premise, str)
            or not isinstance(hypothesis, str)
            or not premise
            or not hypothesis
        ):
            continue

        t0 = time.perf_counter()
        pred = predictor.predict(premise, hypothesis)
        metrics.inference_times.append(time.perf_counter() - t0)
        metrics.y_true.append(label)
        metrics.y_pred.append(pred)

    return metrics


# ── Pytest ─────────────────────────────────────────────────────────


@pytest.mark.slow
def test_mnli_matched_sample() -> None:
    """Matched accuracy on 200 samples stays above 60%."""
    m = run_mnli_benchmark("validation_matched", max_samples=200)
    print_nli_metrics(m, "MNLI Matched (200 sample)")
    assert m.accuracy > 0.60, (
        f"MNLI accuracy {m.accuracy:.1%} below 60% — possible regression"
    )


@pytest.mark.slow
def test_mnli_mismatched_sample() -> None:
    """Mismatched accuracy on 200 samples stays above 60%."""
    m = run_mnli_benchmark("validation_mismatched", max_samples=200)
    print_nli_metrics(m, "MNLI Mismatched (200 sample)")
    assert m.accuracy > 0.60


# ── CLI ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="MNLI NLI regression benchmark")
    add_common_args(parser)
    parser.add_argument(
        "--split",
        choices=["matched", "mismatched", "both"],
        default="both",
    )
    args = parser.parse_args()

    results: dict[str, object] = {"benchmark": "MNLI"}
    splits = (
        ["validation_matched", "validation_mismatched"]
        if args.split == "both"
        else [f"validation_{args.split}"]
    )

    for split in splits:
        m = run_mnli_benchmark(
            split,
            max_samples=args.max_samples,
            model_name=args.model,
        )
        label = split.replace("validation_", "")
        print_nli_metrics(m, f"MNLI {label}")
        results[label] = m.to_dict()

    save_results(results, "mnli_results.json")

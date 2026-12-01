# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — RAGTruth + FreshQA Benchmarks (fixed loaders)

#!/usr/bin/env python3
"""RAGTruth and FreshQA with corrected dataset sources.

- RAGTruth: wandb/RAGTruth-processed (HuggingFace)
  Fields: context, query, output, hallucination_labels_processed
- FreshQA: pinned public reference CSV, with question premise groups.
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("CloudBench")


def _gpu_info() -> dict[str, object]:
    """Report the available CUDA device."""
    import torch

    if not torch.cuda.is_available():
        return {"gpu": "none", "cuda": False}
    return {
        "gpu": torch.cuda.get_device_name(0),
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1),
        "cuda": True,
        "torch": torch.__version__,
    }


def bench_ragtruth_nli() -> None:
    """Evaluate model responses against their RAGTruth context."""
    from datasets import load_dataset

    from benchmarks._common import save_results
    from benchmarks._ragtruth_freshqa_artifacts import (
        RAGTRUTH_GROUNDED_PROTOCOL,
        RAGTRUTH_GROUNDED_RESULTS_FILE,
    )
    from benchmarks.e2e_eval import E2EMetrics, E2ESample, print_e2e_results
    from director_ai.core.retrieval.vector_store import VectorGroundTruthStore
    from director_ai.core.scoring.scorer import CoherenceScorer

    logger.info("=== RAGTruth (NLI, wandb/RAGTruth-processed) ===")
    ds = load_dataset("wandb/RAGTruth-processed", split="test")
    items = list(ds)
    logger.info("Loaded %d RAGTruth samples", len(items))

    scorer = CoherenceScorer(
        threshold=0.5,
        soft_limit=0.6,
        use_nli=True,
        nli_model=os.environ.get("DIRECTOR_NLI_MODEL"),
    )

    metrics = E2EMetrics()
    for i, item in enumerate(items):
        context = item.get("context", "")
        question = item.get("query", "")
        response = item.get("output", "")

        labels_raw = item.get("hallucination_labels_processed", "{}")
        if isinstance(labels_raw, str):
            labels = ast.literal_eval(labels_raw)
        else:
            labels = labels_raw
        is_hallucinated = (labels.get("evident_conflict", 0) > 0) or (
            labels.get("baseless_info", 0) > 0
        )

        if not response:
            continue

        store = VectorGroundTruthStore()
        scorer.ground_truth_store = store
        if context:
            store.ingest([context])

        t0 = time.perf_counter()
        approved, score = scorer.review(question or response, response)
        elapsed = time.perf_counter() - t0

        sample = E2ESample(
            task="ragtruth",
            context=context[:200] if context else "",
            response=response[:200],
            is_hallucinated=is_hallucinated,
            approved=approved,
            coherence_score=score.score,
            latency_ms=elapsed * 1000,
        )
        metrics.samples.append(sample)

        if (i + 1) % 100 == 0:
            logger.info(
                "RAGTruth progress: %d/%d (catch=%.1f%%)",
                i + 1,
                len(items),
                metrics.catch_rate * 100,
            )

    print_e2e_results(metrics)
    result = {
        "benchmark": RAGTRUTH_GROUNDED_PROTOCOL,
        **metrics.to_dict(),
        "hw": _gpu_info(),
    }
    save_results(result, RAGTRUTH_GROUNDED_RESULTS_FILE)


def bench_freshqa_nli(
    *,
    csv_path: Path | None = None,
    split: str = "all",
    max_samples: int | None = None,
) -> None:
    """Use the shared model-backed FreshQA reference-answer stage."""
    from benchmarks.run_cloud_benchmarks import bench_freshqa

    bench_freshqa(csv_path=csv_path, split=split, max_samples=max_samples)


def main(argv: list[str] | None = None) -> None:
    """Run grounded RAGTruth followed by the selected FreshQA references."""
    from benchmarks._freshqa_data import add_freshqa_source_arguments

    parser = argparse.ArgumentParser(description=__doc__)
    add_freshqa_source_arguments(parser)
    parser.add_argument("--max-samples", type=int, help="Limit FreshQA references")
    args = parser.parse_args(argv)
    logger.info("GPU: %s", json.dumps(_gpu_info()))
    bench_ragtruth_nli()
    bench_freshqa_nli(
        csv_path=args.freshqa_csv,
        split=args.freshqa_split,
        max_samples=args.max_samples,
    )
    logger.info("=== RAGTruth + FreshQA DONE ===")


if __name__ == "__main__":
    main()

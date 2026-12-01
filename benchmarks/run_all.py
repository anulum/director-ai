# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Run All Benchmarks & Generate Comparison Table

r"""Run the complete held-out benchmark suite and produce a comparison table.

Runs each model against: MNLI, ANLI R1/R2/R3, FEVER dev, VitaminC dev,
PAWS, and false-positive rate on clean RAG data.

Usage::

    # Compare baseline vs fine-tuned
    python -m benchmarks.run_all \
        --models baseline=MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli \
                 finetuned=training/output/deberta-v3-base-hallucination \
        --max-samples 500

    # Single model, all benchmarks
    python -m benchmarks.run_all --max-samples 300
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from collections.abc import Mapping
from pathlib import Path

from benchmarks._common import save_results
from benchmarks._freshqa_data import add_freshqa_source_arguments
from benchmarks.freshqa_eval import run_freshqa

logger = logging.getLogger("DirectorAI.Benchmark.RunAll")


def _run_suite(
    model_name: str | None,
    max_samples: int | None,
    *,
    freshqa_csv: Path | None = None,
    freshqa_split: str = "all",
    freshqa_only: bool = False,
) -> dict[str, object]:
    """Run every benchmark for one model and return its results by benchmark."""
    results: dict[str, object] = {"model": model_name or "default"}
    t_total = time.time()
    logger.info("=== FreshQA reference answers ===")
    results["freshqa"] = run_freshqa(
        max_samples=max_samples,
        use_nli=model_name is not None,
        nli_model=model_name,
        csv_path=freshqa_csv,
        split=freshqa_split,
    ).to_dict()
    if freshqa_only:
        results["total_time_seconds"] = round(time.time() - t_total, 1)
        return results

    from benchmarks.anli_eval import run_anli_benchmark
    from benchmarks.falsepositive_eval import run_falsepositive_benchmark
    from benchmarks.fever_eval import run_fever_benchmark
    from benchmarks.mnli_eval import run_mnli_benchmark
    from benchmarks.paws_eval import run_paws_benchmark
    from benchmarks.vitaminc_eval import run_vitaminc_benchmark

    # MNLI matched + mismatched
    for split in ["validation_matched", "validation_mismatched"]:
        label = split.replace("validation_", "mnli_")
        logger.info("=== %s ===", label)
        m = run_mnli_benchmark(split, max_samples=max_samples, model_name=model_name)
        results[label] = m.to_dict()

    # ANLI R1, R2, R3
    for rnd in ["r1", "r2", "r3"]:
        label = f"anli_{rnd}"
        logger.info("=== %s ===", label)
        m = run_anli_benchmark(
            rnd,
            "test",
            max_samples=max_samples,
            model_name=model_name,
        )
        results[label] = m.to_dict()

    # FEVER dev
    logger.info("=== fever_dev ===")
    m = run_fever_benchmark(max_samples=max_samples, model_name=model_name)
    results["fever_dev"] = m.to_dict()

    # VitaminC dev
    logger.info("=== vitaminc_dev ===")
    m = run_vitaminc_benchmark(
        "validation",
        max_samples=max_samples,
        model_name=model_name,
    )
    results["vitaminc_dev"] = m.to_dict()

    # PAWS
    logger.info("=== paws ===")
    paws = run_paws_benchmark(max_samples=max_samples, model_name=model_name)
    results["paws"] = paws.to_dict()

    # False-positive rate
    logger.info("=== false_positive ===")
    fp = run_falsepositive_benchmark(max_samples=max_samples, model_name=model_name)
    results["false_positive"] = fp.to_dict()

    # LLM-AggreFact (gated — skip if no HF_TOKEN)
    if os.environ.get("HF_TOKEN"):
        from benchmarks.aggrefact_eval import run_aggrefact_benchmark

        logger.info("=== aggrefact ===")
        af = run_aggrefact_benchmark(max_samples=max_samples, model_name=model_name)
        results["aggrefact"] = af.to_dict()
    else:
        logger.info("=== aggrefact === SKIPPED (no HF_TOKEN)")

    # RAGTruth (requires datasets)
    try:
        from benchmarks.ragtruth_eval import run_ragtruth

        logger.info("=== ragtruth ===")
        rt = run_ragtruth(max_samples=max_samples)
        results["ragtruth"] = rt.to_dict()
    except ImportError:
        logger.info("=== ragtruth === SKIPPED (missing datasets)")

    # SimpleQA factual grounding (requires datasets)
    try:
        from benchmarks.simpleqa_eval import run_simpleqa

        logger.info("=== simpleqa ===")
        sq = run_simpleqa(max_samples=max_samples, use_nli=model_name is not None)
        results["simpleqa"] = sq.to_dict()
    except ImportError:
        logger.info("=== simpleqa === SKIPPED (missing datasets)")

    results["total_time_seconds"] = round(time.time() - t_total, 1)
    return results


def _metric(results: Mapping[str, object], benchmark: str, metric: str) -> float | None:
    """Return one benchmark metric from a model's results, or None when absent.

    Parameters
    ----------
    results : Mapping[str, object]
        One model's results, as :func:`_run_suite` returns them.
    benchmark : str
        The benchmark's key, such as ``"fever_dev"``.
    metric : str
        The metric's key in that benchmark's entry, such as ``"macro_f1"``.

    Returns
    -------
    float or None
        The metric, or None when the benchmark or the metric is missing.

    Raises
    ------
    TypeError
        If the benchmark's entry is not a mapping, or the metric is not a number.
    """
    entry = results.get(benchmark)
    if entry is None:
        return None
    if not isinstance(entry, Mapping):
        raise TypeError(f"{benchmark} results are not a mapping: {entry!r}")
    value = entry.get(metric)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{benchmark}.{metric} is not a number: {value!r}")
    return float(value)


def _print_comparison_table(
    all_results: Mapping[str, Mapping[str, object]], *, freshqa_only: bool = False
) -> None:
    """Print a markdown table of each benchmark metric, one column per model."""
    benchmarks = [
        ("mnli_matched", "accuracy", "MNLI Matched Acc"),
        ("mnli_mismatched", "accuracy", "MNLI Mismatched Acc"),
        ("anli_r1", "accuracy", "ANLI R1 Acc"),
        ("anli_r2", "accuracy", "ANLI R2 Acc"),
        ("anli_r3", "accuracy", "ANLI R3 Acc"),
        ("fever_dev", "macro_f1", "FEVER Dev F1"),
        ("vitaminc_dev", "macro_f1", "VitaminC Dev F1"),
        ("paws", "accuracy", "PAWS Acc"),
        ("false_positive", "false_positive_rate", "FP Rate (lower=better)"),
        ("aggrefact", "avg_balanced_accuracy_pct", "AggreFact Bal Acc %"),
        ("ragtruth", "catch_rate", "RAGTruth Catch Rate"),
        ("ragtruth", "precision", "RAGTruth Precision"),
        ("ragtruth", "f1", "RAGTruth F1"),
        ("freshqa", "reference_approval_rate", "FreshQA Reference Approval"),
        ("simpleqa", "catch_rate", "SimpleQA Catch Rate"),
        ("simpleqa", "false_positive_rate", "SimpleQA FP Rate (lower=better)"),
        ("simpleqa", "f1", "SimpleQA F1"),
    ]

    if freshqa_only:
        benchmarks = [entry for entry in benchmarks if entry[0] == "freshqa"]
    models = list(all_results.keys())
    header = f"| {'Benchmark':<25} |" + "".join(f" {m:>15} |" for m in models)
    sep = f"|{'-' * 27}|" + "".join(f"{'-' * 17}|" for _ in models)

    print(f"\n{'=' * (28 + 18 * len(models))}")
    print("  Benchmark Comparison Table")
    print(f"{'=' * (28 + 18 * len(models))}")
    print(header)
    print(sep)

    for bm_key, metric_key, display_name in benchmarks:
        row = f"| {display_name:<25} |"
        for model in models:
            val = _metric(all_results[model], bm_key, metric_key)
            if val is not None:
                if metric_key == "false_positive_rate":
                    row += f" {val:>14.2%} |"
                else:
                    row += f" {val:>14.4f} |"
            else:
                row += f" {'—':>15} |"
        print(row)

    print(f"{'=' * (28 + 18 * len(models))}")


def main(argv: list[str] | None = None) -> int:
    """Run the comparison suite or only its FreshQA reference evaluation."""
    parser = argparse.ArgumentParser(description="Run all NLI benchmarks")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--freshqa-only", action="store_true")
    add_freshqa_source_arguments(parser)
    parser.add_argument(
        "--models",
        nargs="+",
        metavar="NAME=PATH",
        help="Model specs as name=path pairs (e.g., baseline=model_id)",
    )
    args = parser.parse_args(argv)

    model_specs: dict[str, str | None] = {}
    if args.models:
        for spec in args.models:
            if "=" in spec:
                name, path = spec.split("=", 1)
                model_specs[name] = path
            else:
                model_specs[spec] = spec
    else:
        model_specs = {"default": None}

    all_results = {}
    for name, path in model_specs.items():
        logger.info("\n\n########## Running benchmarks for: %s ##########\n", name)
        all_results[name] = _run_suite(
            path,
            args.max_samples,
            freshqa_csv=args.freshqa_csv,
            freshqa_split=args.freshqa_split,
            freshqa_only=args.freshqa_only,
        )

    _print_comparison_table(all_results, freshqa_only=args.freshqa_only)

    save_results(
        {
            "benchmark_suite": "freshqa" if args.freshqa_only else "all",
            "models": all_results,
        },
        "freshqa_reference_comparison.json"
        if args.freshqa_only
        else "benchmark_comparison.json",
    )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())

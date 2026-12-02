#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Lite Scorer v2 held-out evaluator
"""Evaluate Lite Scorer v2 held-out JSONL datasets and latency evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    from director_ai.core.scoring.distilled_scorer import (
        DistilledNLIBackend,
        OnnxArtifactEvidence,
    )


class SupportsScore(Protocol):
    """Protocol for scorer backends that return supportedness probabilities."""

    def score(self, premise: str, hypothesis: str) -> float:
        """Return ``P(supported)`` for a premise/hypothesis pair."""
        ...


@dataclass(frozen=True)
class EvalRow:
    """One held-out Lite Scorer v2 evaluation row."""

    premise: str
    hypothesis: str
    label: bool


@dataclass(frozen=True)
class LiteScorerV2EvalResult:
    """Evaluation metrics and latency evidence for a held-out dataset."""

    dataset: str
    rows: int
    threshold: float
    balanced_accuracy: float
    true_positive_rate: float
    true_negative_rate: float
    latency_sample_count: int
    latency_p50_ms: float
    latency_p95_ms: float
    heldout_eval_dataset_sha256: str | None = None
    heldout_eval_threshold_source: Literal["provided", "selected"] | None = None


def _row_error(path: Path, line_number: int, message: str) -> str:
    """Return a stable row-scoped validation diagnostic."""
    return f"{path}:{line_number}: {message}"


def _parse_label(value: Any) -> bool | None:
    """Parse supported/unsupported labels from common JSON encodings."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        normalised = value.strip().lower()
        if normalised in {"supported", "entailment", "true", "1"}:
            return True
        if normalised in {"unsupported", "contradiction", "false", "0"}:
            return False
    return None


def load_lite_scorer_v2_dataset(
    path: Path,
    *,
    expected_sha256: str | None = None,
    minimum_rows: int = 1,
    minimum_sources: int | None = None,
) -> tuple[list[EvalRow], list[str]]:
    """Parse verified JSONL and enforce any selected corpus minima.

    Source tags are required only when a source minimum is supplied. They
    describe the author's declared source, with surrounding whitespace removed.
    """
    if not path.exists():
        return [], [f"{path}: dataset does not exist"]
    content = path.read_bytes()
    if (
        expected_sha256 is not None
        and hashlib.sha256(content).hexdigest() != expected_sha256
    ):
        return [], [f"{path}: dataset SHA-256 does not match --dataset-sha256"]
    rows: list[EvalRow] = []
    errors: list[str] = []
    sources: set[str] = set()
    for line_number, line in enumerate(content.decode("utf-8").splitlines(), 1):
        if not line.strip():
            errors.append(_row_error(path, line_number, "blank lines are not allowed"))
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(_row_error(path, line_number, f"invalid JSON: {exc}"))
            continue
        if not isinstance(raw, dict):
            errors.append(_row_error(path, line_number, "row must be a JSON object"))
            continue
        premise = raw.get("premise")
        hypothesis = raw.get("hypothesis")
        label = _parse_label(raw.get("label"))
        if minimum_sources is not None:
            source = raw.get("source")
            if isinstance(source, str) and source.strip():
                sources.add(source.strip())
            else:
                errors.append(_row_error(path, line_number, "source is required"))
        if not isinstance(premise, str) or not premise.strip():
            errors.append(
                _row_error(path, line_number, "premise must be a non-empty string")
            )
        if not isinstance(hypothesis, str) or not hypothesis.strip():
            errors.append(
                _row_error(path, line_number, "hypothesis must be a non-empty string")
            )
        if label is None:
            errors.append(
                _row_error(
                    path, line_number, "label must be boolean or supported/unsupported"
                )
            )
        if (
            isinstance(premise, str)
            and premise.strip()
            and isinstance(hypothesis, str)
            and hypothesis.strip()
            and label is not None
        ):
            rows.append(EvalRow(premise=premise, hypothesis=hypothesis, label=label))
    if not errors and rows:
        labels = {row.label for row in rows}
        if labels != {False, True}:
            errors.append(
                f"{path}: dataset must contain supported and unsupported rows"
            )
    if not errors and not rows:
        errors.append(f"{path}: dataset must contain at least one row")
    if not errors and len(rows) < minimum_rows:
        errors.append(f"{path}: dataset must contain at least {minimum_rows} rows")
    if not errors and minimum_sources is not None and len(sources) < minimum_sources:
        errors.append(
            f"{path}: dataset must contain at least {minimum_sources} distinct sources"
        )
    return rows, errors


def _balanced_accuracy(
    labels: list[bool], scores: list[float], threshold: float
) -> tuple[float, float, float]:
    """Return balanced accuracy, true-positive rate, and true-negative rate."""
    positives = [index for index, label in enumerate(labels) if label]
    negatives = [index for index, label in enumerate(labels) if not label]
    true_positive_rate = sum(scores[index] >= threshold for index in positives) / len(
        positives
    )
    true_negative_rate = sum(scores[index] < threshold for index in negatives) / len(
        negatives
    )
    return (
        (true_positive_rate + true_negative_rate) / 2.0,
        true_positive_rate,
        true_negative_rate,
    )


def _candidate_thresholds(scores: list[float]) -> list[float]:
    """Return default, observed, and midpoint threshold candidates."""
    values = sorted(set(scores))
    candidates = {0.5}
    candidates.update(values)
    for left, right in zip(values, values[1:], strict=False):
        candidates.add((left + right) / 2.0)
    return sorted(candidates)


def _select_threshold(
    labels: list[bool], scores: list[float]
) -> tuple[float, float, float, float]:
    """Select the threshold with the best balanced accuracy."""
    ranked: list[tuple[float, float, float, float, float]] = []
    for threshold in _candidate_thresholds(scores):
        balanced_accuracy, true_positive_rate, true_negative_rate = _balanced_accuracy(
            labels,
            scores,
            threshold,
        )
        ranked.append(
            (
                balanced_accuracy,
                -abs(threshold - 0.5),
                threshold,
                true_positive_rate,
                true_negative_rate,
            )
        )
    best = max(ranked)
    return best[2], best[0], best[3], best[4]


def _validate_score(score: float) -> None:
    """Require a probability before using a backend score in a measurement."""
    if not 0.0 <= score <= 1.0:
        raise ValueError("scorer returned score outside [0, 1]")


def _score_rows(rows: list[EvalRow], scorer: SupportsScore) -> list[float]:
    """Score evaluation rows and reject invalid probability outputs."""
    scores: list[float] = []
    for row in rows:
        score = float(scorer.score(row.premise, row.hypothesis))
        _validate_score(score)
        scores.append(score)
    return scores


def _percentile(values: list[float], percentile: float) -> float:
    """Return a linearly interpolated percentile for non-empty values."""
    if not values:
        raise ValueError("cannot calculate percentile for empty values")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _measure_latency(
    rows: list[EvalRow],
    scorer: SupportsScore,
    sample_count: int,
    clock: Callable[[], float],
) -> tuple[float, float]:
    """Measure p50 and p95 scorer latency over cyclic held-out rows."""
    if sample_count < 1:
        raise ValueError("latency_sample_count must be positive")
    timings_ms: list[float] = []
    for index in range(sample_count):
        row = rows[index % len(rows)]
        start = clock()
        score = float(scorer.score(row.premise, row.hypothesis))
        end = clock()
        _validate_score(score)
        elapsed_ms = (end - start) * 1000.0
        if not math.isfinite(elapsed_ms):
            raise ValueError("latency clock produced non-finite duration")
        if elapsed_ms <= 0.0:
            raise ValueError("latency clock produced non-positive duration")
        timings_ms.append(round(elapsed_ms, 6))
    return round(_percentile(timings_ms, 0.5), 6), round(
        _percentile(timings_ms, 0.95), 6
    )


def _result_payload(
    result: LiteScorerV2EvalResult,
    onnx_evidence: OnnxArtifactEvidence | None = None,
    execution_provider: str | None = None,
) -> dict[str, Any]:
    """Omit missing provenance fields from diagnostic and legacy results."""
    payload = asdict(result)
    for field in ("heldout_eval_dataset_sha256", "heldout_eval_threshold_source"):
        if payload[field] is None:
            del payload[field]
    if onnx_evidence is not None:
        payload["onnx_binding"] = onnx_evidence
        payload["latency_execution_provider"] = execution_provider
    return payload


def _write_result(
    path: Path,
    result: LiteScorerV2EvalResult,
    onnx_evidence: OnnxArtifactEvidence | None = None,
    execution_provider: str | None = None,
) -> None:
    """Write evaluator JSON with evidence-recorder compatibility aliases."""
    payload = _result_payload(result, onnx_evidence, execution_provider)
    payload["heldout_eval_dataset"] = result.dataset
    payload["heldout_eval_rows"] = result.rows
    payload["heldout_eval_balanced_accuracy"] = result.balanced_accuracy
    payload["heldout_eval_threshold"] = result.threshold
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def evaluate_lite_scorer_v2(
    *,
    dataset: Path,
    scorer: SupportsScore,
    threshold: float | None,
    latency_sample_count: int,
    clock: Callable[[], float] = time.perf_counter,
    output: Path | None = None,
    dataset_sha256: str | None = None,
    minimum_rows: int = 1,
    minimum_sources: int | None = None,
) -> LiteScorerV2EvalResult:
    """Measure a scorer's balanced accuracy and inference latency.

    Parameters
    ----------
    dataset : Path
        Held-out JSONL containing both supported and unsupported examples.
    scorer : SupportsScore
        Backend supplying finite supportedness probabilities.
    threshold : float or None
        Inclusive support threshold in [0, 1]. With None, select a threshold
        from the supplied dataset.
    latency_sample_count : int
        Positive number of timing samples over successive rows.
    clock : Callable[[], float]
        Monotonic clock in seconds.
    output : Path or None
        Destination for the resulting JSON, when requested.
    dataset_sha256 : str or None
        Expected SHA-256 of the raw evaluation JSONL, when pinned.
    minimum_rows : int
        Minimum number of evaluation examples.
    minimum_sources : int or None
        Minimum number of distinct source tags, or None for untagged input.

    Returns
    -------
    LiteScorerV2EvalResult
        Measured rates, threshold and latency percentiles.

    Raises
    ------
    ValueError
        If the dataset, threshold, scores or clock samples are invalid.
    """
    if threshold is not None and not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    rows, errors = load_lite_scorer_v2_dataset(
        dataset,
        expected_sha256=dataset_sha256,
        minimum_rows=minimum_rows,
        minimum_sources=minimum_sources,
    )
    if errors:
        raise ValueError("; ".join(errors))
    labels = [row.label for row in rows]
    scores = _score_rows(rows, scorer)

    if threshold is None:
        (
            selected_threshold,
            balanced_accuracy,
            true_positive_rate,
            true_negative_rate,
        ) = _select_threshold(
            labels,
            scores,
        )
    else:
        selected_threshold = threshold
        balanced_accuracy, true_positive_rate, true_negative_rate = _balanced_accuracy(
            labels,
            scores,
            selected_threshold,
        )

    latency_p50_ms, latency_p95_ms = _measure_latency(
        rows,
        scorer,
        latency_sample_count,
        clock,
    )
    result = LiteScorerV2EvalResult(
        dataset=dataset.as_posix(),
        rows=len(rows),
        threshold=selected_threshold,
        balanced_accuracy=round(balanced_accuracy, 6),
        true_positive_rate=round(true_positive_rate, 6),
        true_negative_rate=round(true_negative_rate, 6),
        latency_sample_count=latency_sample_count,
        latency_p50_ms=latency_p50_ms,
        latency_p95_ms=latency_p95_ms,
        heldout_eval_dataset_sha256=dataset_sha256,
        heldout_eval_threshold_source="selected" if threshold is None else "provided",
    )
    if output is not None:
        _write_result(output, result)
    return result


def _positive_int(raw: str) -> int:
    """Convert an argument to a strictly positive integer."""
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _build_parser() -> argparse.ArgumentParser:
    """Build the evaluator command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument(
        "--dataset-sha256", help="Require this SHA-256 of the evaluation JSONL bytes"
    )
    parser.add_argument("--minimum-rows", type=_positive_int, default=1)
    parser.add_argument("--minimum-sources", type=_positive_int)
    parser.add_argument("--model-path", required=True)
    parser.add_argument(
        "--onnx-artifact",
        type=Path,
        help="Require the export manifest to bind evaluation to this file",
    )
    parser.add_argument(
        "--int8-range",
        choices=("reduced", "full"),
        help="Require the loaded INT8 graph to match this range policy",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-length", default=256, type=int)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--latency-sample-count", default=100, type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-onnx", action="store_true")
    return parser


def _build_scorer(args: argparse.Namespace) -> DistilledNLIBackend:
    """Build the configured production scorer backend."""
    from director_ai.core.scoring.distilled_scorer import DistilledNLIBackend

    return DistilledNLIBackend(
        model_path=args.model_path,
        use_onnx=not args.no_onnx,
        device=args.device,
        max_length=args.max_length,
        expected_onnx_file=args.onnx_artifact,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the Lite Scorer v2 evaluator CLI."""
    args = _build_parser().parse_args(argv)
    try:
        if args.int8_range is not None and args.onnx_artifact is None:
            raise ValueError("--int8-range requires --onnx-artifact")
        scorer = _build_scorer(args)
        result = evaluate_lite_scorer_v2(
            dataset=args.dataset,
            scorer=scorer,
            threshold=args.threshold,
            latency_sample_count=args.latency_sample_count,
            dataset_sha256=args.dataset_sha256,
            minimum_rows=args.minimum_rows,
            minimum_sources=args.minimum_sources,
        )
        evidence = scorer.onnx_evidence if args.onnx_artifact is not None else None
        if (
            evidence is not None
            and args.int8_range is not None
            and evidence["int8_reduce_range"] is not (args.int8_range == "reduced")
        ):
            raise ValueError("Loaded ONNX artifact does not match --int8-range")
        execution_provider = (
            scorer.onnx_execution_provider if evidence is not None else None
        )
        if args.output is not None:
            _write_result(args.output, result, evidence, execution_provider)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    payload = _result_payload(result, evidence, execution_provider)
    print(json.dumps(payload, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

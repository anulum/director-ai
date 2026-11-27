# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — a judge's balanced accuracy always travels with its coverage
"""Every AggreFact judge report saves a balanced accuracy with its coverage.

``compute_balanced_accuracy`` drops unparsable (-1) predictions, so a judge
that abstains on hard items scores higher than one that answers them. The
reports saved the balanced accuracy alone. Now every balanced accuracy ``K`` in
a report has ``K_coverage``, the fraction of items the judge answered, and
``K_abstain_as_wrong``, the balanced accuracy with each abstention counted as a
wrong answer for its class. These tests check the helpers, run every report builder
and walk its output, and scan the family's source so that a new report key
cannot leave its coverage out.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from benchmarks import _judge_common as common
from benchmarks._gemma_aggrefact_cot_report import build_report as cot_report
from benchmarks._gemma_aggrefact_eval_schema import dataset_metric
from benchmarks._gemma_aggrefact_hiss_report import build_report as hiss_report
from benchmarks._gemma_aggrefact_hiss_routed_report import (
    build_report as hiss_routed_report,
)
from benchmarks._gemma_aggrefact_logprob_report import (
    build_report as logprob_report,
)
from benchmarks._gemma_aggrefact_logprob_routed_report import (
    build_report as logprob_routed_report,
)
from benchmarks._gemma_aggrefact_routed_core import build_report as routed_report
from benchmarks._gemma_aggrefact_self_consistency_report import (
    build_report as self_consistency_report,
)
from benchmarks.competitor_aggrefact import AggreFactRow, run_competitor_benchmark

ROOT = Path(__file__).resolve().parents[1]
_FAMILY = re.compile(
    r"(_?gemma_aggrefact_\w+|competitor_aggrefact|paladin_mini_aggrefact|_judge_common)"
)
_SUFFIXES = ("_coverage", "_abstain_as_wrong")

# Four items, two abstentions: the answered two are both right.
PREDS = [1, -1, -1, 0]
LABELS = [1, 0, 1, 0]
DATASETS = ["AggreFact-CNN", "AggreFact-CNN", "RAGTruth", "RAGTruth"]
FAMILIES = ["summ", "summ", "rag", "rag"]
SCORES: list[float | None] = [0.9, None, None, 0.1]


def _ba_keys(report: object, path: str = "") -> Iterator[tuple[str, dict[str, object]]]:
    """Yield every balanced-accuracy key in ``report`` with the dict holding it."""
    if isinstance(report, dict):
        for key, value in report.items():
            if (
                isinstance(key, str)
                and "balanced_accuracy" in key
                and not key.endswith(_SUFFIXES)
            ):
                yield f"{path}.{key}", report
            yield from _ba_keys(value, f"{path}.{key}")
    elif isinstance(report, list):
        for index, item in enumerate(report):
            yield from _ba_keys(item, f"{path}[{index}]")


def _assert_every_ba_has_coverage(report: object) -> int:
    """Check each balanced accuracy's siblings; return how many were checked."""
    found = list(_ba_keys(report))
    assert found, "no balanced accuracy in the report"
    for where, holder in found:
        key = where.rsplit(".", 1)[-1]
        coverage = holder.get(f"{key}_coverage")
        lower = holder.get(f"{key}_abstain_as_wrong")
        assert isinstance(coverage, float), f"{where} lacks its coverage"
        assert 0.0 <= coverage <= 1.0, where
        assert isinstance(lower, float), f"{where} has no abstain-as-wrong bound"
    return len(found)


# ── the helpers ──────────────────────────────────────────────────────────


def test_abstaining_on_hard_items_shows_in_coverage_and_the_bound() -> None:
    """Two abstentions: BA 1.0 over the answered half, the bound 0.5."""
    assert common.compute_balanced_accuracy_with_coverage(PREDS, LABELS) == (1.0, 0.5)
    assert common.compute_balanced_accuracy_abstain_as_wrong(PREDS, LABELS) == 0.5
    assert common.ba_fields("global_balanced_accuracy", PREDS, LABELS) == {
        "global_balanced_accuracy": 1.0,
        "global_balanced_accuracy_coverage": 0.5,
        "global_balanced_accuracy_abstain_as_wrong": 0.5,
    }


def test_without_abstentions_the_bound_equals_the_ba() -> None:
    """Full coverage: abstain-as-wrong is the balanced accuracy itself."""
    preds, labels = [1, 0, 0, 1], [1, 0, 1, 0]
    assert common.prediction_coverage(preds) == 1.0
    assert common.compute_balanced_accuracy_abstain_as_wrong(
        preds, labels
    ) == common.compute_balanced_accuracy(preds, labels)


def test_empty_input_has_zero_coverage() -> None:
    """No predictions and no scores have coverage 0.0."""
    assert common.prediction_coverage([]) == 0.0
    assert common.score_coverage([]) == 0.0


def test_score_coverage_and_bound() -> None:
    """Missing scores lower the coverage, and count wrong in the bound."""
    assert common.score_coverage(SCORES) == 0.5
    assert common.score_balanced_accuracy_abstain_as_wrong(SCORES, LABELS, 0.5) == 0.5
    full: list[float | None] = [0.9, 0.2, 0.8, 0.1]
    assert common.score_balanced_accuracy_abstain_as_wrong(full, LABELS, 0.5) == 1.0


def test_grouped_metrics_carry_coverage() -> None:
    """The shared per-group helpers give every group its coverage and bound."""
    _assert_every_ba_has_coverage(common.aggregate_per_dataset(PREDS, LABELS, DATASETS))
    _assert_every_ba_has_coverage(common.aggregate_per_family(PREDS, LABELS, FAMILIES))
    metric = dataset_metric(PREDS, LABELS)
    assert metric["balanced_accuracy_coverage"] == 0.5
    assert metric["balanced_accuracy_abstain_as_wrong"] == 0.5


# ── every report builder ─────────────────────────────────────────────────


def _reports() -> dict[str, object]:
    """Build one report with every builder over the same four items."""
    latencies = [0.01, 0.02, 0.03, 0.04]
    rows: list[AggreFactRow] = [
        {"doc": "d", "claim": "c", "label": label, "dataset": dataset}
        for label, dataset in zip(LABELS, DATASETS, strict=True)
    ]
    return {
        "cot": cot_report(
            model_path="m",
            sample_count=4,
            preds=PREDS,
            labels=LABELS,
            datasets_per_sample=DATASETS,
            latencies=latencies,
            raw_responses=[],
            unknown=2,
            total_time=1.0,
        ),
        "hiss": hiss_report(
            model_path="m",
            sample_count=4,
            preds=PREDS,
            labels=LABELS,
            datasets_per_sample=DATASETS,
            subclaim_counts=[1, 1, 1, 1],
            latencies=latencies,
            traces=[],
            unknown=2,
            total_time=1.0,
        ),
        "hiss_routed": hiss_routed_report(
            model_path="m",
            sample_count=4,
            min_decompose_words=5,
            support_frac=0.5,
            max_subclaims=4,
            skipped_decompose=0,
            preds=PREDS,
            support_fractions=[1.0, None, None, 0.0],
            labels=LABELS,
            datasets_per_sample=DATASETS,
            families_per_sample=FAMILIES,
            subclaim_counts=[1, 1, 1, 1],
            decomposed_flags=[True] * 4,
            latencies=latencies,
            unknown_predictions=2,
            total_time=1.0,
        ),
        "routed": routed_report(
            model_path="m",
            sample_count=4,
            preds=PREDS,
            labels=LABELS,
            datasets_list=DATASETS,
            families=FAMILIES,
            latencies=latencies,
            unknown=2,
            total=1.0,
        ),
        "self_consistency": self_consistency_report(
            model_path="m",
            sample_count=4,
            k=3,
            temperature=0.7,
            top_p=0.9,
            preds=PREDS,
            support_fractions=[1.0, None, None, 0.0],
            labels=LABELS,
            datasets_per_sample=DATASETS,
            families_per_sample=FAMILIES,
            latencies=latencies,
            unknown=2,
            total_time=1.0,
        ),
        "logprob": logprob_report(
            model_path="m",
            sample_count=4,
            scores=SCORES,
            labels=LABELS,
            datasets=DATASETS,
            latencies=latencies,
            total_time=1.0,
        ),
        "logprob_routed": logprob_routed_report(
            model_path="m",
            sample_count=4,
            scores=SCORES,
            labels=LABELS,
            datasets=DATASETS,
            families=FAMILIES,
            latencies=latencies,
            total_time=1.0,
        ),
        "competitor": run_competitor_benchmark(
            model="m",
            rows=rows,
            backend=None,
            precomputed_scores=[0.9, 0.2, 0.8, 0.1],
            threshold=0.5,
            log_every=0,
        ),
    }


@pytest.mark.parametrize(
    "name",
    [
        "cot",
        "hiss",
        "hiss_routed",
        "routed",
        "self_consistency",
        "logprob",
        "logprob_routed",
        "competitor",
    ],
)
def test_every_report_saves_each_ba_with_its_coverage(name: str) -> None:
    """Walk the report: each balanced accuracy has its coverage and its bound."""
    assert _assert_every_ba_has_coverage(_reports()[name]) >= 2


def test_reports_give_the_abstentions_away() -> None:
    """The global coverage and bound show the two abstentions."""
    for name in ("cot", "hiss", "hiss_routed", "routed", "self_consistency"):
        report = _reports()[name]
        assert isinstance(report, dict)
        assert report["global_balanced_accuracy"] == 1.0, name
        assert report["global_balanced_accuracy_coverage"] == 0.5, name
        assert report["global_balanced_accuracy_abstain_as_wrong"] == 0.5, name
    logprob = _reports()["logprob"]
    assert isinstance(logprob, dict)
    assert logprob["global_balanced_accuracy_t05_coverage"] == 0.5
    assert logprob["global_balanced_accuracy_t05_abstain_as_wrong"] == 0.5
    assert math.isclose(
        float(logprob["per_dataset_avg_balanced_accuracy_coverage"]), 0.5
    )
    per_dataset = logprob["per_dataset"]
    assert isinstance(per_dataset, dict)
    bounds = [
        float(metric["balanced_accuracy_abstain_as_wrong"])
        for metric in per_dataset.values()
    ]
    assert math.isclose(
        float(logprob["per_dataset_avg_balanced_accuracy_abstain_as_wrong"]),
        sum(bounds) / len(bounds),
    )


# ── the source cannot leave coverage out ─────────────────────────────────


def _family_sources() -> list[Path]:
    """Return the judge family's modules."""
    files = sorted(
        path
        for path in (ROOT / "benchmarks").glob("*.py")
        if _FAMILY.fullmatch(path.stem)
    )
    assert len(files) >= 25
    return files


def _is_ba_key(value: object) -> bool:
    """Return whether ``value`` names a balanced accuracy, not one of its siblings."""
    return (
        isinstance(value, str)
        and "balanced_accuracy" in value
        and not value.endswith(_SUFFIXES)
    )


def test_no_report_literal_or_schema_has_a_ba_without_coverage() -> None:
    """Every dict literal, TypedDict and subscript store pairs a BA with coverage."""
    missing: list[str] = []
    for path in _family_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                keys = {
                    k.value
                    for k in node.keys
                    if isinstance(k, ast.Constant) and isinstance(k.value, str)
                }
                missing += [
                    f"{path.name}:{node.lineno} dict key {key}"
                    for key in keys
                    if _is_ba_key(key)
                    and not {f"{key}_coverage", f"{key}_abstain_as_wrong"} <= keys
                ]
            if isinstance(node, ast.ClassDef) and any(
                isinstance(base, ast.Name) and base.id == "TypedDict"
                for base in node.bases
            ):
                fields = {
                    item.target.id
                    for item in node.body
                    if isinstance(item, ast.AnnAssign)
                    and isinstance(item.target, ast.Name)
                }
                missing += [
                    f"{path.name}:{node.lineno} {node.name}.{field}"
                    for field in fields
                    if _is_ba_key(field)
                    and not {f"{field}_coverage", f"{field}_abstain_as_wrong"} <= fields
                ]
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.ctx, ast.Store)
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
                and _is_ba_key(node.slice.value)
            ):
                missing.append(
                    f"{path.name}:{node.lineno} item store {node.slice.value}"
                )
    assert missing == []

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — Customer model low-latency selection quality floor tests
"""``low_latency`` selects the fastest model whose F1 is near the best, or none.

The objective scored a candidate as ``1 / latency_ms + f1 / 100``, so a 1 ms
model with F1 0.01 outranked a 2 ms model with F1 0.99. Now a ready candidate
within the latency limit is eligible only when its F1 is within
``LOW_LATENCY_F1_MARGIN`` of the best such F1 and at least
``LOW_LATENCY_MIN_F1``. The fastest eligible candidate wins, then the higher
F1, then the lower benchmark id. When none is eligible, nothing is selected and
the finding says why; the fastest model is never taken as a fallback. A
benchmark's ``latency_p95_ms`` must also be a finite number of milliseconds,
zero or more, since it now decides the winner.
"""

from __future__ import annotations

import math

import pytest

from director_ai.core.customer_model_factory import benchmark_selection
from director_ai.core.customer_model_factory.benchmark_selection import (
    BenchmarkMetrics,
    CustomerBenchmarkResult,
    CustomerModelSelectionReport,
    select_customer_model,
)
from director_ai.core.customer_model_factory.dataset_contract import (
    CustomerWorkspace,
    validate_customer_trace_dataset,
)
from director_ai.core.customer_model_factory.training_manifest import (
    CustomerTrainingManifest,
    TrainingLane,
    build_training_manifest,
)


def _row(trace_id: str, split: str) -> dict[str, object]:
    """Return one customer trace row of ``split``."""
    return {
        "trace_id": trace_id,
        "customer_id": "customer-alpha",
        "tenant_id": "customer-alpha-tenant",
        "split": split,
        "prompt": f"Review customer communication {trace_id}",
        "response": f"Escalate {trace_id} to compliance.",
        "expected_decision": "escalate",
        "severity": "high",
        "label": "policy_violation",
        "source_refs": [f"policy://customer-alpha/{trace_id}"],
        "policy_refs": ["policy://customer-alpha/advice-boundary"],
        "reviewer_role": "compliance_reviewer",
        "observed_at": "2026-05-18T12:00:00Z",
        "contains_pii": False,
        "contains_secret": False,
        "redaction_status": "not_required",
        "metadata": {
            "sector_class": "customer_policy",
            "knowledge_class": "advice_boundary",
            "requires_citation": True,
            "jurisdiction": "CH",
            "evidence_refs": ["policy://customer-alpha/advice-boundary"],
            "numeric_evidence_refs": [],
            "requires_escalation": True,
            "customer_segment": "retail",
            "product_family": "mortgage",
        },
    }


def _training_manifest() -> CustomerTrainingManifest:
    """Return a ready training manifest for customer alpha."""
    workspace = CustomerWorkspace(
        customer_id="customer-alpha",
        workspace_id="customer-alpha-prod",
        tenant_id="customer-alpha-tenant",
        data_classification="confidential",
        allowed_splits=("train", "eval", "test"),
        regulation_mappings=("SOC2", "ISO27001", "ISO42001", "EU_AI_ACT"),
    )
    report = validate_customer_trace_dataset(
        [
            _row("trace-001", "train"),
            _row("trace-002", "eval"),
            _row("trace-003", "test"),
        ],
        workspace,
        vertical_profile="regulated-sector",
    )
    return build_training_manifest(
        package_id="cmf-customer-alpha-20260518",
        dataset_report=report,
        lane=TrainingLane.VERTEX,
        base_model_id="microsoft/deberta-v3-small",
        base_model_revision="abcdef1234567890abcdef1234567890abcdef12",
        output_uri="gs://customer-artifacts/customer-alpha/models/cmf-customer-alpha-20260518",
        hyperparameters={"epochs": 3, "batch_size": 8, "learning_rate": 1e-5},
        objective_profile="low_latency",
    )


def _result(
    benchmark_id: str, *, f1: float, latency_ms: float, ready: bool = True
) -> CustomerBenchmarkResult:
    """Return a benchmark result with ``f1`` and ``latency_ms``.

    A result that is not ``ready`` lacks its claim boundary.
    """
    metrics = BenchmarkMetrics(
        total_samples=240,
        balanced_accuracy=0.94,
        precision=0.91,
        recall=0.96,
        f1=f1,
        false_positive_rate=0.03,
        false_negative_rate=0.0,
        high_risk_false_negative_rate=0.0,
        abstention_rate=0.08,
        escalation_rate=0.12,
        latency_p95_ms=latency_ms,
        severity_counts={"critical": 40, "high": 80, "medium": 80, "low": 40},
    )
    return CustomerBenchmarkResult.from_metrics(
        benchmark_id=benchmark_id,
        training_manifest=_training_manifest(),
        model_artifact_uri=f"gs://customer-artifacts/customer-alpha/models/{benchmark_id}",
        metrics=metrics,
        raw_result_uri=f"gs://customer-artifacts/customer-alpha/benchmarks/{benchmark_id}.json",
        claim_boundary="Customer Alpha private guardrail validation only."
        if ready
        else "",
    )


def _select(*candidates: CustomerBenchmarkResult) -> CustomerModelSelectionReport:
    """Run the ``low_latency`` selection over ``candidates``, in order."""
    return select_customer_model(
        selection_id="customer-alpha-selection-20261125",
        objective_profile="low_latency",
        candidates=list(candidates),
    )


def _no_candidate_message(report: CustomerModelSelectionReport) -> str:
    """Return the message of the report's no-candidate finding."""
    messages = [
        finding["message"]
        for finding in report.findings
        if finding["code"] == "no_candidate_satisfies_objective"
    ]
    assert len(messages) == 1, report.findings
    return messages[0]


def test_the_floors_are_the_ruled_constants() -> None:
    """The limit and both floors are named, with the values the ruling set."""
    assert (
        benchmark_selection.LOW_LATENCY_MAX_P95_MS,
        benchmark_selection.LOW_LATENCY_F1_MARGIN,
        benchmark_selection.LOW_LATENCY_MIN_F1,
    ) == (1000.0, 0.05, 0.5)


def test_a_fast_but_useless_model_does_not_win() -> None:
    """A 1 ms model with F1 0.01 loses to a 2 ms model with F1 0.99."""
    report = _select(
        _result("useless-1ms", f1=0.01, latency_ms=1.0),
        _result("accurate-2ms", f1=0.99, latency_ms=2.0),
    )

    assert report.ready is True
    assert report.selected_benchmark_id == "accurate-2ms"


def test_the_fastest_model_within_the_margin_of_the_best_f1_wins() -> None:
    """F1 within 0.05 of the best is eligible, and the fastest of those wins."""
    report = _select(
        _result("best-100ms", f1=0.95, latency_ms=100.0),
        _result("near-50ms", f1=0.91, latency_ms=50.0),
        _result("below-margin-10ms", f1=0.89, latency_ms=10.0),
    )

    assert report.selected_benchmark_id == "near-50ms"


def test_a_model_exactly_at_the_margin_is_eligible() -> None:
    """0.60 is 0.05 below 0.65, although ``0.65 - 0.60`` exceeds 0.05 in binary."""
    assert 0.65 - 0.60 > 0.05
    report = _select(
        _result("best-100ms", f1=0.65, latency_ms=100.0),
        _result("at-margin-10ms", f1=0.60, latency_ms=10.0),
    )

    assert report.selected_benchmark_id == "at-margin-10ms"


@pytest.mark.parametrize("ineligible", ["not-ready", "too-slow"])
def test_the_best_f1_counts_only_ready_candidates_within_the_limit(
    ineligible: str,
) -> None:
    """A not-ready or too-slow model with a high F1 does not raise the floor."""
    strong = (
        _result("strong", f1=0.99, latency_ms=5.0, ready=False)
        if ineligible == "not-ready"
        else _result("strong", f1=0.99, latency_ms=1001.0)
    )
    report = _select(strong, _result("adequate-10ms", f1=0.80, latency_ms=10.0))

    assert report.selected_benchmark_id == "adequate-10ms"


def test_a_model_at_the_latency_limit_is_eligible() -> None:
    """``latency_p95_ms`` equal to the limit is within it."""
    report = _select(_result("at-limit", f1=0.9, latency_ms=1000.0))

    assert report.selected_benchmark_id == "at-limit"


def test_below_the_absolute_floor_nothing_is_selected() -> None:
    """When even the best F1 is under 0.5, no model is selected, and the finding says so."""
    report = _select(
        _result("weak-5ms", f1=0.45, latency_ms=5.0),
        _result("weaker-1ms", f1=0.30, latency_ms=1.0),
    )

    assert report.ready is False
    assert (report.selected_benchmark_id, report.selected_model_artifact_uri) == (
        "",
        "",
    )
    message = _no_candidate_message(report)
    assert "F1 at least 0.5" in message
    assert "best F1 is 0.45" in message
    assert "never falls back to the fastest" in message


def test_a_model_exactly_at_the_absolute_floor_is_eligible() -> None:
    """F1 0.5 meets the absolute floor."""
    report = _select(_result("half", f1=0.5, latency_ms=5.0))

    assert report.selected_benchmark_id == "half"


def test_with_none_within_the_latency_limit_nothing_is_selected() -> None:
    """Every model over the limit: none is selected, and the finding names the limit."""
    report = _select(
        _result("slow", f1=0.99, latency_ms=1500.0),
        _result("slower", f1=0.99, latency_ms=2500.0),
    )

    assert report.ready is False
    assert report.selected_benchmark_id == ""
    message = _no_candidate_message(report)
    assert "latency_p95_ms at most 1000 ms" in message
    assert "never falls back to the fastest" in message


def test_equal_latency_is_broken_by_the_higher_f1() -> None:
    """Of two equally fast models, the more accurate wins, in either order."""
    first = _result("a-lower-f1", f1=0.90, latency_ms=20.0)
    second = _result("b-higher-f1", f1=0.93, latency_ms=20.0)

    assert _select(first, second).selected_benchmark_id == "b-higher-f1"
    assert _select(second, first).selected_benchmark_id == "b-higher-f1"


def test_an_exact_tie_is_broken_by_the_benchmark_id_in_either_order() -> None:
    """Equal latency and F1: the lower benchmark id wins, whatever the input order."""
    first = _result("model-b", f1=0.92, latency_ms=20.0)
    second = _result("model-a", f1=0.92, latency_ms=20.0)

    assert _select(first, second).selected_benchmark_id == "model-a"
    assert _select(second, first).selected_benchmark_id == "model-a"


def test_a_low_latency_report_reads_back() -> None:
    """The report still equals the selection its candidates give."""
    report = _select(
        _result("useless-1ms", f1=0.01, latency_ms=1.0),
        _result("accurate-2ms", f1=0.99, latency_ms=2.0),
    )

    assert CustomerModelSelectionReport.from_dict(report.to_dict()) == report


@pytest.mark.parametrize("latency_ms", [-1.0, math.nan, math.inf])
def test_a_latency_that_is_not_a_finite_non_negative_number_is_a_finding(
    latency_ms: float,
) -> None:
    """A negative, NaN or infinite p95 latency makes the benchmark not ready."""
    result = _result("bad-latency", f1=0.9, latency_ms=latency_ms)

    assert result.ready is False
    assert [finding["code"] for finding in result.findings] == ["latency_out_of_range"]
    assert _select(result).selected_benchmark_id == ""


def test_a_zero_latency_is_valid() -> None:
    """Zero milliseconds is a valid p95 latency."""
    assert _result("instant", f1=0.9, latency_ms=0.0).ready is True

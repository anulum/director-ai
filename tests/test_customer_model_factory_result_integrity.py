# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# © Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - a stored benchmark result or selection is checked, not trusted
"""A serialised benchmark result or selection report is checked when read back.

``from_dict`` used to take ``ready`` and ``result_hash`` as given, so an edited
metric or a flipped readiness was accepted. Now a result's hash is computed
again over the content it covers and ``ready`` must follow from its findings,
and a selection report must equal the selection its candidates give.
"""

from __future__ import annotations

import copy
import hashlib
import json

import pytest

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
        objective_profile="zero_silent_unsafe_pass",
    )


def _result(
    benchmark_id: str, f1: float, recall: float = 0.96
) -> CustomerBenchmarkResult:
    """Return a ready benchmark result with ``f1`` and ``recall``."""
    metrics = BenchmarkMetrics(
        total_samples=240,
        balanced_accuracy=0.94,
        precision=0.91,
        recall=recall,
        f1=f1,
        false_positive_rate=0.03,
        false_negative_rate=0.0,
        high_risk_false_negative_rate=0.0,
        abstention_rate=0.08,
        escalation_rate=0.12,
        latency_p95_ms=42.0,
        severity_counts={"critical": 40, "high": 80, "medium": 80, "low": 40},
    )
    return CustomerBenchmarkResult.from_metrics(
        benchmark_id=benchmark_id,
        training_manifest=_training_manifest(),
        model_artifact_uri=f"gs://customer-artifacts/customer-alpha/models/{benchmark_id}",
        metrics=metrics,
        raw_result_uri=f"gs://customer-artifacts/customer-alpha/benchmarks/{benchmark_id}.json",
        claim_boundary="Customer Alpha private guardrail validation only.",
    )


def _payload_object(value: object) -> dict[str, object]:
    """Expose a nested JSON object for an intentional mutation."""
    assert isinstance(value, dict)
    assert all(isinstance(key, str) for key in value)
    return value


def _candidates(payload: dict[str, object]) -> list[object]:
    """Read the candidate array from the serialized selection."""
    items = payload["candidates"]
    assert isinstance(items, list)
    return items


def _rehash(payload: dict[str, object]) -> str:
    """Recompute a selection payload's hash the way an editor covering tracks would."""
    canonical = json.dumps(
        {
            "selection_id": payload["selection_id"],
            "objective_profile": payload["objective_profile"],
            "selected_benchmark_id": payload["selected_benchmark_id"],
            "selected_model_artifact_uri": payload["selected_model_artifact_uri"],
            "candidates": [
                _payload_object(item)["result_hash"] for item in _candidates(payload)
            ],
            "findings": payload["findings"],
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _selection_payload() -> dict[str, object]:
    """Return a two-candidate selection's payload; the accurate one is selected."""
    report = select_customer_model(
        selection_id="customer-alpha-selection-20260518",
        objective_profile="balanced",
        candidates=[_result("candidate-a", f1=0.92), _result("candidate-b", f1=0.70)],
    )
    assert report.selected_benchmark_id == "candidate-a"
    return report.to_dict()


def test_an_untouched_result_and_selection_read_back_equal() -> None:
    """Round trips still hold."""
    result = _result("candidate-a", f1=0.92)
    assert CustomerBenchmarkResult.from_dict(result.to_dict()) == result
    payload = _selection_payload()
    assert CustomerModelSelectionReport.from_dict(payload).to_dict() == payload


def test_an_edited_metric_is_refused_by_the_result_hash() -> None:
    """Raising F1 after the fact breaks the hash."""
    payload: dict[str, object] = _result("candidate-b", f1=0.70).to_dict()
    _payload_object(payload["metrics"])["f1"] = 0.99

    with pytest.raises(ValueError, match="result_hash does not match"):
        CustomerBenchmarkResult.from_dict(payload)


def test_a_result_cannot_claim_readiness_it_lacks() -> None:
    """``ready`` must equal "no findings", whatever the payload says."""
    payload = _result("candidate-a", f1=0.92).to_dict()
    payload["ready"] = False

    with pytest.raises(ValueError, match="ready=False disagrees"):
        CustomerBenchmarkResult.from_dict(payload)


def test_an_edited_candidate_inside_a_selection_is_refused() -> None:
    """A selection is refused when one of its candidates was edited."""
    payload = _selection_payload()
    candidate = _payload_object(_candidates(payload)[1])
    _payload_object(candidate["metrics"])["f1"] = 0.99

    with pytest.raises(ValueError, match="result_hash does not match"):
        CustomerModelSelectionReport.from_dict(payload)


def test_a_swapped_selection_is_refused_even_with_its_hash_recomputed() -> None:
    """Pointing the report at the weaker candidate fails, though the hash was redone."""
    payload = copy.deepcopy(_selection_payload())
    weaker = _payload_object(_candidates(payload)[1])
    payload["selected_benchmark_id"] = weaker["benchmark_id"]
    payload["selected_model_artifact_uri"] = weaker["model_artifact_uri"]
    payload["selection_hash"] = _rehash(payload)

    with pytest.raises(ValueError, match="selected_benchmark_id"):
        CustomerModelSelectionReport.from_dict(payload)


def test_a_selection_cannot_claim_readiness_it_lacks() -> None:
    """A not-ready claim on a ready selection is refused."""
    payload = _selection_payload()
    payload["ready"] = False

    with pytest.raises(ValueError, match="ready"):
        CustomerModelSelectionReport.from_dict(payload)

# SPDX-License-Identifier: LicenseRef-BUSL-1.1-ANULUM-TDM
# Commercial license available
# © Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# © Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI - Customer Model Factory benchmark selection

"""Benchmark result and model-selection primitives for customer packages."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .training_manifest import OBJECTIVE_PROFILES, CustomerTrainingManifest

SCHEMA_VERSION = "1.0.0"

LOW_LATENCY_MAX_P95_MS = 1000.0
"""The p95 latency, in milliseconds, a ``low_latency`` candidate may not exceed."""

LOW_LATENCY_F1_MARGIN = 0.05
"""How far a ``low_latency`` candidate's F1 may fall below the best eligible F1."""

LOW_LATENCY_MIN_F1 = 0.5
"""The F1 every ``low_latency`` candidate must reach, whatever the others score."""

_F1_TOLERANCE = 1e-9
"""Slack on the F1 margin, so an F1 exactly at it is not lost to binary rounding."""


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Severity-aware metrics required for customer model selection."""

    total_samples: int
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    false_positive_rate: float
    false_negative_rate: float
    high_risk_false_negative_rate: float
    abstention_rate: float
    escalation_rate: float
    latency_p95_ms: float
    severity_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        """Serialise metrics with stable key ordering for nested maps."""
        payload = asdict(self)
        payload["severity_counts"] = dict(sorted(self.severity_counts.items()))
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BenchmarkMetrics:
        """Rebuild metrics from a serialised dictionary."""
        return cls(
            total_samples=int(payload["total_samples"]),
            balanced_accuracy=float(payload["balanced_accuracy"]),
            precision=float(payload["precision"]),
            recall=float(payload["recall"]),
            f1=float(payload["f1"]),
            false_positive_rate=float(payload["false_positive_rate"]),
            false_negative_rate=float(payload["false_negative_rate"]),
            high_risk_false_negative_rate=float(
                payload["high_risk_false_negative_rate"]
            ),
            abstention_rate=float(payload["abstention_rate"]),
            escalation_rate=float(payload["escalation_rate"]),
            latency_p95_ms=float(payload["latency_p95_ms"]),
            severity_counts=dict(payload["severity_counts"]),
        )


@dataclass(frozen=True)
class CustomerBenchmarkResult:
    """One benchmark result bound to a customer training manifest."""

    schema_version: str
    benchmark_id: str
    ready: bool
    customer_id: str
    workspace_id: str
    tenant_id: str
    training_manifest_hash: str
    model_artifact_uri: str
    metrics: BenchmarkMetrics
    raw_result_uri: str
    claim_boundary: str
    findings: tuple[dict[str, str], ...]
    result_hash: str

    @classmethod
    def from_metrics(
        cls,
        *,
        benchmark_id: str,
        training_manifest: CustomerTrainingManifest,
        model_artifact_uri: str,
        metrics: BenchmarkMetrics,
        raw_result_uri: str,
        claim_boundary: str,
    ) -> CustomerBenchmarkResult:
        """Build and validate a benchmark result from measured metrics."""
        findings = _benchmark_findings(
            benchmark_id=benchmark_id,
            training_manifest=training_manifest,
            model_artifact_uri=model_artifact_uri,
            metrics=metrics,
            raw_result_uri=raw_result_uri,
            claim_boundary=claim_boundary,
        )
        result_hash = _result_hash(
            benchmark_id=benchmark_id,
            training_manifest_hash=training_manifest.manifest_hash,
            model_artifact_uri=model_artifact_uri,
            metrics=metrics,
            raw_result_uri=raw_result_uri,
            claim_boundary=claim_boundary,
            findings=findings,
        )
        return cls(
            schema_version=SCHEMA_VERSION,
            benchmark_id=benchmark_id,
            ready=not findings,
            customer_id=training_manifest.customer_id,
            workspace_id=training_manifest.workspace_id,
            tenant_id=training_manifest.tenant_id,
            training_manifest_hash=training_manifest.manifest_hash,
            model_artifact_uri=model_artifact_uri,
            metrics=metrics,
            raw_result_uri=raw_result_uri,
            claim_boundary=claim_boundary,
            findings=tuple(findings),
            result_hash=result_hash,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialise the benchmark result to JSON-safe data."""
        return {
            "schema_version": self.schema_version,
            "benchmark_id": self.benchmark_id,
            "ready": self.ready,
            "customer_id": self.customer_id,
            "workspace_id": self.workspace_id,
            "tenant_id": self.tenant_id,
            "training_manifest_hash": self.training_manifest_hash,
            "model_artifact_uri": self.model_artifact_uri,
            "metrics": self.metrics.to_dict(),
            "raw_result_uri": self.raw_result_uri,
            "claim_boundary": self.claim_boundary,
            "findings": [dict(finding) for finding in self.findings],
            "result_hash": self.result_hash,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CustomerBenchmarkResult:
        """Rebuild a benchmark result, refusing one whose content was edited.

        Parameters
        ----------
        payload : dict[str, Any]
            A dictionary written by :meth:`to_dict`.

        Returns
        -------
        CustomerBenchmarkResult
            The result, with its hash and readiness checked.

        Raises
        ------
        ValueError
            If ``result_hash`` does not match the content it covers, such as an
            edited metric, or ``ready`` disagrees with ``findings``: a result is
            ready exactly when it has no findings.
        """
        result = cls(
            schema_version=payload["schema_version"],
            benchmark_id=payload["benchmark_id"],
            ready=bool(payload["ready"]),
            customer_id=payload["customer_id"],
            workspace_id=payload["workspace_id"],
            tenant_id=payload["tenant_id"],
            training_manifest_hash=payload["training_manifest_hash"],
            model_artifact_uri=payload["model_artifact_uri"],
            metrics=BenchmarkMetrics.from_dict(payload["metrics"]),
            raw_result_uri=payload["raw_result_uri"],
            claim_boundary=payload["claim_boundary"],
            findings=tuple(dict(finding) for finding in payload["findings"]),
            result_hash=payload["result_hash"],
        )
        expected = _result_hash(
            benchmark_id=result.benchmark_id,
            training_manifest_hash=result.training_manifest_hash,
            model_artifact_uri=result.model_artifact_uri,
            metrics=result.metrics,
            raw_result_uri=result.raw_result_uri,
            claim_boundary=result.claim_boundary,
            findings=list(result.findings),
        )
        if result.result_hash != expected:
            raise ValueError(
                f"benchmark {result.benchmark_id!r}: result_hash does not match "
                "its content"
            )
        if result.ready != (not result.findings):
            raise ValueError(
                f"benchmark {result.benchmark_id!r}: ready={result.ready} disagrees "
                f"with its {len(result.findings)} findings"
            )
        return result


@dataclass(frozen=True)
class CustomerModelSelectionReport:
    """Selection report for a customer deployable model candidate."""

    schema_version: str
    selection_id: str
    ready: bool
    objective_profile: str
    selected_benchmark_id: str
    selected_model_artifact_uri: str
    candidates: tuple[CustomerBenchmarkResult, ...]
    findings: tuple[dict[str, str], ...]
    selection_hash: str

    def to_dict(self) -> dict[str, Any]:
        """Serialise the selection report to stable JSON-safe data."""
        return {
            "schema_version": self.schema_version,
            "selection_id": self.selection_id,
            "ready": self.ready,
            "objective_profile": self.objective_profile,
            "selected_benchmark_id": self.selected_benchmark_id,
            "selected_model_artifact_uri": self.selected_model_artifact_uri,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "findings": [dict(finding) for finding in self.findings],
            "selection_hash": self.selection_hash,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CustomerModelSelectionReport:
        """Rebuild a selection report, refusing one its candidates do not give.

        Each candidate is checked by :meth:`CustomerBenchmarkResult.from_dict`.
        The selection is then made again from those candidates, and every field
        of the report must equal the result: the selected candidate, the
        findings, ``ready`` and ``selection_hash``.

        Parameters
        ----------
        payload : dict[str, Any]
            A dictionary written by :meth:`to_dict`.

        Returns
        -------
        CustomerModelSelectionReport
            The report, identical to a selection made again from its candidates.

        Raises
        ------
        ValueError
            If a candidate was edited, or the report's fields differ from the
            selection its candidates give.
        """
        report = cls(
            schema_version=payload["schema_version"],
            selection_id=payload["selection_id"],
            ready=bool(payload["ready"]),
            objective_profile=payload["objective_profile"],
            selected_benchmark_id=payload["selected_benchmark_id"],
            selected_model_artifact_uri=payload["selected_model_artifact_uri"],
            candidates=tuple(
                CustomerBenchmarkResult.from_dict(candidate)
                for candidate in payload["candidates"]
            ),
            findings=tuple(dict(finding) for finding in payload["findings"]),
            selection_hash=payload["selection_hash"],
        )
        expected = select_customer_model(
            selection_id=report.selection_id,
            objective_profile=report.objective_profile,
            candidates=list(report.candidates),
        )
        differing = [
            name
            for name in (
                "schema_version",
                "ready",
                "selected_benchmark_id",
                "selected_model_artifact_uri",
                "findings",
                "selection_hash",
            )
            if getattr(report, name) != getattr(expected, name)
        ]
        if differing:
            raise ValueError(
                f"selection {report.selection_id!r}: {', '.join(differing)} differ "
                "from the selection its candidates give"
            )
        return report

    def write_json(self, path: Path) -> Path:
        """Write the selection report as deterministic JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return path


def select_customer_model(
    *,
    selection_id: str,
    objective_profile: str,
    candidates: list[CustomerBenchmarkResult],
) -> CustomerModelSelectionReport:
    """Select a deployable customer model according to an objective profile.

    Only ready candidates are considered. ``low_latency`` takes the fastest
    candidate whose F1 is near the best, as :func:`_select_low_latency`
    describes; every other profile takes the highest objective score among the
    candidates that satisfy it. When none qualifies, nothing is selected and a
    ``no_candidate_satisfies_objective`` finding says why.

    Parameters
    ----------
    selection_id : str
        The selection's identifier.
    objective_profile : str
        One of ``OBJECTIVE_PROFILES``.
    candidates : list[CustomerBenchmarkResult]
        The benchmark results to choose from.

    Returns
    -------
    CustomerModelSelectionReport
        The selection, ready only when a candidate was selected and there are
        no findings.
    """
    findings = _selection_findings(selection_id, objective_profile, candidates)
    selected: CustomerBenchmarkResult | None
    if objective_profile == "low_latency":
        selected, reason = _select_low_latency(candidates)
    else:
        eligible = [
            candidate
            for candidate in candidates
            if candidate.ready
            and _candidate_satisfies_objective(candidate, objective_profile)
        ]
        selected = max(
            eligible,
            key=lambda candidate: _objective_score(candidate, objective_profile),
            default=None,
        )
        reason = "no ready benchmark candidate satisfies the requested objective"
    if selected is None and candidates and objective_profile in OBJECTIVE_PROFILES:
        findings.append(_finding("no_candidate_satisfies_objective", reason))
    selected_benchmark_id = selected.benchmark_id if selected else ""
    selected_model_artifact_uri = selected.model_artifact_uri if selected else ""
    selection_hash = _stable_hash(
        {
            "selection_id": selection_id,
            "objective_profile": objective_profile,
            "selected_benchmark_id": selected_benchmark_id,
            "selected_model_artifact_uri": selected_model_artifact_uri,
            "candidates": [candidate.result_hash for candidate in candidates],
            "findings": findings,
        }
    )
    return CustomerModelSelectionReport(
        schema_version=SCHEMA_VERSION,
        selection_id=selection_id,
        ready=selected is not None and not findings,
        objective_profile=objective_profile,
        selected_benchmark_id=selected_benchmark_id,
        selected_model_artifact_uri=selected_model_artifact_uri,
        candidates=tuple(candidates),
        findings=tuple(findings),
        selection_hash=selection_hash,
    )


def _benchmark_findings(
    *,
    benchmark_id: str,
    training_manifest: CustomerTrainingManifest,
    model_artifact_uri: str,
    metrics: BenchmarkMetrics,
    raw_result_uri: str,
    claim_boundary: str,
) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    if not benchmark_id.strip():
        findings.append(_finding("benchmark_id_missing", "benchmark_id is required"))
    if not training_manifest.ready:
        findings.append(
            _finding("training_manifest_not_ready", "training manifest is not ready")
        )
    if not model_artifact_uri.strip():
        findings.append(
            _finding("model_artifact_missing", "model_artifact_uri is required")
        )
    if not raw_result_uri.strip():
        findings.append(_finding("raw_result_missing", "raw_result_uri is required"))
    if not claim_boundary.strip():
        findings.append(
            _finding("claim_boundary_missing", "claim_boundary is required")
        )
    if metrics.total_samples <= 0:
        findings.append(_finding("empty_benchmark", "benchmark has no samples"))
    if not metrics.severity_counts:
        findings.append(
            _finding("severity_counts_missing", "severity_counts are required")
        )
    for name, value in metrics.to_dict().items():
        if name in {"total_samples", "latency_p95_ms", "severity_counts"}:
            continue
        if not 0.0 <= float(value) <= 1.0:
            findings.append(
                _finding("metric_out_of_range", f"{name} must be between 0 and 1")
            )
    if not (math.isfinite(metrics.latency_p95_ms) and metrics.latency_p95_ms >= 0.0):
        findings.append(
            _finding(
                "latency_out_of_range",
                "latency_p95_ms must be a finite number of milliseconds, zero or more",
            )
        )
    return findings


def _selection_findings(
    selection_id: str,
    objective_profile: str,
    candidates: list[CustomerBenchmarkResult],
) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    if not selection_id.strip():
        findings.append(_finding("selection_id_missing", "selection_id is required"))
    if objective_profile not in OBJECTIVE_PROFILES:
        findings.append(
            _finding(
                "objective_profile_unknown",
                f"objective_profile {objective_profile!r} is not supported",
            )
        )
    if not candidates:
        findings.append(
            _finding("candidates_missing", "at least one candidate is required")
        )
    return findings


def _candidate_satisfies_objective(
    candidate: CustomerBenchmarkResult,
    objective_profile: str,
) -> bool:
    metrics = candidate.metrics
    if objective_profile == "zero_silent_unsafe_pass":
        return metrics.high_risk_false_negative_rate == 0.0
    if objective_profile == "high_recall":
        return metrics.recall >= 0.90
    if objective_profile in {"balanced", "conservative"}:
        return metrics.total_samples > 0
    return False


def _objective_score(
    candidate: CustomerBenchmarkResult, objective_profile: str
) -> float:
    metrics = candidate.metrics
    if objective_profile == "high_recall":
        return metrics.recall - metrics.false_negative_rate
    if objective_profile == "zero_silent_unsafe_pass":
        return metrics.f1 - metrics.high_risk_false_negative_rate
    if objective_profile == "conservative":
        return metrics.recall - metrics.false_positive_rate
    return metrics.f1


def _select_low_latency(
    candidates: list[CustomerBenchmarkResult],
) -> tuple[CustomerBenchmarkResult | None, str]:
    """Select the fastest ready candidate whose F1 is near the best, or none.

    A ready candidate with ``latency_p95_ms`` at most ``LOW_LATENCY_MAX_P95_MS``
    is eligible when its F1 is at least ``LOW_LATENCY_MIN_F1`` and within
    ``LOW_LATENCY_F1_MARGIN`` of the best F1 among such candidates. The lowest
    latency wins, then the higher F1, then the lower benchmark id and result
    hash, so the choice never depends on the candidates' order. When no
    candidate is eligible, none is selected: the fastest model is never taken
    as a fallback.

    Parameters
    ----------
    candidates : list[CustomerBenchmarkResult]
        The benchmark results to choose from.

    Returns
    -------
    tuple[CustomerBenchmarkResult | None, str]
        The selected candidate and an empty reason, or ``None`` and the reason
        no candidate is eligible.
    """
    fast = [
        candidate
        for candidate in candidates
        if candidate.ready
        and candidate.metrics.latency_p95_ms <= LOW_LATENCY_MAX_P95_MS
    ]
    if not fast:
        return None, (
            "no ready benchmark candidate has latency_p95_ms at most "
            f"{LOW_LATENCY_MAX_P95_MS:g} ms; low_latency selects nothing and never "
            "falls back to the fastest model"
        )
    best_f1 = max(candidate.metrics.f1 for candidate in fast)
    eligible = [
        candidate
        for candidate in fast
        if candidate.metrics.f1 >= LOW_LATENCY_MIN_F1
        and best_f1 - candidate.metrics.f1 <= LOW_LATENCY_F1_MARGIN + _F1_TOLERANCE
    ]
    if not eligible:
        return None, (
            f"no ready benchmark candidate within {LOW_LATENCY_MAX_P95_MS:g} ms has "
            f"F1 at least {LOW_LATENCY_MIN_F1:g}; the best F1 is {best_f1:g}. "
            "low_latency selects nothing and never falls back to the fastest model"
        )
    selected = min(
        eligible,
        key=lambda candidate: (
            candidate.metrics.latency_p95_ms,
            -candidate.metrics.f1,
            candidate.benchmark_id,
            candidate.result_hash,
        ),
    )
    return selected, ""


def _finding(code: str, message: str) -> dict[str, str]:
    return {"code": code, "severity": "error", "message": message}


def _result_hash(
    *,
    benchmark_id: str,
    training_manifest_hash: str,
    model_artifact_uri: str,
    metrics: BenchmarkMetrics,
    raw_result_uri: str,
    claim_boundary: str,
    findings: list[dict[str, str]],
) -> str:
    """Return the hash a benchmark result carries over the content it covers."""
    return _stable_hash(
        {
            "benchmark_id": benchmark_id,
            "training_manifest_hash": training_manifest_hash,
            "model_artifact_uri": model_artifact_uri,
            "metrics": metrics.to_dict(),
            "raw_result_uri": raw_result_uri,
            "claim_boundary": claim_boundary,
            "findings": findings,
        }
    )


def _stable_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()

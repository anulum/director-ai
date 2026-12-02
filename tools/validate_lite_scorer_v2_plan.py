#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Lite Scorer v2 plan validator

"""Validate Lite Scorer v2 plans, evidence packets and public claim boundaries."""

from __future__ import annotations

import argparse
import json
import re
import runpy
import sys
import tomllib
from collections.abc import Mapping
from hashlib import file_digest, sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from director_ai.core.scoring.distilled_scorer import OnnxArtifactEvidence

PLAN = Path("benchmarks/lite_scorer_v2_plan.toml")
DEFAULT_EVIDENCE_PACKET = Path("benchmarks/lite_scorer_v2_evidence_packet.toml")
CLAIM_SURFACES = (
    Path("README.md"),
    Path("docs/BENCHMARKS.md"),
    Path("docs-site/guide/scoring.md"),
    Path("docs-site/installation.md"),
    Path("src/director_ai/core/scoring/backends.py"),
    Path("src/director_ai/core/scoring/distilled_scorer.py"),
)
REQUIRED_FIELDS = {
    "schema_version",
    "plan_id",
    "public_score_claim",
    "claim_boundary",
    "student_candidates",
    "teacher_artifact_required",
    "heldout_eval_required",
    "onnx_export_required",
    "quantized_latency_required",
    "minimum_real_eval_rows",
    "status",
    "evidence_packet",
}
REQUIRED_EVIDENCE_FIELDS = {
    "schema_version",
    "packet_id",
    "public_score_claim",
    "student_artifact_status",
    "teacher_artifact_status",
    "heldout_eval_status",
    "onnx_export_status",
    "quantized_latency_status",
    "model_card_status",
    "benchmark_claim_review_status",
    "claim_boundary",
}
REQUIRED_STUDENTS = {"minilm_l6", "mobilebert", "distilbert"}
# Parsed status values may be arrays or tables, which are unhashable.
ALLOWED_STATUS = ("design_ready", "training_ready", "validated")
ALLOWED_EVIDENCE_STATUS = ("pending", "recorded", "validated")
RECORDED_STATUS = ("recorded", "validated")
RELEASE_COMPANION_ARTEFACTS = (
    "student_artifact",
    "teacher_artifact",
    "model_card",
    "benchmark_claim_review",
)
EVALUATION_RECEIPT_FIELDS = (
    "heldout_eval_rows",
    "heldout_eval_dataset_sha256",
    "heldout_eval_balanced_accuracy",
    "heldout_eval_threshold",
    "heldout_eval_threshold_source",
    "latency_sample_count",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_execution_provider",
)
OPTIONAL_EVAL_NUMBERS = (
    "balanced_accuracy",
    "threshold",
    "true_positive_rate",
    "true_negative_rate",
    "rows",
)
EVIDENCE_STATUS_KEYS = (
    "student_artifact_status",
    "teacher_artifact_status",
    "heldout_eval_status",
    "onnx_export_status",
    "quantized_latency_status",
    "model_card_status",
    "benchmark_claim_review_status",
)
SHA256 = re.compile(r"^[0-9a-f]{64}$")
UNVERIFIED_CLAIM = re.compile(
    r"(?:~\s*70\s*%\s*BA|70\s*%\s*BA|5\s*ms\s*CPU|5ms\s*CPU)",
    re.IGNORECASE,
)


def _load_plan(path: Path) -> tuple[dict[str, Any], list[str]]:
    """Read the readiness plan and report read or parse errors by path."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}, [f"{PLAN}: missing Lite Scorer v2 plan"]
    except OSError as exc:
        return {}, [f"{PLAN}: unreadable TOML: {exc}"]
    except (ValueError, RecursionError) as exc:
        return {}, [f"{PLAN}: invalid TOML: {exc}"]
    return data, []


def _validate_plan(data: dict[str, Any]) -> list[str]:
    """Check readiness policy fields before evaluating an evidence packet."""
    missing = sorted(REQUIRED_FIELDS - set(data))
    if missing:
        return [f"{PLAN}: missing required fields {', '.join(missing)}"]

    errors: list[str] = []
    if data["public_score_claim"] is not False:
        errors.append(f"{PLAN}: public_score_claim must be false")

    boundary = data["claim_boundary"]
    if not isinstance(boundary, str) or "no public score claim" not in boundary.lower():
        errors.append(f"{PLAN}: claim_boundary must state no public score claim")

    candidates = data["student_candidates"]
    if (
        not isinstance(candidates, list)
        or any(not isinstance(candidate, str) for candidate in candidates)
        or set(candidates) != REQUIRED_STUDENTS
    ):
        errors.append(
            f"{PLAN}: student_candidates must be {sorted(REQUIRED_STUDENTS)!r}"
        )

    for key in (
        "teacher_artifact_required",
        "heldout_eval_required",
        "onnx_export_required",
        "quantized_latency_required",
    ):
        if data[key] is not True:
            errors.append(f"{PLAN}: {key} must be true")

    rows = data["minimum_real_eval_rows"]
    if not isinstance(rows, int) or rows < 1000:
        errors.append(f"{PLAN}: minimum_real_eval_rows must be at least 1000")

    status = data["status"]
    if status not in ALLOWED_STATUS:
        errors.append(f"{PLAN}: unsupported status {status!r}")
    if status == "validated" and data["public_score_claim"] is not True:
        errors.append(
            f"{PLAN}: validated status requires a separate scored release plan"
        )

    if data["evidence_packet"] != DEFAULT_EVIDENCE_PACKET.as_posix():
        errors.append(
            f"{PLAN}: evidence_packet must be {DEFAULT_EVIDENCE_PACKET.as_posix()}"
        )

    return errors


def _require_string(
    packet: dict[str, Any],
    label: Path,
    status_key: str,
    field: str,
) -> list[str]:
    value = packet.get(field)
    if isinstance(value, str) and value.strip():
        return []
    return [f"{label}: {status_key} {packet[status_key]} requires {field}"]


def _require_sha256(
    packet: dict[str, Any],
    label: Path,
    status_key: str,
    field: str,
) -> list[str]:
    value = packet.get(field)
    if isinstance(value, str) and SHA256.fullmatch(value):
        return []
    return [f"{label}: {status_key} {packet[status_key]} requires {field}"]


def _require_float_range(
    packet: dict[str, Any],
    label: Path,
    status_key: str,
    field: str,
    *,
    minimum: float,
    maximum: float | None = None,
) -> list[str]:
    """Require a finite numeric evidence field within its specified range."""
    value = packet.get(field)
    if isinstance(value, int | float) and not isinstance(value, bool):
        upper = sys.float_info.max if maximum is None else maximum
        if minimum <= value <= upper:
            return []
    return [f"{label}: {status_key} {packet[status_key]} requires {field}"]


def _require_int_at_least(
    packet: dict[str, Any],
    label: Path,
    status_key: str,
    field: str,
    minimum: int,
) -> list[str]:
    value = packet.get(field)
    if isinstance(value, int) and not isinstance(value, bool) and value >= minimum:
        return []
    return [f"{label}: {status_key} {packet[status_key]} requires {field}"]


def _validate_recorded_evidence(
    packet: dict[str, Any],
    label: Path,
    minimum_real_eval_rows: int,
) -> list[str]:
    """Validate fields belonging to each recorded evidence category."""
    errors: list[str] = []

    if packet["student_artifact_status"] in RECORDED_STATUS:
        errors.extend(
            _require_string(
                packet, label, "student_artifact_status", "student_candidate"
            )
        )
        candidate = packet.get("student_candidate")
        if not isinstance(candidate, str) or candidate not in REQUIRED_STUDENTS:
            errors.append(
                f"{label}: student_artifact_status {packet['student_artifact_status']} requires student_candidate from {sorted(REQUIRED_STUDENTS)!r}"
            )
        errors.extend(
            _require_string(
                packet, label, "student_artifact_status", "student_artifact_path"
            )
        )
        errors.extend(
            _require_sha256(
                packet, label, "student_artifact_status", "student_artifact_sha256"
            )
        )

    if packet["teacher_artifact_status"] in RECORDED_STATUS:
        errors.extend(
            _require_string(
                packet, label, "teacher_artifact_status", "teacher_artifact_path"
            )
        )
        errors.extend(
            _require_sha256(
                packet, label, "teacher_artifact_status", "teacher_artifact_sha256"
            )
        )

    if packet["heldout_eval_status"] in RECORDED_STATUS:
        if "heldout_eval_threshold_source" in packet and packet[
            "heldout_eval_threshold_source"
        ] not in ("provided", "selected"):
            errors.append(
                f"{label}: heldout_eval_threshold_source must be provided or selected"
            )
        errors.extend(
            _require_string(
                packet, label, "heldout_eval_status", "heldout_eval_dataset"
            )
        )
        for digest in ("heldout_eval_dataset_sha256", "heldout_eval_result_sha256"):
            if digest in packet:
                errors.extend(
                    _require_sha256(packet, label, "heldout_eval_status", digest)
                )
        errors.extend(
            _require_int_at_least(
                packet,
                label,
                "heldout_eval_status",
                "heldout_eval_rows",
                minimum_real_eval_rows,
            )
        )
        errors.extend(
            _require_float_range(
                packet,
                label,
                "heldout_eval_status",
                "heldout_eval_balanced_accuracy",
                minimum=0.0,
                maximum=1.0,
            )
        )
        errors.extend(
            _require_float_range(
                packet,
                label,
                "heldout_eval_status",
                "heldout_eval_threshold",
                minimum=0.0,
                maximum=1.0,
            )
        )

    if packet["onnx_export_status"] in RECORDED_STATUS:
        errors.extend(
            _require_string(packet, label, "onnx_export_status", "onnx_artifact_path")
        )
        errors.extend(
            _require_sha256(packet, label, "onnx_export_status", "onnx_artifact_sha256")
        )

    if packet["quantized_latency_status"] in RECORDED_STATUS:
        errors.extend(
            _require_string(
                packet, label, "quantized_latency_status", "latency_backend"
            )
        )
        errors.extend(
            _require_string(packet, label, "quantized_latency_status", "latency_device")
        )
        errors.extend(
            _require_int_at_least(
                packet, label, "quantized_latency_status", "latency_sample_count", 100
            )
        )
        errors.extend(
            _require_float_range(
                packet,
                label,
                "quantized_latency_status",
                "latency_p50_ms",
                minimum=1e-12,
            )
        )
        errors.extend(
            _require_float_range(
                packet,
                label,
                "quantized_latency_status",
                "latency_p95_ms",
                minimum=1e-12,
            )
        )
        p50 = packet.get("latency_p50_ms")
        p95 = packet.get("latency_p95_ms")
        if (
            isinstance(p50, int | float)
            and not isinstance(p50, bool)
            and isinstance(p95, int | float)
            and not isinstance(p95, bool)
            and p95 < p50
        ):
            errors.append(
                f"{label}: latency_p95_ms must be greater than latency_p50_ms"
            )

    core_statuses = (
        packet["student_artifact_status"],
        packet["teacher_artifact_status"],
        packet["heldout_eval_status"],
        packet["onnx_export_status"],
        packet["quantized_latency_status"],
    )
    recorded_core = any(status in RECORDED_STATUS for status in core_statuses)
    if recorded_core and packet["model_card_status"] not in RECORDED_STATUS:
        errors.append(
            f"{label}: recorded Lite Scorer v2 evidence requires model_card_status recorded"
        )
    if recorded_core and packet["benchmark_claim_review_status"] not in RECORDED_STATUS:
        errors.append(
            f"{label}: recorded Lite Scorer v2 evidence requires benchmark_claim_review_status recorded"
        )

    if packet["model_card_status"] in RECORDED_STATUS:
        errors.extend(
            _require_string(packet, label, "model_card_status", "model_card_path")
        )
        errors.extend(
            _require_sha256(packet, label, "model_card_status", "model_card_sha256")
        )

    if packet["benchmark_claim_review_status"] in RECORDED_STATUS:
        errors.extend(
            _require_string(
                packet,
                label,
                "benchmark_claim_review_status",
                "benchmark_claim_review_path",
            )
        )
        errors.extend(
            _require_sha256(
                packet,
                label,
                "benchmark_claim_review_status",
                "benchmark_claim_review_sha256",
            )
        )

    return errors


def _load_run_plan(
    root: Path, run_manifest: Path | None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read one validated run-plan snapshot and its accompanying checks."""
    planner = runpy.run_path(
        str(Path(__file__).with_name("plan_lite_scorer_v2_run.py"))
    )
    selected = run_manifest if run_manifest is not None else planner["MANIFEST"]
    plan: dict[str, Any]
    try:
        plan, errors = planner["build_lite_scorer_v2_run_plan"](root, selected)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{selected}: invalid run manifest: {exc}") from exc
    if errors:
        raise ValueError("; ".join(errors))
    return planner, plan


def _inspect_plan_bound_export(
    root: Path,
    model_file: Path,
    planner: dict[str, Any],
    plan: dict[str, Any],
    evaluation: Mapping[str, object] | None,
) -> OnnxArtifactEvidence:
    """Verify the export and evaluation against the loaded run plan."""
    if evaluation is not None:
        planner["require_planned_evaluation_threshold"](plan, evaluation)
        planner["require_planned_evaluation_dataset"](root, plan, evaluation)
        planner["require_cpu_onnx_execution_provider"](evaluation)
        planner["require_planned_latency_sample_count"](plan, evaluation)
        planner["require_onnx_latency_labels"](
            evaluation.get("latency_backend"), evaluation.get("latency_device")
        )
    return cast(
        "OnnxArtifactEvidence",
        planner["inspect_planned_onnx_artifact"](root, plan, model_file),
    )


def inspect_lite_scorer_v2_run_export(
    root: Path,
    model_file: Path,
    run_manifest: Path | None = None,
    evaluation: Mapping[str, object] | None = None,
) -> OnnxArtifactEvidence:
    """Verify the export and any supplied evaluation against one run plan."""
    planner, plan = _load_run_plan(root, run_manifest)
    return _inspect_plan_bound_export(root, model_file, planner, plan, evaluation)


def _require_release_companions(
    root: Path, plan: dict[str, Any], packet: Mapping[str, object]
) -> None:
    """Verify the selected student and the current bytes of each planned file."""
    if packet.get("student_candidate") != plan["student_candidate"]:
        raise ValueError("recorded student candidate does not match the run plan")
    for name in RELEASE_COMPANION_ARTEFACTS:
        path = (root / plan["generated_paths"][name]).resolve()
        recorded = packet.get(f"{name}_path")
        if not isinstance(recorded, str) or (root / recorded).resolve() != path:
            raise ValueError(f"recorded {name} path does not match the run plan")
        if not path.is_file():
            raise ValueError(f"planned {name} is missing or not a file: {path}")
        with path.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if packet.get(f"{name}_sha256") != actual:
            raise ValueError(f"recorded {name} SHA-256 does not match the planned file")


def read_evaluation_number(
    payload: Mapping[str, object], path: Path, field: str
) -> tuple[float, list[str]]:
    """Read one finite numerical field from an evaluator report.

    Parameters
    ----------
    payload : Mapping of str to object
        Decoded evaluator report.
    path : Path
        Report path used in diagnostics.
    field : str
        Name of the field to read.

    Returns
    -------
    tuple of float and list of str
        The numerical value and any validation errors.
    """
    value = payload[field]
    if isinstance(value, int | float) and not isinstance(value, bool):
        if not -sys.float_info.max <= value <= sys.float_info.max:
            return 0.0, [f"{path}: {field} must be finite"]
        return float(value), []
    return 0.0, [f"{path}: {field} must be numeric"]


def validate_optional_evaluation_numbers(
    payload: Mapping[str, object], path: Path
) -> list[str]:
    """Check optional class recalls and numeric aliases when supplied.

    Parameters
    ----------
    payload : Mapping of str to object
        Decoded evaluator report.
    path : Path
        Report path used in diagnostics.

    Returns
    -------
    list of str
        Diagnostics for supplied fields that are not finite numbers.
    """
    errors: list[str] = []
    for field in OPTIONAL_EVAL_NUMBERS:
        if field in payload:
            _, field_errors = read_evaluation_number(payload, path, field)
            errors.extend(field_errors)
    return errors


def _require_evaluation_receipt(
    root: Path,
    path: Path,
    packet: Mapping[str, object],
    binding: OnnxArtifactEvidence,
) -> dict[str, object]:
    """Verify the planned JSON, then return it for run-plan alias checks."""
    recorded_digest = packet.get("heldout_eval_result_sha256")
    if not isinstance(recorded_digest, str):
        raise ValueError("release evidence requires heldout_eval_result_sha256")

    try:
        receipt = path.read_bytes()
    except OSError as exc:
        raise ValueError(
            f"{path}: cannot read the planned evaluation result: {exc}"
        ) from exc
    if sha256(receipt).hexdigest() != recorded_digest:
        raise ValueError(f"{path}: evaluation result SHA-256 does not match the packet")
    try:
        evaluation = json.loads(receipt.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{path}: invalid evaluation result JSON: {exc}") from exc
    if not isinstance(evaluation, dict):
        raise ValueError(f"{path}: evaluation result must be a JSON object")

    dataset = evaluation.get("heldout_eval_dataset")
    if (
        not isinstance(dataset, str)
        or (root / dataset).resolve()
        != (root / str(packet["heldout_eval_dataset"])).resolve()
    ):
        raise ValueError(f"{path}: heldout_eval_dataset does not match the packet")
    for field in EVALUATION_RECEIPT_FIELDS:
        value = evaluation.get(field)
        if (
            isinstance(value, bool)
            or value != packet.get(field)
            or (
                field in ("heldout_eval_rows", "latency_sample_count")
                and not isinstance(value, int)
            )
        ):
            raise ValueError(f"{path}: {field} does not match the packet")
    if evaluation.get("onnx_binding") != binding:
        raise ValueError(f"{path}: evaluated ONNX binding does not match the packet")
    if errors := validate_optional_evaluation_numbers(evaluation, path):
        raise ValueError("; ".join(errors))
    return evaluation


def _require_recorded_evidence_packet(
    root: Path, packet: dict[str, Any], label: Path, run_manifest: Path | None
) -> list[str]:
    """Require recorded statuses, source files and a verified INT8 binding."""
    errors: list[str] = []
    for key in EVIDENCE_STATUS_KEYS:
        if packet[key] not in RECORDED_STATUS:
            errors.append(
                f"{label}: {key} must be recorded or validated for release evidence"
            )
    artifact = packet.get("onnx_artifact_path")
    if (
        not isinstance(artifact, str)
        or packet.get("onnx_precision") != "int8"
        or not isinstance(packet.get("onnx_int8_reduce_range"), bool)
    ):
        errors.append(f"{label}: release evidence requires a bound INT8 evaluation")
        return errors

    try:
        planner, plan = _load_run_plan(root, run_manifest)
        missing = [
            field
            for field in ("evaluation_threshold", "heldout_eval_dataset_sha256")
            if field not in plan
        ]
        if missing:
            raise ValueError(
                f"release evidence requires the run plan to set {', '.join(missing)}"
            )
        binding = _inspect_plan_bound_export(
            root, Path(artifact), planner, plan, packet
        )
        _require_release_companions(root, plan, packet)
        if binding != {
            "model_file": packet.get("onnx_evaluated_model_file"),
            "precision": packet["onnx_precision"],
            "sha256": packet.get("onnx_artifact_sha256"),
            "int8_reduce_range": packet["onnx_int8_reduce_range"],
            "tokenizer_sha256": packet.get("onnx_tokenizer_sha256"),
        }:
            raise ValueError("recorded ONNX binding does not match the export")
        evaluation = _require_evaluation_receipt(
            root, root / plan["generated_paths"]["eval_result"], packet, binding
        )
        if "threshold" in evaluation:
            planner["require_planned_evaluation_threshold"](plan, evaluation)
        if "dataset" in evaluation or "rows" in evaluation:
            planner["require_planned_evaluation_dataset"](root, plan, evaluation)
    except (OSError, ValueError) as exc:
        return [*errors, f"{label}: {exc}"]
    return errors


def _validate_evidence_packet(
    root: Path,
    data: dict[str, Any],
    *,
    require_recorded_evidence: bool,
    run_manifest: Path | None,
    candidate_packet: tuple[Path, str] | None,
) -> list[str]:
    """Check the packet and apply the run-bound release gate when requested."""
    packet_ref = data.get("evidence_packet")
    if not isinstance(packet_ref, str):
        return [f"{PLAN}: evidence_packet must be a string path"]
    label = Path(packet_ref) if candidate_packet is None else candidate_packet[0]
    try:
        content = (
            (root / label).read_text(encoding="utf-8")
            if candidate_packet is None
            else candidate_packet[1]
        )
        packet = tomllib.loads(content)
    except FileNotFoundError:
        return [f"{label}: missing Lite Scorer v2 evidence packet"]
    except OSError as exc:
        return [f"{label}: unreadable TOML: {exc}"]
    except (ValueError, RecursionError) as exc:
        return [f"{label}: invalid TOML: {exc}"]

    missing = sorted(REQUIRED_EVIDENCE_FIELDS - set(packet))
    if missing:
        return [f"{label}: missing required fields {', '.join(missing)}"]

    errors: list[str] = []
    if packet["public_score_claim"] is not False:
        errors.append(f"{label}: public_score_claim must be false")
    boundary = packet["claim_boundary"]
    if not isinstance(boundary, str) or "no public score claim" not in boundary.lower():
        errors.append(f"{label}: claim_boundary must state no public score claim")

    for key in EVIDENCE_STATUS_KEYS:
        if packet[key] not in ALLOWED_EVIDENCE_STATUS:
            errors.append(f"{label}: unsupported {key} {packet[key]!r}")
    if require_recorded_evidence:
        errors.extend(
            _require_recorded_evidence_packet(root, packet, label, run_manifest)
        )
    rows = data.get("minimum_real_eval_rows")
    minimum_real_eval_rows = rows if isinstance(rows, int) else 1000
    errors.extend(_validate_recorded_evidence(packet, label, minimum_real_eval_rows))
    return errors


def _validate_claim_surfaces(root: Path) -> list[str]:
    errors: list[str] = []
    for doc in CLAIM_SURFACES:
        path = root / doc
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        if UNVERIFIED_CLAIM.search(text):
            errors.append(
                f"{doc}: remove unverified Lite Scorer v2 accuracy or latency claim"
            )
    return errors


def validate_lite_scorer_v2_plan(
    root: Path,
    candidate_packet: tuple[Path, str] | None = None,
    *,
    require_recorded_evidence: bool = False,
    run_manifest: Path | None = None,
) -> list[str]:
    """Validate the Lite Scorer v2 plan and optional release evidence gate.

    Parameters
    ----------
    root:
        Repository root containing the Lite Scorer v2 plan and evidence packet.
    candidate_packet:
        Destination label and rendered evidence to check before publication.
        With no candidate, read the evidence path named by the plan.
    require_recorded_evidence:
        When true, every release-relevant evidence status must be ``recorded``
        or ``validated``. The INT8 evaluation must match the local export and
        the threshold and cohort digest frozen in the run manifest. The default
        accepts pending and archived no-claim packets.
    run_manifest:
        Run manifest to check when requiring recorded evidence. By default,
        use the maintained run manifest in the repository.

    Returns
    -------
    list[str]
        Human-readable validation errors. An empty list means the checked
        policy surface is valid.
    """
    root = root.resolve()
    data, errors = _load_plan(root / PLAN)
    if errors:
        return errors
    errors.extend(_validate_plan(data))
    errors.extend(
        _validate_evidence_packet(
            root,
            data,
            require_recorded_evidence=require_recorded_evidence,
            run_manifest=run_manifest,
            candidate_packet=candidate_packet,
        )
    )
    errors.extend(_validate_claim_surfaces(root))
    return errors


def main(argv: list[str] | None = None) -> int:
    """Validate the run plan and print the result.

    Parameters
    ----------
    argv : list of str or None
        Arguments following the program name. Use process arguments if omitted.

    Returns
    -------
    int
        Zero for a valid plan and evidence packet, or one for validation errors.

    Raises
    ------
    SystemExit
        If argument parsing prints help or rejects invalid command syntax.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        nargs="?",
        default=Path.cwd(),
        type=Path,
        help="Repository root containing benchmarks/lite_scorer_v2_plan.toml",
    )
    parser.add_argument(
        "--require-recorded-evidence",
        action="store_true",
        help=(
            "Require student, teacher, ONNX, held-out eval, quantized latency, "
            "model-card, and benchmark-review statuses to be recorded or validated."
        ),
    )
    parser.add_argument(
        "--run-manifest",
        type=Path,
        help="Run manifest for recorded evidence validation",
    )
    args = parser.parse_args(argv)

    errors = validate_lite_scorer_v2_plan(
        args.root,
        require_recorded_evidence=args.require_recorded_evidence,
        run_manifest=args.run_manifest,
    )
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print("lite_scorer_v2_plan_ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

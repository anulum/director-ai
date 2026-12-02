#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Lite Scorer v2 evidence packet recorder

"""Record Lite Scorer v2 artifacts and measurements in a validated evidence packet."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from director_ai.core.scoring.distilled_scorer import OnnxArtifactEvidence

TOOLS_DIR = Path(__file__).resolve().parent
VALIDATOR = TOOLS_DIR / "validate_lite_scorer_v2_plan.py"
SPEC = importlib.util.spec_from_file_location("validate_lite_scorer_v2_plan", VALIDATOR)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Cannot load {VALIDATOR}")
VALIDATOR_MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = VALIDATOR_MODULE
SPEC.loader.exec_module(VALIDATOR_MODULE)

DEFAULT_EVIDENCE_PACKET: Path = VALIDATOR_MODULE.DEFAULT_EVIDENCE_PACKET
REQUIRED_STUDENTS: set[str] = VALIDATOR_MODULE.REQUIRED_STUDENTS
validate_lite_scorer_v2_plan = cast(
    Callable[[Path, tuple[Path, str]], list[str]],
    VALIDATOR_MODULE.validate_lite_scorer_v2_plan,
)
inspect_lite_scorer_v2_run_export = cast(
    "Callable[[Path, Path, Path, Mapping[str, object]], OnnxArtifactEvidence]",
    VALIDATOR_MODULE.inspect_lite_scorer_v2_run_export,
)
read_evaluation_number = cast(
    Callable[[Mapping[str, object], Path, str], tuple[float, list[str]]],
    VALIDATOR_MODULE.read_evaluation_number,
)
validate_optional_evaluation_numbers = cast(
    Callable[[Mapping[str, object], Path], list[str]],
    VALIDATOR_MODULE.validate_optional_evaluation_numbers,
)
EVAL_RESULT_FIELDS = {
    "heldout_eval_dataset",
    "heldout_eval_rows",
    "heldout_eval_balanced_accuracy",
    "heldout_eval_threshold",
    "latency_sample_count",
    "latency_p50_ms",
    "latency_p95_ms",
}


@dataclass(frozen=True)
class EvidenceRecord:
    """Local artifacts and evaluation measurements for one evidence packet."""

    student_candidate: str
    student_artifact: Path
    teacher_artifact: Path
    heldout_eval_dataset: Path
    heldout_eval_rows: int
    heldout_eval_balanced_accuracy: float
    heldout_eval_threshold: float
    onnx_artifact: Path
    model_card: Path
    benchmark_claim_review: Path
    latency_backend: str
    latency_device: str
    latency_sample_count: int
    latency_p50_ms: float
    latency_p95_ms: float
    output: Path = DEFAULT_EVIDENCE_PACKET
    onnx_binding: OnnxArtifactEvidence | None = None
    heldout_eval_dataset_sha256: str | None = None
    heldout_eval_threshold_source: str | None = None
    heldout_eval_result_sha256: str | None = None
    latency_execution_provider: str | None = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(root: Path, path: Path) -> str:
    absolute = path if path.is_absolute() else root / path
    try:
        return absolute.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return absolute.as_posix()


def _toml_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _validate_record_inputs(root: Path, record: EvidenceRecord) -> list[str]:
    errors: list[str] = []
    if record.student_candidate not in REQUIRED_STUDENTS:
        errors.append(
            f"{DEFAULT_EVIDENCE_PACKET}: unsupported student_candidate {record.student_candidate!r}"
        )
    for artifact in (
        record.student_artifact,
        record.teacher_artifact,
        record.onnx_artifact,
        record.model_card,
        record.benchmark_claim_review,
    ):
        path = artifact if artifact.is_absolute() else root / artifact
        if not path.is_file():
            errors.append(f"{artifact}: artifact file does not exist")

    if record.heldout_eval_dataset_sha256 is not None:
        dataset = root / record.heldout_eval_dataset
        try:
            digest = _sha256(dataset)
        except OSError as exc:
            errors.append(f"{dataset}: cannot read evaluation dataset: {exc}")
        else:
            if digest != record.heldout_eval_dataset_sha256:
                errors.append(
                    f"{dataset}: SHA-256 does not match the evaluation result"
                )

    if record.heldout_eval_rows < 1:
        errors.append(f"{DEFAULT_EVIDENCE_PACKET}: heldout_eval_rows must be positive")
    for field, value in (
        ("heldout_eval_balanced_accuracy", record.heldout_eval_balanced_accuracy),
        ("heldout_eval_threshold", record.heldout_eval_threshold),
    ):
        if not 0.0 <= value <= 1.0:
            errors.append(f"{DEFAULT_EVIDENCE_PACKET}: {field} must be in [0, 1]")

    if not record.latency_backend.strip():
        errors.append(f"{DEFAULT_EVIDENCE_PACKET}: latency_backend must be non-empty")
    if not record.latency_device.strip():
        errors.append(f"{DEFAULT_EVIDENCE_PACKET}: latency_device must be non-empty")
    if record.latency_sample_count < 100:
        errors.append(
            f"{DEFAULT_EVIDENCE_PACKET}: latency_sample_count must be at least 100"
        )
    if not 0.0 < record.latency_p50_ms <= sys.float_info.max:
        errors.append(
            f"{DEFAULT_EVIDENCE_PACKET}: quantized_latency_status recorded requires latency_p50_ms"
        )
    if not 0.0 < record.latency_p95_ms <= sys.float_info.max:
        errors.append(
            f"{DEFAULT_EVIDENCE_PACKET}: quantized_latency_status recorded requires latency_p95_ms"
        )
    if record.latency_p95_ms < record.latency_p50_ms:
        errors.append(
            f"{DEFAULT_EVIDENCE_PACKET}: latency_p95_ms must be greater than latency_p50_ms"
        )
    return errors


def _render_packet(root: Path, record: EvidenceRecord) -> str:
    """Render the measured values and verified export identity as TOML."""
    binding = record.onnx_binding
    student_artifact = (
        record.student_artifact
        if record.student_artifact.is_absolute()
        else root / record.student_artifact
    )
    teacher_artifact = (
        record.teacher_artifact
        if record.teacher_artifact.is_absolute()
        else root / record.teacher_artifact
    )
    onnx_artifact = (
        record.onnx_artifact
        if record.onnx_artifact.is_absolute()
        else root / record.onnx_artifact
    )
    model_card = (
        record.model_card
        if record.model_card.is_absolute()
        else root / record.model_card
    )
    benchmark_claim_review = (
        record.benchmark_claim_review
        if record.benchmark_claim_review.is_absolute()
        else root / record.benchmark_claim_review
    )

    fields: list[tuple[str, str]] = [
        ("schema_version", _toml_string("1.0.0")),
        ("packet_id", _toml_string("lite-scorer-v2-evidence")),
        ("public_score_claim", "false"),
        ("student_artifact_status", _toml_string("recorded")),
        ("student_candidate", _toml_string(record.student_candidate)),
        (
            "student_artifact_path",
            _toml_string(_display_path(root, record.student_artifact)),
        ),
        ("student_artifact_sha256", _toml_string(_sha256(student_artifact))),
        ("teacher_artifact_status", _toml_string("recorded")),
        (
            "teacher_artifact_path",
            _toml_string(_display_path(root, record.teacher_artifact)),
        ),
        ("teacher_artifact_sha256", _toml_string(_sha256(teacher_artifact))),
        ("heldout_eval_status", _toml_string("recorded")),
        (
            "heldout_eval_dataset",
            _toml_string(_display_path(root, record.heldout_eval_dataset)),
        ),
        ("heldout_eval_rows", str(record.heldout_eval_rows)),
        ("heldout_eval_balanced_accuracy", repr(record.heldout_eval_balanced_accuracy)),
        ("heldout_eval_threshold", repr(record.heldout_eval_threshold)),
        ("onnx_export_status", _toml_string("recorded")),
        ("onnx_artifact_path", _toml_string(_display_path(root, record.onnx_artifact))),
        (
            "onnx_artifact_sha256",
            _toml_string(binding["sha256"] if binding else _sha256(onnx_artifact)),
        ),
        (
            "quantized_latency_status",
            _toml_string(
                "recorded"
                if binding is None or binding["precision"] == "int8"
                else "pending"
            ),
        ),
        ("latency_backend", _toml_string(record.latency_backend)),
        ("latency_device", _toml_string(record.latency_device)),
        ("latency_sample_count", str(record.latency_sample_count)),
        ("latency_p50_ms", repr(record.latency_p50_ms)),
        ("latency_p95_ms", repr(record.latency_p95_ms)),
        ("model_card_status", _toml_string("recorded")),
        ("model_card_path", _toml_string(_display_path(root, record.model_card))),
        ("model_card_sha256", _toml_string(_sha256(model_card))),
        ("benchmark_claim_review_status", _toml_string("recorded")),
        (
            "benchmark_claim_review_path",
            _toml_string(_display_path(root, record.benchmark_claim_review)),
        ),
        (
            "benchmark_claim_review_sha256",
            _toml_string(_sha256(benchmark_claim_review)),
        ),
        (
            "claim_boundary",
            _toml_string(
                "Recorded evidence packet only; no public score claim until the model card and benchmark-claim review are operator approved."
            ),
        ),
    ]
    if binding is not None:
        fields.append(
            ("onnx_evaluated_model_file", _toml_string(binding["model_file"]))
        )
        fields.append(("onnx_precision", _toml_string(binding["precision"])))
        fields.append(
            ("onnx_tokenizer_sha256", _toml_string(binding["tokenizer_sha256"]))
        )
        reduce_range = binding["int8_reduce_range"]
        if reduce_range is not None:
            fields.append(("onnx_int8_reduce_range", str(reduce_range).lower()))
    if record.heldout_eval_dataset_sha256 is not None:
        fields.append(
            (
                "heldout_eval_dataset_sha256",
                _toml_string(record.heldout_eval_dataset_sha256),
            )
        )
    if record.heldout_eval_threshold_source is not None:
        fields.append(
            (
                "heldout_eval_threshold_source",
                _toml_string(record.heldout_eval_threshold_source),
            )
        )
    if record.heldout_eval_result_sha256 is not None:
        fields.append(
            (
                "heldout_eval_result_sha256",
                _toml_string(record.heldout_eval_result_sha256),
            )
        )
    if record.latency_execution_provider is not None:
        fields.append(
            (
                "latency_execution_provider",
                _toml_string(record.latency_execution_provider),
            )
        )
    # REUSE-IgnoreStart
    header = [
        "# SPDX-License-Identifier: Apache-2.0",
        "# Commercial licence available",
        "# Concepts 1996-2026 Miroslav Sotek. All rights reserved.",
        "# Code 2020-2026 Miroslav Sotek. All rights reserved.",
        "# ORCID: 0009-0009-3560-0851",
        "# Contact: www.anulum.li | protoscience@anulum.li",
        "# Director-Class AI - Lite Scorer v2 recorded evidence packet",
        "",
    ]
    # REUSE-IgnoreEnd
    body = [f"{key} = {value}" for key, value in fields]
    return "\n".join(header + body) + "\n"


def record_lite_scorer_v2_evidence(root: Path, record: EvidenceRecord) -> list[str]:
    """Validate the candidate packet before installing it atomically.

    Parameters
    ----------
    root : Path
        Repository root used to resolve relative artifact and output paths.
    record : EvidenceRecord
        Artifact paths, evaluation measurements, and destination for the packet.

    Returns
    -------
    list of str
        Validation errors, or an empty list after successfully writing the packet.

    Raises
    ------
    OSError
        If a required filesystem operation fails.
    """
    root = root.resolve()
    errors = _validate_record_inputs(root, record)
    if errors:
        return errors

    output = (root / record.output).resolve()
    candidate = _render_packet(root, record)
    label = Path(_display_path(root, output))
    validation_errors = validate_lite_scorer_v2_plan(root, (label, candidate))
    if validation_errors:
        return validation_errors

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".lite-scorer-evidence-", dir=output.parent
    ) as directory:
        staged = Path(directory) / output.name
        staged.write_text(candidate, encoding="utf-8")
        try:
            mode = output.stat().st_mode
        except FileNotFoundError:
            pass
        else:
            staged.chmod(S_IMODE(mode))
        staged.replace(output)
    return []


def _load_eval_result(path: Path) -> tuple[dict[str, Any], str | None, list[str]]:
    """Load one evaluator report and name any read or decode failure."""
    try:
        content = path.read_bytes()
        payload = json.loads(content.decode("utf-8"))
    except FileNotFoundError:
        return {}, None, [f"{path}: eval result file does not exist"]
    except OSError as exc:
        return {}, None, [f"{path}: unreadable eval result: {exc}"]
    except (ValueError, RecursionError) as exc:
        return {}, None, [f"{path}: invalid JSON: {exc}"]
    if not isinstance(payload, dict):
        return {}, None, [f"{path}: eval result must be a JSON object"]
    missing = sorted(EVAL_RESULT_FIELDS - set(payload))
    if missing:
        return {}, None, [f"{path}: missing required fields {', '.join(missing)}"]
    return payload, hashlib.sha256(content).hexdigest(), []


def _integer(payload: dict[str, Any], path: Path, field: str) -> tuple[int, list[str]]:
    value = payload[field]
    if isinstance(value, int) and not isinstance(value, bool):
        return value, []
    return 0, [f"{path}: {field} must be an integer"]


def record_lite_scorer_v2_evidence_from_eval_result(
    *,
    root: Path,
    eval_result: Path,
    student_candidate: str,
    student_artifact: Path,
    teacher_artifact: Path,
    onnx_artifact: Path,
    model_card: Path,
    benchmark_claim_review: Path,
    latency_backend: str,
    latency_device: str,
    output: Path = DEFAULT_EVIDENCE_PACKET,
    run_manifest: Path | None = None,
) -> list[str]:
    """Record finite evaluator metrics and verify their ONNX binding.

    Parameters
    ----------
    root : Path
        Repository root for relative artefact and output paths.
    eval_result : Path
        Evaluator JSON file. The packet records the SHA-256 of the bytes read.
        Optional metric aliases and class recalls are checked when present.
    student_candidate : str
        Candidate identifier from the scoring plan.
    student_artifact : Path
        Student weights used for the export.
    teacher_artifact : Path
        Teacher weights used for distillation.
    onnx_artifact : Path
        ONNX model evaluated in the result.
    model_card : Path
        Model card associated with the student.
    benchmark_claim_review : Path
        Review of the proposed claims for the recorded measurements.
    latency_backend : str
        Inference backend used for the timing samples.
    latency_device : str
        Device used for the timing samples.
    output : Path
        Destination for the validated evidence packet.
    run_manifest : Path or None
        Run manifest that the ONNX binding and any frozen threshold must match.

    Returns
    -------
    list of str
        Validation errors, or an empty list when the packet was recorded.
    """
    payload, result_sha256, errors = _load_eval_result(eval_result)
    if errors:
        return errors

    binding = None
    if run_manifest is not None or "onnx_binding" in payload:
        from director_ai.core.scoring.distilled_scorer import (
            inspect_bound_onnx_artifact,
        )

        try:
            binding = (
                inspect_lite_scorer_v2_run_export(
                    root,
                    onnx_artifact,
                    run_manifest,
                    {
                        **payload,
                        "latency_backend": latency_backend,
                        "latency_device": latency_device,
                    },
                )
                if run_manifest is not None
                else inspect_bound_onnx_artifact(root / onnx_artifact)
            )
        except (OSError, ValueError) as exc:
            return [f"{eval_result}: {exc}"]
        if payload.get("onnx_binding") != binding:
            return [f"{eval_result}: evaluated ONNX artifact does not match the export"]
        if latency_backend.casefold() != "onnxruntime":
            return [f"{eval_result}: manifest-bound latency uses ONNX Runtime"]

    rows, row_errors = _integer(payload, eval_result, "heldout_eval_rows")
    balanced_accuracy, ba_errors = read_evaluation_number(
        payload,
        eval_result,
        "heldout_eval_balanced_accuracy",
    )
    threshold, threshold_errors = read_evaluation_number(
        payload,
        eval_result,
        "heldout_eval_threshold",
    )
    latency_sample_count, sample_errors = _integer(
        payload,
        eval_result,
        "latency_sample_count",
    )
    latency_p50_ms, p50_errors = read_evaluation_number(
        payload, eval_result, "latency_p50_ms"
    )
    latency_p95_ms, p95_errors = read_evaluation_number(
        payload, eval_result, "latency_p95_ms"
    )
    errors.extend(
        row_errors
        + ba_errors
        + threshold_errors
        + sample_errors
        + p50_errors
        + p95_errors
    )
    errors.extend(validate_optional_evaluation_numbers(payload, eval_result))
    dataset = payload["heldout_eval_dataset"]
    if not isinstance(dataset, str) or not dataset.strip():
        errors.append(f"{eval_result}: heldout_eval_dataset must be a non-empty string")
    digest = payload.get("heldout_eval_dataset_sha256")
    if "heldout_eval_dataset_sha256" in payload and not isinstance(digest, str):
        errors.append(f"{eval_result}: heldout_eval_dataset_sha256 must be a string")
    threshold_source = payload.get("heldout_eval_threshold_source")
    execution_provider = payload.get("latency_execution_provider")
    if "latency_execution_provider" in payload and not isinstance(
        execution_provider, str
    ):
        errors.append(f"{eval_result}: latency_execution_provider must be a string")
    if "heldout_eval_threshold_source" in payload and not isinstance(
        threshold_source, str
    ):
        errors.append(f"{eval_result}: heldout_eval_threshold_source must be a string")
    if errors:
        return errors

    record = EvidenceRecord(
        student_candidate=student_candidate,
        student_artifact=student_artifact,
        teacher_artifact=teacher_artifact,
        heldout_eval_dataset=Path(dataset),
        heldout_eval_rows=rows,
        heldout_eval_balanced_accuracy=balanced_accuracy,
        heldout_eval_threshold=threshold,
        onnx_artifact=onnx_artifact,
        model_card=model_card,
        benchmark_claim_review=benchmark_claim_review,
        latency_backend=latency_backend,
        latency_device=latency_device,
        latency_sample_count=latency_sample_count,
        latency_p50_ms=latency_p50_ms,
        latency_p95_ms=latency_p95_ms,
        output=output,
        onnx_binding=binding,
        heldout_eval_dataset_sha256=digest if isinstance(digest, str) else None,
        heldout_eval_threshold_source=(
            threshold_source if isinstance(threshold_source, str) else None
        ),
        heldout_eval_result_sha256=result_sha256,
        latency_execution_provider=(
            execution_provider if isinstance(execution_provider, str) else None
        ),
    )
    return record_lite_scorer_v2_evidence(root, record)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Repository root")
    parser.add_argument("--eval-result", type=Path)
    parser.add_argument(
        "--run-manifest", type=Path, help="Require evidence matching this run manifest"
    )
    parser.add_argument(
        "--student-candidate", required=True, choices=sorted(REQUIRED_STUDENTS)
    )
    parser.add_argument("--student-artifact", required=True, type=Path)
    parser.add_argument("--teacher-artifact", required=True, type=Path)
    parser.add_argument("--heldout-eval-dataset", type=Path)
    parser.add_argument("--heldout-eval-rows", type=int)
    parser.add_argument("--heldout-eval-balanced-accuracy", type=float)
    parser.add_argument("--heldout-eval-threshold", type=float)
    parser.add_argument("--onnx-artifact", required=True, type=Path)
    parser.add_argument("--model-card", required=True, type=Path)
    parser.add_argument("--benchmark-claim-review", required=True, type=Path)
    parser.add_argument("--latency-backend", required=True)
    parser.add_argument("--latency-device", required=True)
    parser.add_argument("--latency-sample-count", type=int)
    parser.add_argument("--latency-p50-ms", type=float)
    parser.add_argument("--latency-p95-ms", type=float)
    parser.add_argument("--output", type=Path, default=DEFAULT_EVIDENCE_PACKET)
    return parser


def _missing_manual_args(args: argparse.Namespace) -> list[str]:
    required = (
        "heldout_eval_dataset",
        "heldout_eval_rows",
        "heldout_eval_balanced_accuracy",
        "heldout_eval_threshold",
        "latency_sample_count",
        "latency_p50_ms",
        "latency_p95_ms",
    )
    return [
        f"--{field.replace('_', '-')}"
        for field in required
        if getattr(args, field) is None
    ]


def main(argv: list[str] | None = None) -> int:
    """Record the requested evidence packet and report validation errors.

    Parameters
    ----------
    argv : list of str or None
        Arguments following the program name. Use process arguments if omitted.

    Returns
    -------
    int
        Zero after recording evidence, or one for invalid inputs or evidence.

    Raises
    ------
    SystemExit
        If argument parsing prints help or rejects invalid command syntax.
    """
    args = _build_parser().parse_args(argv)
    if args.run_manifest is not None and args.eval_result is None:
        print("--run-manifest requires --eval-result", file=sys.stderr)
        return 1
    if args.eval_result is not None:
        errors = record_lite_scorer_v2_evidence_from_eval_result(
            root=args.root,
            eval_result=args.eval_result,
            student_candidate=args.student_candidate,
            student_artifact=args.student_artifact,
            teacher_artifact=args.teacher_artifact,
            onnx_artifact=args.onnx_artifact,
            model_card=args.model_card,
            benchmark_claim_review=args.benchmark_claim_review,
            latency_backend=args.latency_backend,
            latency_device=args.latency_device,
            output=args.output,
            run_manifest=args.run_manifest,
        )
        if errors:
            for error in errors:
                print(error, file=sys.stderr)
            return 1
        print("lite_scorer_v2_evidence_recorded")
        return 0

    missing = _missing_manual_args(args)
    if missing:
        print(
            f"missing required arguments without --eval-result: {', '.join(missing)}",
            file=sys.stderr,
        )
        return 1
    record = EvidenceRecord(
        student_candidate=args.student_candidate,
        student_artifact=args.student_artifact,
        teacher_artifact=args.teacher_artifact,
        heldout_eval_dataset=args.heldout_eval_dataset,
        heldout_eval_rows=args.heldout_eval_rows,
        heldout_eval_balanced_accuracy=args.heldout_eval_balanced_accuracy,
        heldout_eval_threshold=args.heldout_eval_threshold,
        onnx_artifact=args.onnx_artifact,
        model_card=args.model_card,
        benchmark_claim_review=args.benchmark_claim_review,
        latency_backend=args.latency_backend,
        latency_device=args.latency_device,
        latency_sample_count=args.latency_sample_count,
        latency_p50_ms=args.latency_p50_ms,
        latency_p95_ms=args.latency_p95_ms,
        output=args.output,
    )
    errors = record_lite_scorer_v2_evidence(args.root, record)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print("lite_scorer_v2_evidence_recorded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

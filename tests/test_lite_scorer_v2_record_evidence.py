# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Lite Scorer v2 evidence recording tests

"""Check the Lite Scorer v2 recorder against source artifacts and evaluator results."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tomllib
from dataclasses import replace
from pathlib import Path
from stat import S_IMODE

ROOT = Path(__file__).resolve().parents[1]
RECORDER = ROOT / "tools" / "record_lite_scorer_v2_evidence.py"
VALIDATOR = ROOT / "tools" / "validate_lite_scorer_v2_plan.py"

RECORDER_SPEC = importlib.util.spec_from_file_location(
    "record_lite_scorer_v2_evidence", RECORDER
)
assert RECORDER_SPEC is not None
assert RECORDER_SPEC.loader is not None
RECORDER_MODULE = importlib.util.module_from_spec(RECORDER_SPEC)
sys.modules[RECORDER_SPEC.name] = RECORDER_MODULE
RECORDER_SPEC.loader.exec_module(RECORDER_MODULE)

VALIDATOR_SPEC = importlib.util.spec_from_file_location(
    "validate_lite_scorer_v2_plan", VALIDATOR
)
assert VALIDATOR_SPEC is not None
assert VALIDATOR_SPEC.loader is not None
VALIDATOR_MODULE = importlib.util.module_from_spec(VALIDATOR_SPEC)
sys.modules[VALIDATOR_SPEC.name] = VALIDATOR_MODULE
VALIDATOR_SPEC.loader.exec_module(VALIDATOR_MODULE)

EvidenceRecord = RECORDER_MODULE.EvidenceRecord
record_lite_scorer_v2_evidence = RECORDER_MODULE.record_lite_scorer_v2_evidence
record_lite_scorer_v2_evidence_from_eval_result = (
    RECORDER_MODULE.record_lite_scorer_v2_evidence_from_eval_result
)
validate_lite_scorer_v2_plan = VALIDATOR_MODULE.validate_lite_scorer_v2_plan


def _write_plan(root: Path) -> None:
    (root / "benchmarks").mkdir()
    (root / "benchmarks" / "lite_scorer_v2_plan.toml").write_text(
        """
schema_version = "1.0.0"
plan_id = "lite-scorer-v2-distillation"
public_score_claim = false
claim_boundary = "Design and readiness plan only; no public score claim."
student_candidates = ["minilm_l6", "mobilebert", "distilbert"]
teacher_artifact_required = true
heldout_eval_required = true
onnx_export_required = true
quantized_latency_required = true
minimum_real_eval_rows = 1000
status = "training_ready"
evidence_packet = "benchmarks/lite_scorer_v2_evidence_packet.toml"
""".strip(),
        encoding="utf-8",
    )


def _write_public_claim_surfaces(root: Path) -> None:
    (root / "docs-site" / "guide").mkdir(parents=True)
    (root / "docs-site" / "guide" / "scoring.md").write_text(
        "Lite Scorer v2 requires recorded evidence.\n",
        encoding="utf-8",
    )
    (root / "docs-site" / "installation.md").write_text(
        "Lite Scorer v2 requires recorded evidence.\n",
        encoding="utf-8",
    )


def _write_artifacts(root: Path) -> tuple[Path, Path, Path, Path, Path]:
    model_dir = root / "MODELS" / "lite-scorer-v2"
    model_dir.mkdir(parents=True)
    student = model_dir / "student.bin"
    teacher = model_dir / "teacher.bin"
    onnx = model_dir / "model.onnx"
    model_card = model_dir / "model_card.md"
    claim_review = root / "benchmarks" / "lite_scorer_v2_claim_review.md"
    student.write_bytes(b"student artefact\n")
    teacher.write_bytes(b"teacher artefact\n")
    onnx.write_bytes(b"onnx artefact\n")
    model_card.write_text("Lite Scorer v2 model card.\n", encoding="utf-8")
    claim_review.write_text(
        "Benchmark claim review: no public score claim.\n",
        encoding="utf-8",
    )
    return student, teacher, onnx, model_card, claim_review


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_lite_scorer_v2_evidence_recorder_writes_valid_packet(
    tmp_path: Path,
) -> None:
    """Record the supplied artifact digests and observed measurements in a valid packet."""
    _write_plan(tmp_path)
    _write_public_claim_surfaces(tmp_path)
    student, teacher, onnx, model_card, claim_review = _write_artifacts(tmp_path)

    record = EvidenceRecord(
        student_candidate="minilm_l6",
        student_artifact=student,
        teacher_artifact=teacher,
        heldout_eval_dataset=Path("benchmarks/heldout/lite_scorer_v2.jsonl"),
        heldout_eval_rows=1200,
        heldout_eval_balanced_accuracy=0.7425,
        heldout_eval_threshold=0.51,
        onnx_artifact=onnx,
        model_card=model_card,
        benchmark_claim_review=claim_review,
        latency_backend="onnxruntime",
        latency_device="cpu:amd-ryzen-9-7950x",
        latency_sample_count=250,
        latency_p50_ms=3.4,
        latency_p95_ms=6.8,
    )

    errors = record_lite_scorer_v2_evidence(tmp_path, record)

    assert errors == []
    packet_path = tmp_path / "benchmarks" / "lite_scorer_v2_evidence_packet.toml"
    packet = tomllib.loads(packet_path.read_text(encoding="utf-8"))
    assert packet["student_artifact_status"] == "recorded"
    assert packet["student_artifact_sha256"] == _sha256(student)
    assert packet["teacher_artifact_sha256"] == _sha256(teacher)
    assert packet["onnx_artifact_sha256"] == _sha256(onnx)
    assert packet["model_card_sha256"] == _sha256(model_card)
    assert packet["benchmark_claim_review_sha256"] == _sha256(claim_review)
    assert packet["heldout_eval_rows"] == 1200
    assert packet["latency_p95_ms"] == 6.8

    packet_path.chmod(0o640)
    previous = packet_path.stat()
    previous_bytes = packet_path.read_bytes()
    errors = record_lite_scorer_v2_evidence(
        tmp_path, replace(record, heldout_eval_rows=999)
    )
    assert len(errors) == 1 and "heldout_eval_rows" in errors[0]
    assert packet_path.read_bytes() == previous_bytes
    kept = packet_path.stat()
    assert (kept.st_ino, kept.st_mtime_ns) == (previous.st_ino, previous.st_mtime_ns)

    errors = record_lite_scorer_v2_evidence(
        tmp_path, replace(record, heldout_eval_rows=1300)
    )
    assert errors == []
    assert tomllib.loads(packet_path.read_text())["heldout_eval_rows"] == 1300
    renewed = packet_path.stat()
    assert renewed.st_ino != previous.st_ino
    assert S_IMODE(renewed.st_mode) == S_IMODE(previous.st_mode)
    assert validate_lite_scorer_v2_plan(tmp_path) == []
    assert any(
        "release evidence requires a bound INT8 evaluation" in error
        for error in validate_lite_scorer_v2_plan(
            tmp_path, require_recorded_evidence=True
        )
    )


def test_lite_scorer_v2_evidence_recorder_rejects_missing_artifact(
    tmp_path: Path,
) -> None:
    """Report a missing student artifact before writing an evidence packet."""
    _write_plan(tmp_path)
    _write_public_claim_surfaces(tmp_path)
    student, teacher, onnx, model_card, claim_review = _write_artifacts(tmp_path)
    missing_student = student.with_name("missing-student.bin")
    record = EvidenceRecord(
        student_candidate="minilm_l6",
        student_artifact=missing_student,
        teacher_artifact=teacher,
        heldout_eval_dataset=Path("benchmarks/heldout/lite_scorer_v2.jsonl"),
        heldout_eval_rows=1200,
        heldout_eval_balanced_accuracy=0.7425,
        heldout_eval_threshold=0.51,
        onnx_artifact=onnx,
        model_card=model_card,
        benchmark_claim_review=claim_review,
        latency_backend="onnxruntime",
        latency_device="cpu:amd-ryzen-9-7950x",
        latency_sample_count=250,
        latency_p50_ms=3.4,
        latency_p95_ms=6.8,
    )

    errors = record_lite_scorer_v2_evidence(tmp_path, record)

    assert errors == [f"{missing_student}: artifact file does not exist"]


def test_lite_scorer_v2_evidence_recorder_rejects_impossible_latency(
    tmp_path: Path,
) -> None:
    """Reject a 95th-percentile latency below the median."""
    _write_plan(tmp_path)
    _write_public_claim_surfaces(tmp_path)
    student, teacher, onnx, model_card, claim_review = _write_artifacts(tmp_path)
    record = EvidenceRecord(
        student_candidate="minilm_l6",
        student_artifact=student,
        teacher_artifact=teacher,
        heldout_eval_dataset=Path("benchmarks/heldout/lite_scorer_v2.jsonl"),
        heldout_eval_rows=1200,
        heldout_eval_balanced_accuracy=0.7425,
        heldout_eval_threshold=0.51,
        onnx_artifact=onnx,
        model_card=model_card,
        benchmark_claim_review=claim_review,
        latency_backend="onnxruntime",
        latency_device="cpu:amd-ryzen-9-7950x",
        latency_sample_count=250,
        latency_p50_ms=6.8,
        latency_p95_ms=3.4,
    )

    errors = record_lite_scorer_v2_evidence(tmp_path, record)

    assert errors == [
        "benchmarks/lite_scorer_v2_evidence_packet.toml: latency_p95_ms must be greater than latency_p50_ms"
    ]


def test_lite_scorer_v2_evidence_recorder_consumes_eval_result_json(
    tmp_path: Path,
) -> None:
    """Carry the evaluator's row count and measured accuracy into the evidence packet."""
    _write_plan(tmp_path)
    _write_public_claim_surfaces(tmp_path)
    student, teacher, onnx, model_card, claim_review = _write_artifacts(tmp_path)
    eval_result = tmp_path / "benchmarks" / "results" / "lite_scorer_v2_eval.json"
    eval_result.parent.mkdir(parents=True)
    eval_result.write_text(
        json.dumps(
            {
                "heldout_eval_dataset": "benchmarks/heldout/lite_scorer_v2.jsonl",
                "heldout_eval_rows": 1500,
                "heldout_eval_balanced_accuracy": 0.8125,
                "heldout_eval_threshold": 0.57,
                "latency_sample_count": 300,
                "latency_p50_ms": 2.9,
                "latency_p95_ms": 5.7,
            }
        ),
        encoding="utf-8",
    )

    errors = record_lite_scorer_v2_evidence_from_eval_result(
        root=tmp_path,
        eval_result=eval_result,
        student_candidate="minilm_l6",
        student_artifact=student,
        teacher_artifact=teacher,
        onnx_artifact=onnx,
        model_card=model_card,
        benchmark_claim_review=claim_review,
        latency_backend="onnxruntime",
        latency_device="cpu:amd-ryzen-9-7950x",
    )

    assert errors == []
    packet = tomllib.loads(
        (tmp_path / "benchmarks" / "lite_scorer_v2_evidence_packet.toml").read_text(
            encoding="utf-8"
        )
    )
    assert packet["heldout_eval_rows"] == 1500
    assert packet["heldout_eval_balanced_accuracy"] == 0.8125
    assert packet["heldout_eval_threshold"] == 0.57
    assert packet["latency_sample_count"] == 300
    assert packet["latency_p50_ms"] == 2.9
    assert packet["latency_p95_ms"] == 5.7
    assert packet["student_artifact_sha256"] == _sha256(student)
    assert validate_lite_scorer_v2_plan(tmp_path) == []

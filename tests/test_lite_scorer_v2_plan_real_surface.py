# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Lite Scorer v2 plan validator real-surface tests
"""Real subprocess coverage for the Lite Scorer v2 plan validator CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VALIDATOR = ROOT / "tools" / "validate_lite_scorer_v2_plan.py"
RECORDER = ROOT / "tools" / "record_lite_scorer_v2_evidence.py"


def _write_pending_packet(root: Path, *, public_score_claim: bool = False) -> None:
    """Write a minimal Lite Scorer v2 evidence packet under ``root``."""
    benchmarks = root / "benchmarks"
    benchmarks.mkdir(parents=True, exist_ok=True)
    (benchmarks / "lite_scorer_v2_evidence_packet.toml").write_text(
        f"""
schema_version = "1.0.0"
packet_id = "lite-scorer-v2-evidence"
public_score_claim = {str(public_score_claim).lower()}
student_artifact_status = "pending"
teacher_artifact_status = "pending"
heldout_eval_status = "pending"
onnx_export_status = "pending"
quantized_latency_status = "pending"
model_card_status = "pending"
benchmark_claim_review_status = "pending"
claim_boundary = "Evidence packet placeholder only; no public score claim."
""".strip(),
        encoding="utf-8",
    )


def _write_plan(root: Path, *, public_score_claim: bool = False) -> None:
    """Write a minimal Lite Scorer v2 readiness plan under ``root``."""
    benchmarks = root / "benchmarks"
    benchmarks.mkdir(parents=True, exist_ok=True)
    (benchmarks / "lite_scorer_v2_plan.toml").write_text(
        f"""
schema_version = "1.0.0"
plan_id = "lite-scorer-v2"
public_score_claim = {str(public_score_claim).lower()}
claim_boundary = "Design and readiness plan only; no public score claim."
student_candidates = ["minilm_l6", "mobilebert", "distilbert"]
teacher_artifact_required = true
heldout_eval_required = true
onnx_export_required = true
quantized_latency_required = true
minimum_real_eval_rows = 1000
status = "design_ready"
evidence_packet = "benchmarks/lite_scorer_v2_evidence_packet.toml"
""".strip(),
        encoding="utf-8",
    )


def test_lite_scorer_v2_validator_cli_refuses_unbound_archive_for_release() -> None:
    """The public CLI preserves the history while refusing unbound release evidence."""
    result = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            "--require-recorded-evidence",
            str(ROOT),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=8,
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert "release evidence requires a bound INT8 evaluation" in result.stderr


def test_lite_scorer_v2_validator_cli_rejects_public_score_claim(
    tmp_path: Path,
) -> None:
    """The production CLI should reject premature public score claims."""
    _write_plan(tmp_path, public_score_claim=True)
    _write_pending_packet(tmp_path)

    result = subprocess.run(
        [sys.executable, str(VALIDATOR), str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=8,
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert (
        "benchmarks/lite_scorer_v2_plan.toml: public_score_claim must be false"
        in result.stderr
    )


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    ("filename", "field", "value", "error"),
    [
        (
            "lite_scorer_v2_plan.toml",
            "student_candidates",
            '["minilm_l6", "mobilebert", {name = "distilbert"}]',
            "student_candidates must be",
        ),
        (
            "lite_scorer_v2_plan.toml",
            "status",
            '["design_ready"]',
            "unsupported status",
        ),
        (
            "lite_scorer_v2_evidence_packet.toml",
            "student_artifact_status",
            '["recorded"]',
            "unsupported student_artifact_status",
        ),
        (
            "lite_scorer_v2_evidence_packet.toml",
            "quantized_latency_status",
            '{state = "recorded"}',
            "unsupported quantized_latency_status",
        ),
        (
            "lite_scorer_v2_evidence_packet.toml",
            "student_candidate",
            '{name = "minilm_l6"}',
            "student_artifact_status recorded requires student_candidate from",
        ),
    ],
)
def test_validator_cli_reports_compound_values_in_named_fields(
    tmp_path: Path, strict: bool, filename: str, field: str, value: str, error: str
) -> None:
    """Report invalid enum and candidate shapes in schema and release modes."""
    benchmarks = tmp_path / "benchmarks"
    benchmarks.mkdir()
    for source in ("lite_scorer_v2_plan.toml", "lite_scorer_v2_evidence_packet.toml"):
        (benchmarks / source).write_bytes((ROOT / "benchmarks" / source).read_bytes())
    damaged = benchmarks / filename
    lines = damaged.read_text(encoding="utf-8").splitlines(keepends=True)
    prefix = f"{field} = "
    assert sum(line.startswith(prefix) for line in lines) == 1
    damaged.write_text(
        "".join(
            f"{prefix}{value}\n" if line.startswith(prefix) else line for line in lines
        ),
        encoding="utf-8",
    )
    args = [sys.executable, str(VALIDATOR), str(tmp_path)]
    if strict:
        args.append("--require-recorded-evidence")

    result = subprocess.run(
        args, check=False, capture_output=True, text=True, timeout=8
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert f"benchmarks/{filename}: {error}" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    "filename", ["lite_scorer_v2_plan.toml", "lite_scorer_v2_evidence_packet.toml"]
)
@pytest.mark.parametrize(
    ("invalid_bytes", "error"),
    [
        (b"\xff", "invalid TOML"),
        (b"status = " + b"[" * 2048, "invalid TOML"),
        (None, "unreadable TOML"),
    ],
    ids=["invalid-utf8", "excessive-nesting", "unreadable-file"],
)
def test_validator_cli_reports_documents_it_cannot_decode_or_read(
    tmp_path: Path, filename: str, invalid_bytes: bytes | None, error: str
) -> None:
    """Convert encoding, excessive nesting and file read errors to CLI failures."""
    _write_plan(tmp_path)
    _write_pending_packet(tmp_path)
    target = tmp_path / "benchmarks" / filename
    if invalid_bytes is None:
        target.unlink()
        target.mkdir()
    else:
        target.write_bytes(invalid_bytes)

    result = subprocess.run(
        [sys.executable, str(VALIDATOR), str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=8,
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert f"benchmarks/{filename}: {error}" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    ("filename", "error"),
    [
        ("lite_scorer_v2_plan.toml", "missing Lite Scorer v2 plan"),
        (
            "lite_scorer_v2_evidence_packet.toml",
            "missing Lite Scorer v2 evidence packet",
        ),
    ],
)
def test_validator_cli_reports_missing_toml(
    tmp_path: Path, filename: str, error: str
) -> None:
    """Keep the named missing-document errors when a required file is absent."""
    _write_plan(tmp_path)
    _write_pending_packet(tmp_path)
    (tmp_path / "benchmarks" / filename).unlink()

    result = subprocess.run(
        [sys.executable, str(VALIDATOR), str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=8,
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.strip() == f"benchmarks/{filename}: {error}"


def test_validator_cli_requires_companion_statuses_for_recorded_evidence(
    tmp_path: Path,
) -> None:
    """Require the model card and benchmark review when evidence is recorded."""
    _write_plan(tmp_path)
    relative = Path("benchmarks/lite_scorer_v2_evidence_packet.toml")
    content = (ROOT / relative).read_text(encoding="utf-8")
    for status in ("model_card_status", "benchmark_claim_review_status"):
        recorded = f'{status} = "recorded"'
        assert recorded in content
        content = content.replace(recorded, f'{status} = "pending"')
    (tmp_path / relative).write_text(content, encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(VALIDATOR), str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=8,
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert "requires model_card_status recorded" in result.stderr
    assert "requires benchmark_claim_review_status recorded" in result.stderr


@pytest.mark.parametrize(
    "payload",
    [b"\xff", b"student_candidate = " + b"[" * 2048],
    ids=["invalid-utf8", "excessive-nesting"],
)
def test_plan_bound_cli_reports_malformed_run_manifest(
    tmp_path: Path, payload: bytes
) -> None:
    """Reject malformed run manifests before checking artifacts or replacing evidence."""
    _write_plan(tmp_path)
    packet = tmp_path / "benchmarks/lite_scorer_v2_evidence_packet.toml"
    recorded = (ROOT / "benchmarks" / packet.name).read_bytes()
    packet.write_bytes(
        recorded + b'\nonnx_precision = "int8"\nonnx_int8_reduce_range = true\n'
    )
    original = packet.read_bytes()
    manifest = tmp_path / "invalid-run.toml"
    manifest.write_bytes(payload)
    result_file = tmp_path / "evaluation.json"
    result_file.write_text(
        json.dumps(tomllib.loads(recorded.decode("utf-8"))), encoding="utf-8"
    )
    strict = [str(VALIDATOR), str(tmp_path), "--require-recorded-evidence"]
    record = [
        str(RECORDER),
        str(tmp_path),
        "--eval-result",
        str(result_file),
        "--student-candidate",
        "minilm_l6",
        "--student-artifact",
        "student.safetensors",
        "--teacher-artifact",
        "teacher.safetensors",
        "--onnx-artifact",
        "model.onnx",
        "--model-card",
        "model-card.md",
        "--benchmark-claim-review",
        "claim-review.md",
        "--latency-backend",
        "onnxruntime",
        "--latency-device",
        "cpu",
    ]

    for command in (strict, record):
        result = subprocess.run(
            [sys.executable, *command, "--run-manifest", str(manifest)],
            check=False,
            capture_output=True,
            text=True,
            timeout=8,
        )

        assert result.returncode == 1
        assert result.stdout == ""
        assert f"{manifest}: invalid run manifest" in result.stderr
        assert "Traceback" not in result.stderr
        assert packet.read_bytes() == original

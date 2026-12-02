# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Lite Scorer v2 evidence recorder real-surface tests
"""Real subprocess coverage for the Lite Scorer v2 evidence recorder CLI."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDER = ROOT / "tools" / "record_lite_scorer_v2_evidence.py"


def _write_plan(root: Path) -> None:
    """Write the Lite Scorer v2 plan required by the validator."""
    benchmarks = root / "benchmarks"
    benchmarks.mkdir(parents=True, exist_ok=True)
    (benchmarks / "lite_scorer_v2_plan.toml").write_text(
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
""".strip()
        + "\n",
        encoding="utf-8",
    )


def _write_run_manifest(root: Path) -> Path:
    """Use the maintained manifest and its required local training entry point."""
    relative = Path("benchmarks/lite_scorer_v2_run_manifest.toml")
    manifest = root / relative
    shutil.copyfile(ROOT / relative, manifest)
    script = Path("training/train_distillation.py")
    (root / script).parent.mkdir()
    shutil.copyfile(ROOT / script, root / script)
    return manifest


def _write_public_claim_surfaces(root: Path) -> None:
    """Write public documentation surfaces checked by the plan validator."""
    guide = root / "docs-site" / "guide"
    guide.mkdir(parents=True, exist_ok=True)
    (guide / "scoring.md").write_text(
        "Lite Scorer v2 requires recorded evidence.\n",
        encoding="utf-8",
    )
    (root / "docs-site" / "installation.md").write_text(
        "Lite Scorer v2 requires recorded evidence.\n",
        encoding="utf-8",
    )


def _write_artifacts(root: Path) -> tuple[Path, Path, Path, Path, Path]:
    """Write local artefacts whose hashes must appear in the evidence packet."""
    manifest = ROOT / "benchmarks/lite_scorer_v2_run_manifest.toml"
    plan = tomllib.loads(manifest.read_text(encoding="utf-8"))
    student = root / plan["student_artifact"]
    teacher = root / plan["teacher_artifact"]
    onnx = root / plan["onnx_artifact"]
    model_card = root / plan["model_card"]
    claim_review = root / plan["benchmark_claim_review"]
    for artifact in (student, teacher, onnx, model_card, claim_review):
        artifact.parent.mkdir(parents=True, exist_ok=True)
    student.write_bytes(b"student artefact bytes\n")
    teacher.write_bytes(b"teacher artefact bytes\n")
    onnx.write_bytes(b"onnx artefact bytes\n")
    (onnx.parent / "tokenizer.json").write_text("{}", encoding="utf-8")
    model_card.write_text("Lite Scorer v2 model card.\n", encoding="utf-8")
    claim_review.write_text(
        "Benchmark claim review: no public score claim.\n",
        encoding="utf-8",
    )
    return student, teacher, onnx, model_card, claim_review


def _write_eval_result(
    root: Path, binding: Mapping[str, str | bool | None] | None = None
) -> Path:
    """Write evaluator JSON consumed by the evidence recorder CLI."""
    eval_result = root / "benchmarks" / "results" / "lite_scorer_v2_eval.json"
    eval_result.parent.mkdir(parents=True, exist_ok=True)
    extra = (
        {
            "onnx_binding": binding,
            "latency_execution_provider": "CPUExecutionProvider",
        }
        if binding
        else {}
    )
    eval_result.write_text(
        json.dumps(
            {
                "heldout_eval_dataset": "benchmarks/heldout/lite_scorer_v2.jsonl",
                "heldout_eval_rows": 1500,
                "heldout_eval_balanced_accuracy": 0.8125,
                "heldout_eval_threshold": 0.57,
                "heldout_eval_threshold_source": "provided",
                "latency_sample_count": 100,
                "latency_p50_ms": 2.9,
                "latency_p95_ms": 5.7,
                **extra,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return eval_result


def _sha256(path: Path) -> str:
    """Return the SHA-256 hex digest for ``path``."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tokeniser_digest(onnx: Path) -> str:
    """Compute the test bundle's one-asset tokeniser identity."""
    names = {"tokenizer.json": _sha256(onnx.with_name("tokenizer.json"))}
    return hashlib.sha256(
        json.dumps(names, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _assert_refused(argv: list[str], *diagnostics: str) -> None:
    """Require the real command to reject its inputs with the given errors."""
    result = subprocess.run(
        argv, check=False, capture_output=True, text=True, timeout=8
    )
    assert result.returncode == 1
    for diagnostic in diagnostics:
        assert diagnostic in result.stderr


def _assert_companion_artefacts_checked(
    release: list[str], packet: Path, planned_files: Mapping[str, Path]
) -> None:
    """Exercise exact path and current-byte verification at the release entry point."""
    original = packet.read_text(encoding="utf-8")
    metadata = tomllib.loads(original)
    for name, path in planned_files.items():
        contents = path.read_bytes()
        path.write_bytes(contents + b"\nchanged after recording")
        _assert_refused(release, f"recorded {name} SHA-256 does not match")
        path.write_bytes(contents)

    teacher = planned_files["teacher_artifact"]
    alternate = teacher.with_name("alternate.safetensors")
    teacher.rename(alternate)
    _assert_refused(release, "planned teacher_artifact is missing or not a file")
    teacher.write_bytes(alternate.read_bytes())
    packet.write_text(
        original.replace(metadata["teacher_artifact_path"], alternate.as_posix()),
        encoding="utf-8",
    )
    _assert_refused(release, "recorded teacher_artifact path does not match")
    packet.write_text(
        original.replace(
            'student_candidate = "minilm_l6"', 'student_candidate = "distilbert"'
        ),
        encoding="utf-8",
    )
    _assert_refused(release, "recorded student candidate does not match")
    packet.write_text(original, encoding="utf-8")


def _assert_alternate_packet_checked(
    argv: list[str], eval_result: Path, default: Path
) -> None:
    """Apply policy to the requested output even when the default packet differs."""
    original = eval_result.read_bytes()
    previous_packet = default.read_bytes()
    output = default.parent / "alternate" / "evidence.toml"
    alternate = list(argv)
    alternate[alternate.index("--output") + 1] = str(output)
    entry = json.loads(original)
    entry["heldout_eval_rows"] = 999
    eval_result.write_text(json.dumps(entry), encoding="utf-8")
    _assert_refused(alternate, "alternate/evidence.toml", "heldout_eval_rows")
    assert not output.parent.exists()
    assert default.read_bytes() == previous_packet

    eval_result.write_bytes(original)
    archived = default.with_name("archived-evidence.toml")
    default.rename(archived)
    try:
        result = subprocess.run(
            alternate, check=False, capture_output=True, text=True, timeout=8
        )
        assert result.returncode == 0, result.stderr
        assert not default.exists()
        assert output.read_bytes() == previous_packet
    finally:
        archived.rename(default)


def _assert_non_finite_evidence_refused(
    argv: list[str], release_argv: list[str], eval_result: Path, output: Path
) -> None:
    """Exercise JSON, manual and release TOML refusal through their CLIs."""
    argv = list(argv)
    manifest_pos = argv.index("--run-manifest")
    del argv[manifest_pos : manifest_pos + 2]
    original_json = eval_result.read_bytes()
    original_packet = output.read_bytes()
    payload = json.loads(original_json)
    payload.update(
        true_positive_rate=0.9,
        true_negative_rate=0.725,
        threshold=payload["heldout_eval_threshold"],
        balanced_accuracy=payload["heldout_eval_balanced_accuracy"],
        rows=payload["heldout_eval_rows"],
    )
    eval_result.write_text(json.dumps(payload), encoding="utf-8")
    finite_result = subprocess.run(
        argv, check=False, capture_output=True, text=True, timeout=8
    )
    assert finite_result.returncode == 0, finite_result.stderr
    alias_packet = original_packet.replace(
        hashlib.sha256(original_json).hexdigest().encode(),
        _sha256(eval_result).encode(),
    )
    assert alias_packet != original_packet
    assert output.read_bytes() == alias_packet

    payload.update(
        true_positive_rate=float("nan"),
        true_negative_rate=float("inf"),
        threshold=-float("inf"),
        balanced_accuracy=float("nan"),
        rows=float("inf"),
    )
    overflow = json.dumps(payload).replace(
        '"true_negative_rate": Infinity', '"true_negative_rate": 1e309'
    )
    assert '"true_negative_rate": 1e309' in overflow
    eval_result.write_text(overflow, encoding="utf-8")
    _assert_refused(
        argv,
        "true_positive_rate must be finite",
        "true_negative_rate must be finite",
        "threshold must be finite",
        "balanced_accuracy must be finite",
        "rows must be finite",
    )
    assert output.read_bytes() == alias_packet
    payload = json.loads(original_json)
    payload["heldout_eval_balanced_accuracy"] = float("nan")
    payload["latency_p95_ms"] = float("inf")
    eval_result.write_text(json.dumps(payload), encoding="utf-8")
    _assert_refused(
        argv,
        "heldout_eval_balanced_accuracy must be finite",
        "latency_p95_ms must be finite",
    )
    assert output.read_bytes() == alias_packet
    eval_result.write_bytes(original_json)
    restored = subprocess.run(
        argv, check=False, capture_output=True, text=True, timeout=8
    )
    assert restored.returncode == 0, restored.stderr
    assert output.read_bytes() == original_packet

    manual = list(argv)
    index = manual.index("--eval-result")
    del manual[index : index + 2]
    manual.extend(
        [
            "--heldout-eval-dataset=benchmarks/heldout/lite_scorer_v2.jsonl",
            "--heldout-eval-rows=1500",
            "--heldout-eval-balanced-accuracy=nan",
            "--heldout-eval-threshold=0.53",
            "--latency-sample-count=300",
            "--latency-p50-ms=nan",
            "--latency-p95-ms=inf",
        ]
    )
    _assert_refused(
        manual,
        "heldout_eval_balanced_accuracy must be in [0, 1]",
        "quantized_latency_status recorded requires latency_p50_ms",
        "quantized_latency_status recorded requires latency_p95_ms",
    )
    assert output.read_bytes() == original_packet

    invalid_packet = original_packet.replace(
        b"latency_p95_ms = 5.7", b"latency_p95_ms = inf"
    )
    assert invalid_packet != original_packet
    output.write_bytes(invalid_packet)
    _assert_refused(
        release_argv, "quantized_latency_status recorded requires latency_p95_ms"
    )
    output.write_bytes(original_packet)


def test_lite_scorer_v2_evidence_recorder_cli_records_eval_result(
    tmp_path: Path,
) -> None:
    """The production CLI should record validated evidence from evaluator JSON."""
    _write_plan(tmp_path)
    run_manifest = _write_run_manifest(tmp_path)
    _write_public_claim_surfaces(tmp_path)
    student, teacher, onnx, model_card, claim_review = _write_artifacts(tmp_path)
    binding: dict[str, str | bool | None] = {
        "model_file": onnx.name,
        "sha256": _sha256(onnx),
        "precision": "int8",
        "int8_reduce_range": True,
        "tokenizer_sha256": _tokeniser_digest(onnx),
    }
    export_manifest = onnx.parent / "director_onnx_manifest.json"
    export_manifest.write_text(
        json.dumps({"schema": "director-ai.onnx-export.v1", **binding}),
        encoding="utf-8",
    )
    eval_result = _write_eval_result(tmp_path, binding)
    output = tmp_path / "benchmarks" / "lite_scorer_v2_evidence_packet.toml"

    result = subprocess.run(
        [
            sys.executable,
            str(RECORDER),
            str(tmp_path),
            "--eval-result",
            str(eval_result),
            "--run-manifest",
            str(run_manifest),
            "--student-candidate",
            "minilm_l6",
            "--student-artifact",
            str(student),
            "--teacher-artifact",
            str(teacher),
            "--onnx-artifact",
            str(onnx),
            "--model-card",
            str(model_card),
            "--benchmark-claim-review",
            str(claim_review),
            "--latency-backend",
            "onnxruntime",
            "--latency-device",
            "cpu:local-test",
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=8,
    )

    assert result.returncode == 0
    assert result.stdout == "lite_scorer_v2_evidence_recorded\n"
    assert result.stderr == ""
    packet = tomllib.loads(output.read_text(encoding="utf-8"))
    assert packet["public_score_claim"] is False
    assert packet["student_artifact_status"] == "recorded"
    assert packet["student_artifact_sha256"] == _sha256(student)
    assert packet["teacher_artifact_sha256"] == _sha256(teacher)
    assert packet["onnx_artifact_sha256"] == _sha256(onnx)
    assert packet["onnx_evaluated_model_file"] == onnx.name
    assert packet["onnx_precision"] == "int8"
    assert packet["onnx_int8_reduce_range"] is True
    assert packet["onnx_tokenizer_sha256"] == binding["tokenizer_sha256"]
    assert packet["model_card_sha256"] == _sha256(model_card)
    assert packet["benchmark_claim_review_sha256"] == _sha256(claim_review)
    assert packet["heldout_eval_rows"] == 1500
    assert packet["heldout_eval_threshold_source"] == "provided"
    assert packet["heldout_eval_result_sha256"] == _sha256(eval_result)
    assert packet["heldout_eval_balanced_accuracy"] == 0.8125
    assert packet["latency_sample_count"] == 100
    assert packet["latency_execution_provider"] == "CPUExecutionProvider"
    assert packet["latency_p95_ms"] == 5.7

    _assert_alternate_packet_checked(result.args, eval_result, output)
    _pin_release_evaluation(tmp_path, run_manifest, eval_result)
    recorded = subprocess.run(
        result.args, check=False, capture_output=True, text=True, timeout=8
    )
    assert recorded.returncode == 0, recorded.stderr
    validator = ROOT / "tools" / "validate_lite_scorer_v2_plan.py"
    release = subprocess.run(
        [sys.executable, str(validator), "--require-recorded-evidence", str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=8,
    )
    assert release.returncode == 0, release.stderr
    _assert_release_pins_required(run_manifest, release.args)
    _assert_release_receipt_checked(release.args, eval_result, output)
    _assert_planned_latency_count_checked(
        run_manifest, result.args, release.args, eval_result, output
    )
    _assert_runtime_labels_checked(result.args, release.args, eval_result, output)
    _assert_companion_artefacts_checked(
        release.args,
        output,
        {
            "student_artifact": student,
            "teacher_artifact": teacher,
            "model_card": model_card,
            "benchmark_claim_review": claim_review,
        },
    )

    _assert_frozen_threshold_checked(
        run_manifest, result.args, release.args, eval_result, output
    )
    _assert_cohort_digest_checked(
        tmp_path, run_manifest, result.args, release.args, eval_result, output
    )
    _assert_non_finite_evidence_refused(result.args, release.args, eval_result, output)
    _assert_unreadable_evaluation_refused(result.args, eval_result, output)
    packet_bytes = output.read_bytes()
    argv = result.args
    backend_pos = argv.index("--latency-backend") + 1
    _assert_refused(
        [*argv[:backend_pos], "pytorch", *argv[backend_pos + 1 :]],
        "manifest-bound latency uses ONNX Runtime",
    )
    eval_pos = argv.index("--eval-result")
    _assert_refused(
        [*argv[:eval_pos], *argv[eval_pos + 2 :]],
        "--run-manifest requires --eval-result",
    )
    tokenizer = onnx.with_name("tokenizer.json")
    original_tokens = tokenizer.read_bytes()
    tokenizer.write_text('{"changed": true}', encoding="utf-8")
    _assert_refused(argv, "evaluated ONNX artifact does not match the export")
    _assert_refused(release.args, "recorded ONNX binding does not match the export")
    tokenizer.write_bytes(original_tokens)
    payload = json.loads(eval_result.read_text(encoding="utf-8"))
    payload["onnx_binding"] = {**binding, "sha256": "0" * 64}
    eval_result.write_text(json.dumps(payload), encoding="utf-8")
    _assert_refused(argv, "evaluated ONNX artifact does not match the export")
    assert output.read_bytes() == packet_bytes

    onnx.write_bytes(b"")
    _assert_refused(argv, "ONNX model file is empty")
    onnx.write_bytes(b"different export")
    _assert_refused(release.args, "digest does not match its manifest")
    export_manifest.write_text(
        json.dumps(
            {"schema": "director-ai.onnx-export.v1", **binding, "sha256": _sha256(onnx)}
        ),
        encoding="utf-8",
    )
    _assert_refused(release.args, "recorded ONNX binding does not match the export")
    assert output.read_bytes() == packet_bytes

    _assert_range_policy_checks(tmp_path, run_manifest, argv, release.args, onnx)
    _assert_fp32_packet(eval_result, run_manifest, argv, release.args, onnx, output)


def _assert_unreadable_evaluation_refused(
    record: list[str], result: Path, packet: Path
) -> None:
    """Report decoding and file errors without replacing existing evidence."""
    original_packet = packet.read_bytes()
    input_idx = record.index("--eval-result") + 1
    directory = result.with_name("result-directory")
    directory.mkdir()
    wrong_encoding = result.with_name("result-invalid-encoding.json")
    wrong_encoding.write_bytes(b"\xff")
    nested = result.with_name("result-too-deep.json")
    nested.write_bytes(b"[" * 2048)
    wrong_shape = result.with_name("result-array.json")
    wrong_shape.write_bytes(b"[]")
    missing_fields = result.with_name("result-incomplete.json")
    missing_fields.write_bytes(b'{"heldout_eval_rows": 1500}')
    for bad, diagnostic in (
        (result.with_name("result-missing.json"), "eval result file does not exist"),
        (directory, "unreadable eval result"),
        (wrong_encoding, "invalid JSON"),
        (nested, "invalid JSON"),
        (wrong_shape, "eval result must be a JSON object"),
        (missing_fields, "missing required fields"),
    ):
        command = [*record[:input_idx], str(bad), *record[input_idx + 1 :]]
        outcome = subprocess.run(
            command, check=False, capture_output=True, text=True, timeout=8
        )
        assert outcome.returncode == 1
        assert outcome.stdout == ""
        assert f"{bad}: {diagnostic}" in outcome.stderr
        assert "Traceback" not in outcome.stderr
        assert packet.read_bytes() == original_packet


def _assert_planned_latency_count_checked(
    manifest: Path, record: list[str], release: list[str], result: Path, packet: Path
) -> None:
    """Reject an existing measurement when the plan requires a different count."""
    original_manifest = manifest.read_text(encoding="utf-8")
    original_packet = packet.read_bytes()
    original_result = result.read_bytes()
    planned = original_manifest.replace(
        "latency_sample_count = 100", "latency_sample_count = 200"
    )
    assert planned != original_manifest
    manifest.write_text(planned, encoding="utf-8")
    error = "latency_sample_count does not match the run plan"
    _assert_refused(record, error)
    _assert_refused(release, error)
    assert packet.read_bytes() == original_packet
    manifest.write_text(original_manifest, encoding="utf-8")

    payload = json.loads(original_result)
    payload["latency_sample_count"] = 100.0
    result.write_text(json.dumps(payload), encoding="utf-8")
    _assert_refused(record, error)
    assert packet.read_bytes() == original_packet
    result.write_bytes(original_result)


def _assert_runtime_labels_checked(
    record: list[str], release: list[str], result: Path, packet: Path
) -> None:
    """Refuse unsupported runtime labels and preserve the original CPU packet."""
    previous = packet.read_bytes()
    original_result = result.read_bytes()
    for key, valid, wrong, message in (
        ("latency_device", "cpu:local-test", "cuda", "manifest-bound latency uses CPU"),
        (
            "latency_backend",
            "onnxruntime",
            "pytorch",
            "manifest-bound latency uses ONNX Runtime",
        ),
        (
            "latency_execution_provider",
            "CPUExecutionProvider",
            "CUDAExecutionProvider",
            "latency_execution_provider must be CPUExecutionProvider",
        ),
    ):
        correct = f'{key} = "{valid}"'.encode()
        assert correct in previous
        packet.write_bytes(previous.replace(correct, f'{key} = "{wrong}"'.encode()))
        _assert_refused(release, message)
        packet.write_bytes(previous)

    device_arg = record.index("--latency-device") + 1
    _assert_refused(
        [*record[:device_arg], "cuda", *record[device_arg + 1 :]],
        "manifest-bound latency uses CPU",
    )
    plan_arg = record.index("--run-manifest")
    diagnostic = [*record[:plan_arg], *record[plan_arg + 2 :]]
    backend_arg = diagnostic.index("--latency-backend") + 1
    _assert_refused(
        [*diagnostic[:backend_arg], "pytorch", *diagnostic[backend_arg + 1 :]],
        "manifest-bound latency uses ONNX Runtime",
    )
    payload = json.loads(original_result)
    del payload["latency_execution_provider"]
    result.write_text(json.dumps(payload), encoding="utf-8")
    _assert_refused(record, "latency_execution_provider must be CPUExecutionProvider")

    payload["latency_execution_provider"] = False
    result.write_text(json.dumps(payload), encoding="utf-8")
    _assert_refused(diagnostic, "latency_execution_provider must be a string")
    assert packet.read_bytes() == previous

    payload["latency_execution_provider"] = "CUDAExecutionProvider"
    result.write_text(json.dumps(payload), encoding="utf-8")
    packet.write_bytes(
        previous.replace(
            hashlib.sha256(original_result).hexdigest().encode(),
            _sha256(result).encode(),
        )
    )
    _assert_refused(release, "latency_execution_provider does not match the packet")
    packet.write_bytes(previous)
    result.write_bytes(original_result)


def _assert_release_receipt_checked(
    release: list[str], result: Path, packet: Path
) -> None:
    """Require original receipt bytes and agreement with the recorded values."""
    original_packet = packet.read_bytes()
    original_result = result.read_bytes()
    digest = _sha256(result)
    line = f'heldout_eval_result_sha256 = "{digest}"\n'.encode()
    assert line in original_packet

    packet.write_bytes(original_packet.replace(line, b""))
    _assert_refused(release, "requires heldout_eval_result_sha256")
    diagnostic = [arg for arg in release if arg != "--require-recorded-evidence"]
    inspected = subprocess.run(
        diagnostic, check=False, capture_output=True, text=True, timeout=8
    )
    assert inspected.returncode == 0, inspected.stderr

    packet.write_bytes(original_packet)
    preserved = result.with_name("preserved-result.json")
    result.rename(preserved)
    _assert_refused(release, "cannot read the planned evaluation result")
    preserved.rename(result)
    result.write_bytes(original_result + b"\n")
    _assert_refused(release, "evaluation result SHA-256 does not match the packet")

    result.write_bytes(original_result)
    packet.write_bytes(
        original_packet.replace(
            b"heldout_eval_balanced_accuracy = 0.8125",
            b"heldout_eval_balanced_accuracy = 0.91",
        )
    )
    _assert_refused(release, "heldout_eval_balanced_accuracy does not match the packet")

    payload = json.loads(original_result)
    invalid: tuple[tuple[bytes, str], ...] = (
        (b"\xff", "invalid evaluation result JSON"),
        (b"[]", "evaluation result must be a JSON object"),
        (
            json.dumps({**payload, "heldout_eval_dataset": False}).encode(),
            "heldout_eval_dataset does not match the packet",
        ),
        (
            json.dumps({**payload, "heldout_eval_dataset": "another.jsonl"}).encode(),
            "heldout_eval_dataset does not match the packet",
        ),
        (
            json.dumps(
                {**payload, "heldout_eval_rows": float(payload["heldout_eval_rows"])}
            ).encode(),
            "heldout_eval_rows does not match the packet",
        ),
        (
            json.dumps({**payload, "heldout_eval_balanced_accuracy": False}).encode(),
            "heldout_eval_balanced_accuracy does not match the packet",
        ),
        (
            json.dumps({**payload, "onnx_binding": {}}).encode(),
            "evaluated ONNX binding does not match the packet",
        ),
    )
    optional = (
        (
            "threshold",
            0.91,
            "threshold does not match the run plan evaluation_threshold",
        ),
        ("dataset", "other.jsonl", "dataset does not match the run plan cohort path"),
        ("rows", 1, "rows does not match the verified cohort size"),
        ("true_positive_rate", float("nan"), "true_positive_rate must be finite"),
        ("true_negative_rate", "0.8", "true_negative_rate must be numeric"),
    )
    invalid += tuple(
        (json.dumps({**payload, field: value}).encode(), error)
        for field, value, error in optional
    )
    for content, error in invalid:
        result.write_bytes(content)
        packet.write_bytes(
            original_packet.replace(digest.encode(), _sha256(result).encode())
        )
        _assert_refused(release, error)

    aliases = json.dumps(
        {
            **payload,
            "dataset": payload["heldout_eval_dataset"],
            "rows": payload["heldout_eval_rows"],
            "threshold": payload["heldout_eval_threshold"],
            "balanced_accuracy": payload["heldout_eval_balanced_accuracy"],
            "true_positive_rate": 0.9,
            "true_negative_rate": 0.725,
        }
    ).encode()
    result.write_bytes(aliases)
    packet.write_bytes(
        original_packet.replace(digest.encode(), _sha256(result).encode())
    )
    checked = subprocess.run(
        release, check=False, capture_output=True, text=True, timeout=8
    )
    assert checked.returncode == 0, checked.stderr

    result.write_bytes(original_result)
    packet.write_bytes(original_packet)


def _assert_frozen_threshold_checked(
    manifest: Path, record: list[str], release: list[str], result: Path, packet: Path
) -> None:
    """Compare planned thresholds at both evidence acceptance entry points."""
    original = manifest.read_bytes()
    original_result = result.read_bytes()
    original_packet = packet.read_bytes()
    payload = json.loads(original_result)
    payload["threshold"] = 0.5700000000000001
    result.write_text(json.dumps(payload), encoding="utf-8")
    _assert_refused(
        record, "threshold does not match the run plan evaluation_threshold"
    )
    result.write_bytes(original_result)

    manifest.write_bytes(
        original.replace(
            b"evaluation_threshold = 0.57", b"evaluation_threshold = 0.5700000000000001"
        )
    )
    for command in (record, release):
        _assert_refused(
            command,
            "heldout_eval_threshold does not match the run plan evaluation_threshold",
        )
    manifest.write_bytes(original)
    assert packet.read_bytes() == original_packet

    for source in ("selected", None):
        payload = json.loads(original_result)
        line = b'heldout_eval_threshold_source = "provided"\n'
        if source is None:
            del payload["heldout_eval_threshold_source"]
            changed_packet = original_packet.replace(line, b"")
        else:
            payload["heldout_eval_threshold_source"] = source
            changed_packet = original_packet.replace(
                line, line.replace(b"provided", b"selected")
            )
        result.write_text(json.dumps(payload), encoding="utf-8")
        _assert_refused(record, "heldout_eval_threshold_source", "provided")
        assert packet.read_bytes() == original_packet
        packet.write_bytes(changed_packet)
        _assert_refused(release, "heldout_eval_threshold_source", "provided")
        packet.write_bytes(original_packet)

    index = record.index("--run-manifest")
    diagnostic = [*record[:index], *record[index + 2 :]]
    for raw, message in (
        (False, "must be a string"),
        ("unknown", "must be provided or selected"),
    ):
        payload = json.loads(original_result)
        payload["heldout_eval_threshold_source"] = raw
        result.write_text(json.dumps(payload), encoding="utf-8")
        _assert_refused(diagnostic, f"heldout_eval_threshold_source {message}")
        assert packet.read_bytes() == original_packet
    result.write_bytes(original_result)


def _pin_release_evaluation(root: Path, manifest: Path, result: Path) -> None:
    """Write the cohort and use its digest and the reported frozen threshold."""
    payload = json.loads(result.read_text(encoding="utf-8"))
    dataset = root / payload["heldout_eval_dataset"]
    dataset.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(
        json.dumps(
            {
                "premise": f"source excerpt {index}",
                "hypothesis": f"claim {index}",
                "label": index % 2 == 0,
                "source": f"collection-{index % 5}",
            }
        )
        + "\n"
        for index in range(payload["heldout_eval_rows"])
    ).encode()
    dataset.write_bytes(content)
    digest = _sha256(dataset)
    manifest.write_bytes(
        manifest.read_bytes()
        + f'\nheldout_eval_dataset_sha256 = "{digest}"\n'.encode()
        + f"evaluation_threshold = {payload['heldout_eval_threshold']!r}\n".encode()
    )
    payload["heldout_eval_dataset_sha256"] = digest
    result.write_text(json.dumps(payload), encoding="utf-8")


def _assert_release_pins_required(manifest: Path, release: list[str]) -> None:
    """Require run-plan pins even when the packet records a hash and a threshold."""
    original = manifest.read_bytes()
    for fields in (
        (b"evaluation_threshold",),
        (b"heldout_eval_dataset_sha256",),
        (b"evaluation_threshold", b"heldout_eval_dataset_sha256"),
    ):
        manifest.write_bytes(
            b"".join(
                line
                for line in original.splitlines(keepends=True)
                if not line.startswith(fields)
            )
        )
        _assert_refused(release, *(field.decode() for field in fields))
    diagnostic = [part for part in release if part != "--require-recorded-evidence"]
    outcome = subprocess.run(
        diagnostic, check=False, capture_output=True, text=True, timeout=8
    )
    assert outcome.returncode == 0, outcome.stderr
    manifest.write_bytes(original)


def _assert_cohort_digest_checked(
    root: Path,
    manifest: Path,
    record: list[str],
    release: list[str],
    result: Path,
    packet: Path,
) -> None:
    """Store the attested digest and refuse substituted bytes at both gates."""
    original_manifest = manifest.read_bytes()
    original_result = result.read_bytes()
    original_packet = packet.read_bytes()
    payload = json.loads(original_result)
    dataset = root / payload["heldout_eval_dataset"]
    content = dataset.read_bytes()
    recorded = packet.read_bytes()
    assert (
        tomllib.loads(recorded.decode())["heldout_eval_dataset_sha256"]
        == payload["heldout_eval_dataset_sha256"]
        == _sha256(dataset)
    )

    run_manifest_flag = record.index("--run-manifest")
    unplanned = [*record[:run_manifest_flag], *record[run_manifest_flag + 2 :]]
    payload["heldout_eval_rows"] -= 1
    result.write_text(json.dumps(payload), encoding="utf-8")
    _assert_refused(record, "heldout_eval_rows does not match the verified cohort size")
    payload["heldout_eval_rows"] += 1
    result.write_text(json.dumps(payload), encoding="utf-8")
    packet.write_bytes(
        recorded.replace(b"heldout_eval_rows = 1500", b"heldout_eval_rows = 1499")
    )
    _assert_refused(
        release, "heldout_eval_rows does not match the verified cohort size"
    )
    packet.write_bytes(recorded)

    dataset.write_bytes(content.replace(b"source excerpt", b"edited excerpt"))
    for argv in (record, release):
        _assert_refused(argv, "dataset SHA-256 does not match")
    manifest.write_bytes(
        b"".join(
            line
            for line in original_manifest.splitlines(keepends=True)
            if not line.startswith(b"heldout_eval_dataset_sha256")
        )
    )
    _assert_refused(record, "cohort file SHA-256 does not match the run plan")
    _assert_refused(unplanned, "SHA-256 does not match the evaluation result")
    dataset.unlink()
    _assert_refused(unplanned, "cannot read evaluation dataset")
    payload["heldout_eval_dataset_sha256"] = 3
    result.write_text(json.dumps(payload), encoding="utf-8")
    _assert_refused(unplanned, "heldout_eval_dataset_sha256 must be a string")
    assert packet.read_bytes() == recorded

    manifest.write_bytes(original_manifest)
    dataset.write_bytes(content)
    result.write_bytes(original_result)
    packet.write_bytes(original_packet)


def _assert_range_policy_checks(
    root: Path, manifest: Path, record: list[str], release: list[str], onnx: Path
) -> None:
    """Require the selected manifest to match the recorded artifact and evidence."""
    original = manifest.read_text(encoding="utf-8")
    manifest.write_text(
        original.replace("int8_reduce_range = true", "int8_reduce_range = false"),
        encoding="utf-8",
    )
    _assert_refused(record, "ONNX artifact does not match run plan policy")
    _assert_refused(
        [*release, "--run-manifest", str(manifest)],
        "ONNX artifact does not match run plan policy",
    )
    _assert_refused(
        [*release, "--run-manifest", str(root / "missing.toml")],
        "missing Lite Scorer v2 run manifest",
    )
    artifact_pos = record.index("--onnx-artifact") + 1
    _assert_refused(
        [
            *record[:artifact_pos],
            str(onnx.with_name("wrong.onnx")),
            *record[artifact_pos + 1 :],
        ],
        "ONNX artifact does not match run plan path",
    )
    manifest.write_text(original, encoding="utf-8")


def _assert_fp32_packet(
    result: Path,
    manifest: Path,
    argv: list[str],
    release: list[str],
    onnx: Path,
    output: Path,
) -> None:
    """FP32 diagnostics can be recorded but cannot qualify as INT8 evidence."""
    fp32 = onnx.with_name("model.onnx")
    fp32.write_bytes(b"FP32 export")
    fp32_binding = {
        "model_file": fp32.name,
        "sha256": _sha256(fp32),
        "precision": "fp32",
        "int8_reduce_range": None,
        "tokenizer_sha256": _tokeniser_digest(fp32),
    }
    (onnx.parent / "director_onnx_manifest.json").write_text(
        json.dumps({"schema": "director-ai.onnx-export.v1", **fp32_binding}),
        encoding="utf-8",
    )
    payload = json.loads(result.read_text(encoding="utf-8"))
    payload["onnx_binding"] = fp32_binding
    result.write_text(json.dumps(payload), encoding="utf-8")
    manifest.write_text(
        manifest.read_text(encoding="utf-8")
        .replace("quantise_onnx = true", "quantise_onnx = false")
        .replace(onnx.name, fp32.name),
        encoding="utf-8",
    )
    onnx_pos = argv.index("--onnx-artifact") + 1
    fp32_result = subprocess.run(
        [*argv[:onnx_pos], str(fp32), *argv[onnx_pos + 1 :]],
        check=False,
        capture_output=True,
        text=True,
        timeout=8,
    )
    assert fp32_result.returncode == 0, fp32_result.stderr
    fp32_packet = tomllib.loads(output.read_text(encoding="utf-8"))
    assert fp32_packet["onnx_precision"] == "fp32"
    assert fp32_packet["quantized_latency_status"] == "pending"
    assert "onnx_int8_reduce_range" not in fp32_packet
    _assert_refused(release, "release evidence requires a bound INT8 evaluation")


def test_lite_scorer_v2_evidence_recorder_cli_rejects_missing_artifact(
    tmp_path: Path,
) -> None:
    """The production CLI should fail closed when an artefact is absent."""
    _write_plan(tmp_path)
    _write_public_claim_surfaces(tmp_path)
    student, teacher, onnx, model_card, claim_review = _write_artifacts(tmp_path)
    missing_student = student.with_name("missing-student.safetensors")
    eval_result = _write_eval_result(tmp_path)
    output = tmp_path / "benchmarks" / "lite_scorer_v2_evidence_packet.toml"

    result = subprocess.run(
        [
            sys.executable,
            str(RECORDER),
            str(tmp_path),
            "--eval-result",
            str(eval_result),
            "--student-candidate",
            "minilm_l6",
            "--student-artifact",
            str(missing_student),
            "--teacher-artifact",
            str(teacher),
            "--onnx-artifact",
            str(onnx),
            "--model-card",
            str(model_card),
            "--benchmark-claim-review",
            str(claim_review),
            "--latency-backend",
            "onnxruntime",
            "--latency-device",
            "cpu:local-test",
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=8,
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert f"{missing_student}: artifact file does not exist" in result.stderr
    assert not output.exists()

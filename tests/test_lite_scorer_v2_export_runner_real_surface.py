# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Lite Scorer v2 export runner real-surface tests
"""Real subprocess coverage for the Lite Scorer v2 export runner CLI."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from tools.test_surface_policy_manifest import KNOWN_TEST_SURFACE_CLASSIFICATIONS

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "tools" / "run_lite_scorer_v2_export.py"


def _write_run_manifest(root: Path) -> Path:
    """Write a complete Lite Scorer v2 run manifest under ``root``."""
    manifest = root / "benchmarks" / "lite_scorer_v2_run_manifest.toml"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        """
schema_version = "1.0.0"
plan_id = "lite-scorer-v2-run-plan"
student_candidate = "minilm_l6"
teacher_model = "training/output/deberta-v3-base-hallucination"
teacher_artifact = "training/output/deberta-v3-base-hallucination/model.safetensors"
student_base_model = "training/output/minilm-safetensors"
training_script = "training/train_distillation.py"
train_output_dir = "MODELS/lite-scorer-v2/student"
student_artifact = "MODELS/lite-scorer-v2/student/model.safetensors"
onnx_output_dir = "MODELS/lite-scorer-v2/onnx"
onnx_artifact = "MODELS/lite-scorer-v2/onnx/model_quantized.onnx"
model_card = "MODELS/lite-scorer-v2/model_card.md"
benchmark_claim_review = "benchmarks/lite_scorer_v2_claim_review.md"
heldout_eval_dataset = "benchmarks/heldout/lite_scorer_v2.jsonl"
heldout_source_dataset = "training/data/eval"
heldout_manifest = "benchmarks/heldout/lite_scorer_v2.manifest.toml"
heldout_target_rows = 1000
heldout_seed = 20260518
heldout_min_sources = 5
eval_result = "benchmarks/results/lite_scorer_v2_eval.json"
evidence_packet = "benchmarks/lite_scorer_v2_evidence_packet.toml"
latency_backend = "onnxruntime"
latency_device = "cpu"
epochs = 5
batch_size = 32
max_length = 256
temperature = 3.0
alpha = 0.5
learning_rate = 0.00005
training_seed = 20260518
eval_limit = 5000
num_workers = 2
device = "auto"
summ_target = 15000
general_target = 15000
latency_sample_count = 100
quantise_onnx = true
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return manifest


def _write_training_status(root: Path) -> Path:
    """Write a completed training run and student artefact for export readiness."""
    from training.distillation_run_receipt import write_checkpoint_receipt

    run_dir = (
        root
        / ".coordination"
        / "runs"
        / "DIRECTOR-AI"
        / "lite_scorer_v2_train_20260703T000000Z"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "train.log").write_text(
        "EXIT 0 2026-07-03T00:00:00Z\n", encoding="utf-8"
    )
    student = root / "MODELS" / "lite-scorer-v2" / "student" / "model.safetensors"
    student.parent.mkdir(parents=True, exist_ok=True)
    student.write_bytes(b"student-weights")
    manifest = student.parent / "training_run_manifest.json"
    manifest.write_text('{"status":"completed"}\n', encoding="utf-8")
    for name in (
        "final_metrics.json",
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
    ):
        (student.parent / name).write_text("{}\n", encoding="utf-8")
    tokenizer_assets = student.parent / "tokenizer_assets"
    tokenizer_assets.mkdir()
    (tokenizer_assets / "tokens.json").write_text("{}\n", encoding="utf-8")
    write_checkpoint_receipt(run_dir / "checkpoint_receipt.json", student.parent)
    return run_dir


def _write_training_inputs(root: Path) -> None:
    """Write local inputs referenced by the temporary run manifest."""
    (root / "training" / "output" / "minilm-safetensors").mkdir(parents=True)
    (root / "training" / "data" / "eval").mkdir(parents=True)
    script = root / "training" / "train_distillation.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("print('training placeholder')\n", encoding="utf-8")


def _write_uv_export_shim(
    root: Path,
    *,
    bad_digest: bool = False,
    force_reduced: bool = False,
    replace_checkpoint: bool = False,
    reserve_destination: bool = False,
    link_asset: bool = False,
) -> Path:
    """Write a protocol-preserving uv shim that materialises the ONNX artefact."""
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    shim = bin_dir / "uv"
    digest = '"0" * 64' if bad_digest else 'hashlib.sha256(b"onnx-bytes").hexdigest()'
    range_policy = "True" if force_reduced else '"--int8-reduce-range" in sys.argv'
    after_export = (
        'pathlib.Path("MODELS/lite-scorer-v2/student/model.safetensors").write_bytes(b"later")\n'
        if replace_checkpoint
        else ""
    )
    if reserve_destination:
        after_export += 'pathlib.Path("MODELS/lite-scorer-v2/onnx").write_bytes(b"new owner file")\n'
    if link_asset:
        after_export += (
            '(output / "tokenizer.json").symlink_to(output / "model_quantized.onnx")\n'
        )
    else:
        after_export += '(output / "tokenizer.json").write_text("{}")\n'
    shim.write_text(
        """#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

if sys.argv[1:4] != ["run", "--frozen", "director-ai"]:
    raise SystemExit("unexpected uv command: " + " ".join(sys.argv[1:]))
try:
    output = pathlib.Path(sys.argv[sys.argv.index("--output") + 1])
except (ValueError, IndexError) as exc:
    raise SystemExit("missing --output") from exc
output.mkdir(parents=True, exist_ok=True)
(output / "model_quantized.onnx").write_bytes(b"onnx-bytes")
(output / "director_onnx_manifest.json").write_text(json.dumps({
    "schema": "director-ai.onnx-export.v1",
    "model_file": "model_quantized.onnx",
    "sha256": DIGEST_EXPRESSION,
    "precision": "int8",
    "int8_reduce_range": RANGE_POLICY,
}), encoding="utf-8")
print("Export command progress")
""".replace("DIGEST_EXPRESSION", digest).replace("RANGE_POLICY", range_policy)
        + after_export,
        encoding="utf-8",
    )
    shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
    return bin_dir


def _run_export_cli(
    root: Path,
    *,
    manifest: Path,
    run_dir: Path,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run the production export runner CLI against ``root``."""
    return subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            str(root),
            "--manifest",
            str(manifest),
            "--run-dir",
            str(run_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=8,
        env=env,
    )


def test_lite_scorer_v2_export_runner_unit_guard_has_real_cli_companion() -> None:
    """The export unit guard should be backed by real subprocess CLI coverage."""
    classification, category = KNOWN_TEST_SURFACE_CLASSIFICATIONS[
        "tests/test_lite_scorer_v2_export_runner.py"
    ]

    assert classification == "unit-guard-with-companion"
    assert "tests/test_lite_scorer_v2_export_runner_real_surface.py" in category


def test_lite_scorer_v2_export_runner_cli_records_export_receipt(
    tmp_path: Path,
) -> None:
    """The production CLI should execute the planned export command and emit JSON."""
    _write_training_inputs(tmp_path)
    manifest = _write_run_manifest(tmp_path)
    run_dir = _write_training_status(tmp_path)
    shim_dir = _write_uv_export_shim(tmp_path)
    env = os.environ.copy()
    env["PATH"] = f"{shim_dir}{os.pathsep}{env['PATH']}"
    env["DIRECTOR_ONNX_ALLOWED_DIRS"] = str(tmp_path / "MODELS/lite-scorer-v2/onnx")

    result = _run_export_cli(tmp_path, manifest=manifest, run_dir=run_dir, env=env)

    assert result.returncode == 0
    assert result.stderr == "Export command progress\n"
    payload = json.loads(result.stdout)
    assert payload == {
        "command": [
            "uv",
            "run",
            "--frozen",
            "director-ai",
            "export",
            "--format",
            "onnx",
            "--model",
            "./MODELS/lite-scorer-v2/student",
            "--output",
            "MODELS/lite-scorer-v2/onnx",
            "--quantize",
            "int8",
            "--int8-reduce-range",
        ],
        "onnx_artifact": {
            "exists": True,
            "path": "MODELS/lite-scorer-v2/onnx/model_quantized.onnx",
            "size_bytes": len(b"onnx-bytes"),
        },
        "onnx_binding": {
            "model_file": "model_quantized.onnx",
            "sha256": hashlib.sha256(b"onnx-bytes").hexdigest(),
            "precision": "int8",
            "int8_reduce_range": True,
            "tokenizer_sha256": hashlib.sha256(
                json.dumps(
                    {"tokenizer.json": hashlib.sha256(b"{}").hexdigest()},
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest(),
        },
        "public_score_claim": False,
        "schema_version": "1.0.0",
        "status": "recorded",
    }


def test_lite_scorer_v2_export_runner_cli_rejects_bad_manifest(tmp_path: Path) -> None:
    """An export with a graph that differs from its manifest fails."""
    _write_training_inputs(tmp_path)
    manifest = _write_run_manifest(tmp_path)
    run_dir = _write_training_status(tmp_path)
    shim_dir = _write_uv_export_shim(tmp_path, bad_digest=True)
    env = os.environ.copy()
    env["PATH"] = f"{shim_dir}{os.pathsep}{env['PATH']}"

    result = _run_export_cli(tmp_path, manifest=manifest, run_dir=run_dir, env=env)
    assert result.returncode == 1
    assert "digest does not match its manifest" in result.stderr

    manifest.write_text(
        manifest.read_text(encoding="utf-8") + "int8_reduce_range = false\n",
        encoding="utf-8",
    )
    _write_uv_export_shim(tmp_path, force_reduced=True)
    result = _run_export_cli(tmp_path, manifest=manifest, run_dir=run_dir, env=env)
    assert result.returncode == 1
    assert "ONNX artifact does not match run plan policy" in result.stderr


def test_lite_scorer_v2_export_runner_cli_rejects_unready_training(
    tmp_path: Path,
) -> None:
    """The production CLI should fail before training is export-ready."""
    _write_training_inputs(tmp_path)
    manifest = _write_run_manifest(tmp_path)
    run_dir = (
        tmp_path
        / ".coordination"
        / "runs"
        / "DIRECTOR-AI"
        / "lite_scorer_v2_train_20260703T000000Z"
    )
    run_dir.mkdir(parents=True)

    result = _run_export_cli(tmp_path, manifest=manifest, run_dir=run_dir)

    assert result.returncode == 1
    assert result.stdout == ""
    assert (
        "Lite Scorer v2 training is not export-ready: state=stale, export_ready=False"
        in result.stderr
    )


@pytest.mark.parametrize(
    "change",
    [
        "legacy",
        "replaced",
        "empty",
        "other-run",
        "other-path",
        "config",
        "tokenizer",
        "extra",
        "missing",
        "symlink",
    ],
)
def test_lite_scorer_v2_export_runner_cli_requires_the_completed_runs_checkpoint(
    tmp_path: Path,
    change: str,
) -> None:
    """Refuse ambiguous input before the real export command is started."""
    _write_training_inputs(tmp_path)
    manifest = _write_run_manifest(tmp_path)
    run_dir = _write_training_status(tmp_path)
    student = tmp_path / "MODELS/lite-scorer-v2/student"
    if change == "legacy":
        (run_dir / "checkpoint_receipt.json").unlink()
    elif change == "replaced":
        (student / "model.safetensors").write_bytes(b"new checkpoint from another run")
    elif change == "empty":
        (student / "model.safetensors").write_bytes(b"")
    elif change == "other-run":
        run_dir = run_dir.rename(run_dir.with_name("another-run"))
    elif change == "config":
        (student / "config.json").write_text('{"changed":true}\n', encoding="utf-8")
    elif change == "tokenizer":
        (student / "tokenizer_assets/tokens.json").write_text(
            '{"changed":true}\n', encoding="utf-8"
        )
    elif change == "extra":
        (student / "special_tokens_map.json").write_text("{}\n", encoding="utf-8")
    elif change == "missing":
        (student / "config.json").unlink()
    elif change == "symlink":
        (student / "additional.json").symlink_to(student / "config.json")
    else:
        manifest.write_text(
            manifest.read_text(encoding="utf-8").replace(
                "student/model.safetensors", "archive/model.safetensors"
            ),
            encoding="utf-8",
        )
    shim_dir = _write_uv_export_shim(tmp_path)
    env = os.environ.copy()
    env["PATH"] = f"{shim_dir}{os.pathsep}{env['PATH']}"
    result = _run_export_cli(tmp_path, manifest=manifest, run_dir=run_dir, env=env)
    assert result.returncode == 1
    assert result.stdout == ""
    expected = (
        "student_artifact must select" if change == "other-path" else "not export-ready"
    )
    assert expected in result.stderr
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "MODELS/lite-scorer-v2/onnx").exists()


@pytest.mark.parametrize("preexisting", [False, True])
def test_lite_scorer_v2_export_runner_cli_rechecks_checkpoint_after_export(
    tmp_path: Path,
    preexisting: bool,
) -> None:
    """Leave the target intact when a training input changes during export."""
    _write_training_inputs(tmp_path)
    manifest = _write_run_manifest(tmp_path)
    run_dir = _write_training_status(tmp_path)
    shim_dir = _write_uv_export_shim(tmp_path, replace_checkpoint=True)
    env = os.environ.copy()
    env["PATH"] = f"{shim_dir}{os.pathsep}{env['PATH']}"
    destination = tmp_path / "MODELS/lite-scorer-v2/onnx"
    if preexisting:
        destination.mkdir()
        (destination / "model_quantized.onnx").write_bytes(b"previous-complete-graph")
        (destination / "tokenizer.json").write_text("previous tokenizer")

    result = _run_export_cli(tmp_path, manifest=manifest, run_dir=run_dir, env=env)
    assert result.returncode == 1
    assert result.stdout == ""
    assert "checkpoint changed during export" in result.stderr
    assert "Export command progress" in result.stderr
    if preexisting:
        assert (
            destination / "model_quantized.onnx"
        ).read_bytes() == b"previous-complete-graph"
        assert (destination / "tokenizer.json").read_text() == "previous tokenizer"
    else:
        assert not destination.exists()
    assert not list(destination.parent.glob(".onnx-export-*"))


def test_lite_scorer_v2_export_runner_cli_retains_the_previous_bundle(
    tmp_path: Path,
) -> None:
    """Publish a verified replacement while preserving the complete old directory."""
    _write_training_inputs(tmp_path)
    manifest = _write_run_manifest(tmp_path)
    run_dir = _write_training_status(tmp_path)
    destination = tmp_path / "MODELS/lite-scorer-v2/onnx"
    destination.mkdir()
    (destination / "model_quantized.onnx").write_bytes(b"old graph")
    (destination / "tokenizer.json").write_text("old tokenizer")
    original = destination.stat()
    shim_dir = _write_uv_export_shim(tmp_path)
    env = os.environ.copy()
    env["PATH"] = f"{shim_dir}{os.pathsep}{env['PATH']}"

    result = _run_export_cli(tmp_path, manifest=manifest, run_dir=run_dir, env=env)
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    prior = tmp_path / receipt["previous_onnx_dir"]
    assert prior.stat().st_ino == original.st_ino
    assert (prior / "model_quantized.onnx").read_bytes() == b"old graph"
    assert (prior / "tokenizer.json").read_text() == "old tokenizer"
    assert (destination / "model_quantized.onnx").read_bytes() == b"onnx-bytes"
    assert (destination / "director_onnx_manifest.json").is_file()


def test_lite_scorer_v2_export_runner_cli_refuses_linked_staged_files(
    tmp_path: Path,
) -> None:
    """Refuse assets whose absolute paths would break after publication."""
    _write_training_inputs(tmp_path)
    manifest = _write_run_manifest(tmp_path)
    run_dir = _write_training_status(tmp_path)
    shim_dir = _write_uv_export_shim(tmp_path, link_asset=True)
    env = os.environ.copy()
    env["PATH"] = f"{shim_dir}{os.pathsep}{env['PATH']}"
    result = _run_export_cli(tmp_path, manifest=manifest, run_dir=run_dir, env=env)
    assert result.returncode == 1
    assert result.stdout == ""
    assert "staged ONNX bundle must not contain symbolic links" in result.stderr
    output = tmp_path / "MODELS/lite-scorer-v2/onnx"
    assert not output.exists()
    assert not list(output.parent.glob(".onnx-export-*"))


@pytest.mark.parametrize("occupied", ["unrelated", "symlink", "root", "racing-file"])
def test_lite_scorer_v2_export_runner_cli_preserves_non_bundle_destinations(
    tmp_path: Path,
    occupied: str,
) -> None:
    """Reject unsafe destinations before installing a graph."""
    _write_training_inputs(tmp_path)
    manifest = _write_run_manifest(tmp_path)
    run_dir = _write_training_status(tmp_path)
    destination = tmp_path / "MODELS/lite-scorer-v2/onnx"
    if occupied == "unrelated":
        destination.mkdir()
        (destination / "operator.txt").write_text("retain")
    elif occupied == "symlink":
        other = destination.with_name("other")
        other.mkdir()
        destination.symlink_to(other)
    elif occupied == "root":
        manifest.write_text(
            manifest.read_text()
            .replace(
                'onnx_output_dir = "MODELS/lite-scorer-v2/onnx"',
                'onnx_output_dir = "."',
            )
            .replace(
                "MODELS/lite-scorer-v2/onnx/model_quantized.onnx",
                "model_quantized.onnx",
            ),
            encoding="utf-8",
        )
    shim_dir = _write_uv_export_shim(
        tmp_path, reserve_destination=occupied == "racing-file"
    )
    env = os.environ.copy()
    env["PATH"] = f"{shim_dir}{os.pathsep}{env['PATH']}"
    result = _run_export_cli(tmp_path, manifest=manifest, run_dir=run_dir, env=env)
    assert result.returncode == 1
    assert result.stdout == ""
    assert "ONNX output" in result.stderr
    assert "Traceback" not in result.stderr
    if occupied == "unrelated":
        assert (destination / "operator.txt").read_text() == "retain"
    elif occupied == "symlink":
        assert destination.is_symlink()
    elif occupied == "racing-file":
        assert destination.read_bytes() == b"new owner file"
    else:
        assert not (tmp_path / "model_quantized.onnx").exists()
    assert not list(destination.parent.glob(".onnx-export-*"))

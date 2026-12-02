# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Lite Scorer v2 evaluation runner real-surface tests
"""Real subprocess coverage for the Lite Scorer v2 evaluation runner CLI."""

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
RUNNER = ROOT / "tools" / "run_lite_scorer_v2_eval.py"
ONNX_BINDING = {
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
}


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


def _write_training_inputs(root: Path) -> None:
    """Write local inputs referenced by the temporary run manifest."""
    (root / "training" / "output" / "minilm-safetensors").mkdir(parents=True)
    (root / "training" / "data" / "eval").mkdir(parents=True)
    script = root / "training" / "train_distillation.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("print('training placeholder')\n", encoding="utf-8")


def _write_onnx_artifact(root: Path) -> Path:
    """Write the ONNX artefact required before evaluation."""
    artifact = root / "MODELS" / "lite-scorer-v2" / "onnx" / "model_quantized.onnx"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes(b"onnx-bytes")
    (artifact.parent / "tokenizer.json").write_bytes(b"{}")
    (artifact.parent / "director_onnx_manifest.json").write_text(
        json.dumps({"schema": "director-ai.onnx-export.v1", **ONNX_BINDING}),
        encoding="utf-8",
    )
    return artifact


def _write_uv_eval_shim(
    root: Path,
    *,
    wrong_binding: bool = False,
    invalid_latency: bool = False,
    optional_metrics: str = "",
    threshold_source: str | None = "provided",
    exit_code: int = 0,
    after_write: str = "",
) -> Path:
    """Write a protocol-preserving uv shim that materialises eval JSON."""
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    shim = bin_dir / "uv"
    shim.write_text(
        """#!/usr/bin/env python3
from __future__ import annotations

import json
import pathlib
import sys

expected_prefix = ["run", "--frozen", "python", "tools/eval_lite_scorer_v2.py"]
if sys.argv[1:5] != expected_prefix:
    raise SystemExit("unexpected uv command: " + " ".join(sys.argv[1:]))
try:
    output = pathlib.Path(sys.argv[sys.argv.index("--output") + 1])
except (ValueError, IndexError) as exc:
    raise SystemExit("missing --output") from exc
output.parent.mkdir(parents=True, exist_ok=True)
artifact = pathlib.Path(sys.argv[sys.argv.index("--onnx-artifact") + 1])
binding = json.loads((artifact.parent / "director_onnx_manifest.json").read_text())
binding.pop("schema")
source = __THRESHOLD_SOURCE__
threshold_provenance = {"heldout_eval_threshold_source": source} if source is not None else {}
result = json.dumps({
    "heldout_eval_balanced_accuracy": 0.71,
    "heldout_eval_rows": 1000,
    "heldout_eval_threshold": 0.53,
    "latency_p50_ms": 2.4,
    "latency_p95_ms": 4.8,
    "latency_sample_count": 100,
    "latency_execution_provider": "CPUExecutionProvider",
    "onnx_binding": binding,
    **threshold_provenance,
})
result = result[:-1] + __OPTIONAL_METRICS__ + "}"
print(result, flush=True)
print("evaluator diagnostic", file=sys.stderr)
output.write_text(result + "\\n", encoding="utf-8")
__AFTER_WRITE__
if __EXIT_CODE__:
    raise SystemExit(__EXIT_CODE__)
argv_receipt = pathlib.Path("benchmarks/results/lite_scorer_v2_eval_argv.json")
argv_receipt.parent.mkdir(parents=True, exist_ok=True)
argv_receipt.write_text(json.dumps(sys.argv[1:]) + "\\n", encoding="utf-8")
""".replace("__OPTIONAL_METRICS__", repr(optional_metrics))
        .replace("__THRESHOLD_SOURCE__", repr(threshold_source))
        .replace("__EXIT_CODE__", str(exit_code))
        .replace("__AFTER_WRITE__", after_write),
        encoding="utf-8",
    )
    shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
    if invalid_latency:
        script = shim.read_text(encoding="utf-8")
        shim.write_text(
            script.replace('"latency_p95_ms": 4.8', '"latency_p95_ms": float("inf")'),
            encoding="utf-8",
        )
    if wrong_binding:
        script = shim.read_text(encoding="utf-8")
        shim.write_text(
            script.replace(
                '"onnx_binding": binding,',
                '"onnx_binding": {**binding, "sha256": "0" * 64},',
            ),
            encoding="utf-8",
        )
    return bin_dir


def _run_eval_cli(
    root: Path,
    *,
    manifest: Path,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run the production evaluation runner CLI against ``root``."""
    return subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            str(root),
            "--manifest",
            str(manifest),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=8,
        env=env,
    )


def test_lite_scorer_v2_eval_runner_unit_guard_has_real_cli_companion() -> None:
    """The eval unit guard should be backed by real subprocess CLI coverage."""
    classification, category = KNOWN_TEST_SURFACE_CLASSIFICATIONS[
        "tests/test_lite_scorer_v2_eval_runner.py"
    ]

    assert classification == "unit-guard-with-companion"
    assert "tests/test_lite_scorer_v2_eval_runner_real_surface.py" in category


@pytest.mark.parametrize(
    "optional_metrics",
    [
        "",
        ', "true_positive_rate": 0.8, "true_negative_rate": 0.62, '
        '"threshold": 0.53, "balanced_accuracy": 0.71, "rows": 1000',
    ],
)
def test_lite_scorer_v2_eval_runner_cli_records_evaluation_receipt(
    tmp_path: Path,
    optional_metrics: str,
) -> None:
    """The production CLI should execute the planned evaluation command."""
    _write_training_inputs(tmp_path)
    manifest = _write_run_manifest(tmp_path)
    _write_onnx_artifact(tmp_path)
    shim_dir = _write_uv_eval_shim(tmp_path, optional_metrics=optional_metrics)
    env = os.environ.copy()
    env["PATH"] = f"{shim_dir}{os.pathsep}{env['PATH']}"

    result = _run_eval_cli(tmp_path, manifest=manifest, env=env)

    assert result.returncode == 0
    payload = json.loads(result.stdout)
    expected_command = [
        "uv",
        "run",
        "--frozen",
        "python",
        "tools/eval_lite_scorer_v2.py",
        "--dataset",
        "benchmarks/heldout/lite_scorer_v2.jsonl",
        "--model-path",
        "MODELS/lite-scorer-v2/onnx",
        "--onnx-artifact",
        "MODELS/lite-scorer-v2/onnx/model_quantized.onnx",
        "--latency-sample-count",
        "100",
        "--output",
        "benchmarks/results/lite_scorer_v2_eval.json",
        "--int8-range",
        "reduced",
    ]
    assert payload == {
        "command": expected_command,
        "eval_result": {
            "exists": True,
            "path": "benchmarks/results/lite_scorer_v2_eval.json",
            "size_bytes": (
                tmp_path / "benchmarks" / "results" / "lite_scorer_v2_eval.json"
            )
            .stat()
            .st_size,
        },
        "onnx_binding": ONNX_BINDING,
        "public_score_claim": False,
        "schema_version": "1.0.0",
        "status": "recorded",
    }
    argv_receipt = tmp_path / "benchmarks" / "results" / "lite_scorer_v2_eval_argv.json"
    child_command = json.loads(argv_receipt.read_text(encoding="utf-8"))
    output_index = child_command.index("--output") + 1
    staged_output = Path(child_command[output_index])
    assert staged_output.parent.parent == argv_receipt.parent
    assert not staged_output.parent.exists()
    child_command[output_index] = payload["eval_result"]["path"]
    assert child_command == expected_command[1:]
    child_output, child_diagnostic = result.stderr.splitlines()
    child_result = tmp_path / payload["eval_result"]["path"]
    assert json.loads(child_output) == json.loads(
        child_result.read_text(encoding="utf-8")
    )
    assert child_diagnostic == "evaluator diagnostic"


def test_lite_scorer_v2_eval_runner_cli_keeps_child_failure_diagnostics(
    tmp_path: Path,
) -> None:
    """Keep both child streams available on stderr when evaluation fails."""
    _write_training_inputs(tmp_path)
    manifest = _write_run_manifest(tmp_path)
    _write_onnx_artifact(tmp_path)
    shim_dir = _write_uv_eval_shim(tmp_path, exit_code=9)
    env = {**os.environ, "PATH": f"{shim_dir}{os.pathsep}{os.environ['PATH']}"}

    result = _run_eval_cli(tmp_path, manifest=manifest, env=env)

    assert result.returncode == 1
    assert result.stdout == ""
    child_output, child_diagnostic, runner_error = result.stderr.splitlines()
    assert json.loads(child_output)["onnx_binding"] == ONNX_BINDING
    assert child_diagnostic == "evaluator diagnostic"
    assert runner_error == "Lite Scorer v2 evaluation failed with exit code 9"
    assert not (tmp_path / "benchmarks/results/lite_scorer_v2_eval.json").exists()


def test_lite_scorer_v2_eval_runner_cli_refuses_non_finite_latency(
    tmp_path: Path,
) -> None:
    """Refuse to issue a receipt for a child result with an infinite percentile."""
    _write_training_inputs(tmp_path)
    manifest = _write_run_manifest(tmp_path)
    _write_onnx_artifact(tmp_path)
    shim_dir = _write_uv_eval_shim(tmp_path, invalid_latency=True)
    env = {**os.environ, "PATH": f"{shim_dir}{os.pathsep}{os.environ['PATH']}"}
    result = _run_eval_cli(tmp_path, manifest=manifest, env=env)

    assert result.returncode == 1
    assert not result.stdout
    assert result.stderr.endswith("latency_p95_ms must be finite\n")


@pytest.mark.parametrize(
    ("field", "raw_number"),
    [
        ("true_positive_rate", "NaN"),
        ("true_negative_rate", "1e309"),
        ("threshold", "-Infinity"),
        ("balanced_accuracy", "NaN"),
        ("rows", "1e309"),
    ],
)
def test_lite_scorer_v2_eval_runner_cli_refuses_non_finite_optional_metric(
    tmp_path: Path, field: str, raw_number: str
) -> None:
    """Refuse a receipt when a provided evaluator metric is non-finite."""
    _write_training_inputs(tmp_path)
    manifest = _write_run_manifest(tmp_path)
    _write_onnx_artifact(tmp_path)
    shim_dir = _write_uv_eval_shim(
        tmp_path, optional_metrics=f", {json.dumps(field)}: {raw_number}"
    )
    env = {**os.environ, "PATH": f"{shim_dir}{os.pathsep}{os.environ['PATH']}"}
    result = _run_eval_cli(tmp_path, manifest=manifest, env=env)

    assert result.returncode == 1
    assert not result.stdout
    assert result.stderr.endswith(f"{field} must be finite\n")


def test_lite_scorer_v2_eval_runner_cli_rejects_missing_onnx(
    tmp_path: Path,
) -> None:
    """The production CLI should fail before eval when the ONNX file is absent."""
    _write_training_inputs(tmp_path)
    manifest = _write_run_manifest(tmp_path)

    result = _run_eval_cli(tmp_path, manifest=manifest)

    assert result.returncode == 1
    assert result.stdout == ""
    assert (
        "Lite Scorer v2 ONNX artifact is missing: "
        "MODELS/lite-scorer-v2/onnx/model_quantized.onnx"
    ) in result.stderr


@pytest.mark.parametrize(
    ("frozen", "metrics", "source", "error"),
    [
        (0.53, "", "provided", None),
        (0.53, ', "threshold": 0.53', "provided", None),
        (
            0.5300000000000001,
            "",
            "provided",
            "heldout_eval_threshold does not match the run plan evaluation_threshold",
        ),
        (
            0.53,
            ', "threshold": 0.5300000000000001',
            "provided",
            "threshold does not match the run plan evaluation_threshold",
        ),
        (0.53, "", "selected", "heldout_eval_threshold_source must be provided"),
        (0.53, "", None, "heldout_eval_threshold_source must be provided"),
    ],
)
def test_lite_scorer_v2_runner_binds_frozen_threshold(
    tmp_path: Path, frozen: float, metrics: str, source: str | None, error: str | None
) -> None:
    """Issue a receipt only for an evaluation that received the planned threshold."""
    _write_training_inputs(tmp_path)
    manifest = _write_run_manifest(tmp_path)
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write(f"\nevaluation_threshold = {frozen!r}\n")
    _write_onnx_artifact(tmp_path)
    shim_dir = _write_uv_eval_shim(
        tmp_path, optional_metrics=metrics, threshold_source=source
    )
    env = {**os.environ, "PATH": f"{shim_dir}{os.pathsep}{os.environ['PATH']}"}

    result = _run_eval_cli(tmp_path, manifest=manifest, env=env)

    if error is not None:
        assert result.returncode == 1
        assert not result.stdout
        assert error in result.stderr
        return
    assert result.returncode == 0, result.stderr
    command = json.loads(result.stdout)["command"]
    assert command[command.index("--threshold") + 1] == str(frozen)


@pytest.mark.parametrize(
    ("scenario", "error"),
    [
        ("match", None),
        ("no_alias", None),
        ("missing_digest", "heldout_eval_dataset_sha256 does not match"),
        ("changed_digest", "heldout_eval_dataset_sha256 does not match"),
        ("wrong_path", "heldout_eval_dataset does not match"),
        ("wrong_alias", "dataset does not match"),
        ("changed_file", "dataset SHA-256 does not match"),
        ("too_few_rows", "at least 1000 rows"),
        ("too_few_sources", "at least 5 distinct sources"),
        ("wrong_count_alias", "rows does not match the verified cohort size"),
    ],
)
def test_lite_scorer_v2_runner_binds_cohort(
    tmp_path: Path, scenario: str, error: str | None
) -> None:
    """Issue the receipt only when the result and current cohort match the pin."""
    _write_training_inputs(tmp_path)
    manifest = _write_run_manifest(tmp_path)
    rel = "benchmarks/heldout/lite_scorer_v2.jsonl"
    dataset = tmp_path / rel
    dataset.parent.mkdir(parents=True, exist_ok=True)
    count = 999 if scenario == "too_few_rows" else 1000
    sources = 4 if scenario == "too_few_sources" else 5
    content = "".join(
        json.dumps(
            {
                "premise": f"source excerpt {index}",
                "hypothesis": f"claim {index}",
                "label": index % 2 == 0,
                "source": f"collection-{index % sources}",
            }
        )
        + "\n"
        for index in range(count)
    ).encode()
    dataset.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write(f'\nheldout_eval_dataset_sha256 = "{digest}"\n')
    _write_onnx_artifact(tmp_path)
    metrics: dict[str, str | int] = {
        "heldout_eval_dataset": "replacement.jsonl"
        if scenario == "wrong_path"
        else rel,
    }
    if scenario != "missing_digest":
        metrics["heldout_eval_dataset_sha256"] = (
            "0" * 64 if scenario == "changed_digest" else digest
        )
    if scenario != "no_alias":
        metrics["dataset"] = "replacement.jsonl" if scenario == "wrong_alias" else rel
    if scenario == "wrong_count_alias":
        metrics["rows"] = 999
    if scenario == "changed_file":
        dataset.write_bytes(content.replace(b"source excerpt", b"edited excerpt"))
    shim_dir = _write_uv_eval_shim(
        tmp_path, optional_metrics=", " + json.dumps(metrics)[1:-1]
    )
    env = {**os.environ, "PATH": f"{shim_dir}{os.pathsep}{os.environ['PATH']}"}
    result = _run_eval_cli(tmp_path, manifest=manifest, env=env)
    if error is not None:
        assert result.returncode == 1
        assert not result.stdout
        assert error in result.stderr
        return
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    command = receipt["command"]
    assert command[command.index("--dataset-sha256") + 1] == digest
    assert receipt["heldout_eval_dataset_sha256"] == digest


def test_lite_scorer_v2_eval_runner_cli_rejects_unbound_output(tmp_path: Path) -> None:
    """A fresh evaluation must identify the locally verified export."""
    _write_training_inputs(tmp_path)
    manifest = _write_run_manifest(tmp_path)
    artifact = _write_onnx_artifact(tmp_path)
    shim_dir = _write_uv_eval_shim(tmp_path, wrong_binding=True)
    env = os.environ.copy()
    env["PATH"] = f"{shim_dir}{os.pathsep}{env['PATH']}"

    result = _run_eval_cli(tmp_path, manifest=manifest, env=env)
    assert result.returncode == 1
    assert "evaluated ONNX artifact does not match the export" in result.stderr

    selected = manifest.with_name("full_range.toml")
    selected.write_text(
        manifest.read_text(encoding="utf-8") + "int8_reduce_range = false\n",
        encoding="utf-8",
    )
    result = _run_eval_cli(tmp_path, manifest=selected, env=env)
    assert result.returncode == 1
    assert "ONNX artifact does not match run plan policy" in result.stderr

    artifact.write_bytes(b"changed")
    result = _run_eval_cli(tmp_path, manifest=manifest, env=env)
    assert result.returncode == 1
    assert "digest does not match its manifest" in result.stderr


@pytest.mark.parametrize(
    ("scenario", "error"),
    [
        ("wrong_binding", "does not match the export"),
        ("changed_graph", "does not match the export"),
        ("changed_tokenizer", "does not match the export"),
        ("failed_child", "failed with exit code 9"),
        ("invalid_metrics", "latency_p95_ms must be finite"),
        ("invalid_report_encoding", "invalid JSON"),
        ("too_deep_report", "invalid JSON"),
        ("fractional_row_count", "heldout_eval_rows must be an integer"),
        ("floating_sample_count", "latency_sample_count must be an integer"),
        ("wrong_sample_count", "latency_sample_count does not match the run plan"),
        ("wrong_provider", "latency_execution_provider must be CPUExecutionProvider"),
        ("missing_provider", "latency_execution_provider must be CPUExecutionProvider"),
        ("linked_report", "staged evaluation result is a symbolic link"),
        ("valid_replacement", None),
    ],
)
def test_lite_scorer_v2_eval_cli_preserves_valid_report_until_publication(
    tmp_path: Path, scenario: str, error: str | None
) -> None:
    """Replace an accepted report only with a newly validated report."""
    _write_training_inputs(tmp_path)
    manifest = _write_run_manifest(tmp_path)
    _write_onnx_artifact(tmp_path)
    shim_dir = _write_uv_eval_shim(tmp_path)
    env = {**os.environ, "PATH": f"{shim_dir}{os.pathsep}{os.environ['PATH']}"}
    first = _run_eval_cli(tmp_path, manifest=manifest, env=env)
    assert first.returncode == 0, first.stderr
    report = tmp_path / json.loads(first.stdout)["eval_result"]["path"]
    original = report.read_bytes()
    inode = report.stat().st_ino

    after_write = {
        "changed_graph": (
            "from hashlib import sha256\n"
            "artifact.write_bytes(b'replacement graph')\n"
            "binding['sha256'] = sha256(artifact.read_bytes()).hexdigest()\n"
            "(artifact.parent / 'director_onnx_manifest.json').write_text("
            "json.dumps({'schema':'director-ai.onnx-export.v1', **binding}))"
        ),
        "changed_tokenizer": (
            'artifact.with_name("tokenizer.json").write_text("{\\"added\\": true}")'
        ),
        "wrong_provider": (
            "report = json.loads(output.read_bytes())\n"
            "report['latency_execution_provider'] = 'CUDAExecutionProvider'\n"
            "output.write_text(json.dumps(report))"
        ),
        "missing_provider": (
            "report = json.loads(output.read_bytes())\n"
            "del report['latency_execution_provider']\n"
            "output.write_text(json.dumps(report))"
        ),
        "linked_report": "output.unlink()\noutput.symlink_to('missing.json')",
        "invalid_report_encoding": r"output.write_bytes(b'\xff')",
        "too_deep_report": "output.write_text('[' * 2048)",
        "fractional_row_count": (
            "report = json.loads(output.read_bytes())\n"
            "report['heldout_eval_rows'] = 1000.5\n"
            "output.write_text(json.dumps(report))"
        ),
        "wrong_sample_count": (
            "report = json.loads(output.read_bytes())\n"
            "report['latency_sample_count'] = 101\n"
            "output.write_text(json.dumps(report))"
        ),
        "floating_sample_count": (
            "report = json.loads(output.read_bytes())\n"
            "report['latency_sample_count'] = 100.0\n"
            "output.write_text(json.dumps(report))"
        ),
    }.get(scenario, "")
    _write_uv_eval_shim(
        tmp_path,
        wrong_binding=scenario == "wrong_binding",
        invalid_latency=scenario == "invalid_metrics",
        exit_code=9 if scenario == "failed_child" else 0,
        optional_metrics=', "true_negative_rate": 0.61',
        after_write=after_write,
    )
    replacement = _run_eval_cli(tmp_path, manifest=manifest, env=env)
    assert not list(report.parent.glob(".lite-scorer-eval-*"))
    if error is not None:
        assert replacement.returncode == 1
        assert replacement.stdout == ""
        assert error in replacement.stderr
        assert "Traceback" not in replacement.stderr
        assert (report.stat().st_ino, report.read_bytes()) == (inode, original)
        return
    assert replacement.returncode == 0, replacement.stderr
    assert report.stat().st_ino != inode
    assert json.loads(report.read_bytes())["true_negative_rate"] == 0.61


def test_lite_scorer_v2_eval_cli_rejects_output_parent_outside_repository(
    tmp_path: Path,
) -> None:
    """Reject the destination before invoking the evaluator across a symlink."""
    root = tmp_path / "repository"
    outside = tmp_path / "outside"
    outside.mkdir()
    _write_training_inputs(root)
    manifest = _write_run_manifest(root)
    _write_onnx_artifact(root)
    (root / "benchmarks/results").symlink_to(outside, target_is_directory=True)

    refused = _run_eval_cli(root, manifest=manifest)
    assert refused.returncode == 1
    assert refused.stdout == ""
    assert "evaluation output parent leaves the repository" in refused.stderr
    assert not list(outside.iterdir())

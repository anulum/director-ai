# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Lite Scorer v2 launcher real-surface tests
"""Real subprocess coverage for the Lite Scorer v2 durable launcher CLI."""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import BinaryIO, cast

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "tools" / "launch_lite_scorer_v2_training.py"
STATUS = ROOT / "tools" / "status_lite_scorer_v2_training.py"


def _write_training_script(root: Path) -> None:
    """Write the local training shim executed through the production launcher."""
    training_script = root / "training" / "train_distillation.py"
    training_script.parent.mkdir(parents=True, exist_ok=True)
    training_script.write_text(
        "\n".join(
            [
                "from __future__ import annotations",
                "",
                "import argparse",
                "import json",
                "from pathlib import Path",
                "",
                "parser = argparse.ArgumentParser()",
                "parser.add_argument('--teacher', required=True)",
                "parser.add_argument('--student', required=True)",
                "parser.add_argument('--epochs', required=True)",
                "parser.add_argument('--batch-size', required=True)",
                "parser.add_argument('--max-length', required=True)",
                "parser.add_argument('--temperature', required=True)",
                "parser.add_argument('--alpha', required=True)",
                "parser.add_argument('--lr', required=True)",
                "parser.add_argument('--seed', required=True)",
                "parser.add_argument('--eval-limit', required=True)",
                "parser.add_argument('--num-workers', required=True)",
                "parser.add_argument('--device', required=True)",
                "parser.add_argument('--summ-target', required=True)",
                "parser.add_argument('--general-target', required=True)",
                "parser.add_argument('--output-dir', required=True)",
                "parser.add_argument('--checkpoint-receipt', required=True)",
                "args = parser.parse_args()",
                "output_dir = Path(args.output_dir)",
                "output_dir.mkdir(parents=True, exist_ok=True)",
                "(output_dir / 'launcher_receipt.json').write_text(",
                "    json.dumps(vars(args), sort_keys=True) + '\\n',",
                "    encoding='utf-8',",
                ")",
                "print('training shim completed')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _write_uv_shim(root: Path) -> Path:
    """Write a local ``uv`` executable that preserves the planned argv contract.

    The shim runs under this test's own interpreter, and it runs a planned
    ``python`` with that interpreter too, as ``uv run`` would with the
    project's. The test therefore needs no ``python`` on PATH.
    """
    bin_dir = root / "bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "from __future__ import annotations",
                "",
                "import json",
                "import subprocess",
                "import sys",
                "from pathlib import Path",
                "",
                "argv = sys.argv[1:]",
                "Path('uv_argv.json').write_text(",
                "    json.dumps(argv, sort_keys=True) + '\\n',",
                "    encoding='utf-8',",
                ")",
                "if argv[:2] != ['run', '--frozen']:",
                "    raise SystemExit(64)",
                "command = argv[2:]",
                "if command[:1] == ['python']:",
                "    command[0] = sys.executable",
                "raise SystemExit(subprocess.run(command, check=False).returncode)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    uv.chmod(0o755)
    return bin_dir


def _write_run_manifest(root: Path) -> Path:
    """Write a complete Lite Scorer v2 run manifest for a temporary repository."""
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
epochs = 1
batch_size = 2
max_length = 32
temperature = 3.0
alpha = 0.5
learning_rate = 0.00005
training_seed = 20260518
eval_limit = 4
num_workers = 0
device = "cpu"
summ_target = 2
general_target = 2
latency_sample_count = 100
quantise_onnx = true
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return manifest


def _load_json_object(path: Path) -> Mapping[str, object]:
    """Load a JSON object from ``path`` with a narrow runtime type check."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return cast(Mapping[str, object], payload)


def _wait_for_text(path: Path, needle: str) -> str:
    """Return file contents once ``needle`` appears or fail after a short wait."""
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            if needle in text:
                return text
        time.sleep(0.05)
    raise AssertionError(f"{needle!r} did not appear in {path}")


def _open_gate(path: Path) -> BinaryIO:
    """Open a FIFO only once another process is waiting to read from it."""
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            descriptor = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as exc:
            if exc.errno != errno.ENXIO:
                raise
            time.sleep(0.02)
        else:
            return os.fdopen(descriptor, "wb")
    raise AssertionError(f"no reader at {path}")


def test_lite_scorer_v2_launcher_cli_excludes_overlapping_runs(tmp_path: Path) -> None:
    """Refuse overlap before a PID exists and after the launcher returns."""
    collection = tmp_path / "collection"
    (collection / ".coordination").mkdir(parents=True)
    root = collection / "03_CODE" / "DIRECTOR-AI"
    other = collection / "03_CODE" / "nested" / "DIRECTOR-AI"
    root.mkdir(parents=True)
    other.mkdir(parents=True)
    _write_training_script(root)
    _write_training_script(other)
    manifest = _write_run_manifest(root)
    other_manifest = _write_run_manifest(other)
    bin_dir = _write_uv_shim(root)
    gate = root / "trainer-gate"
    delayed_manifest = root / "manifest-gate"
    os.mkfifo(gate)
    os.mkfifo(delayed_manifest)
    uv = bin_dir / "uv"
    uv.rename(bin_dir / "uv-original")
    uv.write_text(
        '#!/bin/bash\nread -r gate < trainer-gate\nexec "$(dirname "$0")/uv-original" "$@"\n',
        encoding="utf-8",
    )
    uv.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    command = [sys.executable, str(LAUNCHER)]
    competing_command = [
        *command,
        str(other),
        "--manifest",
        str(other_manifest),
        "--timestamp",
        "competing",
    ]
    with subprocess.Popen(
        [
            *command,
            str(root),
            "--manifest",
            str(delayed_manifest),
            "--timestamp",
            "first",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    ) as launcher:
        try:
            with _open_gate(delayed_manifest) as writer:
                before_pid = subprocess.run(
                    competing_command,
                    check=False,
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=5,
                )
                writer.write(manifest.read_bytes())
            stdout, stderr = launcher.communicate(timeout=5)
            assert launcher.returncode == 0, stderr
            run_dir = Path(json.loads(stdout)["run_dir"])
            with _open_gate(gate) as trainer:
                while_training = subprocess.run(
                    competing_command,
                    check=False,
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=5,
                )
                trainer.write(b"continue\n")
        finally:
            if launcher.poll() is None:
                launcher.kill()
    _wait_for_text(run_dir / "train.log", "EXIT 0")
    for refused in (before_pid, while_training):
        assert refused.returncode == 1
        assert refused.stdout == ""
        assert "already launching or running" in refused.stderr
    assert list(run_dir.parent.glob("lite_scorer_v2_train_*")) == [run_dir]


@pytest.mark.parametrize("nested", [False, True], ids=["standalone", "nested-checkout"])
def test_lite_scorer_v2_launcher_cli_starts_durable_training_run(
    tmp_path: Path,
    nested: bool,
) -> None:
    """Launch a run and find it through the status CLI in either layout."""
    repo = (
        tmp_path / "03_CODE" / "coordination" / "repositories" / "DIRECTOR-AI"
        if nested
        else tmp_path
    )
    if nested:
        (tmp_path / ".coordination").mkdir()
    _write_training_script(repo)
    manifest = _write_run_manifest(repo)
    bin_dir = _write_uv_shim(repo)
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    env.pop("PYTHONPATH", None)
    entrypoint = (
        ["-m", "tools.launch_lite_scorer_v2_training"] if nested else [str(LAUNCHER)]
    )

    result = subprocess.run(
        [
            sys.executable,
            *entrypoint,
            str(repo),
            "--manifest",
            str(manifest),
            "--timestamp",
            "2026-07-04T120000",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=8,
        env=env,
        cwd=ROOT,
    )

    assert result.returncode == 0
    assert result.stderr == ""
    payload = json.loads(result.stdout)
    assert isinstance(payload, dict)
    run_dir = (
        tmp_path
        / ".coordination"
        / "runs"
        / "DIRECTOR-AI"
        / "lite_scorer_v2_train_2026-07-04T120000"
    )
    assert payload["run_dir"] == run_dir.as_posix()
    assert payload["log"] == (run_dir / "train.log").as_posix()
    assert isinstance(payload["pid"], int)
    assert isinstance(payload["session_id"], int | type(None))

    log_text = _wait_for_text(run_dir / "train.log", "EXIT 0")
    assert "START " in log_text
    assert "PWD " in log_text
    assert "training shim completed" in log_text
    assert _load_json_object(run_dir / "metadata.json")["public_score_claim"] is False
    assert (
        (run_dir / "command.txt")
        .read_text(encoding="utf-8")
        .startswith("uv run --frozen python training/train_distillation.py")
    )
    receipt = _load_json_object(
        repo / "MODELS" / "lite-scorer-v2" / "student" / "launcher_receipt.json"
    )
    assert receipt["teacher"] == "training/output/deberta-v3-base-hallucination"
    assert receipt["student"] == "training/output/minilm-safetensors"
    assert receipt["output_dir"] == "MODELS/lite-scorer-v2/student"
    assert (
        receipt["checkpoint_receipt"]
        == (run_dir / "checkpoint_receipt.json").as_posix()
    )
    assert json.loads((repo / "uv_argv.json").read_text(encoding="utf-8"))[:4] == [
        "run",
        "--frozen",
        "python",
        "training/train_distillation.py",
    ]
    observed = subprocess.run(
        [sys.executable, str(STATUS), str(repo), "--manifest", str(manifest)],
        check=False,
        capture_output=True,
        text=True,
        timeout=8,
        env=env,
    )
    assert observed.returncode == 0, observed.stderr
    status = json.loads(observed.stdout)
    expected_run_dir = (
        run_dir.as_posix() if nested else run_dir.relative_to(repo).as_posix()
    )
    assert status["run_dir"] == expected_run_dir
    assert status["exit_code"] == 0
    if nested:
        assert not (repo / ".coordination").exists()


def test_lite_scorer_v2_launcher_cli_respects_an_active_legacy_run(
    tmp_path: Path,
) -> None:
    """Refuse a second run if the checkout-local state still tracks a live PID."""
    repo = tmp_path / "03_CODE" / "coordination" / "repositories" / "DIRECTOR-AI"
    coordination = tmp_path / ".coordination"
    coordination.mkdir()
    legacy = repo / ".coordination/runs/DIRECTOR-AI/lite_scorer_v2_train_legacy"
    legacy.mkdir(parents=True)
    (legacy / "pid").write_text(f"{os.getpid()}\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(LAUNCHER), str(repo)],
        check=False,
        capture_output=True,
        text=True,
        timeout=8,
    )
    assert result.returncode == 1
    assert (
        f"active Lite Scorer v2 training run already exists: {legacy}" in result.stderr
    )
    assert not list((coordination / "runs").rglob("lite_scorer_v2_train_*"))

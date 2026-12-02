# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Lite Scorer v2 Vertex runner tests
"""Check Vertex distillation arguments, staged paths and result receipts."""

from __future__ import annotations

import fcntl
import importlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, ROOT.as_posix())

MODULE: Any = importlib.import_module("training.lite_scorer_v2_vertex_runner")

LiteScorerV2VertexConfig = MODULE.LiteScorerV2VertexConfig
build_train_argv = MODULE.build_train_argv
parse_args = MODULE.parse_args
run_vertex_training = MODULE.run_vertex_training
validate_config = MODULE.validate_config


def _config(tmp_path: Path) -> Any:
    return LiteScorerV2VertexConfig(
        data_uri="gs://bucket/lite/data",
        teacher_uri="gs://bucket/lite/teacher",
        student_uri="gs://bucket/lite/student-base",
        output_uri="gs://bucket/lite/output",
        work_dir=tmp_path / "work",
        epochs=5,
        batch_size=32,
        max_length=256,
        temperature=3.0,
        alpha=0.5,
        learning_rate=5e-5,
        seed=20260518,
        eval_limit=5000,
        num_workers=2,
        device="auto",
        summ_target=15000,
        general_target=15000,
    )


def test_vertex_runner_keeps_download_paths_inside_requested_prefix() -> None:
    """Select object names under the requested input prefix."""
    relative_blob_path = MODULE._relative_blob_path

    assert relative_blob_path("lite/data", "lite/data/train.jsonl") == Path(
        "train.jsonl"
    )
    assert relative_blob_path("lite/data", "lite/data/nested/eval.jsonl") == Path(
        "nested/eval.jsonl"
    )
    assert relative_blob_path("lite/data", "lite/data-old/train.jsonl") is None
    assert relative_blob_path("lite/data", "lite/data") is None


def test_vertex_runner_validates_gcs_inputs(tmp_path: Path) -> None:
    """Require valid GCS input and output URIs."""
    config = _config(tmp_path)

    assert validate_config(config) == []

    invalid = LiteScorerV2VertexConfig(
        **{**config.__dict__, "teacher_uri": "/local/teacher", "epochs": 0}
    )
    assert validate_config(invalid) == [
        "teacher_uri must be a gs:// URI",
        "epochs must be positive",
    ]


def test_vertex_runner_rejects_overlapping_output_prefixes(tmp_path: Path) -> None:
    """Refuse output prefixes that overlap an input prefix."""
    config = _config(tmp_path)

    nested_under_data = LiteScorerV2VertexConfig(
        **{**config.__dict__, "output_uri": "gs://bucket/lite/data/output"}
    )
    assert validate_config(nested_under_data) == [
        "output_uri must not overlap data_uri"
    ]

    parent_of_teacher = LiteScorerV2VertexConfig(
        **{**config.__dict__, "output_uri": "gs://bucket/lite"}
    )
    assert validate_config(parent_of_teacher) == [
        "output_uri must not overlap data_uri",
        "output_uri must not overlap teacher_uri",
        "output_uri must not overlap student_uri",
    ]


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_vertex_cli_rejects_non_finite_hyperparameters(
    tmp_path: Path, value: str
) -> None:
    """Refuse invalid settings before the real worker probes CUDA or stages data."""
    workspace = tmp_path / "worker"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "training.lite_scorer_v2_vertex_runner",
            "--data-uri",
            "gs://bucket/data",
            "--teacher-uri",
            "gs://bucket/teacher",
            "--student-uri",
            "gs://bucket/student",
            "--output-uri",
            "gs://bucket/output",
            "--work-dir",
            str(workspace),
            f"--temperature={value}",
            f"--alpha={value}",
            f"--lr={value}",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=25,
        cwd=ROOT,
        env={**os.environ, "DIRECTOR_REQUIRE_CUDA": "1", "CUDA_VISIBLE_DEVICES": ""},
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.strip() == (
        "temperature must be finite and positive; alpha must be in (0, 1]; "
        "lr must be finite and positive"
    )
    assert not workspace.exists()


def test_vertex_runner_builds_train_argv_from_materialised_paths(
    tmp_path: Path,
) -> None:
    """Forward the materialised dataset with the other per-run paths."""
    config = _config(tmp_path)
    argv = build_train_argv(
        config,
        data_dir=tmp_path / "work" / "data",
        teacher_dir=tmp_path / "work" / "teacher",
        student_dir=tmp_path / "work" / "student-base",
        output_dir=tmp_path / "work" / "student-output",
    )

    assert argv[:2] == ["--teacher", (tmp_path / "work" / "teacher").as_posix()]
    assert "--student" in argv
    assert (tmp_path / "work" / "student-base").as_posix() in argv
    assert argv[argv.index("--data-dir") + 1] == (tmp_path / "work" / "data").as_posix()
    assert argv[argv.index("--device") + 1] == "auto"
    assert argv[argv.index("--summ-target") + 1] == "15000"
    assert argv[argv.index("--general-target") + 1] == "15000"


@pytest.mark.parametrize(
    "occupied", ["data", "student-output", "dangling-teacher", "locked"]
)
def test_vertex_cli_refuses_reused_or_active_workspace(
    tmp_path: Path, occupied: str
) -> None:
    """Protect retained files and honor a real OS lease before contacting GCS."""
    workspace = tmp_path / "worker"
    workspace.mkdir()
    prior = workspace / "prior.txt"
    prior.write_text("keep", encoding="utf-8")
    descriptor = None
    if occupied == "locked":
        descriptor = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        expected = f"{workspace}: Vertex workspace is already in use"
    else:
        path = workspace / ("teacher" if occupied == "dangling-teacher" else occupied)
        if occupied == "dangling-teacher":
            path.symlink_to(tmp_path / "retired-teacher")
        else:
            path.mkdir()
        expected = f"{path}: Vertex workspace path already exists"
    before = sorted(path.name for path in workspace.iterdir())

    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "training.lite_scorer_v2_vertex_runner",
                "--data-uri",
                "gs://bucket/data",
                "--teacher-uri",
                "gs://bucket/teacher",
                "--student-uri",
                "gs://bucket/student",
                "--output-uri",
                "gs://bucket/output",
                "--work-dir",
                str(workspace),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=25,
            cwd=ROOT,
            env={
                **os.environ,
                "DIRECTOR_REQUIRE_CUDA": "0",
                "GOOGLE_APPLICATION_CREDENTIALS": str(
                    tmp_path / "absent-credentials.json"
                ),
            },
        )
    finally:
        if descriptor is not None:
            os.close(descriptor)

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.strip() == expected
    assert sorted(path.name for path in workspace.iterdir()) == before
    assert prior.read_text(encoding="utf-8") == "keep"
    if occupied == "dangling-teacher":
        assert (workspace / "teacher").is_symlink()


@pytest.mark.parametrize("custom_workspace", (False, True))
def test_vertex_runner_downloads_trains_and_uploads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, custom_workspace: bool
) -> None:
    """Record and use the actual workspace for staging and upload."""
    config = _config(tmp_path)
    if custom_workspace:
        config.work_dir.mkdir()
        prior = config.work_dir / "operator-note.txt"
        prior.write_text("keep", encoding="utf-8")
    else:
        config.work_dir = None
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    downloads: list[tuple[str, Path]] = []
    uploads: list[tuple[Path, str]] = []
    train_calls: list[list[str]] = []

    def fake_download(uri: str, destination: Path) -> None:
        downloads.append((uri, destination))
        destination.mkdir(parents=True)

    def fake_upload(source: Path, uri: str) -> None:
        uploads.append((source, uri))

    def fake_train(argv: list[str]) -> int:
        train_calls.append(argv)
        output = Path(argv[argv.index("--output-dir") + 1])
        output.mkdir(parents=True)
        for name in (
            "config.json",
            "final_metrics.json",
            "model.safetensors",
            "tokenizer_config.json",
            "training_run_manifest.json",
        ):
            (output / name).write_text(name, encoding="utf-8")
        return 0

    result = run_vertex_training(
        config,
        download_prefix=fake_download,
        upload_prefix=fake_upload,
        train_main=fake_train,
    )

    work_dir = Path(result["config"]["work_dir"])
    if custom_workspace:
        assert work_dir == config.work_dir
        assert prior.read_text(encoding="utf-8") == "keep"
    else:
        assert work_dir.parent == tmp_path
    assert downloads == [
        ("gs://bucket/lite/data", work_dir / "data"),
        ("gs://bucket/lite/teacher", work_dir / "teacher"),
        ("gs://bucket/lite/student-base", work_dir / "student-base"),
    ]
    output = work_dir / "student-output"
    assert uploads == [(output, "gs://bucket/lite/output")]
    assert result["local_output_dir"] == output.as_posix()
    assert train_calls
    assert result["status"] == "recorded"
    assert result["public_score_claim"] is False
    assert result["official_score_claim"] is False
    assert result["benchmark_eligible"] is False
    assert (
        result["claim_boundary"]
        == "Vertex distillation handoff only; not an official Lite Scorer v2 "
        "benchmark result and not public performance evidence."
    )
    assert result["output_uri"] == "gs://bucket/lite/output"

    result_file = output / "vertex_run_result.json"
    recorded = MODULE.json.loads(result_file.read_text(encoding="utf-8"))
    assert recorded["config"]["work_dir"] == work_dir.as_posix()
    assert recorded["official_score_claim"] is False
    assert recorded["benchmark_eligible"] is False
    assert set(recorded["checkpoint_sha256"]) == {
        path.name for path in output.iterdir() if path != result_file
    }


def test_vertex_runner_requires_cuda_before_downloading_when_configured(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Report required CUDA failure before downloading any input."""
    config = _config(tmp_path)
    downloads: list[tuple[str, Path]] = []

    def fake_download(uri: str, destination: Path) -> None:
        downloads.append((uri, destination))

    def fail_cuda() -> None:
        raise RuntimeError("DIRECTOR_REQUIRE_CUDA=1 but CUDA is not available")

    monkeypatch.setenv("DIRECTOR_REQUIRE_CUDA", "1")
    monkeypatch.setattr(MODULE, "_require_cuda_runtime", fail_cuda)

    try:
        run_vertex_training(config, download_prefix=fake_download)
    except RuntimeError as exc:
        assert "CUDA is not available" in str(exc)
    else:
        raise AssertionError("CUDA-required Vertex run must fail before downloads")

    assert downloads == []


def test_vertex_runner_parse_args_uses_t4_safe_defaults(tmp_path: Path) -> None:
    """Keep the T4 defaults while accepting an explicit workspace override."""
    args = parse_args(
        [
            "--data-uri",
            "gs://bucket/data",
            "--teacher-uri",
            "gs://bucket/teacher",
            "--student-uri",
            "gs://bucket/student",
            "--output-uri",
            "gs://bucket/output",
            "--work-dir",
            str(tmp_path),
        ]
    )

    assert args.batch_size == 32
    assert args.device == "auto"
    assert args.lr == 2e-5
    assert args.num_workers == 2
    assert args.work_dir == tmp_path

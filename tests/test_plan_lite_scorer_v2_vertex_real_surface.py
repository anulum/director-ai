# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Lite Scorer Vertex job plan tests
"""Exercise the actual Lite Scorer Vertex planner and worker argument boundary."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from training.lite_scorer_v2_vertex_runner import (
    build_train_argv,
    config_from_args,
    parse_args,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks/lite_scorer_v2_run_manifest.toml"
IMAGE = "europe-west4-docker.pkg.dev/example/training/lite-scorer@sha256:" + "a" * 64


def _run_planner(*options: str) -> subprocess.CompletedProcess[str]:
    """Run the real offline job planner with one full external configuration."""
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/plan_lite_scorer_v2_vertex.py"),
            str(ROOT),
            "--image-uri",
            IMAGE,
            "--machine-type",
            "n1-standard-8",
            "--accelerator-type",
            "NVIDIA_TESLA_T4",
            "--timeout-seconds",
            "7200",
            "--data-uri",
            "gs://example/lite/arrow",
            "--teacher-uri",
            "gs://example/lite/teacher",
            "--student-uri",
            "gs://example/lite/student-base",
            "--output-uri",
            "gs://example/lite/runs/trial",
            *options,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )


@pytest.mark.parametrize("custom_recipe", (False, True))
def test_vertex_job_plan_preserves_the_local_training_recipe(
    tmp_path: Path, custom_recipe: bool
) -> None:
    """Read both CLI plans and round-trip the submitted flags through the worker."""
    owner = "worker@example.iam.gserviceaccount.com"
    manifest = MANIFEST
    options: list[str] = []
    if custom_recipe:
        manifest = tmp_path / "custom.toml"
        manifest.write_text(
            MANIFEST.read_text(encoding="utf-8")
            .replace("learning_rate = 0.00005", "learning_rate = 0.00042")
            .replace("epochs = 5", "epochs = 2")
            .replace('device = "auto"', 'device = "cuda"'),
            encoding="utf-8",
        )
        options = [
            "--manifest",
            str(manifest),
            "--strategy",
            "SPOT",
            "--service-account",
            owner,
        ]
    generated = _run_planner(*options)
    assert generated.returncode == 0, generated.stderr
    assert generated.stderr == ""
    spec = json.loads(generated.stdout)
    assert spec.get("serviceAccount") == (owner if custom_recipe else None)
    assert spec["scheduling"] == {
        "timeout": "7200s",
        "strategy": "SPOT" if custom_recipe else "STANDARD",
    }
    (pool,) = spec["workerPoolSpecs"]
    assert pool["replicaCount"] == 1
    assert pool["machineSpec"] == {
        "machineType": "n1-standard-8",
        "acceleratorType": "NVIDIA_TESLA_T4",
        "acceleratorCount": 1,
    }
    assert pool["containerSpec"]["imageUri"] == IMAGE
    config = config_from_args(parse_args(pool["containerSpec"]["args"]))
    assert (
        config.data_uri,
        config.teacher_uri,
        config.student_uri,
        config.output_uri,
    ) == (
        "gs://example/lite/arrow",
        "gs://example/lite/teacher",
        "gs://example/lite/student-base",
        "gs://example/lite/runs/trial",
    )
    assert config.work_dir is None
    assert config.learning_rate == (0.00042 if custom_recipe else 0.00005)
    worker = build_train_argv(
        config,
        data_dir=tmp_path / "data",
        teacher_dir=tmp_path / "teacher",
        student_dir=tmp_path / "base",
        output_dir=tmp_path / "checkpoint",
    )
    local = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/plan_lite_scorer_v2_run.py"),
            str(ROOT),
            "--manifest",
            str(manifest),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    local_plan = json.loads(local.stdout)
    (train,) = (
        entry["argv"] for entry in local_plan["commands"] if entry["name"] == "train"
    )
    local_flags = dict(zip(train[5::2], train[6::2], strict=True))
    cloud_flags = dict(zip(worker[::2], worker[1::2], strict=True))
    assert cloud_flags.pop("--data-dir") == (tmp_path / "data").as_posix()
    for flag, leaf in (
        ("--teacher", "teacher"),
        ("--student", "base"),
        ("--output-dir", "checkpoint"),
    ):
        assert cloud_flags.pop(flag) == (tmp_path / leaf).as_posix()
        assert local_flags.pop(flag)
    local_flags["--device"] = "cuda"
    assert cloud_flags == local_flags


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        (
            ("--image-uri", "example:latest"),
            "must use an immutable SHA-256 image digest",
        ),
        (("--timeout-seconds", "0"), "must be positive"),
        (("--machine-type", ""), "must name a Vertex machine type"),
        (("--accelerator-type", "TPU_V2"), "must be a Vertex NVIDIA GPU enum"),
        (("--data-uri", "/input/arrow"), "data_uri must be a gs:// URI"),
        (
            ("--output-uri", "gs://example/lite/arrow/output"),
            "output_uri must not overlap data_uri",
        ),
    ],
)
def test_vertex_job_plan_rejects_invalid_submission_inputs(
    options: tuple[str, ...], reason: str
) -> None:
    """Refuse incomplete or incompatible input without emitting a spec."""
    result = _run_planner(*options)
    assert result.returncode == 1
    assert result.stdout == ""
    assert reason in result.stderr


@pytest.mark.parametrize(
    ("edited", "reason"),
    [
        (None, "missing Lite Scorer v2 run manifest"),
        (('device = "auto"', 'device = "cpu"'), "device auto or cuda"),
        (
            ("training/train_distillation.py", "training/train_judge.py"),
            "requires training_script",
        ),
    ],
)
def test_vertex_job_plan_refuses_incompatible_training_recipes(
    tmp_path: Path, edited: tuple[str, str] | None, reason: str
) -> None:
    """Preserve manifest errors and refuse settings the image cannot honor."""
    manifest = tmp_path / "different.toml"
    if edited is not None:
        manifest.write_text(
            MANIFEST.read_text(encoding="utf-8").replace(*edited), encoding="utf-8"
        )
    result = _run_planner("--manifest", str(manifest))
    assert result.returncode == 1
    assert result.stdout == ""
    assert reason in result.stderr

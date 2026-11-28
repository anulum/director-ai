# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Vertex benchmark metadata tests

"""Regression tests for Vertex launch provenance and gitless benchmark capture."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from benchmarks.orchestrator.environment import capture_environment

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LAUNCHER = Path("benchmarks/run_vertex_benchmarks.sh")
_IMAGE_REPO = "europe-west4-docker.pkg.dev/local-vertex-test/test-repo/test-image"
_IMAGE_DIGEST = "sha256:" + "1" * 64


def test_vertex_environment_uses_explicit_git_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the launcher's full revision and branch in the report."""
    monkeypatch.setenv(
        "DIRECTOR_GIT_COMMIT",
        "87edd82a2286982e0724379135b8ac2d906a16b7",
    )
    monkeypatch.setenv("DIRECTOR_GIT_BRANCH", "main")
    monkeypatch.setenv("DIRECTOR_RUN_ENV", "vertex")

    env = capture_environment()

    assert env.git_commit == "87edd82a2286982e0724379135b8ac2d906a16b7"
    assert env.git_branch == "main"
    assert env.git_dirty is False
    assert env.runner == "vertex"


def test_vertex_environment_defaults_branch_for_detached_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the detached label when explicit metadata has no branch."""
    monkeypatch.setenv(
        "DIRECTOR_GIT_COMMIT",
        "87edd82a2286982e0724379135b8ac2d906a16b7",
    )
    monkeypatch.delenv("DIRECTOR_GIT_BRANCH", raising=False)

    env = capture_environment(runner="vertex")

    assert env.git_commit == "87edd82a2286982e0724379135b8ac2d906a16b7"
    assert env.git_branch == "detached"


def test_environment_keeps_commit_when_git_status_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retain a known Git revision when checking dirtiness times out."""
    calls: list[tuple[str, ...]] = []

    def fake_check_output(cmd: list[str], **kwargs: object) -> str:
        """Return Git identity and time out only the status call."""
        del kwargs
        calls.append(tuple(cmd))
        if cmd == ["git", "rev-parse", "HEAD"]:
            return "87edd82a2286982e0724379135b8ac2d906a16b7\n"
        if cmd == ["git", "rev-parse", "--abbrev-ref", "HEAD"]:
            return "main\n"
        if cmd == ["git", "status", "--porcelain"]:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=5)
        if cmd == [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ]:
            raise FileNotFoundError("nvidia-smi")
        raise AssertionError(f"unexpected command: {cmd!r}")

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)

    env = capture_environment(runner="ci")

    assert env.git_commit == "87edd82a2286982e0724379135b8ac2d906a16b7"
    assert env.git_branch == "main"
    assert env.git_dirty is True
    assert ("git", "status", "--porcelain") in calls


@pytest.fixture
def vertex_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, str]:
    """Create a revision and record cloud-bound calls at the process boundary."""
    repo = tmp_path / "checkout with spaces"
    (repo / "benchmarks").mkdir(parents=True)
    shutil.copy2(_REPO_ROOT / _LAUNCHER, repo / _LAUNCHER)
    shutil.copy2(
        _REPO_ROOT / "benchmarks/cloudbuild.yaml", repo / "benchmarks/cloudbuild.yaml"
    )
    (repo / "build-input.txt").write_text("committed\n", encoding="utf-8")
    subprocess.run(
        ["git", "init", "-b", "Feature/Vertex-Provenance"], cwd=repo, check=True
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Vertex test",
            "-c",
            "user.email=vertex@example.invalid",
            "-c",
            "commit.gpgSign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "-m",
            "benchmark checkout",
        ],
        cwd=repo,
        check=True,
    )
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()
    (repo / "build-input.txt").write_text("dirty\n", encoding="utf-8")
    (repo / "untracked.txt").touch()
    (tmp_path / "build-result.json").write_text(
        json.dumps(
            {
                "status": "SUCCESS",
                "substitutions": {"_DIRECTOR_SOURCE_COMMIT": commit},
                "results": {
                    "images": [
                        {"name": f"{_IMAGE_REPO}:{commit}", "digest": _IMAGE_DIGEST}
                    ]
                },
            }
        ),
        encoding="utf-8",
    )

    gcloud = tmp_path / "bin/gcloud"
    gcloud.parent.mkdir()
    gcloud.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$*" >> "$VERTEX_TEST_DIR/gcloud.log"
case "$1 $2" in
    'config set') ;;
    'builds submit')
        source=\"${@: -1}\"
        test ! -e "$source/untracked.txt"
        test ! -e "$source/.git"
        cp "$source/build-input.txt" "$VERTEX_TEST_DIR/build-input.txt"
        stat -c '%a %n' "$source/benchmarks" "$source/benchmarks/cloudbuild.yaml" \
            | cut -d' ' -f1 > "$VERTEX_TEST_DIR/build-modes.txt"
        cat "$VERTEX_TEST_DIR/build-result.json" ;;
    'builds list')
        printf '['
        cat "$VERTEX_TEST_DIR/build-result.json"
        printf ']\\n' ;;
    'ai custom-jobs')
        flag=\"${@: -1}\"
        test "$flag" != "${flag#--config=}"
        cp "${flag#--config=}" "$VERTEX_TEST_DIR/job.json" ;;
    *) exit 98 ;;
esac
""",
        encoding="utf-8",
    )
    gcloud.chmod(0o700)
    monkeypatch.setenv("PATH", f"{gcloud.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("VERTEX_TEST_DIR", str(tmp_path))
    monkeypatch.setenv("REGION", "europe-west4")
    monkeypatch.setenv("PROJECT", "local-vertex-test")
    monkeypatch.setenv("REPO", "test-repo")
    monkeypatch.setenv("IMAGE_NAME", "test-image")
    monkeypatch.setenv("BUCKET", "gs://test-benchmark")
    monkeypatch.setenv("MACHINE_TYPE", "n1-standard-8")
    monkeypatch.setenv("ACCELERATOR", "NVIDIA_TESLA_T4")
    monkeypatch.setenv("ACCELERATOR_COUNT", "1")
    return repo, commit


@pytest.mark.parametrize("skip_build", [False, True])
def test_vertex_launcher_submits_pinned_revision(
    tmp_path: Path,
    vertex_checkout: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
    skip_build: bool,
) -> None:
    """Pass matching source, image and environment through both launch modes."""
    repo, commit = vertex_checkout
    baseline = "gs://test-benchmark/baseline,revision=1.json"
    options = [
        "--only",
        "rust_parity_safety schema_sanity",
        "--baseline",
        baseline,
        "--strict",
    ]
    if skip_build:
        subprocess.run(["git", "checkout", "--detach", commit], cwd=repo, check=True)
        options.append("--skip-build")
        monkeypatch.setenv("ACCELERATOR", "")

    subprocess.run(
        ["bash", str(repo / _LAUNCHER), *options], cwd=tmp_path, check=True, umask=0o077
    )

    log = (tmp_path / "gcloud.log").read_text(encoding="utf-8")
    if skip_build:
        assert "builds list" in log
        assert f"results.images.name='{_IMAGE_REPO}:{commit}'" in log
        assert "builds submit" not in log
    else:
        assert f"_IMAGE_TAG={commit},_DIRECTOR_SOURCE_COMMIT={commit}," in log
        assert (tmp_path / "build-input.txt").read_text(
            encoding="utf-8"
        ) == "committed\n"
        assert (tmp_path / "build-modes.txt").read_text(
            encoding="utf-8"
        ) == "755\n644\n"
        assert "builds list" not in log

    spec = json.loads((tmp_path / "job.json").read_text(encoding="utf-8"))[
        "workerPoolSpecs"
    ][0]
    machine: dict[str, str | int] = {"machineType": "n1-standard-8"}
    if not skip_build:
        machine.update(acceleratorType="NVIDIA_TESLA_T4", acceleratorCount=1)
    assert spec["machineSpec"] == machine
    assert spec["containerSpec"]["imageUri"] == f"{_IMAGE_REPO}@{_IMAGE_DIGEST}"
    worker_env = {
        entry["name"]: entry["value"] for entry in spec["containerSpec"]["env"]
    }
    assert worker_env["DIRECTOR_BENCH_BUCKET"] == "gs://test-benchmark"
    assert worker_env["DIRECTOR_BENCH_PREFIX"].endswith(f"-{commit[:7]}")
    assert worker_env["DIRECTOR_BENCH_ONLY"] == "rust_parity_safety schema_sanity"
    assert worker_env["DIRECTOR_BENCH_BASELINE"] == baseline
    assert worker_env["DIRECTOR_BENCH_STRICT"] == "1"
    assert worker_env["DIRECTOR_REQUIRE_CUDA"] == ("0" if skip_build else "1")
    monkeypatch.chdir(tmp_path)
    for key, value in worker_env.items():
        monkeypatch.setenv(key, value)
    captured = capture_environment()
    assert captured.git_commit == commit
    assert captured.git_branch == (
        "detached" if skip_build else "Feature/Vertex-Provenance"
    )
    assert captured.runner == "vertex"
    assert captured.git_dirty is False


@pytest.mark.parametrize("mismatch", ["revision", "image", "digest", "status"])
def test_vertex_launcher_refuses_unbound_image(
    tmp_path: Path,
    vertex_checkout: tuple[Path, str],
    mismatch: str,
) -> None:
    """Refuse an image absent from successful build results for this revision."""
    repo, _ = vertex_checkout
    receipt = tmp_path / "build-result.json"
    record = json.loads(receipt.read_text(encoding="utf-8"))
    if mismatch == "revision":
        record["substitutions"]["_DIRECTOR_SOURCE_COMMIT"] = "0" * 40
    elif mismatch == "image":
        record["results"]["images"][0]["name"] = f"{_IMAGE_REPO}:another-revision"
    elif mismatch == "digest":
        record["results"]["images"][0]["digest"] = ""
    else:
        record["status"] = "FAILURE"
    receipt.write_text(json.dumps(record), encoding="utf-8")

    result = subprocess.run(
        ["bash", str(repo / _LAUNCHER), "--skip-build"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "No successful Cloud Build result binds revision" in result.stderr
    assert "ai custom-jobs" not in (tmp_path / "gcloud.log").read_text(encoding="utf-8")

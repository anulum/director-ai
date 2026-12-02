# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Distillation checkpoint identity

"""Bind completed Lite Scorer v2 student outputs to one durable training run."""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

_AT_FDCWD = -100
_RENAME_EXCHANGE = 2
CHECKPOINT_RECEIPT = "checkpoint_receipt.json"
VERTEX_RESULT = "vertex_run_result.json"
_VERTEX_CHECKPOINT_SCHEMA = "director-ai.vertex-checkpoint.v1"
STUDENT_WEIGHTS = "model.safetensors"
_REQUIRED_CHECKPOINT_FILES = {
    STUDENT_WEIGHTS,
    "config.json",
    "tokenizer_config.json",
    "training_run_manifest.json",
    "final_metrics.json",
}


def publish_directory(
    staged: Path, destination: Path, artifact_name: str
) -> Path | None:
    """Install a verified directory and return the retained predecessor path."""
    if not destination.exists():
        staged.rename(destination)
        return None

    exchange = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if exchange is None:
        raise ValueError(f"the filesystem must support atomic {artifact_name} exchange")
    exchange.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    exchange.restype = ctypes.c_int
    sys.audit("os.rename", str(staged), str(destination), -1, -1)
    if exchange(
        _AT_FDCWD,
        os.fsencode(staged),
        _AT_FDCWD,
        os.fsencode(destination),
        _RENAME_EXCHANGE,
    ):
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno), str(staged), None, str(destination))
    return staged


def _validate_checkpoint_destination(destination: Path) -> None:
    """Prevent a publication from moving a working directory or unmanaged data."""
    if Path.cwd().is_relative_to(destination.resolve()) or destination.is_symlink():
        raise ValueError(
            "checkpoint output must be a dedicated directory, not a symbolic link"
        )
    if destination.exists() and (
        not destination.is_dir()
        or (
            any(destination.iterdir()) and not (destination / STUDENT_WEIGHTS).is_file()
        )
    ):
        raise ValueError(
            "checkpoint output must be an empty directory or a student checkpoint"
        )


@dataclass
class StagedCheckpoint:
    """Hold a complete candidate until its named destination is ready."""

    path: Path
    destination: Path
    retain_workspace: bool = False

    def publish(self, receipt: Path | None) -> Path | None:
        """Publish the candidate and keep the prior directory for recovery."""
        _validate_checkpoint_destination(self.destination)
        if receipt is not None:
            if receipt.resolve().is_relative_to(self.destination.resolve()):
                raise ValueError(
                    "checkpoint receipt must be outside the checkpoint output"
                )
            write_checkpoint_receipt(receipt, self.path)
        else:
            _checkpoint_digests(self.path)

        # If execution is interrupted in the exchange, keep the workspace so
        # cleanup cannot delete a directory that just became the predecessor.
        self.retain_workspace = True
        try:
            previous = publish_directory(
                self.path, self.destination, "training checkpoint"
            )
        except (OSError, ValueError):
            self.retain_workspace = False
            if receipt is not None:
                receipt.unlink()
            raise
        self.retain_workspace = previous is not None
        return previous


@contextmanager
def stage_checkpoint(destination: Path) -> Iterator[StagedCheckpoint]:
    """Create a private workspace on the destination's filesystem."""
    _validate_checkpoint_destination(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    workspace = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}-checkpoint-", dir=destination.parent
        )
    )
    stage = StagedCheckpoint(workspace / "checkpoint", destination)
    try:
        yield stage
    finally:
        if not stage.retain_workspace:
            shutil.rmtree(workspace)


def _checkpoint_digests(output_dir: Path) -> dict[str, str]:
    """Bind the complete student directory, including tokenizer and model config."""
    digests: dict[str, str] = {}
    for path in sorted(output_dir.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"{path}: checkpoint contains a symbolic link")
        if not path.is_file():
            continue
        name = path.relative_to(output_dir).as_posix()
        with path.open("rb") as stream:
            if name in _REQUIRED_CHECKPOINT_FILES and not stream.read(1):
                raise ValueError(f"{path}: empty checkpoint file")
            stream.seek(0)
            digests[name] = file_digest(stream, "sha256").hexdigest()
    missing = sorted(_REQUIRED_CHECKPOINT_FILES - digests.keys())
    if missing:
        raise FileNotFoundError(
            f"{output_dir}: missing checkpoint files: {', '.join(missing)}"
        )
    return digests


def _receipt_payload(receipt: Path, digests: dict[str, str]) -> dict[str, object]:
    """Describe the retained run and the exact files it produced."""
    return {
        "schema": "director-ai.distillation-checkpoint.v1",
        "run_id": receipt.parent.name,
        "sha256": digests,
    }


def write_checkpoint_receipt(receipt: Path, output_dir: Path) -> None:
    """Record the finished checkpoint in the launcher's unique run directory."""
    payload = _receipt_payload(receipt, _checkpoint_digests(output_dir))
    with receipt.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def verify_checkpoint_receipt(receipt: Path, output_dir: Path) -> dict[str, str]:
    """Return the current checkpoint digests when they match the named run."""
    recorded: object = json.loads(receipt.read_text(encoding="utf-8"))
    digests = _checkpoint_digests(output_dir)
    if recorded != _receipt_payload(receipt, digests):
        raise ValueError(
            "checkpoint receipt does not match this run and its output files"
        )
    return digests


def write_vertex_checkpoint_result(
    output_dir: Path, metadata: dict[str, object]
) -> dict[str, object]:
    """Write the transport record after binding all finished checkpoint files."""
    result = {
        **metadata,
        "checkpoint_schema": _VERTEX_CHECKPOINT_SCHEMA,
        "checkpoint_sha256": _checkpoint_digests(output_dir),
    }
    with (output_dir / VERTEX_RESULT).open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def verify_vertex_checkpoint_result(
    result_path: Path, output_dir: Path
) -> dict[str, str]:
    """Verify a transported checkpoint against its separate Vertex record."""
    try:
        result: object = json.loads(result_path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{result_path}: invalid Vertex checkpoint JSON") from exc
    if (
        not isinstance(result, dict)
        or result.get("status") != "recorded"
        or result.get("checkpoint_schema") != _VERTEX_CHECKPOINT_SCHEMA
    ):
        raise ValueError(f"{result_path}: missing or invalid Vertex checkpoint record")
    digests = _checkpoint_digests(output_dir)
    if result.get("checkpoint_sha256") != digests:
        raise ValueError(
            f"{result_path}: Vertex record does not match its checkpoint files"
        )
    return digests

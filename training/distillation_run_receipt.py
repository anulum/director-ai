# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Distillation checkpoint identity

"""Bind completed Lite Scorer v2 student outputs to one durable training run."""

from __future__ import annotations

import json
from hashlib import file_digest
from pathlib import Path

CHECKPOINT_RECEIPT = "checkpoint_receipt.json"
STUDENT_WEIGHTS = "model.safetensors"
_REQUIRED_CHECKPOINT_FILES = {
    STUDENT_WEIGHTS,
    "config.json",
    "tokenizer_config.json",
    "training_run_manifest.json",
    "final_metrics.json",
}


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

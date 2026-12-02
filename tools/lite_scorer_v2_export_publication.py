# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Guarded ONNX bundle publication

"""Publish a verified local ONNX directory while retaining the previous bundle."""

from __future__ import annotations

from pathlib import Path

from training.distillation_run_receipt import publish_directory

_ONNX_GRAPHS = ("model.onnx", "model_quantized.onnx", "model_fp16.onnx")


def validate_export_destination(root: Path, destination: Path) -> None:
    """Protect the repository root and non-bundle destinations."""
    resolved = destination.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError("ONNX output directory must be inside the repository")
    if destination.is_symlink():
        raise ValueError("ONNX output directory must not be a symbolic link")
    if destination.exists() and (
        not destination.is_dir()
        or (
            any(destination.iterdir())
            and not any((destination / name).is_file() for name in _ONNX_GRAPHS)
        )
    ):
        raise ValueError(
            "ONNX output path must be an empty directory or a model bundle"
        )


def publish_export_bundle(staged: Path, destination: Path) -> Path | None:
    """Install a verified bundle and return the retained predecessor path."""
    return publish_directory(staged, destination, "ONNX bundle")

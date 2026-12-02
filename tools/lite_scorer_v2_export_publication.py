# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Guarded ONNX bundle publication

"""Publish a verified local ONNX directory while retaining the previous bundle."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

_AT_FDCWD = -100
_RENAME_EXCHANGE = 2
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
    if not destination.exists():
        staged.rename(destination)
        return None

    exchange = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if exchange is None:
        raise ValueError("the filesystem must support atomic ONNX bundle exchange")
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

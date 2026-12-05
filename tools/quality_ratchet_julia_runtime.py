# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — native Julia runtime identity
"""Bind the loaded Julia runtime libraries to the declaration report."""

from __future__ import annotations

import hashlib
from pathlib import Path

from tools.quality_ratchet_contracts import sha256_digest

JULIA_PLATFORM = "linux-x64"
VERIFIER_PATH = "julia_tuner/verify_runtime.jl"

# Use one process for runtime verification and for compilation of declarations.
INSPECT_WITH_VERIFIED_RUNTIME = (
    "verifier, tuner, analyzer, inspector, root = ARGS; "
    "empty!(ARGS); append!(ARGS, (tuner, analyzer)); include(verifier); "
    "empty!(ARGS); push!(ARGS, root); include(inspector)"
)

LIBRARIES = (
    "libssl.so.3",
    "libcrypto.so.3",
    "libcurl.so.4",
    "libpcre2-8.so.0",
    "libz.so.1",
)


def parse_runtime_identity(binary: Path, report: bytes) -> tuple[dict[str, str], bytes]:
    """Match the same-process runtime evidence to the selected installation.

    Parameters
    ----------
    binary : Path
        Resolved Julia executable used for both verification and inspection.
    report : bytes
        Native output beginning with the loaded-library evidence row.

    Returns
    -------
    dict of str to str
        Digest of each currently installed shared object, verified at runtime.
    bytes
        The remaining native declaration report.

    Raises
    ------
    ValueError
        If evidence is missing or the installation differs from the native row.
    """
    head, separator, declarations = report.partition(b"\n")
    fields = head.decode("utf-8").split("\t")
    if (
        not separator
        or len(fields) != len(LIBRARIES) + 3
        or fields[:2] != ["julia-runtime-v2", JULIA_PLATFORM]
    ):
        raise ValueError("Invalid or incomplete Julia runtime evidence")
    directory = (binary.parent.parent / "lib/julia").resolve(strict=True)
    identity: dict[str, str] = {}
    for name, digest in zip(LIBRARIES, fields[2:-1], strict=True):
        path = (directory / name).resolve(strict=True)
        if path.parent != directory or hashlib.sha256(
            path.read_bytes()
        ).hexdigest() != (sha256_digest(digest)):
            raise ValueError(
                f"Native Julia library differs from the installation: {name}"
            )
        identity[name] = digest
    return identity, declarations

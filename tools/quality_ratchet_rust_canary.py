# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — the native Rust documentation canary
"""Exercise each Rust documentation rule through the production native reader."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from tools.quality_ratchet_rust import analyse_rust_documentation
from tools.quality_ratchet_succession import FindingKey
from tools.quality_ratchet_succession_check import finding_key


def rust_canary_findings(
    root: Path,
    cargo: str,
    rustc: str,
    select_paths: Callable[[Path], tuple[str, ...]],
    *,
    timeout: float,
) -> tuple[str, str, tuple[FindingKey, ...]]:
    """Return the qualified compiler's platform, digest and native fixture findings.

    Parameters
    ----------
    root : Path
        Git repository holding the seeded Rust fixture.
    cargo : str
        Cargo executable or its Rustup proxy.
    rustc : str
        Rust compiler or its Rustup proxy.
    select_paths : Callable[[Path], tuple[str, ...]]
        Function returning sorted repository-relative canary source paths.
    timeout : float
        Positive whole-analysis deadline in seconds.

    Returns
    -------
    tuple[str, str, tuple[FindingKey, ...]]
        Compiler platform, executed binary digest and sorted native findings.
    """
    snapshot, compiler = analyse_rust_documentation(
        root, cargo, rustc, select_paths, timeout=timeout
    )
    return (
        compiler.platform,
        compiler.rustc_digest,
        tuple(sorted(map(finding_key, snapshot.findings))),
    )

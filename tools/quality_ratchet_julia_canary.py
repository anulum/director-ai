# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — native Julia documentation canary
"""Exercise every Julia documentation rule through the production reader."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.quality_ratchet_inventory import source_path
from tools.quality_ratchet_julia_native import ENGINE_ROOT, analyse_julia_documentation
from tools.quality_ratchet_julia_runtime import JULIA_PLATFORM
from tools.quality_ratchet_succession import FindingKey
from tools.quality_ratchet_succession_check import finding_key

FIXTURE_SOURCE = "tools/julia_tuner/quality_canary.jl"


def julia_canary_findings(
    root: Path, julia: str, fixture: str, *, timeout: float
) -> tuple[str, str, tuple[FindingKey, ...]]:
    """Read a known-positive fixture with the native parser and macro generators.

    Parameters
    ----------
    root : Path
        Checkout containing the canary fixture.
    julia : str
        Selected Julia executable for native analysis.
    fixture : str
        Canonical repository-relative fixture path.
    timeout : float
        Positive native capture deadline in seconds.

    Returns
    -------
    tuple
        Platform, digest of the executable and native findings at the fixture.
    """
    fixture_data = source_path(root, fixture).read_bytes()

    # Use a separate Git source view so known-positive declarations never
    # enter the real package inventory, even during concurrent checks.
    with TemporaryDirectory(prefix="director-julia-canary-") as directory:
        probe = Path(directory).resolve(strict=True)
        subprocess.run(
            ["git", "init", "--quiet", str(probe)],
            check=True,
            capture_output=True,
            timeout=20,
        )
        source = probe / FIXTURE_SOURCE
        source.parent.mkdir(parents=True)
        for name in ("Project.toml", "Manifest.toml"):
            shutil.copyfile(ENGINE_ROOT / name, source.parent / name)
        source.write_bytes(fixture_data)
        snapshot, digest = analyse_julia_documentation(probe, julia, timeout=timeout)

    keys = tuple(
        sorted(
            replace(finding_key(finding), path=fixture) for finding in snapshot.findings
        )
    )
    return JULIA_PLATFORM, digest, keys

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — production Julia canary tests
"""Exercise the Julia succession canary with the actual runner runtime."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from pathlib import Path

from tools.quality_ratchet_canaries import CANARY_ROOT, run_profile_canaries
from tools.quality_ratchet_julia_report import JULIA_DECLARATIONS
from tools.quality_ratchet_julia_runtime import JULIA_PLATFORM

ROOT = Path(__file__).resolve().parents[2]


def test_julia_succession_canary_reports_all_native_declarations() -> None:
    """Require an actual authored and generated finding for every enabled rule."""
    executable = shutil.which(os.environ.get("DIRECTOR_QUALITY_JULIA", "julia"))
    assert executable is not None, "Install the qualified Julia runner runtime"
    binary = Path(executable).resolve(strict=True)
    run = run_profile_canaries(
        ROOT, argparse.Namespace(julia=str(binary), timeout=300), "julia-docs"
    )

    assert run.platform == JULIA_PLATFORM
    assert run.engine_digest == hashlib.sha256(binary.read_bytes()).hexdigest()
    assert (
        {item.rule for item in run.findings}
        == set(run.enabled_rules)
        == {f"julia-doc-{kind}" for kind in JULIA_DECLARATIONS}
    )
    assert {item.path for item in run.findings} == {
        f"{CANARY_ROOT}/julia-docs/canary.jl.txt"
    }

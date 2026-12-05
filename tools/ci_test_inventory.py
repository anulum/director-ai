# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — tracked CI test modules
"""Discover the modules owned by each CI collection lane."""

from pathlib import Path
from subprocess import check_output

LANE_ROOTS = {
    "python": ("tests/",),
    "rust": ("tools/quality_ratchet_rust_tests/",),
    "lean": ("formal/HaltMonitor/tests/",),
    "lite": ("packages/director-ai-lite/tests/",),
    "quality": (
        "tools/quality_ratchet_julia_tests/",
        "tools/quality_ratchet_required_tests/",
    ),
    "training": ("tools/run_training_standalone_tests/",),
    "guardrails": ("tools/guardrails_contract_tests/",),
    "licence": ("tools/owner_mark_licence_tests/",),
}


def tracked_test_modules(root: Path, lane: str) -> set[str]:
    """Return Git-tracked test modules under the roots of a CI lane."""
    tracked = check_output(
        ["git", "ls-files", "-z", "--", *LANE_ROOTS[lane]], cwd=root, text=True
    )
    return {
        path
        for path in tracked.split("\0")
        if Path(path).name.startswith("test_") and path.endswith(".py")
    }

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — the pinned quality interpreter for the bound typing profile tests
"""Name the pinned quality interpreter that runs the bound typing captures.

The notebook and Python typing profiles refuse any interpreter but the
verified build, so the tests that run their captures launch the one
``tools/install_quality_python.sh``
installs. ``DIRECTOR_QUALITY_PYTHON`` only chooses which interpreter a test
launches; the profile's engine check reads no environment variable.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

TYPING_CAPTURE = """
import json
import subprocess
import sys
from pathlib import Path

from tools.quality_ratchet_contracts import snapshot_payload
from tools.quality_ratchet_typing import capture_python_typing

try:
    snapshot = capture_python_typing(
        Path(sys.argv[1]), sys.argv[2] or sys.executable, timeout=float(sys.argv[3])
    )
except (ValueError, OSError, subprocess.SubprocessError) as error:
    print(json.dumps([type(error).__name__, str(error)]))
    raise SystemExit(3)
print(json.dumps(snapshot_payload(snapshot)))
"""
"""Run the Python typing capture and print its snapshot or its refusal.

A documented refusal prints ``[type, message]`` and exits 3; any other
exception ends the process with its traceback."""


def quality_python() -> str:
    """Return the pinned quality interpreter, or fail the test by name.

    Returns
    -------
    str
        The interpreter ``DIRECTOR_QUALITY_PYTHON`` names.
    """
    value = os.environ.get("DIRECTOR_QUALITY_PYTHON", "")
    if not value:
        pytest.fail(
            "DIRECTOR_QUALITY_PYTHON must name the pinned quality interpreter "
            "that tools/install_quality_python.sh installs"
        )
    return value


def run_typing_capture(
    root: Path, python: str = "", timeout: float = 120.0
) -> subprocess.CompletedProcess[str]:
    """Run the Python typing capture under the pinned quality interpreter.

    Parameters
    ----------
    root : Path
        The repository to capture.
    python : str
        The MyPy interpreter; empty makes it the pinned interpreter as well.
    timeout : float
        The capture's own deadline, in seconds.

    Returns
    -------
    subprocess.CompletedProcess[str]
        Exit 0 with the snapshot payload as JSON, or exit 3 with the refusal's
        ``[type, message]``.
    """
    return subprocess.run(
        [
            quality_python(),
            "-B",
            "-c",
            TYPING_CAPTURE,
            str(root),
            python,
            repr(timeout),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )

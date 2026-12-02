# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — preflight quality interpreter test

"""Verify preflight runs typing with the configured interpreter."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN_MYPY = """\
import sys
from tools.preflight import GATES, run_gate

gates = dict(GATES)
assert gates["quality-ratchet"][0] == gates["mypy"][0]
assert gates["pytest"][0] == sys.executable
raise SystemExit(0 if run_gate("mypy", gates["mypy"]) else 1)
"""


@pytest.mark.parametrize("configured", [False, True], ids=["default", "quality"])
def test_preflight_routes_mypy_through_quality_interpreter(
    tmp_path: Path, configured: bool
) -> None:
    """Execute the real MyPy gate and observe only the selected Python wrapper."""
    package = tmp_path / "src" / "director_ai"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('"""Preflight typing sample."""\n')
    witness = tmp_path / "quality-called"
    python = tmp_path / "quality-python"
    python.write_text(
        "#!/bin/sh\n"
        f"touch {shlex.quote(str(witness))}\n"
        f'exec {shlex.quote(sys.executable)} "$@"\n'
    )
    python.chmod(0o755)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    if configured:
        env["DIRECTOR_QUALITY_PYTHON"] = str(python)
    else:
        env.pop("DIRECTOR_QUALITY_PYTHON", None)
    result = subprocess.run(
        [sys.executable, "-c", RUN_MYPY],
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "Success: no issues found in 1 source file" in result.stdout
    assert witness.is_file() is configured

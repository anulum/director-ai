# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — dataset loads ask for no repository code
"""No benchmark, tool, script or training module asks a dataset to run its code.

``load_dataset(..., trust_remote_code=True)`` ran a dataset repository's loading
script in older ``datasets`` releases. The pinned release ignores the flag and
only logs an error, so eleven loads in ``tools/`` and two in ``benchmarks/``
carried a dead flag that would run remote code again under an older
``datasets``. They no longer pass it, and this scan keeps it out.
"""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _remote_code_dataset_loads(source: str) -> list[int]:
    """Return the lines of ``load_dataset`` calls that pass ``trust_remote_code=True``."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.attr if isinstance(node.func, ast.Attribute) else None
        if isinstance(node.func, ast.Name):
            name = node.func.id
        if name != "load_dataset":
            continue
        for keyword in node.keywords:
            if (
                keyword.arg == "trust_remote_code"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value is True
            ):
                lines.append(node.lineno)
    return lines


def test_the_scan_finds_a_remote_code_load() -> None:
    """The scan reports a direct and a qualified call that asks for remote code."""
    source = (
        "from datasets import load_dataset\n"
        "import datasets\n"
        'load_dataset("a", trust_remote_code=True)\n'
        'datasets.load_dataset("b", split="test", trust_remote_code=True)\n'
        'load_dataset("c", trust_remote_code=False)\n'
        'load_dataset("d")\n'
    )
    assert _remote_code_dataset_loads(source) == [3, 4]


def test_no_tracked_dataset_load_asks_for_remote_code() -> None:
    """No tracked Python file outside the tests passes the flag as true."""
    tracked = subprocess.run(
        [
            "git",
            "ls-files",
            "benchmarks/*.py",
            "tools/*.py",
            "scripts/*.py",
            "training/*.py",
            "src/*.py",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert len(tracked) > 100
    found = {
        path: lines
        for path in tracked
        if (
            lines := _remote_code_dataset_loads(
                (ROOT / path).read_text(encoding="utf-8")
            )
        )
    }
    assert found == {}

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — the judge benchmarks run as package modules
"""The AggreFact judge benchmarks run as ``python -m benchmarks.<module>``.

They imported their siblings by bare name (``from _judge_common import ...``),
which works only when ``benchmarks/`` itself is on ``sys.path``: as a script,
or in tests that inserted it. They now import ``benchmarks.<module>``. These
tests run every entry point's ``--help`` through ``python -m`` from the
repository root with no ``PYTHONPATH``, and scan the tracked documentation for
any remaining ``python benchmarks/<judge module>.py`` command.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / "benchmarks"

_FAMILY = re.compile(
    r"(_?gemma_aggrefact_\w+|competitor_aggrefact|paladin_mini_aggrefact|_judge_common)"
)
"""The judge family's module names."""

_SCANNED_SUFFIXES = (".md", ".rst", ".toml", ".txt", ".yml", ".yaml", ".py")
"""The tracked text files scanned for commands."""


def _family_modules() -> list[str]:
    """Return the judge family's module names, from the files on disk."""
    return sorted(
        path.stem for path in BENCHMARKS.glob("*.py") if _FAMILY.fullmatch(path.stem)
    )


def _entry_points() -> list[str]:
    """Return the family modules that run as a program (``__main__`` guard)."""
    names = []
    for name in _family_modules():
        tree = ast.parse((BENCHMARKS / f"{name}.py").read_text(encoding="utf-8"))
        for node in tree.body:
            if (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Compare)
                and isinstance(node.test.left, ast.Name)
                and node.test.left.id == "__name__"
            ):
                names.append(name)
                break
    return names


def _tracked_text_files() -> list[Path]:
    """Return the tracked files a command could be documented in."""
    listed = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout.split(b"\0")
    return [
        ROOT / name.decode()
        for name in listed
        if name and name.decode().endswith(_SCANNED_SUFFIXES)
    ]


def test_the_family_and_its_entry_points_are_found() -> None:
    """The scan covers the whole family, so a rename cannot empty it."""
    family = _family_modules()
    assert "_judge_common" in family
    assert len(family) >= 25
    assert {
        "competitor_aggrefact",
        "gemma_aggrefact_routed",
        "paladin_mini_aggrefact",
    } <= set(_entry_points())


def test_no_family_module_imports_a_sibling_by_bare_name() -> None:
    """Every sibling import names the ``benchmarks`` package."""
    family = set(_family_modules())
    bare = []
    for name in sorted(family):
        tree = ast.parse((BENCHMARKS / f"{name}.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and node.module
                and node.module.split(".")[0] in family
            ):
                bare.append(f"{name}.py:{node.lineno} from {node.module}")
            if isinstance(node, ast.Import):
                bare += [
                    f"{name}.py:{node.lineno} import {alias.name}"
                    for alias in node.names
                    if alias.name.split(".")[0] in family
                ]
    assert bare == []


def test_no_tracked_file_documents_the_script_form() -> None:
    """No tracked document, manifest or docstring runs a judge module by path."""
    script_form = re.compile(r"python3?\s+benchmarks/" + _FAMILY.pattern + r"\.py\b")
    offenders = []
    for path in _tracked_text_files():
        if not path.is_file():
            continue
        for number, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
        ):
            if script_form.search(line):
                offenders.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
    assert offenders == []


@pytest.mark.parametrize("module", _entry_points())
def test_help_runs_as_a_package_module(module: str) -> None:
    """``python -m benchmarks.<module> --help`` works from the root, without PYTHONPATH."""
    env = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
    done = subprocess.run(
        [sys.executable, "-m", f"benchmarks.{module}", "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.lower().startswith("usage:"), done.stdout[:500]

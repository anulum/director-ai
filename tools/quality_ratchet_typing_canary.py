# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — the python-types canary run
"""Run the python-types profile's own analysis over its seeded canary fixture.

The run goes through :func:`analyse_python_typing`, the function the
profile's capture uses: the same engine checks, configuration, environment,
MyPy run and revalidation. The analysis reads a Git repository's whole
Python inventory, so the fixture is copied to :data:`CANARY_TARGET` in a
temporary repository that holds the candidate's typing configuration files
byte for byte. A change to the engine, the configuration or the environment
that silences a rule therefore reaches the canary.

The enabled rules are derived mechanically from the trusted base commit's
committed python-types baseline, never from the candidate's: one rule per
MyPy error code recorded there. Other MyPy codes are not checked by this
canary. Each key names the fixture's own path, so a record does not depend
on the temporary repository.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
import tempfile
import time
from pathlib import Path

from tools.quality_ratchet_baseline import read_committed_baseline
from tools.quality_ratchet_inventory import source_path
from tools.quality_ratchet_succession import FindingKey
from tools.quality_ratchet_typing import (
    PYTHON_TYPING_CONFIGURATIONS,
    analyse_python_typing,
)

CANARY_SOURCE = "canary.py.txt"
"""The fixture file holding one seeded known positive per enabled rule."""

CANARY_TARGET = "tests/canary.py"
"""Where the fixture is analysed, inside the temporary repository."""


def enabled_rules(root: Path, base: str) -> tuple[str, ...]:
    """Derive the canary's rules from the trusted base's committed baseline.

    Parameters
    ----------
    root : Path
        Repository root.
    base : str
        The resolved trusted base commit.

    Returns
    -------
    tuple[str, ...]
        The sorted MyPy codes of the base's python-types findings.

    Raises
    ------
    ValueError, OSError, subprocess.SubprocessError
        If Git refuses, or the base has no python-types baseline or no
        python-types finding to derive a rule from.
    """
    baseline = read_committed_baseline(root, base)
    snapshot = None if baseline is None else baseline.profiles.get("python-types")
    if snapshot is None:
        raise ValueError("The trusted base has no python-types baseline")
    codes = {finding.rule for finding in snapshot.findings}
    if not codes:
        raise ValueError("The trusted base's python-types baseline has no rule")
    return tuple(sorted(codes))


def _remaining(deadline: float) -> float:
    """Return the positive time left before the whole canary deadline."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ValueError("Native python-types canary exhausted its whole deadline")
    return remaining


def _repository(root: Path, fixture: str, work: Path, deadline: float) -> bytes:
    """Fill a temporary Git repository with the configuration and the fixture.

    Returns the fixture's bytes, which the analysis must report as its only
    source.
    """
    subprocess.run(
        ["git", "init", "--quiet", "--initial-branch=main"],
        cwd=work,
        check=True,
        capture_output=True,
        timeout=_remaining(deadline),
    )
    for relative in PYTHON_TYPING_CONFIGURATIONS:
        target = work / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source_path(root, relative).read_bytes())
    content = source_path(root, fixture).read_bytes()
    target = work / CANARY_TARGET
    target.parent.mkdir(parents=True)
    target.write_bytes(content)
    return content


def typing_canary_findings(
    root: Path,
    python: str,
    base: str,
    paths: tuple[str, ...],
    *,
    timeout: float,
) -> tuple[tuple[str, ...], str, str, tuple[FindingKey, ...]]:
    """Return the canary's rules, the engine's platform and digest, and its keys.

    Parameters
    ----------
    root : Path
        Repository root holding the fixture and the typing configuration.
    python : str
        The interpreter with the pinned MyPy that the profile runs.
    base : str
        The resolved trusted base commit, the source of the enabled rules.
    paths : tuple[str, ...]
        Repository-relative fixture files: exactly one, named
        :data:`CANARY_SOURCE`.
    timeout : float
        Positive finite whole-run deadline in seconds.

    Returns
    -------
    tuple[tuple[str, ...], str, str, tuple[FindingKey, ...]]
        The enabled rules, the platform, the verified interpreter binary's
        digest and the sorted canary keys, each on the fixture's path.

    Raises
    ------
    ValueError, OSError, subprocess.SubprocessError
        If the fixture files are not as described, the profile's own
        analysis refuses, or it analysed another source than the fixture.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(
            "Native python-types canary deadline must be positive and finite"
        )
    deadline = time.monotonic() + timeout
    if len(paths) != 1 or Path(paths[0]).name != CANARY_SOURCE:
        raise ValueError("Invalid python-types canary fixture files")
    rules = enabled_rules(root, base)
    with tempfile.TemporaryDirectory(prefix="director-python-types-canary-") as name:
        work = Path(name)
        content = _repository(root, paths[0], work, deadline)
        snapshot, platform, engine = analyse_python_typing(
            work, python, timeout=_remaining(deadline)
        )
    if snapshot.sources != {CANARY_TARGET: hashlib.sha256(content).hexdigest()}:
        raise ValueError("The python-types canary analysed another source")
    keys = tuple(
        sorted(
            FindingKey(paths[0], finding.rule, finding.line, finding.column, None)
            for finding in snapshot.findings
        )
    )
    return rules, platform, engine, keys

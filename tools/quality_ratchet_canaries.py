# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — seeded known-positive canaries for native tool successions
"""Run a profile's seeded canaries so a tool change cannot silently stop checking.

Equal findings on unchanged sources prove nothing for a rule with no findings
there. Each profile that may change its tool identity therefore keeps a
canary fixture under :data:`CANARY_ROOT`, one seeded known positive per rule
it enforces, outside every profile's source roots. A transition is applied
only after the profile's runner reproduces the recorded canary findings with
the engine binary the new identity names.

A profile receives its runner and fixture at its first transition. Until
then, :func:`run_profile_canaries` refuses it by name, so no transition of
that profile can apply. ``notebook-types`` has both, from its first
succession, the projection fix for Python 3.12 and later,
``typescript-docs`` from its first, the Node 26.13.1 security release, and
``python-types`` from its first, the binding of its engine to the verified
interpreter build, and ``rust-docs`` from its first, the binding
of the toolchain to Cargo and compiler bytes. The Julia runner seeds authored
and generated declarations for the first bundled-library security transition.
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from tools.quality_ratchet_baseline import resolve_commit
from tools.quality_ratchet_julia_canary import julia_canary_findings
from tools.quality_ratchet_julia_report import JULIA_DECLARATIONS
from tools.quality_ratchet_notebook_canary import notebook_canary_findings
from tools.quality_ratchet_rust_canary import rust_canary_findings
from tools.quality_ratchet_rust_declarations import RUST_DOCUMENTATION_RULES
from tools.quality_ratchet_succession import FindingKey
from tools.quality_ratchet_typescript import TYPESCRIPT_RULES
from tools.quality_ratchet_typescript_canary import typescript_canary_findings
from tools.quality_ratchet_typing_canary import typing_canary_findings

CANARY_ROOT = "tests/fixtures/quality_ratchet_canaries"


@dataclass(frozen=True)
class CanaryRun:
    """The result of one canary run.

    Attributes
    ----------
    enabled_rules : tuple[str, ...]
        The rules the profile enforces, derived from its configuration.
    fixture_digest : str
        Digest of the fixture the run read.
    platform : str
        The running process's platform, for example ``linux-x64``.
    engine_digest : str
        Digest of the engine binary the run executed.
    findings : tuple[FindingKey, ...]
        The canary findings.
    """

    enabled_rules: tuple[str, ...]
    fixture_digest: str
    platform: str
    engine_digest: str
    findings: tuple[FindingKey, ...]


CanaryRunner = Callable[[Path, argparse.Namespace], CanaryRun]


def fixture_paths(root: Path, profile: str) -> tuple[str, ...]:
    """Return a profile's canary fixture files, repository-relative and sorted.

    Parameters
    ----------
    root : Path
        Repository root.
    profile : str
        The native profile.

    Returns
    -------
    tuple[str, ...]
        POSIX paths relative to ``root``.

    Raises
    ------
    ValueError
        If the fixture is missing, empty, or holds anything but regular files.
    """
    directory = root / CANARY_ROOT / profile
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"Profile {profile} has no canary fixture")
    entries = sorted(directory.rglob("*"))
    files = [entry for entry in entries if entry.is_file() and not entry.is_symlink()]
    if not files or len(files) != len([e for e in entries if not e.is_dir()]):
        raise ValueError(f"Profile {profile} canary fixture is not regular files")
    return tuple(path.relative_to(root).as_posix() for path in files)


def fixture_digest(root: Path, profile: str) -> str:
    """Digest a profile's canary fixture as a sorted set of named files.

    Parameters
    ----------
    root : Path
        Repository root.
    profile : str
        The native profile.

    Returns
    -------
    str
        SHA-256 over each file's relative name and byte digest, in name order.

    Raises
    ------
    ValueError
        If the fixture is missing, empty, or holds anything but regular files.
    """
    prefix = f"{CANARY_ROOT}/{profile}/"
    digest = hashlib.sha256()
    for relative in fixture_paths(root, profile):
        content = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        digest.update(f"{relative.removeprefix(prefix)}\0{content}\n".encode())
    return digest.hexdigest()


def _notebook_runner(root: Path, args: argparse.Namespace) -> CanaryRun:
    """Run the notebook-types canaries with the profile's interpreter."""
    rules, platform, engine, findings = notebook_canary_findings(
        root,
        args.python,
        resolve_commit(root, args.base_ref),
        fixture_paths(root, "notebook-types"),
        timeout=args.timeout,
    )
    return CanaryRun(
        rules, fixture_digest(root, "notebook-types"), platform, engine, findings
    )


def _typescript_runner(root: Path, args: argparse.Namespace) -> CanaryRun:
    """Run the typescript-docs canaries with the profile's Node and helper."""
    paths = fixture_paths(root, "typescript-docs")
    platform, engine, findings = typescript_canary_findings(
        root, args.node, paths, timeout=args.timeout
    )
    return CanaryRun(
        TYPESCRIPT_RULES,
        fixture_digest(root, "typescript-docs"),
        platform,
        engine,
        findings,
    )


def _typing_runner(root: Path, args: argparse.Namespace) -> CanaryRun:
    """Run the python-types canary with the profile's interpreter."""
    rules, platform, engine, findings = typing_canary_findings(
        root,
        args.python,
        resolve_commit(root, args.base_ref),
        fixture_paths(root, "python-types"),
        timeout=args.timeout,
    )
    return CanaryRun(
        rules, fixture_digest(root, "python-types"), platform, engine, findings
    )


def _rust_runner(root: Path, args: argparse.Namespace) -> CanaryRun:
    """Run the Rust documentation fixture through the qualified native reader."""
    digest = fixture_digest(root, "rust-docs")
    platform, engine, findings = rust_canary_findings(
        root,
        args.cargo,
        args.rustc,
        lambda source: fixture_paths(source, "rust-docs"),
        timeout=args.timeout,
    )
    if fixture_digest(root, "rust-docs") != digest:
        raise ValueError("Rust documentation canary fixture changed during analysis")
    return CanaryRun(RUST_DOCUMENTATION_RULES, digest, platform, engine, findings)


def _julia_runner(root: Path, args: argparse.Namespace) -> CanaryRun:
    """Run the Julia fixture through the same native parser and generators."""
    profile = "julia-docs"
    digest = fixture_digest(root, profile)
    (fixture,) = fixture_paths(root, profile)
    platform, engine, findings = julia_canary_findings(
        root, args.julia, fixture, timeout=args.timeout
    )
    if fixture_digest(root, profile) != digest:
        raise ValueError("Julia documentation canary fixture changed during analysis")
    rules = tuple(sorted(f"julia-doc-{kind}" for kind in JULIA_DECLARATIONS))
    return CanaryRun(rules, digest, platform, engine, findings)


CANARY_RUNNERS: dict[str, CanaryRunner] = {
    "julia-docs": _julia_runner,
    "notebook-types": _notebook_runner,
    "python-types": _typing_runner,
    "rust-docs": _rust_runner,
    "typescript-docs": _typescript_runner,
}
"""Canary runners by profile; a profile joins at its first transition."""


def run_profile_canaries(
    root: Path, args: argparse.Namespace, profile: str
) -> CanaryRun:
    """Run one profile's canaries through its registered runner.

    Parameters
    ----------
    root : Path
        Repository root.
    args : argparse.Namespace
        The ratchet's native tool arguments.
    profile : str
        The native profile.

    Returns
    -------
    CanaryRun
        The run's result.

    Raises
    ------
    ValueError
        If the profile has no canary runner.
    """
    runner = CANARY_RUNNERS.get(profile)
    if runner is None:
        raise ValueError(f"Profile {profile} has no canary runner")
    return runner(root, args)

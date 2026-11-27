# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — the closed rules of a typing-policy transition
"""Decide whether a ``typing_policy`` transition stays inside its closed scope.

A typing-policy transition changes what the type checker reads, so it moves
the identities of the profiles that bind ``/tool/mypy``. It admits exactly one
edit: adding module patterns to an existing, reviewed ``[[tool.mypy.overrides]]``
entry that sets ``ignore_missing_imports = true``. Each added pattern is an
exact top-level package name, or that name followed by ``.*``. Anything else
under ``/tool/mypy`` or elsewhere in ``pyproject.toml`` is refused.

The added packages must be optional: each is the top-level import name of a
distribution in ``[project.optional-dependencies]`` and of none in
``[project.dependencies]``. The record maps each package to its distribution;
the evidence packet binds that mapping to the pinned wheel's file list.

The findings rule rests on :func:`tools.quality_ratchet_succession_check.
compare_transition`: no unchanged source gains a finding, and only declared
drops may disappear. Here, every declared drop must carry ``import-untyped`` or
``import-not-found`` and name an import of an added package. Because the
override makes a package's names ``Any``, a finding of another code on its
objects (``attr-defined``, ``arg-type``, ...) may vanish with it; such a drop
cannot be declared, and an undeclared one is refused, so nothing rides in
silently. Finally, the inline suppression markers of the tracked Python
sources may not increase.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from tools.quality_ratchet_baseline import committed_files
from tools.quality_ratchet_configuration import (
    PYPROJECT,
    changed_pointers,
    parse_configuration,
)
from tools.quality_ratchet_contracts import Snapshot
from tools.quality_ratchet_inventory import source_candidate
from tools.quality_ratchet_succession import Transition
from tools.quality_ratchet_succession_check import finding_key

OVERRIDES_POINTER = "/tool/mypy/overrides"
"""The one configuration leaf a typing-policy transition may change."""
POLICY_KEY = "ignore_missing_imports"
"""The override setting every changed override must carry, before and after."""
PACKAGE_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.\*)?")
"""An added module pattern: one top-level package, optionally with ``.*``."""
IMPORT_CODES = frozenset({"import-untyped", "import-not-found"})
"""The only codes a typing-policy drop may carry."""
IMPORTED_MODULE = re.compile(
    r'(?:module named|stubs not installed for|Skipping analyzing) "([^"]+)"'
)
"""The imported module that a missing-stub finding's message names."""
MARKER_PATTERN = (
    r"#[[:space:]]*(type:[[:space:]]*ignore|noqa|nosec|pragma:[[:space:]]*no"
    r"[[:space:]]*cover|pyright:[[:space:]]*ignore|pylint:[[:space:]]*disable)"
    r"|^[[:space:]]*@(typing\.)?no_type_check\b"
)
"""Inline suppression markers and whole-function ``no_type_check`` decorators (ERE)."""
MARKED_SOURCES = ("*.py", "*.pyi")
"""The tracked files whose markers are counted."""
RENDERED_SETTINGS = {
    "python-types": "/configuration",
    "notebook-types": "/configuration",
}
"""The preimage leaf in which a typing profile holds its rendered MyPy settings."""
_SECTION_HEADER = re.compile(r"\[mypy-([^\]]+)\]")
_REQUIREMENT_NAME = re.compile(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def normalise_distribution(name: str) -> str:
    """Return a distribution name normalised as PEP 503 compares them."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _table(value: object, key: str) -> Mapping[str, object]:
    """Return ``value[key]`` when both are tables, else an empty table."""
    if not isinstance(value, Mapping):
        return {}
    item = value.get(key)
    return item if isinstance(item, Mapping) else {}


def _overrides(document: Mapping[str, object]) -> list[Mapping[str, object]] | None:
    """Return the ``[[tool.mypy.overrides]]`` entries, or None when malformed."""
    overrides = _table(_table(document, "tool"), "mypy").get("overrides", [])
    if not isinstance(overrides, list) or not all(
        isinstance(entry, Mapping) for entry in overrides
    ):
        return None
    return overrides


def _modules(entry: Mapping[str, object]) -> list[str] | None:
    """Return an override's module patterns, or None when they are not text."""
    module = entry.get("module")
    if isinstance(module, str):
        return [module]
    if isinstance(module, list) and all(isinstance(item, str) for item in module):
        return list(module)
    return None


def _is_subsequence(kept: Sequence[str], within: Sequence[str]) -> bool:
    """Return whether ``kept`` appears in ``within`` in the same order."""
    remaining = iter(within)
    return all(item in remaining for item in kept)


def added_packages(
    base: Mapping[str, object], candidate: Mapping[str, object]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Diff the override arrays and return the added packages and the refusals.

    Parameters
    ----------
    base, candidate : Mapping[str, object]
        ``pyproject.toml`` parsed before and after.

    Returns
    -------
    tuple[tuple[str, ...], tuple[str, ...]]
        The sorted top-level packages the edit adds, and the sorted refusals;
        the packages are meaningful only when there are no refusals.
    """
    refusals: set[str] = set()
    pointers = changed_pointers(dict(base), dict(candidate))
    refusals.update(
        f"Typing policy changed another configuration path: {PYPROJECT} {pointer}"
        for pointer in pointers
        if pointer != OVERRIDES_POINTER
    )
    if OVERRIDES_POINTER not in pointers:
        refusals.add("Typing policy changes no override list")
    old, new = _overrides(base), _overrides(candidate)
    if old is None or new is None:
        return (), tuple(sorted(refusals | {"Typing policy overrides are malformed"}))
    if len(old) != len(new):
        refusals.add("Typing policy added or removed an override list")
        return (), tuple(sorted(refusals))
    added: list[str] = []
    for index, (before, after) in enumerate(zip(old, new, strict=True)):
        if before == after:
            continue
        refusals.update(
            f"Typing policy changed another key of override {index}: {key}"
            for key in sorted(set(before) | set(after))
            if key != "module" and before.get(key) != after.get(key)
        )
        if before.get(POLICY_KEY) is not True or after.get(POLICY_KEY) is not True:
            refusals.add(
                f"Typing policy changed an override without {POLICY_KEY}: {index}"
            )
        old_modules, new_modules = _modules(before), _modules(after)
        if old_modules is None or new_modules is None:
            refusals.add(f"Typing policy module list is not text: override {index}")
            continue
        if not _is_subsequence(old_modules, new_modules):
            refusals.add(
                f"Typing policy removed or reordered a pattern: override {index}"
            )
            continue
        remaining = list(new_modules)
        for module in old_modules:
            remaining.remove(module)
        added.extend(remaining)
    refusals.update(
        f"Typing policy pattern is wider than one package: {pattern}"
        for pattern in added
        if not PACKAGE_PATTERN.fullmatch(pattern)
    )
    if not added and not refusals:
        refusals.add("Typing policy adds no package")
    packages = sorted({pattern.removesuffix(".*") for pattern in added})
    return tuple(packages), tuple(sorted(refusals))


def _requirement_names(requirements: object) -> frozenset[str]:
    """Return the normalised distribution names of a list of requirement strings."""
    if not isinstance(requirements, list):
        return frozenset()
    names = set()
    for requirement in requirements:
        if isinstance(requirement, str):
            match = _REQUIREMENT_NAME.match(requirement)
            if match:
                names.add(normalise_distribution(match.group(1)))
    return frozenset(names)


def optional_refusals(
    candidate: Mapping[str, object],
    packages: Sequence[str],
    distributions: Mapping[str, str],
) -> tuple[str, ...]:
    """Refuse an added package that is not the import name of an optional extra.

    Parameters
    ----------
    candidate : Mapping[str, object]
        ``pyproject.toml`` after the edit.
    packages : Sequence[str]
        The top-level packages the edit adds.
    distributions : Mapping[str, str]
        The record's map from each added package to its distribution.

    Returns
    -------
    tuple[str, ...]
        Sorted refusals; empty when every package maps to a distribution that
        an optional extra names and the core dependencies do not.
    """
    project = _table(candidate, "project")
    core = _requirement_names(project.get("dependencies"))
    extras = _table(project, "optional-dependencies")
    optional = frozenset().union(
        *(_requirement_names(group) for group in extras.values())
    )
    refusals: set[str] = set()
    if set(distributions) != set(packages):
        refusals.add("Typing policy packages differ from the recorded distributions")
    for package in packages:
        distribution = normalise_distribution(distributions.get(package, ""))
        if distribution in core:
            refusals.add(f"Typing policy package is a core dependency: {package}")
        elif distribution not in optional:
            refusals.add(f"Typing policy package is no optional extra: {package}")
    return tuple(sorted(refusals))


def _names_package(message: str, packages: Sequence[str]) -> bool:
    """Return whether a missing-stub message names an added package or a submodule."""
    match = IMPORTED_MODULE.search(message)
    if match is None:
        return False
    module = match.group(1)
    return any(
        module == package or module.startswith(f"{package}.") for package in packages
    )


def drop_refusals(
    transition: Transition, original: Snapshot, packages: Sequence[str]
) -> tuple[str, ...]:
    """Refuse a declared drop that is not a missing-stub import of an added package.

    Parameters
    ----------
    transition : Transition
        The typing-policy record.
    original : Snapshot
        The trusted snapshot under the old identity, with its messages.
    packages : Sequence[str]
        The top-level packages the edit adds.

    Returns
    -------
    tuple[str, ...]
        Sorted refusals; empty when every drop qualifies. The drops' codes are
        already limited to :data:`IMPORT_CODES` when the record is parsed.
    """
    refusals: set[str] = set()
    for drop in transition.drops:
        key = drop.key
        messages = [
            finding.message
            for finding in original.findings
            if finding_key(finding) == key
        ]
        if not any(_names_package(message, packages) for message in messages):
            refusals.add(
                f"Typing policy drop is not an import of an added package: "
                f"{key.path}:{key.line}"
            )
    return tuple(sorted(refusals))


def _section_modules(line: str) -> list[str] | None:
    """Return the module patterns of a rendered ``[mypy-...]`` header, or None."""
    match = _SECTION_HEADER.fullmatch(line)
    return match.group(1).split(",") if match else None


def _section_ignores_missing_imports(lines: Sequence[str], header: int) -> bool:
    """Return whether the section starting at ``header`` ignores missing imports."""
    for line in lines[header + 1 :]:
        if line.startswith("["):
            return False
        if line.replace(" ", "") == f"{POLICY_KEY}=true":
            return True
    return False


def rendered_refusals(
    before: object, after: object, packages: Sequence[str]
) -> tuple[str, ...]:
    """Refuse a change of the rendered MyPy settings beyond the added packages.

    The python-types and notebook-types identities hold the MyPy settings that
    their adapter renders from ``pyproject.toml``, so a typing-policy edit
    changes them too. It may change only the header of a section whose
    settings ignore missing imports, by adding module patterns of the declared
    packages (the package, or the package followed by ``.*``) while the other
    patterns keep their order; every other line must stay as it was.

    Parameters
    ----------
    before, after : object
        The rendered settings under the old and the new identity.
    packages : Sequence[str]
        The top-level packages the record declares.

    Returns
    -------
    tuple[str, ...]
        Sorted refusals; empty when the change stays inside that scope.
    """
    if not isinstance(before, str) or not isinstance(after, str):
        return ("Typing policy rendered settings are not text",)
    old_lines, new_lines = before.split("\n"), after.split("\n")
    if len(old_lines) != len(new_lines):
        return ("Typing policy changed the rendered settings' lines",)
    allowed = {pattern for name in packages for pattern in (name, f"{name}.*")}
    refusals: set[str] = set()
    changed = [
        index
        for index, (old, new) in enumerate(zip(old_lines, new_lines, strict=True))
        if old != new
    ]
    for index in changed:
        old_modules = _section_modules(old_lines[index])
        new_modules = _section_modules(new_lines[index])
        if old_modules is None or new_modules is None:
            refusals.add("Typing policy changed a rendered setting, not a header")
            continue
        added = [name for name in new_modules if name not in old_modules]
        if (
            not added
            or not set(added) <= allowed
            or len(new_modules) != len(old_modules) + len(added)
            or not _is_subsequence(old_modules, new_modules)
        ):
            refusals.add(
                "Typing policy rendered other module patterns: "
                + ",".join(sorted(set(new_modules) ^ set(old_modules)))
            )
        if not _section_ignores_missing_imports(new_lines, index):
            refusals.add(
                "Typing policy changed a section that does not ignore missing imports"
            )
    return tuple(sorted(refusals))


def marker_count(root: Path, commit: str | None) -> int:
    """Count the suppression-marker lines of the tracked Python sources.

    Parameters
    ----------
    root : Path
        Repository root.
    commit : str or None
        The commit to count in; None counts the working tree's tracked files.

    Returns
    -------
    int
        The number of matching lines.

    Raises
    ------
    subprocess.SubprocessError
        If Git fails for any reason other than finding no match.
    """
    command = ["git", "--no-replace-objects", "grep", "-c", "-i", "-E", MARKER_PATTERN]
    command += ([commit] if commit is not None else []) + ["--", *MARKED_SOURCES]
    done = subprocess.run(
        command, cwd=root, capture_output=True, text=True, check=False
    )
    if done.returncode == 1 and not done.stdout:
        return 0
    if done.returncode != 0:
        raise subprocess.SubprocessError(done.stderr.strip() or "git grep failed")
    return sum(int(line.rsplit(":", 1)[1]) for line in done.stdout.splitlines() if line)


def typing_refusals(
    entries: Sequence[Transition],
    pyproject: tuple[bytes | None, bytes | None],
    markers: tuple[int, int],
    previous: Mapping[str, Snapshot],
) -> tuple[str, ...]:
    """Check typing-policy entries against one configuration diff and marker count.

    Parameters
    ----------
    entries : Sequence[Transition]
        The ``typing_policy`` entries that apply.
    pyproject : tuple[bytes | None, bytes | None]
        ``pyproject.toml`` before and after.
    markers : tuple[int, int]
        The suppression-marker counts before and after.
    previous : Mapping[str, Snapshot]
        The trusted snapshots by profile, with their messages.

    Returns
    -------
    tuple[str, ...]
        Profile-qualified, sorted refusals; empty when every entry qualifies.
    """
    base = parse_configuration(pyproject[0], PYPROJECT)
    candidate = parse_configuration(pyproject[1], PYPROJECT)
    packages, diff = added_packages(base, candidate)
    shared = set(diff)
    shared.update(
        optional_refusals(candidate, packages, entries[0].typing_packages)
        if entries
        else ()
    )
    if markers[1] > markers[0]:
        shared.add(
            f"Typing policy raised the suppression markers: {markers[0]} -> {markers[1]}"
        )
    refusals: set[str] = set()
    for entry in entries:
        if dict(entry.typing_packages) != dict(entries[0].typing_packages):
            refusals.add(
                f"{entry.profile}: Typing policy entries record different packages"
            )
        refusals.update(f"{entry.profile}: {refusal}" for refusal in shared)
        original = previous.get(entry.profile)
        if original is None:
            refusals.add(f"{entry.profile}: Typing policy has no trusted snapshot")
            continue
        refusals.update(
            f"{entry.profile}: {refusal}"
            for refusal in drop_refusals(entry, original, packages)
        )
    return tuple(sorted(refusals))


def commit_typing_refusals(
    root: Path,
    parent: str,
    commit: str,
    entries: Sequence[Transition],
    previous: Mapping[str, Snapshot],
) -> tuple[str, ...]:
    """Check the typing-policy entries one commit adds, on its Git objects.

    Parameters
    ----------
    root : Path
        Repository root.
    parent, commit : str
        The resolved first parent and commit.
    entries : Sequence[Transition]
        The ``typing_policy`` entries the commit adds.
    previous : Mapping[str, Snapshot]
        The parent baseline's snapshots by profile.

    Returns
    -------
    tuple[str, ...]
        Sorted refusals.

    Raises
    ------
    ValueError, subprocess.SubprocessError
        If Git refuses or ``pyproject.toml`` is not valid TOML.
    """
    before = committed_files(root, parent, (PYPROJECT,)).get(PYPROJECT)
    after = committed_files(root, commit, (PYPROJECT,)).get(PYPROJECT)
    markers = (marker_count(root, parent), marker_count(root, commit))
    return typing_refusals(entries, (before, after), markers, previous)


def tip_typing_refusals(
    root: Path,
    base: str,
    entries: Sequence[Transition],
    trusted: Mapping[str, Snapshot],
) -> tuple[str, ...]:
    """Check the typing-policy entries the working tree applies, from the trusted base.

    Parameters
    ----------
    root : Path
        Repository root of the checked working tree.
    base : str
        The resolved trusted base commit.
    entries : Sequence[Transition]
        The applying ``typing_policy`` entries.
    trusted : Mapping[str, Snapshot]
        The trusted base snapshots by profile.

    Returns
    -------
    tuple[str, ...]
        Sorted refusals.

    Raises
    ------
    ValueError, OSError, subprocess.SubprocessError
        If Git refuses, the file is unreadable or it is not valid TOML.
    """
    before = committed_files(root, base, (PYPROJECT,)).get(PYPROJECT)
    path = source_candidate(root, PYPROJECT)
    after = path.read_bytes() if path.is_file() else None
    markers = (marker_count(root, base), marker_count(root, None))
    return typing_refusals(entries, (before, after), markers, trusted)

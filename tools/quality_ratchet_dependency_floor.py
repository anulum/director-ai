# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — validation of a closed dependency floor transition
"""Verify the reviewed stable Transformers floor against original Git inputs."""

from __future__ import annotations

import hashlib
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from tools.ci_workflow_inventory import object_mapping
from tools.quality_ratchet_baseline import BASELINE_PATH, committed_files
from tools.quality_ratchet_configuration import (
    CONFIGURATION_FIELDS,
    PYPROJECT,
    canonical_value,
    changed_pointers,
    parse_configuration,
)
from tools.quality_ratchet_configuration_check import changed_paths
from tools.quality_ratchet_contracts import Snapshot
from tools.quality_ratchet_inventory import source_path
from tools.quality_ratchet_succession import TRANSITIONS_PATH, Transition
from tools.quality_ratchet_typing_policy import MARKED_SOURCES, MARKER_PATTERN

FLOOR_PROFILES = frozenset({"python-docs", "python-types", "notebook-types"})
EXTRAS = ("finetune", "nli", "nli-lite", "train")
FLOOR_POINTERS = tuple(f"/project/optional-dependencies/{extra}" for extra in EXTRAS)
LOCK = "uv.lock"
_FILES = (PYPROJECT, LOCK)
_PACKAGE = "transformers"
_OLD = ">=5.0.0rc3,<6"
_NEW = ">=5.0.0,<6"
_SDK_ADAPTER = "tools/_legacy_jarvislabs.py"
_PRODUCT_PATHS = frozenset(
    {
        PYPROJECT,
        LOCK,
        BASELINE_PATH,
        TRANSITIONS_PATH,
        "CHANGELOG.md",
        "docs-site/deployment/airgap.md",
        "docs-site/deployment/onnx-artefacts.md",
        "docs-site/deployment/supply-chain.md",
        "docs-site/guide/onnx-export.md",
        "gpu_deploy/requirements_gpu.txt",
        "gpu_deploy/requirements_modernbert.txt",
        "sbom/director-ai-all-extras.cdx.json",
        "sbom/director-ai-nli.cdx.json",
        "sbom/director-ai-training.cdx.json",
        "tests/test_run_remote_benchmark_gpu.py",
        _SDK_ADAPTER,
        "tools/run_remote_benchmark_gpu.py",
    }
)
_SUPPRESSION = re.compile(MARKER_PATTERN.replace("[[:space:]]", r"\s"), re.IGNORECASE)


def _verify_requirements(before: bytes, after: bytes) -> None:
    """Require only the reviewed narrowing in the four named optional extras."""
    original = parse_configuration(before, PYPROJECT)
    candidate = parse_configuration(after, PYPROJECT)
    if changed_pointers(original, candidate) != FLOOR_POINTERS:
        raise ValueError("Dependency floor changes other or missing TOML pointers")
    project = object_mapping(original.get("project"))
    extras = object_mapping(project.get("optional-dependencies"))
    required, raised = _PACKAGE + _OLD, _PACKAGE + _NEW
    for extra in EXTRAS:
        values = extras.get(extra)
        if not isinstance(values, list) or values.count(required) != 1:
            raise ValueError(
                f"Dependency floor has no unique reviewed requirement in {extra}"
            )
        extra_values: list[object] = list(values)
        extras[extra] = [
            raised if value == required else value for value in extra_values
        ]
    project["optional-dependencies"] = extras
    original["project"] = project
    if canonical_value(original) != canonical_value(candidate):
        raise ValueError(
            "Dependency floor changed a requirement outside the reviewed bounds"
        )


def _tables(value: object) -> list[dict[str, object]]:
    """Read a TOML array of tables without accepting another value shape."""
    if not isinstance(value, list):
        raise ValueError("Dependency floor lock has no array of tables")
    return [object_mapping(item) for item in value]


def _verify_lock(before: bytes, after: bytes) -> None:
    """Permit only four specifier updates in the local package lock metadata."""
    original = parse_configuration(before, LOCK)
    candidate = parse_configuration(after, LOCK)
    packages = _tables(original.get("package"))
    roots = [row for row in packages if row.get("source") == {"editable": "."}]
    versions = [row.get("version") for row in packages if row.get("name") == _PACKAGE]
    if (
        len(roots) != 1
        or roots[0].get("name") != "director-ai"
        or versions != ["5.18.0"]
    ):
        raise ValueError(
            "Dependency floor lock has an unexpected local root or pinned version"
        )
    root = roots[0]
    metadata = object_mapping(root.get("metadata"))
    requirements = _tables(metadata.get("requires-dist"))
    for extra in EXTRAS:
        row: dict[str, object] = {
            "name": _PACKAGE,
            "marker": f"extra == '{extra}'",
            "specifier": _OLD,
        }
        if requirements.count(row) != 1:
            raise ValueError(
                f"Dependency floor lock has no unique metadata entry for {extra}"
            )
        requirements[requirements.index(row)] = {**row, "specifier": _NEW}
    metadata["requires-dist"] = requirements
    root["metadata"] = metadata
    original["package"] = packages
    if canonical_value(original) != canonical_value(candidate):
        raise ValueError(
            "Dependency floor lock changed the resolved graph or other metadata"
        )


def _entry_refusals(
    entries: Sequence[Transition], before: bytes, after: bytes
) -> set[str]:
    """Require all profiles to bind the exact bytes and the same approval packet."""
    refusals: set[str] = set()
    if (
        len(entries) != len(FLOOR_PROFILES)
        or {e.profile for e in entries} != FLOOR_PROFILES
    ):
        refusals.add("Dependency floor requires one transition for each Python profile")
    approvals = {
        (
            e.packet_digest,
            e.evidence_digest,
            e.authority_approval_digest,
            e.rigor_approval_digest,
        )
        for e in entries
    }
    if len(approvals) != 1:
        refusals.add(
            "Dependency floor profiles must reference the same evidence and approvals"
        )
    digests = hashlib.sha256(before).hexdigest(), hashlib.sha256(after).hexdigest()
    for entry in entries:
        fields = CONFIGURATION_FIELDS.get(entry.profile, {})
        if (
            len(entry.changed_fields) != 1
            or fields.get(entry.changed_fields[0].path) != PYPROJECT
            or (entry.changed_fields[0].old, entry.changed_fields[0].new) != digests
            or entry.configuration_paths != {PYPROJECT: FLOOR_POINTERS}
        ):
            refusals.add(
                f"{entry.profile}: Dependency floor record differs from the TOML diff"
            )
    return refusals


def _file_refusals(
    entries: Sequence[Transition],
    before: Mapping[str, bytes],
    after: Mapping[str, bytes],
) -> set[str]:
    """Verify the exact configuration and lock, returning named refusal messages."""
    if any(path not in view for path in _FILES for view in (before, after)):
        return {"Dependency floor requires both pyproject.toml and uv.lock"}
    refusals = _entry_refusals(entries, before[PYPROJECT], after[PYPROJECT])
    for path, verify in ((PYPROJECT, _verify_requirements), (LOCK, _verify_lock)):
        try:
            verify(before[path], after[path])
        except ValueError as error:
            refusals.add(str(error))
    return refusals


def _suppression_refusals(root: Path, base: str, commit: str | None) -> set[str]:
    """Detect newly added suppression lines, even when an old marker disappears."""
    diff = subprocess.run(
        [
            "git",
            "--no-replace-objects",
            "diff",
            "--no-textconv",
            "--no-ext-diff",
            "--no-renames",
            "--no-color",
            "--text",
            "--unified=0",
            base,
            *([commit] if commit is not None else []),
            "--",
            *MARKED_SOURCES,
        ],
        cwd=root,
        capture_output=True,
        check=True,
        timeout=60,
    ).stdout.decode("utf-8", errors="replace")
    inside_hunk = False
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            inside_hunk = False
        if line.startswith("@@ "):
            inside_hunk = True
        if inside_hunk and line.startswith("+") and _SUPPRESSION.search(line[1:]):
            return {"Dependency floor adds a Python suppression marker"}
    return set()


def _baseline_refusals(
    before: Mapping[str, Snapshot],
    after: Mapping[str, Snapshot],
    entries: Sequence[Transition],
    changed: Mapping[str, str],
) -> set[str]:
    """Preserve unchanged source findings and allow only clean changed sources."""
    if set(before) != set(after):
        return {"Dependency floor changes the baseline profile set"}
    identities = {e.profile: (e.old_identity, e.new_identity) for e in entries}
    refusals: set[str] = set()
    for name, old in before.items():
        new = after[name]
        pair = (old.identity, new.identity)
        if identities.get(name, (old.identity, old.identity)) != pair:
            refusals.add(f"{name}: Dependency floor changes an undeclared identity")
        if any(finding.path in changed for finding in new.findings):
            refusals.add(
                f"{name}: Dependency floor changed a source with native findings"
            )
        unchanged_findings = tuple(f for f in old.findings if f.path not in changed)
        old_sources = {
            path: digest for path, digest in old.sources.items() if path not in changed
        }
        new_sources = {
            path: digest for path, digest in new.sources.items() if path not in changed
        }
        if (
            unchanged_findings
            != tuple(f for f in new.findings if f.path not in changed)
            or old_sources != new_sources
            or old.advisories != new.advisories
            or old.complete != new.complete
        ):
            refusals.add(
                f"{name}: Dependency floor changes the unchanged baseline sources"
            )
    return refusals


def commit_dependency_floor_refusals(
    root: Path,
    parent: str,
    commit: str,
    entries: Sequence[Transition],
    previous: Mapping[str, Snapshot],
    candidate: Mapping[str, Snapshot],
) -> tuple[str, ...]:
    """Evaluate one transition step using original Git objects.

    Parameters
    ----------
    root : Path
        Repository root.
    parent, commit : str
        The first parent and the commit being checked.
    entries : Sequence[Transition]
        The dependency floor records the commit adds.
    previous, candidate : Mapping[str, Snapshot]
        The parent and candidate baseline snapshots by profile.

    Returns
    -------
    tuple[str, ...]
        Sorted refusals, empty when the step satisfies the closed transition.
    """
    before = committed_files(root, parent, _FILES)
    after = committed_files(root, commit, _FILES)
    changed = changed_paths(root, parent, commit)
    refusals = _file_refusals(entries, before, after)
    for path, status in sorted(changed.items()):
        if path not in _PRODUCT_PATHS:
            refusals.add(f"Dependency floor carries an unrelated change: {path}")
        elif status != ("A" if path == _SDK_ADAPTER else "M"):
            refusals.add(
                f"Dependency floor carries an unreviewed path operation: {path}"
            )
    refusals.update(_baseline_refusals(previous, candidate, entries, changed))
    refusals.update(_suppression_refusals(root, parent, commit))
    return tuple(sorted(refusals))


def tip_dependency_floor_refusals(
    root: Path, base: str, entries: Sequence[Transition]
) -> tuple[str, ...]:
    """Recheck the tip transition against the trusted Git and working bytes.

    Parameters
    ----------
    root : Path
        Checked repository root.
    base : str
        Resolved commit holding the trusted files.
    entries : Sequence[Transition]
        The dependency floor records that apply to the working tip.

    Returns
    -------
    tuple[str, ...]
        Sorted refusals, empty when the applied transition qualifies.
    """
    before = committed_files(root, base, _FILES)
    after = {path: source_path(root, path).read_bytes() for path in _FILES}
    refusals = _file_refusals(entries, before, after)
    refusals.update(_suppression_refusals(root, base, None))
    return tuple(sorted(refusals))

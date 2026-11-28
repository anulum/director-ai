# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — closed dependency floor transition cases
"""Exercise the exact metadata, artifact and approval boundaries of the floor."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.quality_ratchet_configuration_support import PROFILES, configuration_entry
from tests.test_quality_ratchet_configuration_check import commit, git, write
from tools.quality_ratchet_configuration import PYPROJECT
from tools.quality_ratchet_dependency_floor import (
    FLOOR_POINTERS,
    LOCK,
    tip_dependency_floor_refusals,
)
from tools.quality_ratchet_succession import DEPENDENCY_FLOOR_REASON
from tools.quality_ratchet_succession_parse import parse_transition

BASE_TOML = b"""[project]
name = "director-ai"
requires-python = ">=3.11"
[project.optional-dependencies]
finetune = ["torch>=2.8,<3", "transformers>=5.0.0rc3,<6"]
nli = ["transformers>=5.0.0rc3,<6"]
nli-lite = ["transformers>=5.0.0rc3,<6", "onnx>=1.21,<2"]
train = ["transformers>=5.0.0rc3,<6"]
[tool.mypy]
strict = true
[tool.ruff]
line-length = 88
"""
FLOOR_TOML = BASE_TOML.replace(b"5.0.0rc3", b"5.0.0")
BASE_LOCK = b"""version = 1
[[package]]
name = "director-ai"
version = "3.21.0"
source = { editable = "." }
[package.metadata]
requires-dist = [
    { name = "transformers", marker = "extra == 'finetune'", specifier = ">=5.0.0rc3,<6" },
    { name = "transformers", marker = "extra == 'nli'", specifier = ">=5.0.0rc3,<6" },
    { name = "transformers", marker = "extra == 'nli-lite'", specifier = ">=5.0.0rc3,<6" },
    { name = "transformers", marker = "extra == 'train'", specifier = ">=5.0.0rc3,<6" },
]
[[package]]
name = "transformers"
version = "5.18.0"
source = { registry = "https://example.test/simple" }
dependencies = [{ name = "tokenizers" }]
wheels = [{ url = "https://example.test/transformers.whl", hash = "sha256:ffff" }]
[[package]]
name = "tokenizers"
version = "0.22.0"
source = { registry = "https://example.test/simple" }
"""
FLOOR_LOCK = BASE_LOCK.replace(b"5.0.0rc3", b"5.0.0")


def floor_entry(profile: str, after: bytes = FLOOR_TOML) -> dict[str, object]:
    """Return a complete floor record binding the chosen project bytes."""
    entry = configuration_entry(
        profile, before=BASE_TOML, after=after, pointers=FLOOR_POINTERS
    )
    entry["reason"] = DEPENDENCY_FLOOR_REASON
    return entry


@pytest.mark.parametrize("profile", ["python-docs", "python-types", "notebook-types"])
def test_floor_records_bind_all_four_extras(profile: str) -> None:
    """Every covered profile parses a record with both approvals."""
    entry = parse_transition(floor_entry(profile))
    assert entry.configuration_paths == {PYPROJECT: FLOOR_POINTERS}
    assert entry.authority_approval_digest == "7" * 64
    assert entry.rigor_approval_digest == "8" * 64


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("authority_approval_digest", None, "SHA-256 identity"),
        ("rigor_approval_digest", None, "SHA-256 identity"),
        ("rigor_approval_digest", "7" * 64, "distinct"),
        ("packet_digest", "", "SHA-256 identity"),
        ("evidence_digest", "", "SHA-256 identity"),
        ("drops", [{}], "findings or canaries"),
        ("message_only", [{}], "findings or canaries"),
        ("canary", {}, "findings or canaries"),
        ("verification_records", {"a": "1" * 64}, "findings or canaries"),
        (
            "configuration_paths",
            {PYPROJECT: list(FLOOR_POINTERS[:-1])},
            "optional extras",
        ),
        ("configuration_paths", {PYPROJECT: ["/tool/mypy"]}, "optional extras"),
        ("profile", "rust-docs", "PyProject digest"),
    ],
)
def test_floor_records_refuse_unreviewed_members(
    field: str, value: object, match: str
) -> None:
    """Neither a shared approval nor a forged field grants metadata authority."""
    entry = floor_entry("python-docs")
    entry[field] = value
    with pytest.raises(ValueError, match=match):
        parse_transition(entry)


@pytest.fixture
def project(tmp_path: Path) -> tuple[Path, str]:
    """Store the parent project and lock in original Git objects."""
    git(tmp_path, "init", "-q", "-b", "main")
    base = commit(tmp_path, {PYPROJECT: BASE_TOML, LOCK: BASE_LOCK}, "parent")
    return tmp_path, base


def _check_tip(
    project: tuple[Path, str], metadata: bytes = FLOOR_TOML, lock: bytes = FLOOR_LOCK
) -> tuple[str, ...]:
    """Read the working files through the production tip validator."""
    root, base = project
    write(root, {PYPROJECT: metadata, LOCK: lock})
    entries = tuple(
        parse_transition(floor_entry(profile, metadata)) for profile in PROFILES
    )
    return tip_dependency_floor_refusals(root, base, entries)


def test_exact_floor_preserves_all_other_requirements_and_resolutions(
    project: tuple[Path, str],
) -> None:
    """The approved minimum and matching lock rows are accepted."""
    assert _check_tip(project) == ()


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        (b'">=3.11"', b'">=3.10"', "TOML pointers"),
        (b"strict = true", b"strict = false", "TOML pointers"),
        (b"line-length = 88", b"line-length = 99", "TOML pointers"),
        (b'train = ["transformers>=5.0.0,<6"]', b"train = []", "reviewed bounds"),
        (b'"torch>=2.8,<3", ', b"", "reviewed bounds"),
        (b'"onnx>=1.21,<2"', b'"onnx>=1.21,<2", "unreviewed>=1"', "reviewed bounds"),
        (b">=5.0.0,<6", b">=5.0.0,<7", "reviewed bounds"),
        (b">=5.0.0,<6", b">=4,<6", "reviewed bounds"),
    ],
)
def test_project_refuses_widening_and_unrelated_edits(
    project: tuple[Path, str], old: bytes, new: bytes, match: str
) -> None:
    """Changing another key or requirement cannot accompany the floor."""
    assert any(
        match in item for item in _check_tip(project, FLOOR_TOML.replace(old, new))
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (b'"5.18.0"', b'"5.19.0"'),
        (b"sha256:ffff", b"sha256:eeee"),
        (b'name = "tokenizers"', b'name = "other-package"'),
        (b'dependencies = [{ name = "tokenizers" }]', b"dependencies = []"),
        (
            b'url = "https://example.test/transformers.whl"',
            b'url = "https://example.test/other.whl"',
        ),
        (b"version = 1", b"version = 2"),
        (b"extra == 'nli'", b"extra == 'other'"),
        (b"<6", b"<7"),
    ],
)
def test_lock_refuses_drift_beyond_the_four_metadata_rows(
    project: tuple[Path, str], old: bytes, new: bytes
) -> None:
    """An artifact, package, metadata or edge mutation is visible after parsing."""
    assert (
        "Dependency floor lock changed the resolved graph or other metadata"
        in _check_tip(project, lock=FLOOR_LOCK.replace(old, new))
    )


def test_lock_refuses_additions_and_removals(project: tuple[Path, str]) -> None:
    """The resolved universe cannot grow or lose packages."""
    last = FLOOR_LOCK.rindex(b"[[package]]")
    refusal = "Dependency floor lock changed the resolved graph or other metadata"
    assert refusal in _check_tip(project, lock=FLOOR_LOCK[:last])
    assert refusal in _check_tip(project, lock=FLOOR_LOCK + FLOOR_LOCK[last:])


@pytest.mark.parametrize(
    ("bad_lock", "diagnosis"),
    [
        (b"version = 1\n", "no array of tables"),
        (
            BASE_LOCK.replace(b'editable = "."', b'editable = "other"'),
            "unexpected local root",
        ),
        (
            BASE_LOCK.replace(b"5.18.0", b"5.19.0"),
            "unexpected local root or pinned version",
        ),
        (
            BASE_LOCK.replace(b"extra == 'nli'", b"extra == 'other'"),
            "no unique metadata entry for nli",
        ),
    ],
)
def test_lock_refuses_unqualified_parent_objects(
    project: tuple[Path, str], bad_lock: bytes, diagnosis: str
) -> None:
    """The migration requires one original matching entry for each extra."""
    root, _ = project
    base = commit(root, {LOCK: bad_lock}, "malformed parent lock")
    assert any(diagnosis in item for item in _check_tip((root, base)))


def test_project_requires_one_original_requirement_per_extra(
    project: tuple[Path, str],
) -> None:
    """A newly added dependency cannot be dressed as a dependency floor increase."""
    root, _ = project
    original = BASE_TOML.replace(
        b'train = ["transformers>=5.0.0rc3,<6"]', b"train = []"
    )
    base = commit(root, {PYPROJECT: original}, "missing original training dependency")
    write(root, {PYPROJECT: FLOOR_TOML, LOCK: FLOOR_LOCK})
    entries = []
    for profile in PROFILES:
        entry = configuration_entry(
            profile, before=original, after=FLOOR_TOML, pointers=FLOOR_POINTERS
        )
        entry["reason"] = DEPENDENCY_FLOOR_REASON
        entries.append(parse_transition(entry))
    assert "Dependency floor has no unique reviewed requirement in train" in (
        tip_dependency_floor_refusals(root, base, tuple(entries))
    )

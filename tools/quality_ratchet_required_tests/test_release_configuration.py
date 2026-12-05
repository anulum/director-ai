# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — release configuration regression tests
"""Check release transitions against committed Git and working-tree inputs."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pytest

from tests.test_quality_ratchet_cli import commit_repository
from tools.quality_ratchet_baseline import resolve_commit
from tools.quality_ratchet_release_configuration import (
    RUST_LOCK,
    RUST_MANIFEST,
    _check_rust,
    release_configuration_refusals,
)
from tools.quality_ratchet_succession import (
    RELEASE_CONFIGURATION_REASON,
    Transition,
    preimage_identity,
)
from tools.quality_ratchet_succession_parse import parse_transition


def _write_release(root: Path, version: str) -> str:
    data = f'[project]\nname = "director-ai"\nversion = "{version}"\n'
    (root / "pyproject.toml").write_text(data, encoding="utf-8")
    (root / "uv.lock").write_text(
        f'version = 1\n[[package]]\nname = "director-ai"\nversion = "{version}"\n'
        'source = {editable = "."}\n'
        '[[package]]\nname = "example"\nversion = "1.0.0"\n',
        encoding="utf-8",
    )
    return hashlib.sha256(data.encode()).hexdigest()


def _entry(base: str, before: str, after: str) -> dict[str, object]:
    original: dict[str, object] = {"configurations": {"pyproject.toml": before}}
    successor: dict[str, object] = {"configurations": {"pyproject.toml": after}}
    return {
        "profile": "python-docs",
        "reason": RELEASE_CONFIGURATION_REASON,
        "old_identity": preimage_identity(original),
        "new_identity": preimage_identity(successor),
        "old_preimage": original,
        "new_preimage": successor,
        "changed_fields": [
            {"path": "/configurations/pyproject.toml", "old": before, "new": after}
        ],
        "configuration_paths": {
            "pyproject.toml": ["/project/version"],
            "uv.lock": ["/package"],
        },
        "configuration_base": base,
        "verification_records": {},
        "evidence_digest": "a" * 64,
        "packet_digest": "b" * 64,
        "authority_approval_digest": "c" * 64,
        "rigor_approval_digest": "d" * 64,
        "message_only": [],
        "drops": [],
        "canary": None,
    }


@pytest.fixture
def release_repository(tmp_path: Path) -> tuple[Path, str, dict[str, object]]:
    """Commit the original and release inputs as separate history steps."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    old_hash = _write_release(tmp_path, "3.21.0")
    commit_repository(tmp_path)
    original = resolve_commit(tmp_path, "HEAD")
    new_hash = _write_release(tmp_path, "4.0.0")
    commit_repository(tmp_path)
    return (
        tmp_path,
        resolve_commit(tmp_path, "HEAD"),
        _entry(original, old_hash, new_hash),
    )


def test_release_transition_qualifies_earlier_committed_version_change(
    release_repository: tuple[Path, str, dict[str, object]],
) -> None:
    """Qualify an immutable prior version in both verification paths."""
    root, tip, raw = release_repository
    entry: Transition = parse_transition(raw)
    assert release_configuration_refusals(root, tip, [entry], tip) == ()
    assert release_configuration_refusals(root, tip, [entry], None) == ()


def test_release_transition_refuses_changed_resolution(
    release_repository: tuple[Path, str, dict[str, object]],
) -> None:
    """Keep other dependencies fixed even if the package version matches."""
    root, tip, raw = release_repository
    lock = root / "uv.lock"
    lock.write_text(
        lock.read_text(encoding="utf-8").replace("1.0.0", "2.0.0"), encoding="utf-8"
    )
    assert any(
        "Python dependency resolution" in error
        for error in release_configuration_refusals(
            root, tip, [parse_transition(raw)], None
        )
    )


def test_release_transition_refuses_untrusted_origin(
    release_repository: tuple[Path, str, dict[str, object]],
) -> None:
    """Refuse an origin outside the trusted Git history."""
    root, tip, raw = release_repository
    raw["configuration_base"] = "0" * 40
    assert release_configuration_refusals(root, tip, [parse_transition(raw)], None) == (
        "python-docs: release configuration base is not trusted",
    )


def test_release_transition_requires_second_approval(
    release_repository: tuple[Path, str, dict[str, object]],
) -> None:
    """Require an independent statistics approval for release transitions."""
    _, _, raw = release_repository
    raw["rigor_approval_digest"] = None
    with pytest.raises(ValueError, match="Invalid SHA-256 identity"):
        parse_transition(raw)


def test_rust_release_requires_exact_patched_tokio() -> None:
    """Qualify the expected lock-only Tokio update and refuse the unsafe old version."""
    registry = "registry+https://github.com/rust-lang/crates.io-index"
    original: dict[str, dict[str, object]] = {
        RUST_MANIFEST: {"dependencies": {"curve25519-dalek": "4.1"}},
        RUST_LOCK: {
            "package": [
                {
                    "name": "curve25519-dalek",
                    "version": "4.1.3",
                    "source": registry,
                    "checksum": "a" * 64,
                },
                {
                    "name": "tokio",
                    "version": "1.53.1",
                    "source": registry,
                    "checksum": "b" * 64,
                    "dependencies": ["pin-project-lite"],
                },
            ]
        },
    }
    dalek = {
        "name": "curve25519-dalek",
        "version": "5.1.0",
        "source": registry,
        "checksum": "c" * 64,
    }
    tokio = {
        "name": "tokio",
        "version": "1.53.3",
        "source": registry,
        "checksum": "d" * 64,
        "dependencies": ["pin-project-lite"],
    }
    candidate: dict[str, dict[str, object]] = {
        RUST_MANIFEST: {"dependencies": {"curve25519-dalek": "5.1"}},
        RUST_LOCK: {"package": [dalek, tokio]},
    }
    _check_rust(original, candidate)
    tokio["version"] = "1.53.1"
    with pytest.raises(ValueError, match="reviewed tokio version"):
        _check_rust(original, candidate)

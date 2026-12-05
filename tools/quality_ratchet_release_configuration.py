# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — release configuration transitions
"""Bind the reviewed release version and Backfire dependency updates to Git.

The release version may have reached the branch before its native records.
An explicit reviewed ancestor binds the old files in that case. The current
trusted baseline still supplies the original findings and profile identity.
"""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Sequence
from pathlib import Path

from tools.quality_ratchet_baseline import committed_files
from tools.quality_ratchet_configuration import (
    CONFIGURATION_FIELDS,
    PYPROJECT,
    changed_pointers,
    parse_configuration,
)
from tools.quality_ratchet_contracts import sha256_digest
from tools.quality_ratchet_inventory import source_candidate
from tools.quality_ratchet_succession import Transition, pointer_token

UV_LOCK = "uv.lock"
RUST_LOCK = "backfire-kernel/Cargo.lock"
RUST_MANIFEST = "backfire-kernel/crates/backfire-ffi/Cargo.toml"
RUST_DEPENDENCY = "curve25519-dalek"
_VERSION_POINTER = "/project/version"
_DEPENDENCY_POINTER = "/dependencies/curve25519-dalek"
_RELEASE_VERSIONS = ("3.21.0", "4.0.0")
_RUST_VERSIONS = ("4.1.3", "5.1.0")
_TOKIO_VERSIONS = ("1.53.1", "1.53.3")
_RUST_REQUIREMENTS = ("4.1", "5.1")
_RUST_LOCK_PACKAGES = frozenset(
    {
        "block-buffer",
        "bulletproofs",
        "cpufeatures",
        "crypto-common",
        RUST_DEPENDENCY,
        "digest",
        "ff",
        "fiat-crypto",
        "group",
        "hmac",
        "hybrid-array",
        "keccak",
        "merlin",
        "rand",
        "rand_chacha",
        "rand_core",
        "sha2",
        "sha3",
        "tokio",
    }
)


def release_identity_files(profile: str) -> dict[str, str]:
    """Name the only profile identity fields this release may change."""
    if profile == "rust-docs":
        return {
            f"/configuration/{pointer_token(path)}": path
            for path in (RUST_MANIFEST, RUST_LOCK)
        }
    if profile not in CONFIGURATION_FIELDS:
        raise ValueError("The release transition names an unsupported profile")
    return CONFIGURATION_FIELDS[profile]


def release_configuration_paths(profile: str) -> dict[str, tuple[str, ...]]:
    """Specify the permitted configuration paths for each release profile."""
    if profile == "rust-docs":
        return {RUST_MANIFEST: (_DEPENDENCY_POINTER,), RUST_LOCK: ("/package",)}
    release_identity_files(profile)
    return {PYPROJECT: (_VERSION_POINTER,), UV_LOCK: ("/package",)}


def _table(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("Expected a release configuration table")
    return value


def _packages(document: dict[str, object]) -> dict[tuple[str, str], dict[str, object]]:
    packages = document.get("package")
    if not isinstance(packages, list):
        raise ValueError("Expected lockfile packages")
    result: dict[tuple[str, str], dict[str, object]] = {}
    for value in packages:
        item = _table(value)
        name, version = item.get("name"), item.get("version")
        if not isinstance(name, str) or not isinstance(version, str):
            raise ValueError("Expected a named package with a locked version")
        key = name, version
        if key in result:
            raise ValueError(f"Ambiguous locked package {name} {version}")
        result[key] = item
    return result


def _check_python(
    before: dict[str, dict[str, object]], after: dict[str, dict[str, object]]
) -> None:
    old, new = before[PYPROJECT], after[PYPROJECT]
    if (
        changed_pointers(old, new) != (_VERSION_POINTER,)
        or (
            _table(old["project"]).get("version"),
            _table(new["project"]).get("version"),
        )
        != _RELEASE_VERSIONS
    ):
        raise ValueError("The release changes more than the reviewed project version")
    old_lock, new_lock = before[UV_LOCK], after[UV_LOCK]
    old_packages, new_packages = _packages(old_lock), _packages(new_lock)
    old_version, new_version = _RELEASE_VERSIONS
    key = ("director-ai", old_version)
    successor = ("director-ai", new_version)
    package = old_packages.pop(key, None)
    if package is None or package.get("source") != {"editable": "."}:
        raise ValueError("The lock lacks the reviewed editable root package")
    old_packages[successor] = {**package, "version": new_version}
    if old_packages != new_packages or {
        k: v for k, v in old_lock.items() if k != "package"
    } != {k: v for k, v in new_lock.items() if k != "package"}:
        raise ValueError("The release changes the Python dependency resolution")


def _check_rust(
    before: dict[str, dict[str, object]], after: dict[str, dict[str, object]]
) -> None:
    old, new = before[RUST_MANIFEST], after[RUST_MANIFEST]
    if (
        changed_pointers(old, new) != (_DEPENDENCY_POINTER,)
        or (
            _table(old["dependencies"]).get(RUST_DEPENDENCY),
            _table(new["dependencies"]).get(RUST_DEPENDENCY),
        )
        != _RUST_REQUIREMENTS
    ):
        raise ValueError("The Rust manifest changes outside the reviewed dependency")
    old_lock, new_lock = before[RUST_LOCK], after[RUST_LOCK]
    old_packages, new_packages = _packages(old_lock), _packages(new_lock)
    for name, expected in (
        (RUST_DEPENDENCY, _RUST_VERSIONS),
        ("tokio", _TOKIO_VERSIONS),
    ):
        for packages, version in zip(
            (old_packages, new_packages), expected, strict=True
        ):
            resolved = tuple(resolved for crate, resolved in packages if crate == name)
            if resolved != (version,):
                raise ValueError(
                    f"The Rust lock does not select the reviewed {name} version"
                )
            package = packages[name, version]
            if (
                package.get("source")
                != "registry+https://github.com/rust-lang/crates.io-index"
            ):
                raise ValueError(
                    f"The reviewed {name} dependency must resolve from crates.io"
                )
            sha256_digest(package.get("checksum"))
    old_tokio = old_packages["tokio", _TOKIO_VERSIONS[0]]
    new_tokio = new_packages["tokio", _TOKIO_VERSIONS[1]]
    if {k: v for k, v in old_tokio.items() if k not in {"version", "checksum"}} != {
        k: v for k, v in new_tokio.items() if k not in {"version", "checksum"}
    }:
        raise ValueError("The release changes the Tokio dependency metadata")
    changed = {
        key[0]
        for key in old_packages.keys() | new_packages.keys()
        if old_packages.get(key) != new_packages.get(key)
    }
    if not changed <= _RUST_LOCK_PACKAGES or {
        k: v for k, v in old_lock.items() if k != "package"
    } != {k: v for k, v in new_lock.items() if k != "package"}:
        raise ValueError("The Rust lock changes outside the reviewed dependency set")


def release_configuration_refusals(
    root: Path, trusted: str, entries: Sequence[Transition], commit: str | None
) -> tuple[str, ...]:
    """Verify the actual version, lock and manifest edits against trusted history.

    The commit walk reads candidate blobs from the commit. The native tip check
    reads them from the working tree. Both require the old Git object to be an
    ancestor of the trusted base and verify its bound configuration digests.
    """
    errors = set()
    for entry in entries:
        anchor = entry.configuration_base
        ancestor = subprocess.run(
            [
                "git",
                "--no-replace-objects",
                "merge-base",
                "--is-ancestor",
                anchor,
                trusted,
            ],
            cwd=root,
            check=False,
            capture_output=True,
            timeout=20,
        )
        if ancestor.returncode != 0:
            errors.add(f"{entry.profile}: release configuration base is not trusted")
            continue
        names = tuple(sorted(entry.configuration_paths))
        before = committed_files(root, anchor, names)
        after = (
            committed_files(root, commit, names)
            if commit is not None
            else {name: source_candidate(root, name).read_bytes() for name in names}
        )
        try:
            if set(before) != set(after) or set(before) != set(names):
                raise ValueError("A release configuration file is missing")
            fields = release_identity_files(entry.profile)
            for change in entry.changed_fields:
                name = fields[change.path]
                if (
                    hashlib.sha256(before[name]).hexdigest() != change.old
                    or hashlib.sha256(after[name]).hexdigest() != change.new
                ):
                    raise ValueError(
                        "Release configuration bytes do not match the record"
                    )
            verify = _check_rust if entry.profile == "rust-docs" else _check_python
            verify(
                {name: parse_configuration(before[name], name) for name in names},
                {name: parse_configuration(after[name], name) for name in names},
            )
        except (KeyError, ValueError) as error:
            errors.add(f"{entry.profile}: {error}")
    return tuple(sorted(errors))

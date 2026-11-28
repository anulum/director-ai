# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — qualified Rust documentation toolchain
"""Resolve the native Rust toolchain before capturing its executable identity."""

from __future__ import annotations

import hashlib
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from subprocess import CompletedProcess

RUST_VERSION = "1.98.1"
RUST_COMMIT = "48a229ceaefd4985c50990b14116b6d856af0985"
NativeProcess = Callable[[list[str]], CompletedProcess[str]]


def executable_digest(path: Path) -> str:
    """Return the SHA-256 of a selected executable's actual bytes."""
    with path.open("rb") as executable:
        return hashlib.file_digest(executable, "sha256").hexdigest()


@dataclass(frozen=True)
class RustToolchain:
    """The tools, version reports and binary digests used by the reader build."""

    cargo: Path
    rustc: Path
    platform: str
    cargo_version: str
    rustc_version: str
    cargo_digest: str
    rustc_digest: str

    def unchanged(self) -> bool:
        """Check that the two executed binaries still have their captured bytes."""
        return (
            executable_digest(self.cargo) == self.cargo_digest
            and executable_digest(self.rustc) == self.rustc_digest
        )


def _rustup_proxy(launcher: Path, rustup: Path) -> bool:
    """Recognise Rustup's links and byte-identical proxy copies."""
    return launcher.samefile(rustup) or (
        launcher.stat().st_size == rustup.stat().st_size
        and executable_digest(launcher) == executable_digest(rustup)
    )


def _resolve_tool(command: str, member: str, run: NativeProcess) -> Path:
    """Find one executable and resolve a Rustup proxy through the pinned toolchain."""
    found = shutil.which(command)
    if found is None:
        raise ValueError("Native Rust executables are unavailable")
    launcher = Path(found).absolute()
    for rustup in dict.fromkeys(
        filter(
            None,
            (shutil.which(str(launcher.with_name("rustup"))), shutil.which("rustup")),
        )
    ):
        if not _rustup_proxy(launcher, Path(rustup)):
            continue
        selected = run(
            [str(Path(rustup).absolute()), "which", "--toolchain", RUST_VERSION, member]
        )
        path = Path(selected.stdout.strip())
        if selected.returncode or selected.stderr or not path.is_absolute():
            raise ValueError("Rustup did not resolve the qualified Rust toolchain")
        if _rustup_proxy(path, Path(rustup)) or shutil.which(str(path)) is None:
            raise ValueError("Rustup did not resolve a native executable")
        return path.resolve(strict=True)
    return launcher.resolve(strict=True)


def resolve_rust_toolchain(cargo: str, rustc: str, run: NativeProcess) -> RustToolchain:
    """Resolve and fingerprint the real, version-qualified Cargo and Rust compiler."""
    cargo_path = _resolve_tool(cargo, "cargo", run)
    rustc_path = _resolve_tool(rustc, "rustc", run)
    cargo_digest = executable_digest(cargo_path)
    rustc_digest = executable_digest(rustc_path)
    rustc_version = run([str(rustc_path), "--version", "--verbose"])
    cargo_version = run([str(cargo_path), "--version", "--verbose"])
    host = re.search(r"^host: ([a-zA-Z0-9_.-]+)$", rustc_version.stdout, re.MULTILINE)
    if (
        rustc_version.returncode
        or rustc_version.stderr
        or not rustc_version.stdout.startswith(f"rustc {RUST_VERSION} ")
        or f"commit-hash: {RUST_COMMIT}\n" not in rustc_version.stdout
        or cargo_version.returncode
        or cargo_version.stderr
        or not cargo_version.stdout.startswith(f"cargo {RUST_VERSION} ")
        or host is None
        or f"host: {host[1]}\n" not in cargo_version.stdout
    ):
        raise ValueError("Native Rust toolchain differs from the qualified profile")
    return RustToolchain(
        cargo_path,
        rustc_path,
        host[1],
        cargo_version.stdout.partition("\n")[0] + "\n",
        rustc_version.stdout,
        cargo_digest,
        rustc_digest,
    )

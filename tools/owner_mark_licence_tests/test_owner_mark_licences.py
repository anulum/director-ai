# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — the owner brand marks keep their licence
"""Pin the licence of every owner-supplied brand mark, as REUSE itself resolves it.

``REUSE.toml`` gives the brand kit and the ANULUM, PROTOSCIENCE and Fortis Studio
logos, including the documentation site's copies under ``docs-site/assets``,
``LicenseRef-Owner-Supplied-Emblem`` with an override annotation, and the
README header, which carries the AGENTIC emblem, ``CC-BY-4.0 AND
LicenseRef-Owner-Supplied-Emblem``. The ``docs/**`` and ``docs-site/**``
annotation covers every asset as well, so ``reuse lint`` still passes when a path drops out of one of those
overrides: the file silently falls back to ``CC-BY-4.0``. These tests read the
licence REUSE computes for each mark, after precedence, from its JSON lint
report, and fail on that fallback. They also check the kit against its
``SHA256SUMS``.

The report comes from ``python -m reuse lint --json`` rather than an import, so
the module type-checks in every environment, including the quality ratchet's.
Only the owner-mark licence lane collects this file, and that lane installs
``requirements/ci-reuse.txt``. Nothing here skips: without REUSE the command
fails and so does the lane.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BRAND = ROOT / "docs" / "assets" / "brand"
OWNER_MARK_LICENCE = "LicenseRef-Owner-Supplied-Emblem"
LOGOS = (
    "docs/assets/protoscience_logo.png",
    "docs/assets/anulum_logo.png",
    "docs/assets/anulum_logo_company.jpg",
    "docs/assets/fortis_studio_logo.jpg",
    "docs-site/assets/anulum_logo.png",
    "docs-site/assets/anulum_logo_company.jpg",
    "docs-site/assets/fortis_studio_logo.jpg",
)
HEADER = "docs/assets/director_ai_header.png"
HEADER_LICENCE = f"CC-BY-4.0 AND {OWNER_MARK_LICENCE}"
"""The header is a generated schematic that includes the AGENTIC emblem."""


def _kit_digests() -> dict[str, str]:
    """Read the kit's ``SHA256SUMS``.

    Returns
    -------
    dict[str, str]
        Each listed kit file, relative to the repository root, with its digest.
    """
    digests: dict[str, str] = {}
    for line in (BRAND / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = (BRAND / name).resolve()
        digests[path.relative_to(ROOT).as_posix()] = digest
    return digests


def _resolved_licences() -> dict[str, set[str]]:
    """Run ``reuse lint --json`` and read the licence it resolves for each file.

    Returns
    -------
    dict[str, set[str]]
        Each file REUSE covers, relative to the repository root, with every SPDX
        expression REUSE resolves for it after precedence.
    """
    completed = subprocess.run(
        [sys.executable, "-m", "reuse", "--root", str(ROOT), "lint", "--json"],
        capture_output=True,
        check=False,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    document: object = json.loads(completed.stdout)
    assert isinstance(document, dict)
    files = document["files"]
    assert isinstance(files, list)
    licences: dict[str, set[str]] = {}
    for entry in files:
        assert isinstance(entry, dict)
        path = entry["path"]
        expressions = entry["spdx_expressions"]
        assert isinstance(path, str)
        assert isinstance(expressions, list)
        values: set[str] = set()
        for expression in expressions:
            assert isinstance(expression, dict)
            value = expression["value"]
            assert isinstance(value, str)
            values.add(value)
        licences[path] = values
    return licences


@pytest.fixture(scope="module")
def licences() -> dict[str, set[str]]:
    """Return the licence REUSE resolves for each file, read once per module.

    Returns
    -------
    dict[str, set[str]]
        Each covered file with its resolved SPDX expressions.
    """
    return _resolved_licences()


def test_the_kit_matches_its_checksums_and_has_no_unlisted_file() -> None:
    """Every kit file has its listed digest, and every file in the kit is listed."""
    digests = _kit_digests()
    assert digests, "SHA256SUMS lists no kit file"
    actual = {
        path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in digests
    }
    assert actual == digests
    present = {
        path.relative_to(ROOT).as_posix()
        for path in BRAND.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS"
    }
    assert present == set(digests)


@pytest.mark.parametrize("relative_path", sorted(_kit_digests()) + list(LOGOS))
def test_each_owner_mark_resolves_to_the_owner_mark_licence_only(
    licences: dict[str, set[str]], relative_path: str
) -> None:
    """A kit file or logo resolves to exactly the owner-supplied licence."""
    assert licences.get(relative_path) == {OWNER_MARK_LICENCE}


def test_the_header_keeps_the_owner_mark_licence(licences: dict[str, set[str]]) -> None:
    """The header resolves to its recorded expression, which names the owner mark."""
    assert licences.get(HEADER) == {HEADER_LICENCE}

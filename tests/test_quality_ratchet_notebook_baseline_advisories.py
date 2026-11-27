# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — the notebook baseline's projection advisories stay current
"""The notebook-types baseline holds the projection advisories of its sources.

For each notebook it analyses, the notebook adapter reports two advisories:
- ``notebook-projection-sha256``: the digest of the module it projects;
- ``notebook-shell-escape``: the cell and line of each static shell escape it
  keeps out of that module.

Both depend only on the notebook's bytes and the projection engine. The
baseline records each notebook's source digest. For every notebook whose
bytes still have that digest, the baseline must hold exactly the advisories
the engine derives today, so a change to the engine cannot leave them stale.

A notebook changed since the baseline recorded it keeps the advisories of its
recorded bytes. A shallow checkout cannot read those bytes, so
``RECORDED_EARLIER`` pins the advisories the engine derives from them, keyed
by the path and the recorded digest. A pin applies only while the baseline
records that digest and the file has moved on. Every recorded notebook has
exactly one projection advisory, and no advisory may name a notebook the
baseline does not record.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tools.quality_ratchet_notebook_source import project_notebook

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tools" / "quality_ratchet_baseline.json"
PROFILE = "notebook-types"
PROJECTION = "notebook-projection-sha256"
ESCAPE = "notebook-shell-escape"
FINE_TUNING = "notebooks/15_custom_fine_tuning.ipynb"
RECORDED_EARLIER: dict[tuple[str, str], frozenset[str]] = {
    (
        FINE_TUNING,
        "bb5cc2a3b368193ad3ce6b5528dd89b773674828dd4f017ef3597916f509d271",
    ): frozenset(
        {
            f"{PROJECTION}:{FINE_TUNING}:"
            "867555e41900a6a014b3dc2a68d4dde27902c854ad9711a225cc0ce5e2f94b88",
            f"{ESCAPE}:{FINE_TUNING}:2:1",
        }
    ),
}
"""Projection advisories of notebooks the baseline records at earlier bytes.

Each key is a notebook path and the source digest the baseline records for it.
Each value holds the advisories that today's engine derives from the bytes
with that digest. The bytes were read from the history (commit a30805dbb for
the fine-tuning notebook).
"""


def _recorded() -> tuple[dict[str, str], frozenset[str]]:
    """Return the baseline's notebook source digests and its advisories.

    Returns
    -------
    tuple[dict[str, str], frozenset[str]]
        Each recorded notebook path bound to its source digest, and every
        advisory the notebook-types baseline holds.
    """
    data = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    profiles = data["profiles"]
    assert isinstance(profiles, dict)
    profile = profiles[PROFILE]
    assert isinstance(profile, dict)
    sources = profile["sources"]
    advisories = profile["advisories"]
    assert isinstance(sources, dict)
    assert isinstance(advisories, list)
    notebooks = {
        str(path): str(digest)
        for path, digest in sources.items()
        if str(path).endswith(".ipynb")
    }
    return notebooks, frozenset(str(advisory) for advisory in advisories)


def _projection_advisories(advisories: frozenset[str], path: str) -> set[str]:
    """Return the projection and escape advisories that name one notebook.

    Parameters
    ----------
    advisories : frozenset[str]
        Every advisory of the profile.
    path : str
        Repository-relative notebook path.

    Returns
    -------
    set[str]
        The advisories of either kind whose path field is exactly ``path``.
    """
    prefixes = (f"{PROJECTION}:{path}:", f"{ESCAPE}:{path}:")
    return {advisory for advisory in advisories if advisory.startswith(prefixes)}


def _derived(path: str, data: bytes) -> set[str]:
    """Derive one notebook's projection advisories with today's engine.

    Parameters
    ----------
    path : str
        Repository-relative notebook path.
    data : bytes
        The notebook's exact bytes.

    Returns
    -------
    set[str]
        Its projection digest advisory and one advisory per shell escape, in
        the adapter's format.
    """
    projection = project_notebook(data, path)
    digest = hashlib.sha256(projection.text.encode()).hexdigest()
    escapes = {f"{ESCAPE}:{path}:{cell}:{line}" for cell, line in projection.escapes}
    return {f"{PROJECTION}:{path}:{digest}", *escapes}


def test_unchanged_notebooks_hold_the_advisories_the_engine_derives() -> None:
    """Every notebook still at its recorded digest has today's advisories."""
    notebooks, advisories = _recorded()
    compared = []
    for path, recorded in sorted(notebooks.items()):
        data = (ROOT / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != recorded:
            continue
        assert _projection_advisories(advisories, path) == _derived(path, data), path
        compared.append(path)
    assert compared, "no recorded notebook is unchanged, so nothing was compared"


def test_changed_notebooks_hold_the_advisories_of_their_recorded_bytes() -> None:
    """A pinned changed notebook keeps exactly its recorded advisories."""
    notebooks, advisories = _recorded()
    for path, recorded in sorted(notebooks.items()):
        pinned = RECORDED_EARLIER.get((path, recorded))
        if pinned is not None:
            assert _projection_advisories(advisories, path) == pinned, path


def test_every_pin_names_a_recorded_notebook_that_has_moved_on() -> None:
    """A pin whose record was refreshed or whose file is unchanged is stale."""
    notebooks, _ = _recorded()
    for path, recorded in RECORDED_EARLIER:
        assert notebooks.get(path) == recorded, path
        today = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        assert today != recorded, path


def test_every_recorded_notebook_has_one_projection_digest() -> None:
    """A changed notebook keeps the one projection digest of its record."""
    notebooks, advisories = _recorded()
    for path in notebooks:
        digests = [
            advisory
            for advisory in advisories
            if advisory.startswith(f"{PROJECTION}:{path}:")
        ]
        assert len(digests) == 1, (path, digests)


def test_no_projection_advisory_names_an_unrecorded_notebook() -> None:
    """Each projection or escape advisory names a notebook the baseline records."""
    notebooks, advisories = _recorded()
    for advisory in advisories:
        kind, _, rest = advisory.partition(":")
        if kind not in {PROJECTION, ESCAPE}:
            continue
        path = rest.split(":", 1)[0]
        assert path in notebooks, advisory


def test_the_baseline_records_the_quickstart_shell_escapes() -> None:
    """The quickstart notebook's two shell escapes are recorded advisories."""
    notebooks, advisories = _recorded()
    path = "notebooks/quickstart.ipynb"
    assert path in notebooks
    assert {
        f"{ESCAPE}:{path}:2:1",
        f"{ESCAPE}:{path}:12:1",
    } <= _projection_advisories(advisories, path)

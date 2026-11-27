# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — the typing-policy rules run in the walk, the tip and the canary step
"""The walk, the tip and the canary step apply the typing-policy rules.

The edit changes ``pyproject.toml``, which all three Python profiles bind by
digest, so each gets a ``typing_policy`` entry. The per-commit walk checks the
entries a commit adds; the canary step runs no canary for them and rechecks
the rules from the trusted base to the working tree; the range canaries skip
them. The repository fixture and helpers are the configuration checks' own.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

import tools.quality_ratchet_succession_load as load_module
import tools.quality_ratchet_walk_tip as tip_module
from tests.quality_ratchet_configuration_support import PROFILES, configuration_entry
from tests.test_quality_ratchet_configuration_check import (
    POLICY,
    baseline,
    commit,
    envelope,
    git,
    no_canary,
    snapshot,
    write,
)
from tests.test_quality_ratchet_typing_policy import ADDED_TOML, BASE_TOML
from tools.quality_ratchet_baseline import BASELINE_PATH
from tools.quality_ratchet_configuration import PYPROJECT
from tools.quality_ratchet_gate import POLICY_PATH
from tools.quality_ratchet_succession import (
    TRANSITIONS_PATH,
    TYPING_POLICY_REASON,
    Transition,
)
from tools.quality_ratchet_succession_load import canary_refusals
from tools.quality_ratchet_succession_parse import parse_transition
from tools.quality_ratchet_walk import check_step
from tools.quality_ratchet_walk_tip import range_canary_refusals

STRICTER = ADDED_TOML.replace("strict = true", "strict = false")
"""The sklearn edit plus a change of another mypy key."""


def typing_entry(profile: str, after: str = ADDED_TOML) -> dict[str, object]:
    """Return a typing-policy entry of ``profile`` from the base to ``after``."""
    entry = configuration_entry(
        profile, before=BASE_TOML.encode(), after=after.encode()
    )
    entry["reason"] = TYPING_POLICY_REASON
    entry["configuration_paths"] = {PYPROJECT: ["/tool/mypy/overrides"]}
    entry["typing_packages"] = {"sklearn": "scikit-learn"}
    return entry


def applied(*entries: dict[str, object]) -> tuple[Transition, ...]:
    """Parse the entries."""
    return tuple(parse_transition(entry) for entry in entries)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Return a repository that adopted the ratchet over the base pyproject."""
    git(tmp_path, "init", "-q", "-b", "main")
    commit(tmp_path, {"README.md": b"before the ratchet\n"}, "before")
    old = [typing_entry(profile) for profile in PROFILES]
    commit(
        tmp_path,
        {
            POLICY_PATH: POLICY,
            BASELINE_PATH: baseline(old, "old"),
            PYPROJECT: BASE_TOML.encode(),
            "src/director_ai/core.py": b'"""Core."""\n',
        },
        "adopt",
    )
    return tmp_path


def _configure(
    root: Path, after: str, extra: dict[str, object | bytes | None] | None = None
) -> tuple[str, str]:
    """Commit the typing edit, its entries and the new identity lines."""
    parent = git(root, "rev-parse", "HEAD")
    entries = [typing_entry(profile, after) for profile in PROFILES]
    files: dict[str, object | bytes | None] = {
        PYPROJECT: after.encode(),
        TRANSITIONS_PATH: envelope(*entries),
        BASELINE_PATH: baseline(entries, "new"),
    }
    files.update(extra or {})
    return parent, commit(root, files, "typing policy")


def test_the_walk_accepts_the_sklearn_edit(repo: Path) -> None:
    """The reviewed edit, recorded for every profile, passes the commit check."""
    parent, change = _configure(repo, ADDED_TOML)
    assert check_step(repo, parent, change).refusals == ()


def test_the_walk_refuses_another_mypy_key(repo: Path) -> None:
    """A changed global mypy key in the same commit is refused for each profile."""
    parent, change = _configure(repo, STRICTER)
    refusals = check_step(repo, parent, change).refusals
    for profile in PROFILES:
        assert (
            f"{profile}: Typing policy changed another configuration path: "
            "pyproject.toml /tool/mypy/strict"
        ) in refusals


def test_the_walk_refuses_a_rising_marker_count(repo: Path) -> None:
    """A suppression marker added in the typing commit is refused."""
    parent, change = _configure(
        repo,
        ADDED_TOML,
        {"src/director_ai/core.py": b'"""Core."""\nx = 1  # type: ignore\n'},
    )
    refusals = check_step(repo, parent, change).refusals
    assert (
        "python-types: Typing policy raised the suppression markers: 0 -> 1" in refusals
    )


def test_the_canary_step_rechecks_typing_entries_from_the_base(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No canary runs; the working tree's edit is rechecked against the base."""
    monkeypatch.setattr(load_module, "run_profile_canaries", no_canary)
    base = git(repo, "rev-parse", "HEAD")
    items = [typing_entry(profile) for profile in PROFILES]
    transitions = applied(*items)
    trusted = {
        str(i["profile"]): snapshot(str(i["profile"]), str(i["old_identity"]))
        for i in items
    }
    actual = {
        str(i["profile"]): snapshot(str(i["profile"]), str(i["new_identity"]))
        for i in items
    }
    args = argparse.Namespace(base_ref=base)
    write(repo, {PYPROJECT: ADDED_TOML.encode()})
    assert canary_refusals(repo, args, trusted, actual, transitions) == ()
    write(repo, {PYPROJECT: STRICTER.encode()})
    assert (
        "python-types: Typing policy changed another configuration path: "
        "pyproject.toml /tool/mypy/strict"
    ) in canary_refusals(repo, args, trusted, actual, transitions)


def test_the_range_canaries_skip_typing_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run no canary at the tip for an applied typing-policy entry."""
    monkeypatch.setattr(tip_module, "run_profile_canaries", no_canary)
    item = typing_entry("python-types")
    actual = {"python-types": snapshot("python-types", str(item["new_identity"]))}
    assert (
        range_canary_refusals(Path("."), argparse.Namespace(), applied(item), actual)
        == ()
    )

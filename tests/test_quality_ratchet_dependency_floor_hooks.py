# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — dependency floor transition enforcement
"""Verify the dependency floor through the real commit walk and tip check."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

import tools.quality_ratchet_succession_load as load_module
import tools.quality_ratchet_walk_tip as range_module
from tests.quality_ratchet_configuration_support import PROFILES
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
from tests.test_quality_ratchet_dependency_floor import (
    BASE_LOCK,
    BASE_TOML,
    FLOOR_LOCK,
    FLOOR_TOML,
    floor_entry,
)
from tools.ci_workflow_inventory import object_mapping
from tools.quality_ratchet_baseline import BASELINE_PATH
from tools.quality_ratchet_configuration import PYPROJECT
from tools.quality_ratchet_dependency_floor import LOCK
from tools.quality_ratchet_gate import POLICY_PATH
from tools.quality_ratchet_succession import TRANSITIONS_PATH, preimage_identity
from tools.quality_ratchet_succession_load import canary_refusals
from tools.quality_ratchet_succession_parse import parse_transition
from tools.quality_ratchet_walk import check_step
from tools.quality_ratchet_walk_tip import range_canary_refusals

RUNNER = "tools/run_remote_benchmark_gpu.py"
OLD_RUNNER = b'"""Runner."""\ndata = 1  # noqa\n'


def _floor_files() -> dict[str, object | bytes | None]:
    """Return a minimal complete dependency and identity update in the fixture."""
    entries = [floor_entry(profile) for profile in PROFILES]
    return {
        PYPROJECT: FLOOR_TOML,
        LOCK: FLOOR_LOCK,
        BASELINE_PATH: baseline(entries, "new"),
        TRANSITIONS_PATH: envelope(*entries),
        RUNNER: b'"""Runner."""\ndata = 2\n',
    }


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """Adopt the real quality policy in an isolated Git repo with a pinned lock."""
    git(tmp_path, "init", "-q", "-b", "main")
    commit(tmp_path, {"README.md": b"Test repo.\n"}, "init")
    entries = [floor_entry(profile) for profile in PROFILES]
    commit(
        tmp_path,
        {
            POLICY_PATH: POLICY,
            BASELINE_PATH: baseline(entries, "old"),
            TRANSITIONS_PATH: envelope(),
            PYPROJECT: BASE_TOML,
            LOCK: BASE_LOCK,
            RUNNER: OLD_RUNNER,
        },
        "adopt quality policy",
    )
    return tmp_path


def test_walk_accepts_exact_floor_update(repository: Path) -> None:
    """The real first-parent walker accepts the lock and declared identities."""
    parent = git(repository, "rev-parse", "HEAD")
    candidate = commit(repository, _floor_files(), "raise the dependency floor")
    assert check_step(repository, parent, candidate).refusals == ()


@pytest.mark.parametrize(
    ("path", "data", "match"),
    [
        (LOCK, FLOOR_LOCK.replace(b"5.18.0", b"5.19.0"), "resolved graph"),
        (LOCK, None, "requires both"),
        (
            PYPROJECT,
            FLOOR_TOML.replace(b"strict = true", b"strict = false"),
            "TOML pointers",
        ),
        (PYPROJECT, FLOOR_TOML + b"\n# Different bytes.\n", "record differs"),
        (RUNNER, b'"""Runner."""\ndata = 2  # nosec\n', "adds a Python suppression"),
        (RUNNER, None, "unreviewed path operation"),
        ("elsewhere.py", b'"""Extra module."""\n', "unrelated change"),
    ],
)
def test_walk_refuses_drift_outside_the_approved_floor(
    repository: Path, path: str, data: bytes | None, match: str
) -> None:
    """The commit walk examines original objects and actual added lines."""
    parent = git(repository, "rev-parse", "HEAD")
    changes = _floor_files()
    changes[path] = data
    candidate = commit(repository, changes, "exercise refusal")
    assert any(
        match in refusal
        for refusal in check_step(repository, parent, candidate).refusals
    )


def test_walk_refuses_a_missing_profile_record(repository: Path) -> None:
    """A dependency floor is a single configuration change for all three profiles."""
    parent = git(repository, "rev-parse", "HEAD")
    changes = _floor_files()
    changes[TRANSITIONS_PATH] = envelope(*(floor_entry(p) for p in PROFILES[:2]))
    candidate = commit(repository, changes, "omit a profile")
    assert (
        "Dependency floor requires one transition for each Python profile"
        in check_step(repository, parent, candidate).refusals
    )


def test_walk_binds_all_profiles_to_one_approval_packet(repository: Path) -> None:
    """A second evidence packet cannot be substituted for one profile."""
    parent = git(repository, "rev-parse", "HEAD")
    entries = [floor_entry(profile) for profile in PROFILES]
    entries[0]["packet_digest"] = "a" * 64
    changes = _floor_files()
    changes[TRANSITIONS_PATH] = envelope(*entries)
    candidate = commit(repository, changes, "substitute an approval packet")
    assert (
        "Dependency floor profiles must reference the same evidence and approvals"
        in check_step(repository, parent, candidate).refusals
    )


@pytest.mark.parametrize("mode", ["drop", "regression"])
def test_walk_preserves_unmodified_source_findings(repository: Path, mode: str) -> None:
    """A changed digest or altered finding on untouched code cannot hide debt."""
    parent = git(repository, "rev-parse", "HEAD")
    changes = _floor_files()
    proposed = json.loads(json.dumps(changes[BASELINE_PATH]))
    docs = proposed["profiles"]["python-docs"]
    first_path = docs["findings"][0]["path"]
    if mode == "drop":
        docs["findings"] = [f for f in docs["findings"] if f["path"] != first_path]
        docs["sources"].pop(first_path)
    else:
        docs["findings"][0]["message"] += "altered"
    changes[BASELINE_PATH] = proposed
    candidate = commit(repository, changes, "alter an unchanged finding")
    assert (
        "python-docs: Dependency floor changes the unchanged baseline sources"
        in check_step(repository, parent, candidate).refusals
    )


def test_tip_rechecks_lock_and_skips_executable_canaries(
    repository: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the actual tip dispatcher while refusing any call to a canary."""
    monkeypatch.setattr(load_module, "run_profile_canaries", no_canary)
    monkeypatch.setattr(range_module, "run_profile_canaries", no_canary)
    base = git(repository, "rev-parse", "HEAD")
    entries = tuple(parse_transition(floor_entry(profile)) for profile in PROFILES)
    trusted = {
        entry.profile: snapshot(entry.profile, entry.old_identity) for entry in entries
    }
    actual = {
        entry.profile: snapshot(entry.profile, entry.new_identity) for entry in entries
    }
    args = argparse.Namespace(base_ref=base)
    write(repository, _floor_files())
    assert canary_refusals(repository, args, trusted, actual, entries) == ()
    assert range_canary_refusals(repository, args, entries, actual) == ()
    write(repository, {LOCK: FLOOR_LOCK.replace(b"sha256:ffff", b"sha256:aaaa")})
    refusals = canary_refusals(repository, args, trusted, actual, entries)
    assert any("resolved graph or other metadata" in refusal for refusal in refusals)


@pytest.mark.parametrize("profile", PROFILES)
def test_tip_accepts_one_captured_profile_with_all_three_records(
    repository: Path, profile: str
) -> None:
    """A single-profile check still verifies the common evidence in the file."""
    base = git(repository, "rev-parse", "HEAD")
    write(repository, _floor_files())
    entries = tuple(parse_transition(floor_entry(name)) for name in PROFILES)
    trusted = {
        entry.profile: snapshot(entry.profile, entry.old_identity) for entry in entries
    }
    active = next(entry for entry in entries if entry.profile == profile)
    actual = {profile: snapshot(profile, active.new_identity)}
    assert (
        canary_refusals(
            repository, argparse.Namespace(base_ref=base), trusted, actual, entries
        )
        == ()
    )


def test_single_profile_tip_refuses_a_missing_or_unrelated_record(
    repository: Path,
) -> None:
    """A selected profile cannot legitimise an incomplete approval packet."""
    base = git(repository, "rev-parse", "HEAD")
    write(repository, _floor_files())
    items = [floor_entry(name) for name in PROFILES]
    entries = tuple(parse_transition(item) for item in items)
    trusted = {
        entry.profile: snapshot(entry.profile, entry.old_identity) for entry in entries
    }
    active = entries[0]
    actual = {active.profile: snapshot(active.profile, active.new_identity)}
    args = argparse.Namespace(base_ref=base)
    absent = canary_refusals(repository, args, trusted, actual, entries[:2])
    assert "Dependency floor requires one transition for each Python profile" in absent
    items[2]["packet_digest"] = "a" * 64
    unrelated = tuple(parse_transition(item) for item in items)
    refusals = canary_refusals(repository, args, trusted, actual, unrelated)
    assert (
        "Dependency floor requires one transition for each Python profile" in refusals
    )

    stale = floor_entry(PROFILES[2])
    for side in ("old", "new"):
        preimage = object_mapping(stale[f"{side}_preimage"])
        preimage["projection_runtime"] = "different compiler environment"
        stale[f"{side}_preimage"] = preimage
        stale[f"{side}_identity"] = preimage_identity(preimage)
    stale_records = (*entries[:2], parse_transition(stale))
    refusals = canary_refusals(repository, args, trusted, actual, stale_records)
    assert (
        "Dependency floor requires one transition for each Python profile" in refusals
    )

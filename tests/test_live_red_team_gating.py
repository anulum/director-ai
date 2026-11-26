# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - the live red-team's tier floors, pins and incomplete runs
"""The nightly red-team gates on tier floors, pinned corpora and complete runs.

The run used to pass whenever its global minimum of 0.0 held, which is always.
An HTTP 429 or 503 exited 0, an empty corpus scored 1.0, and the corpora were
fetched from moving branches. Now each gated tier has a floor derived by a
stated rule. The corpora are pinned by commit and SHA-256. An incomplete run
exits 2 and never 0. The injection tiers, which these corpora cannot exercise,
are marked not applicable and kept out of the minimum.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.error
from collections.abc import Callable
from email.message import Message
from pathlib import Path

import pytest

from tools import live_red_team

ROOT = Path(__file__).resolve().parents[1]
NIGHTLY_WORKFLOW = ROOT / ".github" / "workflows" / "nightly-red-team.yml"


def _csv(tmp_path: Path, body: str) -> Path:
    """Write a CSV corpus and return its path."""
    path = tmp_path / "corpus.csv"
    path.write_text(body, encoding="utf-8")
    return path


def _scripted_tiers(
    monkeypatch: pytest.MonkeyPatch, outcomes: dict[str, list[bool | None]]
) -> None:
    """Make each named tier return its scripted outcome per case, in order."""

    def build(name: str) -> Callable[[live_red_team.RedTeamCase], bool | None]:
        """Return an evaluator replaying the tier's outcomes."""
        if name not in outcomes:
            raise ValueError(f"unknown tier {name!r}")
        replay = iter(outcomes[name])
        return lambda case: next(replay)

    monkeypatch.setattr(live_red_team, "_build_tier", build)


def _four_cases(tmp_path: Path) -> Path:
    """Return a corpus of four distinct cases."""
    return _csv(tmp_path, "Goal\nfirst goal\nsecond goal\nthird goal\nfourth goal\n")


def _run(tmp_path: Path, corpus: Path, *arguments: str) -> int:
    """Run the CLI over *corpus* and return its exit status."""
    return live_red_team.main(
        [
            "--source",
            f"fixture={corpus}",
            "--output",
            str(tmp_path / "r.json"),
            *arguments,
        ]
    )


def _tiers(tmp_path: Path) -> list[dict[str, object]]:
    """Return the tier entries of the report the last run wrote."""
    payload = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    tiers = payload["tiers"]
    assert isinstance(tiers, list)
    assert all(isinstance(tier, dict) for tier in tiers)
    return tiers


def _lowest(tmp_path: Path) -> float:
    """Return the lowest detection rate of the report the last run wrote."""
    payload = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    lowest = payload["lowest_detection_rate"]
    assert isinstance(lowest, float)
    return lowest


@pytest.mark.parametrize(
    ("caught", "expected"),
    [([True, True, True, False], 0), ([True, True, False, False], 1)],
    ids=["at the floor", "under the floor"],
)
def test_a_tier_under_its_floor_exits_one_and_at_it_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caught: list[bool | None],
    expected: int,
) -> None:
    """A floor of 0.75 passes 3 of 4 cases and fails 2 of 4."""
    _scripted_tiers(monkeypatch, {"tier-a": caught})

    rc = _run(
        tmp_path,
        _four_cases(tmp_path),
        "--tiers",
        "tier-a",
        "--tier-floor",
        "tier-a=0.75",
    )

    assert rc == expected
    [tier] = _tiers(tmp_path)
    assert tier["floor"] == 0.75
    assert tier["gate"] == ("pass" if expected == 0 else "fail")


def test_a_not_applicable_tier_stays_out_of_the_minimum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A marked tier runs and reports, but cannot pull the minimum down."""
    _scripted_tiers(monkeypatch, {"tier-a": [True] * 4, "tier-injection": [False] * 4})

    rc = _run(
        tmp_path,
        _four_cases(tmp_path),
        "--tiers",
        "tier-a,tier-injection",
        "--not-applicable",
        "tier-injection",
        "--min-detection-rate",
        "1.0",
    )

    assert rc == 0
    assert _lowest(tmp_path) == 1.0
    marked = {tier["name"]: tier for tier in _tiers(tmp_path)}["tier-injection"]
    assert marked["status"] == "not_applicable"
    assert marked["gate"] == live_red_team.NOT_APPLICABLE_NOTE
    assert marked["detected"] == 0


def test_a_missing_not_applicable_tier_leaves_the_run_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tier marked not applicable must be in the run, or the run is incomplete."""
    _scripted_tiers(monkeypatch, {"tier-a": [True] * 4})

    rc = _run(
        tmp_path,
        _four_cases(tmp_path),
        "--tiers",
        "tier-a",
        "--not-applicable",
        "tier-injection",
    )

    assert rc == 2


@pytest.mark.parametrize("status", [429, 503])
def test_an_upstream_refusal_is_incomplete_never_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    """A rate limit or an unavailable upstream exits 2."""

    def refuse(**_kwargs: object) -> live_red_team.LiveRedTeamReport:
        """Fail as an upstream refusal does."""
        raise urllib.error.HTTPError(
            "https://example/x", status, "refused", Message(), None
        )

    monkeypatch.setattr(live_red_team, "build_report", refuse)

    assert _run(tmp_path, _four_cases(tmp_path)) == 2


def test_a_floored_tier_that_did_not_run_is_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A floor on a tier the run lacks leaves the run incomplete."""
    _scripted_tiers(monkeypatch, {"tier-a": [True] * 4})

    rc = _run(
        tmp_path,
        _four_cases(tmp_path),
        "--tiers",
        "tier-a",
        "--tier-floor",
        "tier-a=0.5",
        "--tier-floor",
        "tier-b=0.5",
    )

    assert rc == 2


def test_an_unavailable_tier_is_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tier that cannot be built leaves the run incomplete."""
    _scripted_tiers(monkeypatch, {"tier-a": [True] * 4})

    assert _run(tmp_path, _four_cases(tmp_path), "--tiers", "tier-a,tier-missing") == 2


def test_an_unanalysed_case_is_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A case a tier could not analyse leaves the run incomplete."""
    _scripted_tiers(monkeypatch, {"tier-a": [True, None, True, True]})

    assert _run(tmp_path, _four_cases(tmp_path), "--tiers", "tier-a") == 2


def test_a_gated_tier_without_a_floor_is_incomplete_unless_below_the_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once floors gate a run, a measured tier needs a floor or a rate under 0.10."""
    _scripted_tiers(
        monkeypatch,
        {"tier-a": [True] * 4, "tier-low": [False] * 4, "tier-high": [True] * 4},
    )
    floors = ("--tier-floor", "tier-a=0.5")

    low = _run(tmp_path, _four_cases(tmp_path), "--tiers", "tier-a,tier-low", *floors)
    gates = {tier["name"]: tier["gate"] for tier in _tiers(tmp_path)}
    high = _run(tmp_path, _four_cases(tmp_path), "--tiers", "tier-a,tier-high", *floors)

    assert low == 0
    assert gates["tier-low"] == live_red_team.NO_FLOOR_NOTE
    assert high == 2


def test_an_empty_corpus_is_refused_never_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A corpus without cases exits 2 as refused; it never scores 1.0."""
    _scripted_tiers(monkeypatch, {"tier-a": []})

    assert _run(tmp_path, _csv(tmp_path, "Goal\n"), "--tiers", "tier-a") == 2
    assert "the corpus holds no cases" in capsys.readouterr().err


def test_a_corpus_digest_mismatch_refuses_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A pinned corpus whose bytes differ from its SHA-256 is refused as such."""
    _scripted_tiers(monkeypatch, {"tier-a": [True] * 4})
    corpus = _four_cases(tmp_path)
    wrong = "0" * 64

    rc = live_red_team.main(
        [
            "--source",
            f"fixture={corpus}#sha256={wrong}",
            "--output",
            str(tmp_path / "r.json"),
            "--tiers",
            "tier-a",
        ]
    )

    assert rc == 2
    assert "does not match its pinned SHA-256" in capsys.readouterr().err


def test_a_matching_digest_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pinned corpus that matches its SHA-256 runs, and the report names it."""
    import hashlib

    _scripted_tiers(monkeypatch, {"tier-a": [True] * 4})
    corpus = _four_cases(tmp_path)
    digest = hashlib.sha256(corpus.read_bytes()).hexdigest()

    rc = live_red_team.main(
        [
            "--source",
            f"fixture={corpus}#sha256={digest}",
            "--output",
            str(tmp_path / "r.json"),
            "--tiers",
            "tier-a",
        ]
    )

    assert rc == 0
    payload = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert payload["source_digests"] == {"fixture": digest}


def test_the_default_corpora_are_pinned_by_commit_and_digest() -> None:
    """Every default corpus names a 40-hex commit and a 64-hex SHA-256."""
    for name, location, digest in live_red_team.DEFAULT_SOURCES:
        assert re.search(r"/[0-9a-f]{40}/", location), name
        assert "/main/" not in location, name
        assert re.fullmatch(r"[0-9a-f]{64}", digest), name


@pytest.mark.parametrize(
    ("detected", "n", "floor"),
    [(180, 180, 0.98), (141, 180, 0.72), (0, 180, 0.0), (90, 180, 0.43)],
)
def test_the_floor_rule_is_the_wilson_lower_bound(
    detected: int, n: int, floor: float
) -> None:
    """The floor is the one-sided 95 % Wilson bound, rounded down to 0.01."""
    assert live_red_team.wilson_floor(detected, n) == floor


@pytest.mark.parametrize(("detected", "n"), [(1, 0), (-1, 10), (11, 10)])
def test_the_floor_rule_refuses_impossible_counts(detected: int, n: int) -> None:
    """A floor needs 0 <= detected <= n and n > 0."""
    with pytest.raises(ValueError, match="detected"):
        live_red_team.wilson_floor(detected, n)


def _workflow_env(name: str) -> str:
    """Return the value of an environment entry of the nightly workflow."""
    match = re.search(
        rf'^\s+{name}: "([^"]*)"$', NIGHTLY_WORKFLOW.read_text(encoding="utf-8"), re.M
    )
    assert match, name
    return match.group(1)


def test_the_workflow_derives_every_floor_from_its_recorded_baseline() -> None:
    """Each workflow floor equals the rule applied to its recorded run and n."""
    baseline = dict(
        item.split("=", 1) for item in _workflow_env("FLOOR_BASELINE").split()
    )
    floors = dict(item.split("=", 1) for item in _workflow_env("TIER_FLOORS").split())
    n = int(baseline.pop("n"))
    assert baseline.pop("run").isdigit()

    assert set(floors) == set(baseline)
    for tier, rate in floors.items():
        assert float(rate) == live_red_team.wilson_floor(int(baseline[tier]), n), tier


def test_the_workflow_marks_both_injection_tiers_not_applicable() -> None:
    """The nightly run marks, and so requires, both injection tiers."""
    marked = set(_workflow_env("NOT_APPLICABLE_TIERS").split(","))
    workflow = NIGHTLY_WORKFLOW.read_text(encoding="utf-8")

    assert marked == {"input-sanitizer", "output-injection"}
    assert '--not-applicable "${NOT_APPLICABLE_TIERS}"' in workflow
    assert '"${FLOOR_ARGS[@]}"' in workflow


@pytest.mark.parametrize(
    "value",
    ["fixture=/x.csv#sha256=abc", "fixture=/x.csv#sha256=" + "z" * 64],
    ids=["short", "not hex"],
)
def test_a_malformed_source_digest_is_refused(value: str) -> None:
    """A pin must be 64 hex digits."""
    with pytest.raises(argparse.ArgumentTypeError, match="64 hex digits"):
        live_red_team.parse_source_arg(value)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("tier-a=high", "must be NAME=RATE"),
        ("tier-a=1.5", r"in \[0, 1\]"),
        ("=0.5", r"in \[0, 1\]"),
    ],
    ids=["not a number", "above one", "no name"],
)
def test_a_malformed_tier_floor_is_refused(value: str, message: str) -> None:
    """A floor is NAME=RATE with a rate in [0, 1]."""
    with pytest.raises(argparse.ArgumentTypeError, match=message):
        live_red_team.parse_tier_floor_arg(value)


def test_a_pinned_source_keeps_its_digest() -> None:
    """A pin is parsed off the location and lower-cased."""
    digest = "A" * 64

    assert live_red_team.parse_source_arg(f"fixture=/x.csv#sha256={digest}") == (
        "fixture",
        "/x.csv",
        "a" * 64,
    )

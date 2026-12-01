# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — native pytest scheduling contracts
"""Schedule cases collected from real core and model-backed test modules."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from tools.ci_test_inventory import tracked_test_modules
from tools.ci_workflow_inventory import ROOT, load_ci_workflow_policy
from tools.pytest_partition_plan import (
    MAX_WORKERS_PER_LANE,
    read_partition_plan,
    write_partition_plans,
)
from tools.pytest_partition_schedule import (
    HALUEVAL_PREFIX,
    partition_assignments,
    partition_for_nodeid,
)
from tools.pytest_partition_timings import (
    COLD_SNAPSHOT,
    PYTHON_LANES,
    read_timing_snapshot,
)


def test_publish_verified_cold_plans_and_matrix(tmp_path: Path) -> None:
    """The production planner assigns all live modules and original model rows."""
    source = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    timings = tmp_path / "snapshot.json"
    timings.write_bytes(COLD_SNAPSHOT)
    matrix = tmp_path / "matrix.txt"
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.pytest_partition_plan",
            "--output",
            str(tmp_path),
            "--timings",
            str(timings),
            "--matrix-output",
            str(matrix),
            "--target-seconds",
            "900",
            "--revision",
            source,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert process.stdout.count("Using an even split.") == len(PYTHON_LANES)
    policy = load_ci_workflow_policy()
    modules = tracked_test_modules(ROOT, "python")
    outputs = dict(
        line.split("=", maxsplit=1) for line in matrix.read_text().splitlines()
    )
    assert json.loads(outputs["partitions"]) == list(range(policy.partitions))
    assert json.loads(outputs["python-versions"]) == list(PYTHON_LANES)
    for lane in PYTHON_LANES:
        path = tmp_path / f"plan-{lane}.json"
        _, digest = read_timing_snapshot(timings, lane)
        plan = read_partition_plan(path, source, lane, digest)
        counts = Counter(plan.owners[module] for module in modules)
        assert len(counts) == policy.partitions
        assert max(counts.values()) - min(counts.values()) <= 1
        for task in policy.dataset_sha256:
            assert Counter(
                plan.owner(f"{HALUEVAL_PREFIX}[{task}-{row}]")
                for row in range(policy.rows_per_task)
            ) == dict.fromkeys(
                range(policy.partitions), policy.rows_per_task // policy.partitions
            )


def test_malformed_plan_fails_and_warm_history_reports_growth(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Validate complete timed plans and name indivisible work above the target."""
    source = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    timings = tmp_path / "snapshot.json"
    snapshot = json.loads(COLD_SNAPSHOT)
    snapshot["source_revision"] = source
    snapshot["lanes"]["3.12"] = {"tests/test_types.py": 1100.0, "removed.py": 1e200}
    snapshot["lanes"]["3.13"] = {"tests/test_types.py": 1.0}
    timings.write_text(json.dumps(snapshot))
    policy = load_ci_workflow_policy()
    units = len(tracked_test_modules(ROOT, "python")) + policy.rows_per_task * len(
        policy.dataset_sha256
    )
    next_count = next(
        (
            count
            for count in range(policy.partitions + 1, MAX_WORKERS_PER_LANE + 1)
            if policy.rows_per_task % count == 0
        ),
        None,
    )
    target = (units + next_count - 1) // next_count if next_count else 1
    write_partition_plans(tmp_path, timings, source, target, tmp_path / "matrix.txt")
    warnings = capsys.readouterr().out
    assert "::warning::Python 3.12" in warnings
    assert "'tests/test_types.py' (1100s)" in warnings
    assert "no supported worker count meets the target" in warnings
    if next_count:
        assert f"suggested worker count {next_count}" in warnings
    assert "removed.py" not in warnings
    path = tmp_path / "plan-3.12.json"
    _, digest = read_timing_snapshot(timings, "3.12")
    plan = read_partition_plan(path, source, "3.12", digest)
    assert "removed.py" not in plan.owners
    contents = json.loads(path.read_text())
    del contents["owners"]["tests/test_types.py"]
    path.write_text(json.dumps(contents))
    with pytest.raises(ValueError, match="omits or adds"):
        read_partition_plan(path, source, "3.12", digest)


@pytest.fixture(scope="module")
def native_cases() -> list[str]:
    """Collect the real installed pytest entry point without model execution."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-o",
            "addopts=",
            "tests/test_types.py",
            "tests/test_config.py",
            "tests/test_halueval_benchmark.py",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    cases = [line for line in result.stdout.splitlines() if line.startswith("tests/")]
    assert len(cases) == len(set(cases))
    return cases


@pytest.mark.parametrize("count", [8, 10])
def test_complete_native_row_collection_and_cold_assignment(
    native_cases: list[str],
    count: int,
) -> None:
    """Retain every real row, both-label test body and ordinary module owner."""
    policy = load_ci_workflow_policy()
    actual_rows = {case for case in native_cases if case.startswith(HALUEVAL_PREFIX)}
    assert actual_rows == {
        f"{HALUEVAL_PREFIX}[{task}-{index}]"
        for task in policy.dataset_sha256
        for index in range(policy.rows_per_task)
    }
    assignments = partition_assignments(native_cases, count, 200, {})
    assert list(assignments) == native_cases
    for task in policy.dataset_sha256:
        for worker in range(count):
            assert (
                sum(
                    assignments[case] == worker
                    for case in actual_rows
                    if case.startswith(f"{HALUEVAL_PREFIX}[{task}-")
                )
                == policy.rows_per_task // count
            )
    for module in ("tests/test_types.py", "tests/test_config.py"):
        owners = {
            assignments[case] for case in native_cases if case.startswith(module + "::")
        }
        assert owners == {partition_for_nodeid(module, count, 200)}


@pytest.mark.parametrize("count", [8, 10])
def test_warm_schedule_is_deterministic_and_uses_every_native_case(
    native_cases: list[str],
    count: int,
) -> None:
    """Deliberate timing hints change placement, never the discovered inventory."""
    hints = {"tests/test_config.py": 1000.0, "tests/test_types.py": 1.0}
    assignments = partition_assignments(native_cases, count, 200, hints)
    assert set(assignments) == set(native_cases)
    assert set(assignments.values()) == set(range(count))
    assert assignments == partition_assignments(
        list(reversed(native_cases)), count, 200, hints
    )
    assert {
        assignments[case]
        for case in native_cases
        if case.startswith("tests/test_config.py::")
    } == {0}


def test_removed_timing_entries_never_change_membership_or_default_weights(
    native_cases: list[str],
) -> None:
    """Ignore stale units while automatically admitting real newly discovered units."""
    hints = {"tests/test_types.py": 4.0}
    current = partition_assignments(native_cases, 8, 200, hints)
    stale = partition_assignments(
        native_cases, 8, 200, {**hints, "tests/test_removed_module.py": 1e100}
    )
    assert current == stale
    assert "tests/test_removed_module.py" not in stale
    assert any(case.startswith("tests/test_config.py::") for case in stale)
    assert partition_assignments(
        native_cases, 8, 200, {"tests/test_removed_module.py": 1.0}
    ) == partition_assignments(native_cases, 8, 200, {})


@pytest.mark.parametrize(
    "count,rows",
    [(0, 200), (8, 0), (3, 200), (True, 200), (8, True), (1.5, 200), (8, "200")],
)
def test_invalid_native_partition_contract_is_refused(count: int, rows: int) -> None:
    """Refuse malformed runtime inputs at the public scheduling boundary."""
    with pytest.raises(ValueError, match="Invalid complete test partition"):
        partition_for_nodeid(
            "tests/test_types.py::TestClamp::test_within_range", count, rows
        )


@pytest.mark.parametrize(
    "nodeid",
    [
        "",
        "README.md",
        HALUEVAL_PREFIX,
        f"{HALUEVAL_PREFIX}[unknown-0]",
        f"{HALUEVAL_PREFIX}[qa-200]",
        f"{HALUEVAL_PREFIX}[qa-01]",
    ],
)
def test_undeclared_case_identity_is_refused(nodeid: str) -> None:
    """An invalid row identity cannot be assigned to a successful native worker."""
    with pytest.raises(ValueError):
        partition_for_nodeid(nodeid, 8, 200)


@pytest.mark.parametrize(
    "seconds", [True, "1", 0.0, -1.0, float("nan"), float("inf"), 10**1000]
)
def test_invalid_timing_weights_are_refused_before_scheduling(
    native_cases: list[str], seconds: float
) -> None:
    """Even stale hints must contain positive finite numeric measurements."""
    with pytest.raises(ValueError, match="positive finite"):
        partition_assignments(
            native_cases, 8, 200, {"tests/test_removed_module.py": seconds}
        )


@pytest.mark.parametrize("name", ["", False])
def test_unnamed_timing_weights_are_refused(native_cases: list[str], name: str) -> None:
    """Refuse malformed scheduling identifiers without touching native membership."""
    with pytest.raises(ValueError, match="positive finite"):
        partition_assignments(native_cases, 8, 200, {name: 1.0})


def test_duplicate_native_discovery_is_refused(native_cases: list[str]) -> None:
    """A repeated real test cannot produce overlapping execution receipts."""
    with pytest.raises(ValueError, match="unique"):
        partition_assignments([*native_cases, native_cases[0]], 8, 200, {})
    with pytest.raises(ValueError, match="nonempty"):
        partition_assignments([], 8, 200, {})


def test_worker_load_overflow_is_refused(native_cases: list[str]) -> None:
    """Finite individual hints cannot silently overflow into infinite worker loads."""
    cases = [case for case in native_cases if case.startswith(HALUEVAL_PREFIX)][:2]
    with pytest.raises(ValueError, match="overflow"):
        partition_assignments(cases, 1, 200, {case: 1e308 for case in cases})

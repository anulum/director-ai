# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — shared Python CI shard assignments
"""Publish one revision-bound partition plan for each Python lane."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from subprocess import CalledProcessError, check_output

from tools.ci_test_inventory import tracked_test_modules
from tools.ci_workflow_inventory import (
    ROOT,
    WorkflowPolicy,
    load_ci_workflow_policy,
    object_mapping,
)
from tools.pytest_partition_schedule import (
    HALUEVAL_PREFIX,
    partition_assignments,
    partition_for_nodeid,
    scheduling_unit,
)
from tools.pytest_partition_timings import (
    PYTHON_LANES,
    decode_partition_mapping,
    read_timing_snapshot,
)

PLAN_SCHEMA = "director-pytest-partition-plan.v1"
# GitHub Actions permits at most 256 jobs in one matrix.
MAX_WORKERS_PER_LANE = 256 // len(PYTHON_LANES)


@dataclass(frozen=True)
class PartitionPlan:
    """Validated assignment of native scheduling units to worker indices."""

    owners: dict[str, int]
    sha256: str

    def owner(self, case: str) -> int:
        """Find the published owner of a native case or refuse an unplanned unit."""
        try:
            return self.owners[scheduling_unit(case)]
        except KeyError as exc:
            raise ValueError(f"Native case has no published owner: {case}") from exc


def _units(root: Path, policy: WorkflowPolicy) -> tuple[list[str], list[str]]:
    """Discover tracked Python modules and the required original HaluEval rows."""
    modules = sorted(tracked_test_modules(root, "python"))
    if HALUEVAL_PREFIX.split("::", maxsplit=1)[0] not in modules:
        raise ValueError("The tracked Python lane must contain HaluEval")
    rows = [
        f"{HALUEVAL_PREFIX}[{task}-{offset}]"
        for task in sorted(policy.dataset_sha256)
        for offset in range(policy.rows_per_task)
    ]
    return modules, rows


def _loads(
    owners: dict[str, int], weights: dict[str, float], count: int
) -> list[float]:
    """Sum projected test durations for each worker."""
    loads = [0.0] * count
    for unit, worker in owners.items():
        loads[worker] += weights[unit]
    return loads


def _warn_growth(
    lane: str,
    plan: dict[str, int],
    observed: dict[str, float],
    policy: WorkflowPolicy,
    target: int,
) -> None:
    """Report projected growth and the first supported count that fits."""
    median = statistics.median(observed.values())
    weights = {unit: observed.get(unit, median) for unit in plan}
    peak = max(_loads(plan, weights, policy.partitions))
    if peak <= target:
        return
    dominant = max(weights, key=lambda unit: (weights[unit], unit in observed))
    suggested = (
        next(
            (
                count
                for count in range(
                    policy.partitions + 1,
                    min(policy.rows_per_task, MAX_WORKERS_PER_LANE) + 1,
                )
                if policy.rows_per_task % count == 0
                and max(
                    _loads(
                        partition_assignments(
                            list(plan), count, policy.rows_per_task, observed
                        ),
                        weights,
                        count,
                    )
                )
                <= target
            ),
            None,
        )
        if weights[dominant] <= target
        else None
    )
    advice = (
        f"suggested worker count {suggested}"
        if suggested is not None
        else "no supported worker count meets the target"
    )
    print(
        f"::warning::Python {lane} projected {peak:.0f}s exceeds the "
        f"{target}s target. Dominant unit {dominant!r} ({weights[dominant]:.0f}s). "
        f"{advice}."
    )


def write_partition_plans(
    output: Path,
    timing_snapshot: Path,
    revision: str,
    target_seconds: int,
    matrix_output: Path,
    root: Path = ROOT,
) -> None:
    """Publish validated plans and the exact matrix used to consume them."""
    current = check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if revision != current or type(target_seconds) is not int or target_seconds <= 0:
        raise ValueError("Planning requires the exact checkout and a positive target")
    policy = load_ci_workflow_policy(root)
    if policy.partitions > MAX_WORKERS_PER_LANE:
        raise ValueError("Python partition count exceeds the Actions matrix limit")
    modules, rows = _units(root, policy)
    units = modules + rows
    output.mkdir(parents=True, exist_ok=True)
    for lane in PYTHON_LANES:
        timings, timing_digest = read_timing_snapshot(timing_snapshot, lane)
        observed = {unit: timings[unit] for unit in units if unit in timings}
        if observed:
            owners = partition_assignments(
                units, policy.partitions, policy.rows_per_task, observed
            )
            _warn_growth(lane, owners, observed, policy, target_seconds)
        else:
            print(
                f"::notice::Python {lane} has no timing history. Using an even split."
            )
            owners = {unit: pos % policy.partitions for pos, unit in enumerate(modules)}
            owners.update(
                {
                    row: partition_for_nodeid(
                        row, policy.partitions, policy.rows_per_task
                    )
                    for row in rows
                }
            )
        plan_path = output / f"plan-{lane}.json"
        with plan_path.open("x", encoding="utf-8") as stream:
            json.dump(
                {
                    "schema": PLAN_SCHEMA,
                    "revision": revision,
                    "python_lane": lane,
                    "timing_snapshot_sha256": timing_digest,
                    "partitions": policy.partitions,
                    "rows_per_task": policy.rows_per_task,
                    "owners": owners,
                },
                stream,
                sort_keys=True,
                allow_nan=False,
            )
        read_partition_plan(plan_path, revision, lane, timing_digest, root)

    with matrix_output.open("a", encoding="utf-8") as stream:
        stream.write(f"python-versions={json.dumps(PYTHON_LANES)}\n")
        stream.write(f"partitions={json.dumps(list(range(policy.partitions)))}\n")


def read_partition_plan(
    path: Path, revision: str, lane: str, timing_digest: str, root: Path = ROOT
) -> PartitionPlan:
    """Require an exact source, lane, history and complete scheduling-unit inventory."""
    raw = path.read_bytes()
    data = decode_partition_mapping(raw)
    policy = load_ci_workflow_policy(root)
    expected = {
        "schema": PLAN_SCHEMA,
        "revision": revision,
        "python_lane": lane,
        "timing_snapshot_sha256": timing_digest,
        "partitions": policy.partitions,
        "rows_per_task": policy.rows_per_task,
    }
    if (
        lane not in PYTHON_LANES
        or set(data) != set(expected) | {"owners"}
        or any(
            type(data[key]) is not type(value) or data[key] != value
            for key, value in expected.items()
        )
    ):
        raise ValueError("Partition plan identity differs from the requested run")
    modules, rows = _units(root, policy)
    owner_values = object_mapping(data["owners"])
    if set(owner_values) != set(modules) | set(rows):
        raise ValueError("Partition plan omits or adds scheduling units")
    owners: dict[str, int] = {}
    for unit, owner in owner_values.items():
        if type(owner) is not int or not 0 <= owner < policy.partitions:
            raise ValueError("Partition plan contains an invalid worker index")
        owners[unit] = owner
    if set(owners.values()) != set(range(policy.partitions)):
        raise ValueError("Partition plan does not assign every declared worker")
    return PartitionPlan(owners, hashlib.sha256(raw).hexdigest())


def main() -> int:
    """Write all lane plans and matrix values from one planner invocation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timings", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--matrix-output", type=Path, required=True)
    parser.add_argument("--target-seconds", type=int, required=True)
    args = parser.parse_args()
    try:
        write_partition_plans(
            args.output,
            args.timings,
            args.revision,
            args.target_seconds,
            args.matrix_output,
        )
    except (OSError, CalledProcessError, ValueError, KeyError) as exc:
        print(f"Python partition plan refused: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — actual indexed native coverage admission
"""Validate genuine worker-attempt artifacts without claiming a complete model run."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

from tools.ci_workflow_inventory import ROOT, load_ci_workflow_policy
from tools.pytest_partition_artifacts import (
    junit_case_timings,
    partition_artifact_reports,
)
from tools.pytest_partition_plan import read_partition_plan, write_partition_plans
from tools.pytest_partition_timings import COLD_SNAPSHOT, read_timing_snapshot


def test_native_worker_consumes_plan_and_binds_junit_durations(tmp_path: Path) -> None:
    """Use the published worker assignment and inspect actual pytest XML."""
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    lane = ".".join(platform.python_version().split(".")[:2])
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_bytes(COLD_SNAPSHOT)
    write_partition_plans(tmp_path, snapshot, revision, 900, tmp_path / "matrix.txt")
    _, digest = read_timing_snapshot(snapshot, lane)
    plan_path = tmp_path / f"plan-{lane}.json"
    plan = read_partition_plan(plan_path, revision, lane, digest)
    report = tmp_path / "partition.json"
    junit = tmp_path / "partition.xml"
    optional_module = "tests/test_langgraph_integration_real_surface.py"
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_types.py",
            optional_module,
            "-q",
            "-p",
            "tools.pytest_partition",
            "--partition-index",
            str(plan.owners["tests/test_types.py"]),
            "--partition-revision",
            revision,
            "--partition-report",
            str(report),
            "--partition-timings",
            str(snapshot),
            "--partition-plan",
            str(plan_path),
            "--junitxml",
            str(junit),
            "-o",
            "junit_family=xunit1",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    native = json.loads(report.read_text())
    assert native["schema"] == "director-test-partition.v3"
    assert native["partition_plan_sha256"] == plan.sha256
    selected = tuple(native["selected"])
    assert selected == tuple(
        node
        for node in native["collected"]
        if plan.owner(node) == plan.owners["tests/test_types.py"]
    )
    skips = tuple(native["collection_skips"])
    assert skips == (optional_module,) or (
        not skips
        and any(node.startswith(optional_module + "::") for node in native["collected"])
    )
    assert set(junit_case_timings(junit, selected, skips)) == set(selected)
    if skips:
        with pytest.raises(ValueError, match="collection skip differs"):
            junit_case_timings(junit, selected)
        with pytest.raises(ValueError, match="omits native collection skips"):
            junit_case_timings(junit, selected, (*skips, "tests/test_exceptions.py"))
    with pytest.raises(ValueError, match="differ from the native selected"):
        junit_case_timings(junit, selected[:-1], skips)
    original = junit.read_text()
    junit.write_text(original.replace('name="director-nodeid"', 'name="unknown"', 1))
    with pytest.raises(ValueError, match="case identity differs"):
        junit_case_timings(junit, selected, skips)
    xml = ElementTree.fromstring(original)
    timed_case = next(
        case
        for case in xml.iter("testcase")
        if case.find("properties/property[@name='director-nodeid']") is not None
    )
    timed_case.set("time", "nan")
    junit.write_text(ElementTree.tostring(xml, encoding="unicode"))
    with pytest.raises(ValueError, match="finite and nonnegative"):
        junit_case_timings(junit, selected, skips)
    junit.write_text(original.replace("</testsuite>", "</testsuite><testcase />", 1))
    with pytest.raises(ValueError, match="outside the native suite"):
        junit_case_timings(junit, selected, skips)


def test_native_worker_binds_inherited_case_source_location(tmp_path: Path) -> None:
    """Accept pytest's inherited definition file and refuse a mismatched file."""
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    lane = ".".join(platform.python_version().split(".")[:2])
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_bytes(COLD_SNAPSHOT)
    write_partition_plans(tmp_path, snapshot, revision, 900, tmp_path / "matrix.txt")
    _, digest = read_timing_snapshot(snapshot, lane)
    plan_path = tmp_path / f"plan-{lane}.json"
    plan = read_partition_plan(plan_path, revision, lane, digest)

    modules = tmp_path / "tests"
    modules.mkdir()
    (modules / "inherited_cases.py").write_text(
        "from unittest import TestCase\n\n"
        "class InheritedCheck(TestCase):\n"
        "    def test_scalar_round_trip(self):\n"
        "        self.assertEqual(int(str(42)), 42)\n"
    )
    module = "tests/test_types.py"
    (tmp_path / module).write_text(
        "import inherited_cases\n\n"
        "class TestNativeInherited(inherited_cases.InheritedCheck):\n"
        "    pass\n"
    )
    report, junit = tmp_path / "partition.json", tmp_path / "partition.xml"
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            module,
            "-q",
            "-p",
            "tools.pytest_partition",
            "--partition-index",
            str(plan.owners[module]),
            "--partition-revision",
            revision,
            "--partition-report",
            str(report),
            "--partition-timings",
            str(snapshot),
            "--partition-plan",
            str(plan_path),
            "--junitxml",
            str(junit),
            "-o",
            "junit_family=xunit1",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    native = json.loads(report.read_text())
    selected = ("tests/test_types.py::TestNativeInherited::test_scalar_round_trip",)
    assert tuple(native["selected"]) == selected
    locations = {
        row["nodeid"]: row["location"]
        for row in native["results"]
        if row["phase"] == "teardown"
    }
    assert locations == {selected[0]: "tests/inherited_cases.py"}
    xml = ElementTree.parse(junit)
    case = next(xml.iter("testcase"))
    assert case.attrib["file"] == locations[selected[0]]
    assert junit_case_timings(junit, selected, case_locations=locations) == {
        selected[0]: float(case.attrib["time"])
    }
    case.set("file", module)
    xml.write(junit, encoding="unicode")
    with pytest.raises(ValueError, match="case identity differs"):
        junit_case_timings(junit, selected, case_locations=locations)


@pytest.fixture(scope="module")
def native_artifacts(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, Path]:
    """Generate every declared partial worker and actual incompatible coverage."""
    root = tmp_path_factory.mktemp("native-indexed-coverage")
    bundles = root / "bundles"
    bundles.mkdir()
    lane = ".".join(platform.python_version().split(".")[:2])
    hints = json.loads(COLD_SNAPSHOT)
    hints["source_revision"] = "a" * 40
    for version in hints["lanes"]:
        hints["lanes"][version] = {"tests/test_types.py": 1.0}
    snapshot = root / "snapshot.json"
    snapshot.write_text(json.dumps(hints))
    branch_config = root / "branch.ini"
    line_config = root / "line.ini"
    branch_config.write_text("[run]\nbranch = true\n")
    line_config.write_text("[run]\nbranch = false\n")
    env = dict(os.environ)
    env.pop("COVERAGE_PROCESS_START", None)
    for index in range(load_ci_workflow_policy().partitions):
        bundle = bundles / f"test-partition-{lane}-{index}"
        bundle.mkdir()
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "coverage",
                "run",
                "--rcfile=" + str(branch_config),
                "--data-file=" + str(bundle / ".coverage.native"),
                "--parallel-mode",
                "--include=" + str(ROOT / "src/director_ai/core/types.py"),
                "-m",
                "pytest",
                "tests/test_types.py",
                "-q",
                "-p",
                "tools.pytest_partition",
                "--partition-index",
                str(index),
                "--partition-report",
                str(bundle / "partition.json"),
                "--partition-revision",
                "b" * 40,
                "--partition-timings",
                str(snapshot),
                "--junitxml",
                str(bundle / "partition.xml"),
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert (result.returncode == 0) == (index == 0), result.stdout + result.stderr
    line_data, empty_data = root / ".coverage.lines", root / ".coverage.unmeasured"
    commands = [
        [
            "--rcfile=" + str(line_config),
            "--data-file=" + str(line_data),
            "--include=" + str(ROOT / "src/director_ai/core/types.py"),
            "-m",
            "pytest",
            "tests/test_types.py",
            "-q",
        ],
        [
            "--rcfile=" + str(branch_config),
            "--data-file=" + str(empty_data),
            "--include=" + str(ROOT / "src/director_ai/core/types.py"),
            "-m",
            "json.tool",
            str(snapshot),
        ],
    ]
    for arguments in commands:
        result = subprocess.run(
            [sys.executable, "-m", "coverage", "run", *arguments],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    return bundles, line_data, empty_data


def test_actual_layout_is_readable_without_accepting_partial_execution(
    tmp_path: Path, native_artifacts: tuple[Path, Path, Path]
) -> None:
    """Require every real artifact; readable coverage alone cannot qualify partial tests."""
    root, _, _ = native_artifacts
    before = {
        p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }
    lane = ".".join(platform.python_version().split(".")[:2])
    count = load_ci_workflow_policy().partitions
    reports = partition_artifact_reports(root, lane, count)
    assert [json.loads(p.read_text())["index"] for p in reports] == list(range(count))
    assert sum(json.loads(p.read_text())["exit_code"] == 0 for p in reports) == 1
    assert all(
        json.loads(p.read_text())["targets"] == ["tests/test_types.py"] for p in reports
    )
    assert {
        p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()
    } == before
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.aggregate_test_partitions",
            "--input",
            str(root),
            "--revision",
            "b" * 40,
            "--python-version",
            lane,
            "--output",
            str(tmp_path / "complete.json"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert not (tmp_path / "complete.json").exists()


@pytest.mark.parametrize(
    "mutation",
    [
        "missing-directory",
        "missing-last-directory",
        "extra-directory",
        "bundle-link",
        "bundle-file",
        "report-missing",
        "report-link",
        "report-empty",
        "junit-missing",
        "report-array",
        "wrong-index",
        "boolean-index",
        "coverage-missing",
        "coverage-link",
        "coverage-directory",
        "coverage-empty",
        "coverage-corrupt",
        "coverage-lines",
        "coverage-unmeasured",
    ],
)
def test_missing_wrong_or_unusable_native_coverage_cannot_be_combined(
    tmp_path: Path, native_artifacts: tuple[Path, Path, Path], mutation: str
) -> None:
    """Mutate copies of actual native outputs; every invalid indexed input must refuse."""
    original, line_data, empty_data = native_artifacts
    root = tmp_path / "bundles"
    shutil.copytree(original, root)
    lane = ".".join(platform.python_version().split(".")[:2])
    index = (
        load_ci_workflow_policy().partitions - 1
        if mutation == "missing-last-directory"
        else 0
    )
    bundle = root / f"test-partition-{lane}-{index}"
    report = bundle / "partition.json"
    coverage_file = next(bundle.glob(".coverage.*"))
    if mutation in {"missing-directory", "missing-last-directory"}:
        bundle.rename(tmp_path / "retained-bundle")
    elif mutation == "extra-directory":
        (root / "unindexed-extra").mkdir()
    elif mutation in {"bundle-link", "bundle-file"}:
        target = tmp_path / "retained-bundle"
        bundle.rename(target)
        if mutation == "bundle-link":
            bundle.symlink_to(target, target_is_directory=True)
        else:
            bundle.write_bytes(b"not a directory")
    elif mutation in {"report-missing", "report-link", "report-empty", "junit-missing"}:
        path = bundle / "partition.xml" if mutation == "junit-missing" else report
        target = tmp_path / "retained-report"
        path.rename(target)
        if mutation == "report-link":
            path.symlink_to(target)
        elif mutation == "report-empty":
            path.write_bytes(b"")
    elif mutation in {"wrong-index", "boolean-index", "report-array"}:
        value = json.loads(report.read_text())
        value["index"] = True if mutation == "boolean-index" else 1
        report.write_text(json.dumps([] if mutation == "report-array" else value))
    else:
        retained = tmp_path / "retained-coverage"
        coverage_file.rename(retained)
        if mutation == "coverage-link":
            coverage_file.symlink_to(retained)
        elif mutation == "coverage-directory":
            coverage_file.mkdir()
        elif mutation == "coverage-empty":
            coverage_file.write_bytes(b"")
        elif mutation == "coverage-corrupt":
            coverage_file.write_bytes(b"not a native coverage database")
        elif mutation == "coverage-lines":
            shutil.copyfile(line_data, coverage_file)
        elif mutation == "coverage-unmeasured":
            shutil.copyfile(empty_data, coverage_file)
    with pytest.raises(ValueError):
        partition_artifact_reports(root, lane, load_ci_workflow_policy().partitions)


@pytest.mark.parametrize("lane,count", [("3.14", 8), ("3.12", 0), ("3.12", True)])
def test_unknown_or_nonpositive_artifact_contract_is_refused(
    native_artifacts: tuple[Path, Path, Path], lane: str, count: int
) -> None:
    """An invalid artifact contract cannot admit a reduced native input set."""
    root, _, _ = native_artifacts
    with pytest.raises(ValueError):
        partition_artifact_reports(root, lane, count)

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — indexed native pytest coverage artifacts
"""Require every indexed coverage bundle before complete-run semantic verification."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from xml.parsers import expat

from coverage import CoverageData
from coverage.exceptions import CoverageException

from tools.ci_workflow_inventory import object_mapping
from tools.pytest_partition_timings import PYTHON_LANES


def junit_case_timings(
    path: Path,
    selected: tuple[str, ...],
    collection_skips: tuple[str, ...] = (),
    *,
    case_locations: Mapping[str, str] | None = None,
) -> dict[str, float]:
    """Bind native JUnit durations to the worker's actual pytest cases.

    Parameters
    ----------
    path : Path
        Native JUnit report for the selected worker.
    selected : tuple of str
        Exact identities of the cases assigned to the worker.
    collection_skips : tuple of str
        Expected paths of modules skipped during native collection.
    case_locations : Mapping of str to str or None
        Source locations from the native teardown reports. Legacy reports
        use the module path in the selected case identity.

    Returns
    -------
    dict of str to float
        One finite execution duration for each selected case.

    Raises
    ------
    ValueError
        If the native report differs from the worker evidence.
    OSError
        If the JUnit report cannot be opened.
    """
    locations = {} if case_locations is None else case_locations
    case_tags = ["testsuites", "testsuite", "testcase"]
    tags: list[str] = []
    durations: dict[str, float] = {}
    remaining_skips = set(collection_skips)
    case: dict[str, str] = {}
    nodeid: str | None = None
    collection_skip = False

    def reject_doctype(*_args: object) -> None:
        """Refuse declarations before expanding any XML entities."""
        raise ValueError("JUnit document type declarations are not accepted")

    def start(tag: str, attrs: dict[str, str]) -> None:
        """Track native cases and their exact ID property."""
        nonlocal case, nodeid, collection_skip
        tags.append(tag)
        if tag == "testcase":
            if tags != case_tags:
                raise ValueError("JUnit testcase is outside the native suite")
            case, nodeid = attrs, None
            collection_skip = False
        elif tags == [*case_tags, "properties", "property"]:
            if attrs.get("name") != "director-nodeid":
                return
            if nodeid is not None:
                raise ValueError("JUnit case has repeated native identity")
            nodeid = attrs["value"]
        elif tags == [*case_tags, "skipped"]:
            collection_skip = attrs == {"message": "collection skipped"}
        elif tags[:3] == case_tags and tag in {
            "error",
            "failure",
        }:
            raise ValueError("JUnit records a failed native case")

    def end(_tag: str) -> None:
        """Accept each case once with a finite duration from its XML record."""
        if tags == case_tags:
            file = case.get("file", "")
            seconds = float(case["time"])
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError("JUnit case duration must be finite and nonnegative")
            if collection_skip:
                if nodeid is not None or file not in remaining_skips:
                    raise ValueError(
                        "JUnit collection skip differs from the native report"
                    )
                remaining_skips.remove(file)
            else:
                if (
                    not nodeid
                    or nodeid in durations
                    or locations.get(nodeid, nodeid.split("::", maxsplit=1)[0]) != file
                ):
                    raise ValueError("JUnit native case identity differs")
                durations[nodeid] = seconds
        tags.pop()

    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler = reject_doctype
    parser.StartElementHandler = start
    parser.EndElementHandler = end
    try:
        with path.open("rb") as stream:
            parser.ParseFile(stream)
    except expat.ExpatError as exc:
        raise ValueError("JUnit is unreadable") from exc
    if remaining_skips:
        raise ValueError("JUnit omits native collection skips")
    if not selected or set(durations) != set(selected):
        raise ValueError("JUnit cases differ from the native selected cases")
    return durations


def partition_artifact_reports(
    directory: Path, python_version: str, count: int
) -> list[Path]:
    """Validate indexed native coverage inputs without accepting test outcomes.

    Parameters
    ----------
    directory : Path
        Fresh download root containing exactly one artifact per expected worker.
    python_version : str
        Supported Python major.minor lane.
    count : int
        Positive number of mandatory workers.

    Returns
    -------
    list of Path
        Indexed native JSON reports, ready for the strict complete-run verifier.
        Readable artifacts alone never prove successful or complete execution.

    Raises
    ------
    ValueError, KeyError, OSError
        If an indexed artifact, report, JUnit or native branch database is absent,
        unexpected, misidentified, empty, unreadable or contains no measured arcs.
    """
    if python_version not in PYTHON_LANES or type(count) is not int or count <= 0:
        raise ValueError("A supported lane and positive worker count are required")
    bundles = [directory / f"test-partition-{python_version}-{i}" for i in range(count)]
    if set(directory.iterdir()) != set(bundles):
        raise ValueError("Every exact indexed native artifact directory is required")
    reports: list[Path] = []
    for index, bundle in enumerate(bundles):
        if bundle.is_symlink() or not bundle.is_dir():
            raise ValueError("An indexed native artifact must be a real directory")
        report = bundle / "partition.json"
        for required in (report, bundle / "partition.xml"):
            if (
                required.is_symlink()
                or not required.is_file()
                or not required.stat().st_size
            ):
                raise ValueError("Every native report and JUnit artifact is required")
        value: object = json.loads(report.read_bytes())
        identity = object_mapping(value)["index"]
        if type(identity) is not int or identity != index:
            raise ValueError("Native report index differs from its artifact directory")
        databases = sorted(bundle.glob(".coverage.*"))
        if not databases:
            raise ValueError("Every indexed worker requires native coverage data")
        for path in databases:
            if path.is_symlink() or not path.is_file() or not path.stat().st_size:
                raise ValueError(
                    "Native coverage input must be a nonempty regular file"
                )
            try:
                data = CoverageData(basename=str(path))
                data.read()
                if not data.has_arcs() or not any(
                    data.arcs(filename) for filename in data.measured_files()
                ):
                    raise ValueError(
                        "Native coverage must contain measured branch arcs"
                    )
            except CoverageException as exc:
                raise ValueError("Native coverage data is unreadable") from exc
        reports.append(report)
    return reports

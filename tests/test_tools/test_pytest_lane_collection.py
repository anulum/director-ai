# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — pytest lane collection command tests
"""Exercise the lane check inside real pytest processes with tracked test files."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools.ci_workflow_inventory import load_ci_workflow_policy
from tools.pytest_partition_schedule import partition_for_nodeid

ROOT = Path(__file__).resolve().parents[2]

NATIVE_TEST = "def test_native():\n    assert 1 + 2 == 3\n"
OPTIONAL_TEST = (
    "import pytest\npytest.importorskip('director_collection_missing_optional')\n"
    + NATIVE_TEST
)


@pytest.fixture
def lane_checkout(tmp_path: Path) -> Path:
    """Make a Git checkout with tracked cases under their real lane roots."""
    files = {
        "tests/test_first.py": NATIVE_TEST,
        "tests/test_optional.py": OPTIONAL_TEST,
        "tools/run_training_standalone_tests/test_entrypoint.py": NATIVE_TEST,
        "packages/director-ai-lite/tests/test_lite.py": NATIVE_TEST,
    }
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "--", *files], cwd=tmp_path, check=True)
    optionals = tmp_path / "packages/director-ai-lite/pyproject.toml"
    optionals.write_text("[tool.pytest.ini_options]\n")
    return tmp_path


def _pytest(
    checkout: Path, *args: str, addopts: str = ""
) -> subprocess.CompletedProcess[str]:
    """Run the shipping plugin in the requested native pytest invocation."""
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "tools.pytest_lane_collection",
            "-q",
            *args,
        ],
        cwd=checkout,
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT),
            "PYTEST_ADDOPTS": addopts,
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        },
        capture_output=True,
        text=True,
        check=False,
    )


def test_python_lane_counts_explicit_optional_module_result(
    lane_checkout: Path,
) -> None:
    """Distinguish a native module skip from a test file pytest never encounters."""
    result = _pytest(lane_checkout, "tests", "--collection-lane=python")
    assert result.returncode == 0, result.stderr
    assert "1 passed, 1 skipped" in result.stdout


@pytest.mark.parametrize("file_name", ["test_first.py", "test_optional.py"])
def test_environment_cannot_hide_a_tracked_test_file(
    lane_checkout: Path, file_name: str
) -> None:
    """Refuse a real omission through the inherited pytest CLI options."""
    result = _pytest(
        lane_checkout,
        "tests",
        "--collection-lane=python",
        addopts=f"--ignore=tests/{file_name}",
    )
    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert f"missing=['tests/{file_name}']" in result.stderr


def test_deselection_after_import_cannot_hide_a_whole_file(lane_checkout: Path) -> None:
    """Compare selected collection items after ordinary pytest deselection."""
    result = _pytest(
        lane_checkout,
        "tests",
        "--collection-lane=python",
        "--deselect=tests/test_first.py::test_native",
    )
    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert "missing=['tests/test_first.py']" in result.stderr


def test_untracked_test_file_refuses_the_lane(lane_checkout: Path) -> None:
    """Detect a new file that will not exist when another runner checks out Git."""
    (lane_checkout / "tests/test_extra.py").write_text(NATIVE_TEST)
    result = _pytest(lane_checkout, "tests", "--collection-lane=python")
    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert "unexpected=['tests/test_extra.py']" in result.stderr


def test_lite_package_uses_git_inventory_from_its_nested_config(
    lane_checkout: Path,
) -> None:
    """Find the repository inventory from the standalone package root."""
    result = _pytest(
        lane_checkout / "packages/director-ai-lite",
        "tests",
        "--collection-lane=lite",
    )
    assert result.returncode == 0, result.stderr
    assert "1 passed" in result.stdout


def test_training_lane_owns_only_the_standalone_directory(lane_checkout: Path) -> None:
    """Allow the extras job to rerun covered Python tests alongside its own."""
    result = _pytest(
        lane_checkout,
        "tests/test_first.py",
        "tools/run_training_standalone_tests",
        "--collection-lane=training",
    )
    assert result.returncode == 0, result.stderr
    assert "2 passed" in result.stdout
    missing = _pytest(
        lane_checkout, "tests/test_first.py", "--collection-lane=training"
    )
    assert missing.returncode == pytest.ExitCode.USAGE_ERROR
    assert (
        "missing=['tools/run_training_standalone_tests/test_entrypoint.py']"
        in missing.stderr
    )


def test_unpopulated_lane_refuses_an_empty_git_contract(lane_checkout: Path) -> None:
    """Reject a configured lane with no files owned by its tracked roots."""
    result = _pytest(lane_checkout, "tests", "--collection-lane=lean")
    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert "expected=0" in result.stderr


def test_loading_the_plugin_without_a_lane_leaves_pytest_normal(
    lane_checkout: Path,
) -> None:
    """Allow a plain invocation to collect its explicitly named test file."""
    result = _pytest(lane_checkout, "tests/test_first.py")
    assert result.returncode == 0, result.stderr
    assert "1 passed" in result.stdout


def test_partition_still_checks_files_assigned_to_other_workers(
    lane_checkout: Path,
) -> None:
    """Check the complete collection before the real partition plugin selects."""
    other = "tests/test_each_worker.py"
    (lane_checkout / other).write_text(NATIVE_TEST)
    subprocess.run(["git", "add", "--", other], cwd=lane_checkout, check=True)
    nodeid = "tests/test_first.py::test_native"
    policy = load_ci_workflow_policy()
    index = partition_for_nodeid(nodeid, policy.partitions, policy.rows_per_task)
    assert index != partition_for_nodeid(
        f"{other}::test_native", policy.partitions, policy.rows_per_task
    )
    report = lane_checkout / "partition.json"
    result = _pytest(
        lane_checkout,
        "tests",
        "--collection-lane=python",
        "-p",
        "tools.pytest_partition",
        "--partition-index",
        str(index),
        "--partition-report",
        str(report),
        "--partition-revision",
        "1" * 40,
    )
    assert result.returncode == 0, result.stderr
    evidence = json.loads(report.read_text())
    assert evidence["collected"] == [f"{other}::test_native", nodeid]
    assert evidence["selected"] == [nodeid]


def test_collection_import_error_keeps_its_original_diagnostic(
    lane_checkout: Path,
) -> None:
    """Leave a failed native collection visible rather than masking its cause."""
    (lane_checkout / "tests/test_first.py").write_text(
        'raise RuntimeError("native test import error")\n'
    )
    result = _pytest(lane_checkout, "tests", "--collection-lane=python")
    assert result.returncode == pytest.ExitCode.INTERRUPTED
    assert "RuntimeError: native test import error" in result.stdout
    assert "Test file inventory differs" not in result.stderr

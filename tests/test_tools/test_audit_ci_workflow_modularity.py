# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — native workflow ownership and graph refusals
"""Audit actual repository workflows and deliberate drift in their real bytes."""

import itertools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tools.audit_ci_workflow_modularity import (
    audit_ci_workflow_modularity,
    read_workflow,
)
from tools.ci_workflow_inventory import (
    POLICY_PATH,
    ROOT,
    ci_workflow_paths,
    load_ci_workflow_policy,
    object_mapping,
    string_tuple,
)


def test_actual_distributed_workflows_have_complete_ownership() -> None:
    """Audit the shipping coordinator, every actual owner and all native inputs."""
    assert audit_ci_workflow_modularity() == []


def test_main_timing_cache_waits_for_both_required_checks() -> None:
    """Keep the cache writer behind the complete matrix and bind the timing artifact."""
    jobs = object_mapping(read_workflow(ROOT / ".github/workflows/ci.yml")["jobs"])
    gate = object_mapping(jobs["ci-gate"])
    matrix = object_mapping(object_mapping(gate["strategy"])["matrix"])
    assert matrix["check"] == list(load_ci_workflow_policy().checks)
    writer = object_mapping(jobs["retain-test-timings"])
    assert writer["needs"] == ["ci-gate", "python"]
    assert writer["if"] == (
        "always() && needs.python.result == 'success' && github.event_name == 'push' && "
        "github.ref == 'refs/heads/main' && "
        "needs.python.outputs.timing-artifact-id != ''"
    )
    steps = writer["steps"]
    assert isinstance(steps, list) and len(steps) == 2
    download, save = (object_mapping(step) for step in steps)
    assert str(download["uses"]).startswith("actions/download-artifact@")
    assert object_mapping(download["with"]) == {
        "artifact-ids": "${{ needs.python.outputs.timing-artifact-id }}",
        "path": "${{ runner.temp }}/director-test-timings",
    }
    assert str(save["uses"]).startswith("actions/cache/save@")
    assert object_mapping(save["with"]) == {
        "path": "${{ runner.temp }}/director-test-timings/snapshot.json",
        "key": (
            "${{ github.repository }}-director-pytest-junit-timings-v2-"
            "${{ github.run_id }}-${{ github.run_attempt }}"
        ),
    }


@pytest.mark.parametrize(
    "category", ["sbom", "fuzz", "benchmark", "runtime", "quality"]
)
def test_independent_validation_does_not_wait_for_model_tests(category: str) -> None:
    """Keep independent checks concurrent and required by the final native gate.

    Parameters
    ----------
    category : str
        Native validation owner that builds from the checked-out source.
    """
    callers = object_mapping(read_workflow(ROOT / ".github/workflows/ci.yml")["jobs"])
    assert "needs" not in object_mapping(callers[category])
    policy = load_ci_workflow_policy()
    owner = {item.identity: item for item in policy.categories}[category]
    assert owner.caller_needs == ()
    assert all(policy.dependencies[job] == () for job in owner.jobs)
    assert category in string_tuple(object_mapping(callers["ci-gate"])["needs"])


@pytest.mark.parametrize(
    "outcomes",
    list(itertools.product(("success", "failure", "skipped", "cancelled"), repeat=4)),
)
def test_actual_native_aggregate_guard_requires_every_success(
    outcomes: tuple[str, str, str, str],
) -> None:
    """Execute the shipping shell guard for every mandatory prerequisite outcome."""
    source = read_workflow(ROOT / ".github/workflows/ci-python.yml")
    job = object_mapping(object_mapping(source["jobs"])["test"])
    assert job["if"] == "always()"
    assert job["needs"] == [
        "test-timing-baseline",
        "test-partitions",
        "go-quality-parser",
        "gateway-go",
    ]
    steps = job["steps"]
    assert isinstance(steps, list)
    step = object_mapping(steps[0])
    script = step["run"]
    assert isinstance(script, str)
    keys = (
        "TIMING_BASELINE_RESULT",
        "PARTITION_RESULT",
        "NATIVE_GO_RESULT",
        "GATEWAY_GO_RESULT",
    )
    assert set(object_mapping(step["env"])) == set(keys)
    result = subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=ROOT,
        env={**os.environ, **dict(zip(keys, outcomes, strict=True))},
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode == 0) == all(value == "success" for value in outcomes)


@pytest.mark.parametrize(
    ("quality", "passed", "icon"),
    [
        ("success", "true", "✅"),
        ("failure", "false", "❌"),
        ("cancelled", "false", "⏹️"),
        ("skipped", "false", "⏭️"),
        ("", "false", "❓"),
    ],
)
def test_actual_notification_requires_native_quality_success(
    quality: str, passed: str, icon: str, tmp_path: Path
) -> None:
    """Require the real native quality result in the main branch notification.

    Parameters
    ----------
    quality : str
        Required quality job outcome supplied to the reusable workflow.
    passed : str
        Overall status expected in the notification output.
    icon : str
        Display symbol expected for the quality job outcome.
    tmp_path : Path
        Isolated destination for the GitHub Actions step outputs.
    """
    workflows = ROOT / ".github/workflows"
    callers = object_mapping(read_workflow(workflows / "ci.yml")["jobs"])
    caller = object_mapping(callers["notify"])
    assert "quality" in string_tuple(caller["needs"])
    result_input = object_mapping(caller["with"])["results"]
    assert isinstance(result_input, str)
    assert object_mapping(json.loads(result_input))["quality"] == (
        "${{ needs.quality.result }}"
    )
    notification = object_mapping(read_workflow(workflows / "ci-notify.yml")["jobs"])
    steps = object_mapping(notification["discord-notify"])["steps"]
    assert isinstance(steps, list)
    output = tmp_path / "step-output"
    for raw in steps[:2]:
        step = object_mapping(raw)
        names = object_mapping(step["env"])
        assert names["QUALITY"] == "${{ fromJSON(inputs.results).quality }}"
        script = step["run"]
        assert isinstance(script, str)
        env = dict.fromkeys(names, "success")
        env.update(QUALITY=quality, TEST_EXTRAS="skipped", GITHUB_OUTPUT=str(output))
        subprocess.run(
            ["bash", "-e", "-c", script],
            cwd=ROOT,
            env={**os.environ, **env},
            check=True,
            timeout=10,
        )
    overall, summary = output.read_text(encoding="utf-8").splitlines()
    assert overall == f"passed={passed}"
    assert summary.endswith(f"{icon} quality")


@pytest.mark.parametrize(
    "path,before,after",
    [
        (".github/workflows/ci.yml", "needs: [static, lite", "needs: [lite"),
        (
            ".github/workflows/ci.yml",
            "  retain-test-timings:\n",
            "  unrelated-coordinator-job:\n",
        ),
        (".github/workflows/ci.yml", "needs: [ci-gate, python]", "needs: [python]"),
        (
            ".github/workflows/ci.yml",
            "needs.python.result == 'success' && github.event_name",
            "needs.python.result != 'failure' && github.event_name",
        ),
        (
            ".github/workflows/ci-python.yml",
            "coverage report --fail-under=97",
            "coverage report --fail-under=96",
        ),
        (".github/workflows/ci-extras.yml", "test-extras:", "unowned-extra:"),
        (".github/workflows/ci-runtime.yml", "contents: read", "contents: write"),
        (
            ".github/workflows/ci-static.yml",
            "value: ${{ jobs.static-results.outputs.lint }}",
            "value: success",
        ),
        (
            ".github/workflows/ci-security.yml",
            "value: ${{ jobs.security-results.outputs.sast }}",
            "value: success",
        ),
        (".github/workflows/ci.yml", "name: CI\n", "name: CI\nrun-name: other\n"),
        (".github/workflows/ci.yml", "branches: [main]", "branches: [other]"),
        (".github/workflows/ci.yml", "contents: read", "contents: write"),
        (
            ".github/workflows/ci.yml",
            "cancel-in-progress: true",
            "cancel-in-progress: false",
        ),
        (
            ".github/workflows/ci.yml",
            "uses: ./.github/workflows/ci-lite.yml",
            "uses: other/repo/.github/workflows/ci.yml@main",
        ),
        (".github/workflows/ci.yml", "  lite:\n", "  lite:\n    needs: [static]\n"),
        (".github/workflows/ci.yml", "  sbom:\n", "  sbom:\n    needs: [python]\n"),
        (".github/workflows/ci.yml", "  fuzz:\n", "  fuzz:\n    needs: [python]\n"),
        (
            ".github/workflows/ci.yml",
            "  benchmark:\n",
            "  benchmark:\n    needs: [python]\n",
        ),
        (
            ".github/workflows/ci.yml",
            "  runtime:\n",
            "  runtime:\n    needs: [python]\n",
        ),
        (".github/workflows/ci.yml", "  lite:\n", "  lite:\n    if: false\n"),
        (".github/workflows/ci.yml", "  lite:\n", "  lite:\n    secrets: inherit\n"),
        (
            ".github/workflows/ci.yml",
            "  lite:\n",
            "  lite:\n    with: {unexpected: value}\n",
        ),
        (
            ".github/workflows/ci-lite.yml",
            "name: CI lite\n",
            "name: CI lite\nrun-name: other\n",
        ),
        (
            ".github/workflows/ci-lite.yml",
            "  workflow_call:\n",
            "  workflow_call:\n  push:\n",
        ),
        (
            ".github/workflows/ci-lite.yml",
            "  workflow_call:\n",
            "  workflow_call:\n    secrets: {TOKEN: {required: true}}\n",
        ),
        (
            ".github/workflows/ci-lite.yml",
            "  workflow_call:\n",
            "  workflow_call:\n    inputs: {unexpected: {type: string}}\n",
        ),
        (
            ".github/workflows/ci-lite.yml",
            "  workflow_call:\n",
            "  workflow_call:\n    unexpected: value\n",
        ),
        (
            ".github/workflows/ci-lite.yml",
            'CARGO_NET_RETRY: "10"',
            'CARGO_NET_RETRY: "1"',
        ),
        (
            ".github/workflows/ci-lite.yml",
            "    steps:\n",
            "    needs: [lint]\n    steps:\n",
        ),
        (
            ".github/workflows/ci-lite.yml",
            "    steps:\n",
            "    uses: invalid\n    steps:\n",
        ),
        (
            ".github/workflows/ci-lite.yml",
            "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1",
            "actions/checkout@main",
        ),
        (
            ".github/workflows/ci.yml",
            'check: ["Test (Python 3.11)", "Lint & Format"]',
            'check: ["Other"]',
        ),
        (
            ".github/workflows/ci.yml",
            "CI_EVENT: ${{ github.event_name }}",
            "CI_EVENT: push",
        ),
        (
            ".github/workflows/ci-python.yml",
            "partition: ${{ fromJSON(needs.test-timing-baseline.outputs.partitions) }}",
            "partition: [0, 1, 2]",
        ),
        ("tools/ci_workflow_policy.toml", '"sbom" = []', '"sbom" = ["unknown"]'),
        (
            "tools/ci_workflow_policy.toml",
            'jobs = ["sbom"]\ncaller_needs = []',
            'jobs = ["sbom"]\ncaller_needs = ["python"]',
        ),
        ("tools/ci_workflow_policy.toml", "skip_events = []", 'skip_events = ["push"]'),
        ("tools/ci_workflow_policy.toml", "reusable_count = 20", "reusable_count = 50"),
        (
            "tools/ci_workflow_policy.toml",
            "reusable_lines = 1000",
            "reusable_lines = 1",
        ),
        (
            "tools/ci_workflow_policy.toml",
            "coordinator_bytes = 20000",
            "coordinator_bytes = 1",
        ),
    ],
)
def test_real_native_workflow_drift_is_refused(
    tmp_path: Path,
    path: str,
    before: str,
    after: str,
) -> None:
    """Refuse omitted categories, weakened coverage, unowned jobs and privileges.

    Parameters
    ----------
    tmp_path : Path
        Isolated copy of the actual native workflow surfaces.
    path, before, after : str
        Exact real YAML bytes and the incompatible alteration under test.
    """
    for source in (
        *ci_workflow_paths(),
        ROOT / POLICY_PATH,
        ROOT / "benchmarks/halueval_ci_inputs.tsv",
    ):
        target = tmp_path / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    target = tmp_path / path
    original = target.read_text()
    assert before in original
    target.write_text(original.replace(before, after, 1))
    try:
        violations = audit_ci_workflow_modularity(tmp_path)
    except (ValueError, KeyError):
        return
    assert violations


def test_duplicate_yaml_mapping_members_are_refused(tmp_path: Path) -> None:
    """A repeated gate or job cannot hide behind the YAML parser's last value."""
    path = tmp_path / "duplicate.yml"
    path.write_text("jobs:\n  gate: {}\n  gate: {}\n")
    with pytest.raises(ValueError, match="repeated"):
        read_workflow(path)


def test_an_unowned_actual_ci_workflow_is_refused(tmp_path: Path) -> None:
    """An extra executable CI workflow cannot escape the declared owner inventory."""
    for source in (
        *ci_workflow_paths(),
        ROOT / POLICY_PATH,
        ROOT / "benchmarks/halueval_ci_inputs.tsv",
    ):
        target = tmp_path / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    shutil.copyfile(
        tmp_path / ".github/workflows/ci-lite.yml",
        tmp_path / ".github/workflows/ci-undeclared.yml",
    )
    assert "CI workflow files differ from the exclusive ownership inventory" in (
        audit_ci_workflow_modularity(tmp_path)
    )


@pytest.mark.parametrize("source", ["jobs: [", "[not, a, mapping]"])
def test_malformed_native_yaml_is_refused(tmp_path: Path, source: str) -> None:
    """The public reader refuses invalid syntax and nonmapping native documents."""
    path = tmp_path / "workflow.yml"
    path.write_text(source)
    with pytest.raises(ValueError):
        read_workflow(path)


@pytest.mark.parametrize("valid", [True, False])
def test_public_workflow_audit_cli_uses_the_selected_checkout(
    tmp_path: Path, valid: bool
) -> None:
    """Run the real CLI against the shipping checkout or a missing contract."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.audit_ci_workflow_modularity",
            "--root",
            str(ROOT if valid else tmp_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == (0 if valid else 1), result.stdout + result.stderr
    assert ("contracts verified" if valid else "refused") in result.stdout

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — the python-types canary run
"""Run the python-types canary through the profile's own analysis.

The analysis refuses every interpreter but the pinned build, so the runs that
reach it go through ``DIRECTOR_QUALITY_PYTHON``; the checks made before it,
and the refusal of the lane's own interpreter, run in process.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from identify.identify import tags_from_path

from tests.quality_ratchet_python_support import quality_python
from tests.test_quality_ratchet_walk import commit, git
from tests.test_quality_ratchet_walk import repo as repo
from tools.quality_ratchet_baseline import BASELINE_PATH
from tools.quality_ratchet_canaries import CANARY_ROOT, fixture_digest, fixture_paths
from tools.quality_ratchet_inventory import python_sources
from tools.quality_ratchet_python_engine import PYTHON_ARTEFACTS
from tools.quality_ratchet_typing_canary import enabled_rules, typing_canary_findings

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = f"{CANARY_ROOT}/python-types"
PATHS = (f"{FIXTURE}/canary.py.txt",)
BASELINE = json.loads((ROOT / BASELINE_PATH).read_text(encoding="utf-8"))
CODES = tuple(
    sorted(
        {
            finding["rule"]
            for finding in BASELINE["profiles"]["python-types"]["findings"]
        }
    )
)


def run_quality(code: str, *arguments: str) -> object:
    """Run Python code under the pinned interpreter and decode its JSON output.

    Parameters
    ----------
    code : str
        The program, which prints one JSON document.
    *arguments : str
        Its arguments.

    Returns
    -------
    object
        The decoded output.
    """
    result = subprocess.run(
        [quality_python(), "-B", "-c", code, *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_the_fixture_is_one_file_no_profile_reads(repo: Path) -> None:
    """Keep the fixture out of every inventory and every committed baseline."""
    assert fixture_paths(ROOT, "python-types") == PATHS
    assert not [path for path in python_sources(ROOT) if path.startswith(CANARY_ROOT)]
    for name, profile in BASELINE["profiles"].items():
        listed = [*profile["sources"], *(f["path"] for f in profile["findings"])]
        assert not [path for path in listed if path.startswith(CANARY_ROOT)], name
    commit(repo, {path: (ROOT / path).read_bytes() for path in PATHS}, "fixture")
    assert fixture_digest(repo, "python-types") == fixture_digest(ROOT, "python-types")


def test_no_python_hook_reads_the_fixture() -> None:
    """Keep the fixture away from the hooks that read Python.

    The ruff hooks take files that identify tags python, pyi or jupyter, and
    identify tags the fixture as plain text. The generic text hooks
    (whitespace, end of file, merge conflict, file size and typos) read it as
    text and interpret no type comment.
    """
    tags = tags_from_path(str(ROOT / PATHS[0]))
    assert tags == {"file", "non-executable", "plain-text", "text"}
    # The guard of coverage-exclusion justifications reads src/**/*.py only.
    assert not PATHS[0].startswith("src/")
    assert Path(PATHS[0]).suffix != ".py"


MARKER_WORDS = (
    "type: ignore",
    "noqa",
    "nosec",
    "pragma",
    "skipif",
    "mark.skip",
    "xfail",
    "pytest.skip",
    "@ts-ignore",
    "@ts-expect-error",
    "eslint-disable",
    "nolint",
    "#[allow(",
    "pylint: disable",
    "fmt: off",
    "pyright: ignore",
    "no cover",
)
"""The suppression and skip markers of the Tier 0 scan, matched without case."""

SEEDED_MARKER_LINES = [
    (f"{CANARY_ROOT}/python-types/canary.py.txt", 29),
    (f"{CANARY_ROOT}/rust-docs/known-findings.rs.txt", 1),
    (f"{CANARY_ROOT}/typescript-docs/canary.ts", 10),
]
"""The only marker-bearing lines of the canaries: each is a rule's known positive.

``unused-ignore`` fires only on a type comment that suppresses nothing, and
the Rust and TypeScript ``source-directive`` rules each need a directive.
"""


def test_the_seeded_markers_are_the_only_marker_lines_of_the_canaries() -> None:
    """Match the exact marker lines seeded for the three profiles."""
    pattern = re.compile(
        "|".join(re.escape(word).replace(r"\ ", r"\s*") for word in MARKER_WORDS),
        re.IGNORECASE,
    )
    found = [
        (path.relative_to(ROOT).as_posix(), number)
        for path in sorted((ROOT / CANARY_ROOT).rglob("*"))
        if path.is_file()
        for number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        )
        if pattern.search(line)
    ]
    assert found == SEEDED_MARKER_LINES
    seeded = (ROOT / PATHS[0]).read_text(encoding="utf-8").splitlines()[28]
    assert seeded.endswith("  # unused-ignore: suppresses nothing")


def test_the_rules_come_from_the_trusted_base_baseline(repo: Path) -> None:
    """Derive the codes from the base commit, never from a later candidate."""
    first = commit(repo, {BASELINE_PATH: BASELINE}, "baseline")
    assert enabled_rules(repo, first) == CODES
    fewer = json.loads(json.dumps(BASELINE))
    fewer["profiles"]["python-types"]["findings"] = []
    later = commit(repo, {BASELINE_PATH: fewer}, "drop every finding")
    assert enabled_rules(repo, first) == CODES
    with pytest.raises(ValueError, match="python-types baseline has no rule"):
        enabled_rules(repo, later)
    del fewer["profiles"]["python-types"]
    without = commit(repo, {BASELINE_PATH: fewer}, "drop the profile")
    with pytest.raises(ValueError, match="no python-types baseline"):
        enabled_rules(repo, without)
    absent = commit(repo, {BASELINE_PATH: None}, "drop the baseline")
    with pytest.raises(ValueError, match="no python-types baseline"):
        enabled_rules(repo, absent)


@pytest.mark.parametrize("timeout", [0.0, -1.0, float("nan"), float("inf")])
def test_the_run_needs_a_positive_finite_deadline(timeout: float) -> None:
    """Refuse a deadline that cannot bound the run."""
    with pytest.raises(ValueError, match="deadline must be positive and finite"):
        typing_canary_findings(ROOT, sys.executable, "0" * 40, PATHS, timeout=timeout)


@pytest.mark.parametrize(
    "paths",
    [
        (),
        (f"{FIXTURE}/other.py.txt",),
        (*PATHS, f"{FIXTURE}/notes.txt"),
        (f"{FIXTURE}/canary.py",),
    ],
)
def test_the_fixture_must_be_the_one_canary_file(paths: tuple[str, ...]) -> None:
    """Refuse a fixture that is not exactly the one canary file."""
    with pytest.raises(ValueError, match="Invalid python-types canary fixture files"):
        typing_canary_findings(ROOT, sys.executable, "0" * 40, paths, timeout=60)


def test_an_exhausted_deadline_is_refused() -> None:
    """Refuse a run whose deadline passes before the analysis starts."""
    head = git(ROOT, "rev-parse", "HEAD")
    with pytest.raises(ValueError, match="exhausted its whole deadline"):
        typing_canary_findings(ROOT, sys.executable, head, PATHS, timeout=1e-9)


def test_the_lane_interpreter_cannot_run_the_canary() -> None:
    """Refuse by name a canary run by the lane's own setup-python build."""
    head = git(ROOT, "rev-parse", "HEAD")
    with pytest.raises(ValueError, match="The running Python binary differs"):
        typing_canary_findings(ROOT, sys.executable, head, PATHS, timeout=300)


RUN = """
import json, sys
from argparse import Namespace
from pathlib import Path
from tools.quality_ratchet_canaries import run_profile_canaries
run = run_profile_canaries(
    Path.cwd(),
    Namespace(python=sys.executable, base_ref="HEAD", timeout=600.0),
    "python-types",
)
print(json.dumps({
    "rules": run.enabled_rules,
    "fixture": run.fixture_digest,
    "platform": run.platform,
    "engine": run.engine_digest,
    "paths": sorted({k.path for k in run.findings}),
    "cells": sorted({str(k.cell) for k in run.findings}),
    "keys": [[k.rule, k.line, k.column] for k in run.findings],
}))
"""

SEEDED = [
    ["arg-type", 47, 5],
    ["assignment", 24, 14],
    ["attr-defined", 31, 1],
    ["call-arg", 46, 1],
    ["call-overload", 48, 1],
    ["comparison-overlap", 52, 12],
    ["dict-item", 26, 26],
    ["exit-return", 125, 5],
    ["func-returns-value", 59, 10],
    ["has-type", 150, 22],
    ["import-not-found", 21, 1],
    ["import-untyped", 22, 1],
    ["index", 63, 12],
    ["list-item", 25, 21],
    ["method-assign", 135, 5],
    ["misc", 28, 1],
    ["name-defined", 30, 7],
    ["no-any-return", 71, 5],
    ["no-redef", 108, 1],
    ["no-untyped-call", 39, 5],
    ["no-untyped-def", 34, 1],
    ["no-untyped-def", 112, 1],
    ["operator", 67, 20],
    ["override", 144, 5],
    ["return-value", 75, 12],
    ["str-bytes-safe", 79, 12],
    ["type-arg", 82, 25],
    ["type-var", 101, 1],
    ["union-attr", 87, 12],
    ["untyped-decorator", 116, 2],
    ["unused-ignore", 29, None],
    ["var-annotated", 91, 5],
]


def test_the_registered_runner_fires_every_rule_with_the_pinned_engine() -> None:
    """Fire every derived code at its line and column, on the fixture's path."""
    run = run_quality(RUN)
    assert isinstance(run, dict)
    head = git(ROOT, "rev-parse", "HEAD")
    assert run["rules"] == list(enabled_rules(ROOT, head))
    assert {key[0] for key in run["keys"]} == set(run["rules"])
    assert run["keys"] == SEEDED
    assert run["paths"] == list(PATHS)
    assert run["cells"] == ["None"]
    assert run["fixture"] == fixture_digest(ROOT, "python-types")
    assert run["platform"] == "linux-x64"
    assert run["engine"] == PYTHON_ARTEFACTS["linux-x64"]["binary"]


SECOND_SOURCE = """
import json, sys
from pathlib import Path
import tools.quality_ratchet_typing_canary as canary
canary.PYTHON_TYPING_CONFIGURATIONS = (
    *canary.PYTHON_TYPING_CONFIGURATIONS,
    "tools/quality_ratchet_python_engine.py",
)
try:
    canary.typing_canary_findings(
        Path.cwd(), sys.executable, sys.argv[1], (sys.argv[2],), timeout=600.0
    )
except ValueError as error:
    print(json.dumps(str(error)))
else:
    print(json.dumps("accepted"))
"""


def test_an_analysis_of_another_source_is_refused() -> None:
    """Refuse a run whose analysis read a source besides the fixture.

    A configuration list naming a Python file would put a second source into
    the temporary repository; the keys would then not all be the fixture's.
    """
    head = git(ROOT, "rev-parse", "HEAD")
    assert run_quality(SECOND_SOURCE, head, PATHS[0]) == (
        "The python-types canary analysed another source"
    )


WRONG_DIGEST = """
import dataclasses, hashlib, json, sys
from pathlib import Path
import tools.quality_ratchet_typing_canary as canary
real = canary.analyse_python_typing
seen = []
def another_digest(work, python, *, timeout):
    snapshot, platform, engine = real(work, python, timeout=timeout)
    seen.append(sorted(snapshot.sources))
    sources = {path: hashlib.sha256(b"another source").hexdigest() for path in snapshot.sources}
    return dataclasses.replace(snapshot, sources=sources), platform, engine
canary.analyse_python_typing = another_digest
try:
    canary.typing_canary_findings(
        Path.cwd(), sys.executable, sys.argv[1], (sys.argv[2],), timeout=600.0
    )
except ValueError as error:
    print(json.dumps({"paths": seen, "outcome": str(error)}))
else:
    print(json.dumps({"paths": seen, "outcome": "accepted"}))
"""


def test_an_analysis_of_other_bytes_on_the_canary_path_is_refused() -> None:
    """Refuse a run whose analysis read other bytes at the canary's own path.

    The analysis is wrapped to return its real snapshot with the one source,
    ``tests/canary.py``, under another digest. The path alone matches, so only
    the byte half of the check can refuse it.
    """
    head = git(ROOT, "rev-parse", "HEAD")
    assert run_quality(WRONG_DIGEST, head, PATHS[0]) == {
        "paths": [["tests/canary.py"]],
        "outcome": "The python-types canary analysed another source",
    }

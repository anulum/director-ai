# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — benchmark models run repository code only at a commit
"""Benchmark loaders run a model repository's code only at a full commit id.

``trust_remote_code=True`` runs Python from the model repository, and a branch
or tag can move to other code. The HHEM backend of the competitor benchmark
and the Paladin-mini benchmark load such models; they now take the commit from
``--revision`` or from the package's model revision registry, and refuse an
unpinned remote id before anything is downloaded.
"""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

import pytest

from benchmarks import _common, competitor_aggrefact, paladin_mini_aggrefact
from director_ai.core.model_revisions import MODEL_REVISION_REGISTRY

ROOT = Path(__file__).resolve().parents[1]
HHEM = "vectara/hallucination_evaluation_model"
PALADIN = "qualifire/context-grounding-paladin-mini"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every load offline, so nothing here can reach the network."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")


def test_a_registry_pin_is_the_commit() -> None:
    """A pinned remote id runs at its registry commit."""
    model = "lytang/MiniCheck-DeBERTa-v3-Large"
    assert _common.remote_code_revision(model) == MODEL_REVISION_REGISTRY[model]


def test_an_explicit_commit_is_used() -> None:
    """A full commit id given by the caller is used as it is."""
    assert _common.remote_code_revision(HHEM, COMMIT) == COMMIT


def test_a_local_path_needs_no_commit() -> None:
    """A local path is the caller's own code and needs no commit."""
    assert _common.remote_code_revision("./models/hhem") is None


def test_an_unpinned_remote_id_is_refused() -> None:
    """A remote id with no pin and no revision is refused."""
    with pytest.raises(ValueError, match="explicit immutable revision"):
        _common.remote_code_revision(HHEM)


@pytest.mark.parametrize(
    "revision", ["main", "v2.1", COMMIT[:12], COMMIT.upper(), COMMIT + "0"]
)
def test_a_revision_that_is_not_a_full_commit_is_refused(revision: str) -> None:
    """A branch, a tag, a short id or an altered id is refused."""
    with pytest.raises(ValueError, match="full commit id"):
        _common.remote_code_revision(HHEM, revision)


def test_hhem_refuses_an_unpinned_model_before_loading() -> None:
    """The HHEM backend refuses before it imports or downloads anything."""
    with pytest.raises(ValueError, match="explicit immutable revision"):
        competitor_aggrefact.HHEMBackend(HHEM, 512)


def test_hhem_refuses_a_branch() -> None:
    """The HHEM backend refuses a branch name."""
    with pytest.raises(ValueError, match="full commit id"):
        competitor_aggrefact.HHEMBackend(HHEM, 512, "main")


def test_the_competitor_command_refuses_an_unpinned_hhem(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command line reports the refusal and writes no result."""
    rows = tmp_path / "rows.jsonl"
    rows.write_text(
        json.dumps({"doc": "d", "claim": "c", "label": 1, "dataset": "unit"}) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "out.json"
    with pytest.raises(SystemExit) as stopped:
        competitor_aggrefact.main(
            ["--model", HHEM, "--input-jsonl", str(rows), "--output", str(output)]
        )
    assert stopped.value.code == 2
    assert "explicit immutable revision" in capsys.readouterr().err
    assert not output.exists()


def test_paladin_refuses_an_unpinned_model_before_loading(tmp_path: Path) -> None:
    """Paladin-mini refuses before it loads the dataset or the model."""
    output = tmp_path / "paladin.json"
    with pytest.raises(ValueError, match="explicit immutable revision"):
        paladin_mini_aggrefact.main(["--model", PALADIN, "--output", str(output)])
    assert not output.exists()


def test_paladin_refuses_a_branch(tmp_path: Path) -> None:
    """Paladin-mini refuses a branch name."""
    output = tmp_path / "paladin.json"
    with pytest.raises(ValueError, match="full commit id"):
        paladin_mini_aggrefact.main(
            ["--model", PALADIN, "--revision", "main", "--output", str(output)]
        )


def _remote_code_loads_without_a_revision(path: Path) -> list[int]:
    """Return the lines of ``from_pretrained`` calls with remote code and no revision."""
    lines = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "from_pretrained"
        ):
            continue
        keywords = {keyword.arg: keyword.value for keyword in node.keywords}
        remote = keywords.get("trust_remote_code")
        if (
            isinstance(remote, ast.Constant)
            and remote.value is True
            and "revision" not in keywords
        ):
            lines.append(node.lineno)
    return lines


def test_no_benchmark_or_tool_runs_remote_code_without_a_revision() -> None:
    """Every tracked ``from_pretrained`` with remote code names its revision."""
    tracked = subprocess.run(
        ["git", "ls-files", "benchmarks/*.py", "tools/*.py", "scripts/*.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert tracked
    unpinned = {
        path: lines
        for path in tracked
        if (lines := _remote_code_loads_without_a_revision(ROOT / path))
    }
    assert unpinned == {}

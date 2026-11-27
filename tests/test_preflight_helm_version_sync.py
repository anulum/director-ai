# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — the release version check covers the Helm chart
"""``check_version_sync`` holds the Helm chart's ``appVersion`` to the release.

The chart's ``appVersion`` is its default image tag. It stayed at 3.11.0 while
the package reached 3.21.0, because nothing compared it with the package version. These tests
build a minimal tree of every versioned file and show the check failing on a
stale chart, passing on a current one, and passing on this repository.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.preflight import check_version_sync

ROOT = Path(__file__).resolve().parents[1]


def _versioned_tree(root: Path, version: str, chart_version: str) -> None:
    """Write every file ``check_version_sync`` reads, at ``version``."""
    pyproject = f'[project]\nname = "x"\nversion = "{version}"\n'
    (root / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    for tier in ("lite", "pro", "full"):
        package = root / "packages" / f"director-ai-{tier}"
        package.mkdir(parents=True)
        (package / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    init = f'__version__ = "{version}"\n'
    source = root / "src" / "director_ai"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text(init, encoding="utf-8")
    lite = root / "packages" / "director-ai-lite" / "src" / "director_ai_lite"
    lite.mkdir(parents=True)
    (lite / "__init__.py").write_text(init, encoding="utf-8")
    (root / "CITATION.cff").write_text(f'version: "{version}"\n', encoding="utf-8")
    (root / ".zenodo.json").write_text(
        json.dumps({"version": version}), encoding="utf-8"
    )
    chart = root / "deploy" / "helm" / "director-ai"
    chart.mkdir(parents=True)
    (chart / "Chart.yaml").write_text(
        f'apiVersion: v2\nname: director-ai\nversion: 0.2.0\nappVersion: "{chart_version}"\n',
        encoding="utf-8",
    )


def test_a_stale_chart_app_version_fails_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every other file at 3.21.0 and the chart at 3.11.0 is a mismatch."""
    _versioned_tree(tmp_path, "3.21.0", "3.11.0")
    monkeypatch.chdir(tmp_path)

    assert check_version_sync() is False
    output = capsys.readouterr().out
    assert "helm appVersion=3.11.0" in output
    assert "Version mismatch!" in output


def test_a_current_chart_app_version_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The chart at the package version passes."""
    _versioned_tree(tmp_path, "3.21.0", "3.21.0")
    monkeypatch.chdir(tmp_path)

    assert check_version_sync() is True


def test_a_missing_chart_fails_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tree without the chart cannot prove the chart's version."""
    _versioned_tree(tmp_path, "3.21.0", "3.21.0")
    (tmp_path / "deploy" / "helm" / "director-ai" / "Chart.yaml").unlink()
    monkeypatch.chdir(tmp_path)

    assert check_version_sync() is False
    assert "Cannot read the Helm chart's appVersion" in capsys.readouterr().out


def test_this_repository_is_in_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """The repository's own versioned files, the chart included, agree."""
    monkeypatch.chdir(ROOT)

    assert check_version_sync() is True

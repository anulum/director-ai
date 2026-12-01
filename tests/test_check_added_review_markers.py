# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — review directive CLI tests

"""Exercise directive detection through real changes between Git commits."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tools.check_added_review_markers import main

_PROJECT = Path(__file__).resolve().parents[1]


def _git(root: Path, *arguments: str) -> None:
    """Run Git against the isolated test repository and require success."""
    subprocess.run(
        ["git", *arguments], cwd=root, capture_output=True, check=True, timeout=20
    )


def _commit(root: Path, message: str) -> None:
    """Stage and commit the actual test files for the comparison."""
    _git(root, "add", ".")
    _git(
        root,
        "-c",
        "user.name=Review Test",
        "-c",
        "user.email=review-test@example.invalid",
        "-c",
        "commit.gpgSign=false",
        "commit",
        "-qm",
        message,
    )


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """Create a real repository whose parent already contains a directive."""
    _git(tmp_path, "init", "-q", "--template=")
    (tmp_path / "existing.py").write_text(
        "existing = 1  # noqa\nsecond = 2\nthird = 3\n", encoding="utf-8"
    )
    _commit(tmp_path, "Parent")
    return tmp_path


def test_cli_reports_each_added_form_at_its_source_line(repository: Path) -> None:
    """Keep every directive family caught, including a line beginning with pluses."""
    _git(repository, "config", "diff.outputIndicatorOld", ">")
    _git(repository, "config", "diff.outputIndicatorContext", ">")
    _git(repository, "config", "diff.interHunkContext", "10")
    source_lines = {
        "review source.py": (
            "# ruff: noqa: F401",
            "# flake8: noqa",
            "#ruff : NOQA: F401",
            "value = fn()  # type: ignore[attr-defined]",
            "+++value  # noqa: B018",
            "value = fn()  # nosec",
            "value = fn()  # pragma: no cover",
            "value = fn()  # pragma: no branch",
            "# pylint: disable-next=unused-import",
            "# fmt: off",
            "value = fn()  # pyright: ignore[reportUnknownVariableType]",
            "@pytest.mark.skipif(force, reason='review fixture')",
            "@mark.skip(reason='review fixture')",
            "@pytest.mark.xfail(reason='review fixture')",
            "pytest.skip('review fixture')",
            "pytest.xfail('review fixture')",
            "pytest.importorskip('example')",
            "importorskip('example')",
            "unittest.skipIf(force, 'review fixture')",
        ),
        "review.ts": (
            "// @ts-ignore: review fixture",
            "// @ts-expect-error: review fixture",
            "/* eslint-disable no-unused-vars */",
            "// eslint-disable-next-line no-unused-vars",
        ),
        "review.go": ("//nolint:errcheck",),
        "review.rs": ("#[allow(dead_code)]", "#![allow(dead_code)]"),
    }
    expected: list[str] = []
    for name, lines in source_lines.items():
        (repository / name).write_text(
            "\n".join((*lines, "ordinary_value = 1")), encoding="utf-8"
        )
        expected.extend(
            f"{name}:{index}: {line}" for index, line in enumerate(lines, start=1)
        )
    (repository / "existing.py").write_text(
        "first = 1  # pragma: no cover\nsecond = 2\nthird = 3  # nosec\n",
        encoding="utf-8",
    )
    expected.extend(
        [
            "existing.py:1: first = 1  # pragma: no cover",
            "existing.py:3: third = 3  # nosec",
        ]
    )
    _commit(repository, "Add directive controls")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.check_added_review_markers",
            "HEAD^",
            "HEAD",
            "--root",
            str(repository),
        ],
        cwd=_PROJECT,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )

    assert result.returncode == 1, result.stderr
    assert sorted(result.stdout.splitlines()) == sorted(expected)
    assert result.stderr == ""


def test_cli_accepts_sql_and_ordinary_names(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exclude bare SQL and prose and restrict findings to the committed range."""
    (repository / "database.py").write_text(
        'query = "PRAGMA table_info(events)"\n'
        "# Explain a pragma and the noqa and nosec words in prose.\n"
        "xfail_policy = 'recorded'\n"
        "importorskip_count = 0\n"
        "checker_flags = ['--ignore-noqa']\n"
        "applied_pragma = query\n",
        encoding="utf-8",
    )
    _commit(repository, "Add ordinary text")
    (repository / "database.py").write_text(
        "def current_edit():\n    return 1  # pragma: no cover\n",
        encoding="utf-8",
    )

    assert main(["HEAD^", "HEAD", "--root", str(repository)]) == 0
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == ""


def test_cli_reports_an_invalid_revision(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Separate a failed Git lookup from either review outcome."""
    assert main(["unknown-commit", "HEAD", "--root", str(repository)]) == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "Could not inspect review range" in output.err

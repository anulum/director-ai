# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — the production scaffold report's two dictionaries
"""The scaffold report serialises every check, and its CLI form stays redacted.

``ProductionScaffoldReport.to_dict`` carries each check with its message and
repeats the failed ones as blockers. ``to_cli_dict`` keeps only codes, results
and counts, because the check reads ``.env`` files. Neither had a test: the
coverage pattern ``pass`` hid both return statements, since each names the
``passed`` field. The report comes from a real generated scaffold with one
secret check made to fail.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from director_ai._cli_production import (
    ProductionScaffoldReport,
    validate_production_scaffold,
)
from director_ai.cli import main

URL_CHECK = "secret:DIRECTOR_LLM_API_URL:url"


def _failing_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> ProductionScaffoldReport:
    """Generate a production scaffold whose model URL is not HTTPS, and check it.

    Parameters
    ----------
    tmp_path : Path
        Directory the scaffold is generated in.
    monkeypatch : pytest.MonkeyPatch
        Changes into ``tmp_path`` for the generator.

    Returns
    -------
    ProductionScaffoldReport
        The report with secrets required, which has at least one blocker.
    """
    monkeypatch.chdir(tmp_path)
    main(["quickstart", "--profile", "production"])
    scaffold = tmp_path / "director_guard"
    env_path = scaffold / ".env"
    env_path.write_text(
        env_path.read_text(encoding="utf-8").replace(
            "DIRECTOR_LLM_API_URL=", "DIRECTOR_LLM_API_URL='ftp://model'"
        ),
        encoding="utf-8",
    )
    return validate_production_scaffold(scaffold, require_secrets=True)


def test_the_full_dictionary_carries_every_check_and_each_blocker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each check appears with its code, result and message; failures repeat as blockers."""
    report = _failing_report(tmp_path, monkeypatch)
    data = report.to_dict()
    assert data["path"] == report.path
    assert data["require_secrets"] is True
    assert data["passed"] is False
    assert data["checks"] == [
        {"code": check.code, "passed": check.passed, "message": check.message}
        for check in report.checks
    ]
    blockers = data["blockers"]
    assert isinstance(blockers, list)
    assert [entry["code"] for entry in blockers] == [
        check.code for check in report.checks if not check.passed
    ]
    url = next(entry for entry in blockers if entry["code"] == URL_CHECK)
    assert url["passed"] is False
    assert "points to HTTPS or localhost" in url["message"]


def test_the_cli_dictionary_keeps_codes_and_counts_without_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The redacted form lists codes and results, counts them, and drops every message."""
    report = _failing_report(tmp_path, monkeypatch)
    data = report.to_cli_dict()
    assert data["path"] == report.path
    assert data["passed"] is False
    assert data["check_count"] == len(report.checks)
    assert data["blocker_count"] == len(report.blockers)
    assert data["checks"] == [
        {"code": check.code, "passed": check.passed} for check in report.checks
    ]
    blockers = data["blockers"]
    assert isinstance(blockers, list)
    assert {"code": URL_CHECK, "passed": False} in blockers
    assert "points to HTTPS or localhost" not in repr(data)

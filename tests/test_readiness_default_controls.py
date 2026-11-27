# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — default readiness controls never assert a deployment's status
"""Default readiness controls report capability, never PASS, and cite real files.

A library cannot observe a deployment's control, so the built-in SOC 2 / ISO
controls and HIPAA obligations report at most WARNING, and each records that
its source is ``default``. Only an operator-supplied row, with its own status,
reports PASS, and it records ``operator``. Every default evidence reference
names a file or directory tracked in this repository. These are the witnesses
of the design ruling on DEF-DAI-017 (017-W1 and 017-W2).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from director_ai.compliance import (
    ReadinessStatus,
    Soc2IsoControl,
    build_soc2_iso_readiness_report,
    default_readiness_controls,
)
from director_ai.compliance.readiness import (
    HipaaDeploymentObligation,
    default_hipaa_obligations,
)

ROOT = Path(__file__).resolve().parents[1]


def _tracked(reference: str) -> bool:
    """Return whether ``reference``, without its anchor, is tracked in the repository."""
    path = reference.split("#", 1)[0]
    listed = subprocess.run(
        ["git", "ls-files", "--", path],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return bool(listed.stdout.strip())


def _control(status: str, source: str) -> Soc2IsoControl:
    """Build one access-control row with ``status`` and ``source``."""
    return Soc2IsoControl(
        control_id="SEC-01",
        title="Tenant access control",
        soc2_criteria=("security",),
        iso27001_refs=("A.5.15",),
        status=status,
        evidence_refs=("tests/test_server_auth.py",),
        source=source,
    )


def test_no_default_control_or_obligation_reports_pass() -> None:
    """Every built-in row is at most WARNING and says it is a default."""
    for control in default_readiness_controls():
        assert control.status is not ReadinessStatus.PASS, control.control_id
        assert control.source == "default", control.control_id
    for obligation in default_hipaa_obligations():
        assert obligation.status is not ReadinessStatus.PASS, obligation.obligation_id
        assert obligation.source == "default", obligation.obligation_id


def test_every_default_evidence_reference_is_tracked() -> None:
    """No default row cites a file that does not exist in the tree."""
    references = [ref for c in default_readiness_controls() for ref in c.evidence_refs]
    references += [ref for o in default_hipaa_obligations() for ref in o.evidence_refs]

    missing = sorted({ref for ref in references if not _tracked(ref)})

    assert missing == []


def test_the_default_report_counts_no_warning_as_passed() -> None:
    """The kit's summary passes nothing a default row only warns about."""
    report = build_soc2_iso_readiness_report(generated_at="2026-11-25T00:00:00Z")
    summary = report.summary()

    assert summary["passed"] == 0
    assert summary["warnings"] == len(default_readiness_controls())
    assert summary["readiness_score"] == 0.0
    payload = report.to_dict()
    assert {control["source"] for control in payload["controls"]} == {"default"}
    assert "| Source |" in report.to_markdown()
    assert all(row.control.endswith(" (default)") for row in report.to_trust_controls())
    hipaa = [o.to_dict()["source"] for o in default_hipaa_obligations()]
    assert set(hipaa) == {"default"}


def test_an_operator_pass_stays_pass_and_says_operator() -> None:
    """An operator-supplied PASS is kept, and its source is ``operator``."""
    control = Soc2IsoControl(
        control_id="SEC-01",
        title="Tenant access control",
        soc2_criteria=("security",),
        iso27001_refs=("A.5.15",),
        status="passed",
        evidence_refs=("internal://access-review/2026-q4",),
    )
    report = build_soc2_iso_readiness_report(controls=[control], generated_at="x")

    assert control.source == "operator"
    assert report.summary()["passed"] == 1
    assert report.to_dict()["controls"][0]["source"] == "operator"
    assert "| operator |" in report.to_markdown()


def test_a_default_row_cannot_claim_pass() -> None:
    """A row marked ``default`` with PASS is refused when it is built."""
    with pytest.raises(ValueError, match="only an operator"):
        _control("passed", "default")
    with pytest.raises(ValueError, match="only an operator"):
        HipaaDeploymentObligation(
            obligation_id="HIPAA-AUD-01",
            title="Audit controls",
            hipaa_security_refs=("45 CFR 164.312(b)",),
            status="passed",
            evidence_refs=("tests/test_audit_log.py",),
            operator_action="Define the review frequency.",
            source="default",
        )


def test_the_source_is_normalised() -> None:
    """``Default `` normalises to ``default``; an operator may pass."""
    assert _control("warning", "Default ").source == "default"
    assert _control("passed", " OPERATOR").source == "operator"


@pytest.mark.parametrize("source", ["", "vendor", "auditor"])
def test_an_unknown_source_is_refused(source: str) -> None:
    """The source is ``default`` or ``operator``; anything else fails at build."""
    with pytest.raises(ValueError, match="source"):
        _control("warning", source)

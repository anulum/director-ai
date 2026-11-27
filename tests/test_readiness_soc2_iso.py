# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — SOC 2 / ISO 27001 readiness tests
"""SOC 2 / ISO 27001 readiness: scoring, Markdown, tenant safety and validation."""

from __future__ import annotations

import json
from collections.abc import Callable

import pytest

from director_ai.compliance import (
    ReadinessStatus,
    Soc2IsoControl,
    build_soc2_iso_readiness_report,
)

pytestmark = pytest.mark.enterprise


def test_readiness_report_scores_controls_and_exports_trust_controls() -> None:
    """Operator controls are scored, and each becomes a Trust Console row."""
    report = build_soc2_iso_readiness_report(
        controls=[
            Soc2IsoControl(
                control_id="SEC-01",
                title="Tenant access control",
                soc2_criteria=("security", "confidentiality"),
                iso27001_refs=("A.5.15", "A.8.3"),
                status=ReadinessStatus.PASS,
                evidence_refs=("tests/test_server_auth.py", "SECURITY.md"),
                owner="security",
                updated_at="2026-05-17",
            ),
            Soc2IsoControl(
                control_id="MON-01",
                title="Continuous monitoring",
                soc2_criteria=("availability",),
                iso27001_refs=("A.8.16",),
                status=ReadinessStatus.WARNING,
                evidence_refs=("deploy/observability/grafana-dashboard.json",),
            ),
        ],
        generated_at="2026-05-17T13:00:00Z",
    )

    payload = report.to_dict()
    trust_controls = report.to_trust_controls()

    assert payload["summary"] == {
        "total_controls": 2,
        "passed": 1,
        "warnings": 1,
        "failures": 0,
        "not_applicable": 0,
        "readiness_score": 0.5,
        "risk_level": "attention_required",
    }
    assert payload["privacy"] == {
        "payload_classification": "tenant_safe",
        "raw_security_evidence_included": False,
        "certification_claimed": False,
    }
    assert payload["soc2_type_i_path"]
    assert payload["controls"][0]["hipaa_security_refs"] == []
    assert trust_controls[0].control == "SOC2/ISO SEC-01: Tenant access control"
    assert trust_controls[0].status == "passed"
    assert trust_controls[1].status == "warning"


def test_default_catalogue_covers_product_readiness_surfaces() -> None:
    """The built-in catalogue maps the product's surfaces to the frameworks."""
    report = build_soc2_iso_readiness_report(generated_at="2026-05-17T13:00:00Z")
    payload = report.to_dict()
    control_ids = {control["control_id"] for control in payload["controls"]}

    assert {
        "SEC-01",
        "PRIV-01",
        "MON-01",
        "INC-01",
        "VULN-01",
        "CHANGE-01",
    }.issubset(control_ids)
    hipaa_refs = {
        ref for control in payload["controls"] for ref in control["hipaa_security_refs"]
    }
    assert {
        "45 CFR 164.308(a)(1)(ii)(B)",
        "45 CFR 164.308(a)(1)(ii)(D)",
        "45 CFR 164.312(a)(1)",
    }.issubset(hipaa_refs)
    assert payload["summary"]["risk_level"] == "attention_required"
    assert payload["disclaimer"] == (
        "Readiness evidence only; this is not a SOC 2 report, ISO/IEC 27001 "
        "certification, or auditor opinion."
    )


def test_readiness_markdown_renders_summary_and_control_rows() -> None:
    """The Markdown kit renders the summary and one row per control, with its source."""
    report = build_soc2_iso_readiness_report(
        controls=[
            Soc2IsoControl(
                control_id="SEC-02",
                title="Credential rotation",
                soc2_criteria=("security",),
                iso27001_refs=("A.5.17",),
                status=ReadinessStatus.FAIL,
                evidence_refs=("SECURITY.md#rotation",),
            ),
            Soc2IsoControl(
                control_id="NA-01",
                title="Legacy data centre controls",
                soc2_criteria=("availability",),
                iso27001_refs=("A.5.30",),
                status=ReadinessStatus.NOT_APPLICABLE,
                evidence_refs=("docs/PRODUCTION_CHECKLIST.md",),
            ),
        ],
        generated_at="2026-05-17T13:00:00Z",
    )

    summary = report.summary()
    markdown = report.to_markdown()

    assert summary["risk_level"] == "critical"
    assert summary["readiness_score"] == 0.0
    assert "# SOC 2 / ISO 27001 Readiness" in markdown
    assert "## SOC 2 Type I Path" in markdown
    assert "- Failures: 1" in markdown
    assert (
        "| SEC-02 | Credential rotation | failing | operator | security | A.5.17 |  |"
        in markdown
    )
    assert (
        "| NA-01 | Legacy data centre controls | not_applicable | operator |"
        in markdown
    )


def test_report_is_tenant_safe_and_does_not_serialize_raw_evidence() -> None:
    """Raw evidence never reaches the serialised report."""
    report = build_soc2_iso_readiness_report(
        controls=[
            Soc2IsoControl(
                control_id="PRIV-01",
                title="PII redaction",
                soc2_criteria=("privacy", "confidentiality"),
                iso27001_refs=("A.8.11",),
                status="passed",
                evidence_refs=("docs/BENCHMARKS.md#pii-redaction",),
                raw_evidence="Customer email jane@example.com was redacted.",
            ),
        ],
    )

    encoded = json.dumps(report.to_dict(), sort_keys=True)

    assert "jane@example.com" not in encoded
    assert "raw_evidence" not in encoded
    assert "docs/BENCHMARKS.md#pii-redaction" in encoded


def _operator_control(
    *,
    control_id: str = "SEC-01",
    title: str = "Tenant access control",
    soc2_criteria: tuple[str, ...] = ("security",),
    iso27001_refs: tuple[str, ...] = ("A.5.15",),
    hipaa_security_refs: tuple[str, ...] = (),
    evidence_refs: tuple[str, ...] = ("SECURITY.md",),
    status: str = "passed",
) -> Soc2IsoControl:
    """Build an operator control; each argument replaces one valid field."""
    return Soc2IsoControl(
        control_id=control_id,
        title=title,
        soc2_criteria=soc2_criteria,
        iso27001_refs=iso27001_refs,
        hipaa_security_refs=hipaa_security_refs,
        status=status,
        evidence_refs=evidence_refs,
    )


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: _operator_control(control_id="bad id"), "control_id"),
        (lambda: _operator_control(title="  "), "title"),
        (lambda: _operator_control(soc2_criteria=("unknown",)), "soc2"),
        (lambda: _operator_control(iso27001_refs=("5.15",)), "iso27001"),
        (lambda: _operator_control(hipaa_security_refs=("164.312(a)(1)",)), "hipaa"),
        (lambda: _operator_control(evidence_refs=()), "evidence_refs"),
        (lambda: _operator_control(status="maybe"), "status"),
    ],
)
def test_control_validation_rejects_invalid_operator_input(
    build: Callable[[], Soc2IsoControl],
    message: str,
) -> None:
    """Each malformed field of an operator control is refused when it is built."""
    assert _operator_control().source == "operator"

    with pytest.raises(ValueError, match=message):
        build()

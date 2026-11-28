# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Computed Governance Controls Tests

"""Multi-angle tests for the computed NIST/ISO 42001/EU AI Act controls.

Everything goes through the public ``director_ai.compliance`` surface;
audit-chain signals are exercised against a real SQLite ``AuditLog``,
including a deliberate tamper to prove the chain verification is live,
not a stored flag. The logs are keyed with a durable secret, so a reopened
chain fails only because it was tampered with.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

import director_ai
from director_ai.compliance import (
    AuditEntry,
    AuditLog,
    ControlSignal,
    GovernanceControl,
    GovernanceControlsReport,
    ReadinessStatus,
    compute_governance_controls,
)
from director_ai.core.config import DirectorConfig

_SECRET = "governance-controls-test-secret"
_DISCLAIMER_SNIPPET = "not an EU AI Act conformity assessment"


def _entry(response: str = "Blue.", score: float = 0.9) -> AuditEntry:
    """Return one audited interaction with ``response`` and ``score``."""
    return AuditEntry(
        prompt="What colour is the sky?",
        response=response,
        model="mock-model",
        provider="test",
        score=score,
        approved=True,
        verdict_confidence=0.8,
        task_type="chat",
        domain="",
        latency_ms=12.0,
        timestamp=time.time(),
    )


@pytest.fixture
def audit_log(tmp_path: Path) -> Iterator[AuditLog]:
    """Yield a durably keyed audit log holding two interactions."""
    log = AuditLog(str(tmp_path / "audit.sqlite"), hmac_secret=_SECRET)
    log.log(_entry())
    log.log(_entry(response="Azure.", score=0.7))
    yield log
    log.close()


def _control(report: GovernanceControlsReport, control_id: str) -> GovernanceControl:
    """Return the one control of ``report`` with ``control_id``."""
    matches = [c for c in report.controls if c.control_id == control_id]
    assert len(matches) == 1, f"{control_id} missing from report"
    return matches[0]


def _signal(control: GovernanceControl, name: str) -> ControlSignal:
    """Return the one signal of ``control`` named ``name``."""
    matches = [s for s in control.signals if s.name == name]
    assert len(matches) == 1, f"signal {name} missing from {control.control_id}"
    return matches[0]


def _new_control(
    *,
    control_id: str = "gov-x-01",
    title: str = "Test control",
    nist_ai_rmf_refs: tuple[str, ...] = ("GOVERN 1",),
    iso42001_refs: tuple[str, ...] = ("Clause 6.1",),
    eu_ai_act_refs: tuple[str, ...] = ("Article 9(1)",),
) -> GovernanceControl:
    """Build a one-signal control, with any field replaced."""
    return GovernanceControl(
        control_id=control_id,
        title=title,
        nist_ai_rmf_refs=nist_ai_rmf_refs,
        iso42001_refs=iso42001_refs,
        eu_ai_act_refs=eu_ai_act_refs,
        signals=(ControlSignal(name="s", observed="ok", satisfied=True),),
    )


def _live_config() -> DirectorConfig:
    """Return the fully configured state the live-state tests start from."""
    return DirectorConfig(
        use_nli=False,
        scorer_backend="lite",
        vector_backend="memory",
        redact_pii=True,
        tenant_routing=True,
    )


def _count(summary: dict[str, int | float | str], key: str) -> int:
    """Return the integer count ``key`` of a report summary."""
    value = summary[key]
    assert isinstance(value, int)
    return value


class TestControlSignalValidation:
    """A signal needs a name and an observation."""

    def test_blank_name_rejected(self) -> None:
        """A blank name is refused."""
        with pytest.raises(ValueError, match="name"):
            ControlSignal(name="  ", observed="x", satisfied=True)

    def test_blank_observation_rejected(self) -> None:
        """A blank observation is refused."""
        with pytest.raises(ValueError, match="observation"):
            ControlSignal(name="x", observed="  ", satisfied=True)

    def test_to_dict_shape(self) -> None:
        """A signal serialises to its three fields."""
        signal = ControlSignal(name="s", observed="seen", satisfied=False)
        assert signal.to_dict() == {
            "name": "s",
            "observed": "seen",
            "satisfied": False,
        }


class TestGovernanceControlValidation:
    """A control's identifier, title and framework references are checked."""

    def test_id_is_normalised_uppercase(self) -> None:
        """The identifier is stored upper-case."""
        control = _new_control()
        assert control.control_id == "GOV-X-01"

    @pytest.mark.parametrize("bad_id", ["", "  ", "id with spaces", "x/y"])
    def test_invalid_id_rejected(self, bad_id: str) -> None:
        """A blank, spaced or slashed identifier is refused."""
        with pytest.raises(ValueError, match="control_id"):
            _new_control(control_id=bad_id)

    def test_blank_title_rejected(self) -> None:
        """A blank title is refused."""
        with pytest.raises(ValueError, match="title"):
            _new_control(title="  ")

    @pytest.mark.parametrize("bad", [(), ("RMF 1",), ("govern 1",)])
    def test_nist_refs_must_use_rmf_functions(self, bad: tuple[str, ...]) -> None:
        """NIST references must name an AI RMF function."""
        with pytest.raises(ValueError, match="nist_ai_rmf_refs"):
            _new_control(nist_ai_rmf_refs=bad)

    @pytest.mark.parametrize("bad", [(), ("6.1",), ("ISO 42001 6.1",)])
    def test_iso_refs_must_use_clause_or_annex(self, bad: tuple[str, ...]) -> None:
        """ISO references must name a clause or an Annex A control."""
        with pytest.raises(ValueError, match="iso42001_refs"):
            _new_control(iso42001_refs=bad)

    @pytest.mark.parametrize("bad", [(), ("Art 9",), ("9(1)",)])
    def test_eu_refs_must_use_article_prefix(self, bad: tuple[str, ...]) -> None:
        """EU AI Act references must start with "Article"."""
        with pytest.raises(ValueError, match="eu_ai_act_refs"):
            _new_control(eu_ai_act_refs=bad)

    def test_annex_a_reference_accepted(self) -> None:
        """An Annex A reference is a valid ISO reference."""
        control = _new_control(iso42001_refs=("A.7",))
        assert control.iso42001_refs == ("A.7",)


class TestStatusDerivation:
    """A control's status follows from its signals."""

    def _control_with(self, satisfied_flags: list[bool]) -> GovernanceControl:
        """Build a control whose signals are satisfied as ``satisfied_flags`` says."""
        signals = tuple(
            ControlSignal(name=f"s{i}", observed="seen", satisfied=flag)
            for i, flag in enumerate(satisfied_flags)
        )
        return GovernanceControl(
            control_id="GOV-D-01",
            title="Derivation",
            nist_ai_rmf_refs=("MEASURE 2",),
            iso42001_refs=("Clause 9.1",),
            eu_ai_act_refs=("Article 12(1)",),
            signals=signals,
        )

    def test_all_satisfied_is_pass(self) -> None:
        """Every signal satisfied passes."""
        assert self._control_with([True, True]).status is ReadinessStatus.PASS

    def test_some_satisfied_is_warning(self) -> None:
        """Some signals satisfied is a warning."""
        assert self._control_with([True, False]).status is ReadinessStatus.WARNING

    def test_none_satisfied_is_fail(self) -> None:
        """No signal satisfied fails."""
        assert self._control_with([False, False]).status is ReadinessStatus.FAIL

    def test_no_signals_is_not_applicable(self) -> None:
        """A control without signals is not applicable."""
        assert self._control_with([]).status is ReadinessStatus.NOT_APPLICABLE


class TestComputedReportWithoutInputs:
    """With no configuration and no audit log, every control fails honestly."""

    def test_degrades_honestly_with_no_config_and_no_audit_log(
        self, tmp_path: Path
    ) -> None:
        """All eight controls fail and the report says what was missing."""
        report = compute_governance_controls(evidence_root=tmp_path)
        assert report.inputs == {
            "config_attached": False,
            "audit_log_attached": False,
            "evidence_root": str(tmp_path),
        }
        for control_id in (
            "GOV-RISK-01",
            "GOV-DATA-01",
            "GOV-DOC-01",
            "GOV-LOG-01",
            "GOV-TRA-01",
            "GOV-ACC-01",
            "GOV-OVR-01",
            "GOV-PMM-01",
        ):
            assert _control(report, control_id).status is ReadinessStatus.FAIL
        summary = report.summary()
        assert summary["failures"] == 8
        assert summary["risk_level"] == "critical"
        assert summary["readiness_score"] == 0.0

    def test_generated_at_override_and_default(self, tmp_path: Path) -> None:
        """A given timestamp is kept; the default is a UTC timestamp."""
        stamped = compute_governance_controls(
            evidence_root=tmp_path, generated_at="2026-07-12T00:00:00Z"
        )
        assert stamped.generated_at == "2026-07-12T00:00:00Z"
        defaulted = compute_governance_controls(evidence_root=tmp_path)
        assert defaulted.generated_at.endswith("Z")


class TestComputedReportWithLiveState:
    """Controls computed from a live configuration and a live audit log."""

    def test_full_state_passes_risk_data_log_and_oversight(
        self, audit_log: AuditLog, tmp_path: Path
    ) -> None:
        """A full configuration and a durable, populated log pass five controls."""
        report = compute_governance_controls(
            config=_live_config(),
            audit_log=audit_log,
            evidence_root=tmp_path,
        )
        assert _control(report, "GOV-RISK-01").status is ReadinessStatus.PASS
        assert _control(report, "GOV-DATA-01").status is ReadinessStatus.PASS
        assert _control(report, "GOV-LOG-01").status is ReadinessStatus.PASS
        assert _control(report, "GOV-ACC-01").status is ReadinessStatus.PASS
        assert _control(report, "GOV-OVR-01").status is ReadinessStatus.PASS

    def test_documentation_signals_reflect_evidence_root(self, tmp_path: Path) -> None:
        """A capability inventory alone gives the documentation control a warning."""
        (tmp_path / "docs" / "_generated").mkdir(parents=True)
        (tmp_path / "docs" / "_generated" / "capability_manifest.json").write_text(
            "{}", encoding="utf-8"
        )
        report = compute_governance_controls(evidence_root=tmp_path)
        doc = _control(report, "GOV-DOC-01")
        assert _signal(doc, "capability_inventory_present").satisfied is True
        assert _signal(doc, "public_benchmark_evidence_present").satisfied is False
        assert doc.status is ReadinessStatus.WARNING

    def test_repo_checkout_satisfies_documentation_artefacts(
        self, audit_log: AuditLog
    ) -> None:
        """The repository's own checkout passes the documentation control."""
        repo_root = Path(director_ai.__file__).parents[2]
        report = compute_governance_controls(
            audit_log=audit_log, evidence_root=repo_root
        )
        assert _control(report, "GOV-DOC-01").status is ReadinessStatus.PASS

    def test_disabled_knobs_downgrade_data_governance(self, tmp_path: Path) -> None:
        """Without redaction and tenant routing, data governance is a warning."""
        config = DirectorConfig(
            use_nli=False,
            scorer_backend="lite",
            vector_backend="memory",
            redact_pii=False,
            tenant_routing=False,
        )
        report = compute_governance_controls(config=config, evidence_root=tmp_path)
        data = _control(report, "GOV-DATA-01")
        assert data.status is ReadinessStatus.WARNING
        assert _signal(data, "pii_redaction_enabled").satisfied is False
        assert _signal(data, "tenant_isolation_enabled").satisfied is False
        assert _signal(data, "grounding_store_configured").satisfied is True

    def test_inverted_thresholds_fail_guard_signal(self, tmp_path: Path) -> None:
        """A coherence threshold below the hard limit fails the guard signals."""
        config = DirectorConfig(
            use_nli=False,
            scorer_backend="lite",
            vector_backend="memory",
            redact_pii=True,
            tenant_routing=True,
            coherence_threshold=0.3,
            hard_limit=0.5,
        )
        report = compute_governance_controls(config=config, evidence_root=tmp_path)
        risk = _control(report, "GOV-RISK-01")
        assert _signal(risk, "guard_thresholds_configured").satisfied is False
        oversight = _control(report, "GOV-OVR-01")
        assert _signal(oversight, "review_band_configured").satisfied is False

    def test_empty_audit_log_is_warning_not_pass(self, tmp_path: Path) -> None:
        """A verified, durable but empty log is a warning, not a pass."""
        log = AuditLog(str(tmp_path / "empty.sqlite"), hmac_secret=_SECRET)
        try:
            report = compute_governance_controls(audit_log=log, evidence_root=tmp_path)
            record = _control(report, "GOV-LOG-01")
            assert _signal(record, "tamper_evident_chain_verified").satisfied is True
            assert _signal(record, "durable_seal_key").satisfied is True
            assert _signal(record, "audit_entries_recorded").satisfied is False
            assert record.status is ReadinessStatus.WARNING
            accuracy = _control(report, "GOV-ACC-01")
            assert (
                _signal(accuracy, "interactions_recorded_for_metrics").satisfied
                is False
            )
        finally:
            log.close()

    def test_tampered_chain_is_detected_live(self, tmp_path: Path) -> None:
        """A reopened chain verifies until a sealed row is edited, then fails."""
        db_path = tmp_path / "tampered.sqlite"
        log = AuditLog(str(db_path), hmac_secret=_SECRET)
        log.log(_entry())
        log.log(_entry(response="Azure."))
        log.close()
        untouched = AuditLog(str(db_path), hmac_secret=_SECRET)
        try:
            assert untouched.verify_chain() == (True, None)
        finally:
            untouched.close()
        with closing(sqlite3.connect(db_path)) as conn, conn:
            conn.execute("UPDATE audit_log SET score = 0.01 WHERE id = 1")
            conn.commit()
        reopened = AuditLog(str(db_path), hmac_secret=_SECRET)
        try:
            report = compute_governance_controls(
                audit_log=reopened, evidence_root=tmp_path
            )
            record = _control(report, "GOV-LOG-01")
            chain = _signal(record, "tamper_evident_chain_verified")
            assert chain.satisfied is False
            assert "FAILED at row" in chain.observed
            assert record.status is ReadinessStatus.WARNING
        finally:
            reopened.close()


class TestReportSerialisation:
    """The report's dictionary, Markdown and summary forms."""

    def test_to_dict_shape_and_privacy_block(self, tmp_path: Path) -> None:
        """The dictionary names the frameworks, every control and no certification."""
        report = compute_governance_controls(evidence_root=tmp_path)
        payload = report.to_dict()
        assert payload["frameworks"] == [
            "NIST AI RMF 1.0",
            "ISO/IEC 42001:2023",
            "EU AI Act (Regulation (EU) 2024/1689)",
        ]
        assert payload["computed"] is True
        assert payload["privacy"]["certification_claimed"] is False
        assert payload["privacy"]["raw_interaction_text_included"] is False
        assert "not" in payload["disclaimer"]
        ids = [control["control_id"] for control in payload["controls"]]
        assert ids == [
            "GOV-RISK-01",
            "GOV-DATA-01",
            "GOV-DOC-01",
            "GOV-LOG-01",
            "GOV-TRA-01",
            "GOV-ACC-01",
            "GOV-OVR-01",
            "GOV-PMM-01",
        ]
        first = payload["controls"][0]
        assert first["nist_ai_rmf_refs"] == ["GOVERN 1", "MANAGE 1"]
        assert first["iso42001_refs"] == ["Clause 6.1", "Clause 8.2"]
        assert first["eu_ai_act_refs"] == ["Article 9(1)", "Article 9(2)"]
        assert all("observed" in s for s in first["signals"])

    def test_markdown_contains_crosswalk_and_disclaimer(
        self, audit_log: AuditLog, tmp_path: Path
    ) -> None:
        """The Markdown carries the crosswalk, each signal and the disclaimer."""
        report = compute_governance_controls(
            audit_log=audit_log, evidence_root=tmp_path
        )
        rendered = report.to_markdown()
        assert "# Computed AI-Governance Controls" in rendered
        assert "| GOV-LOG-01 |" in rendered
        assert "MANAGE 4" in rendered
        assert "Clause 9.1" in rendered
        assert "Article 12(1)" in rendered
        assert "✓ tamper_evident_chain_verified" in rendered
        assert "✓ durable_seal_key" in rendered
        assert _DISCLAIMER_SNIPPET in rendered

    def test_summary_counts_mixed_statuses(
        self, audit_log: AuditLog, tmp_path: Path
    ) -> None:
        """The summary's four counts add up to the eight controls."""
        report = compute_governance_controls(
            audit_log=audit_log, evidence_root=tmp_path
        )
        summary = report.summary()
        assert summary["total_controls"] == 8
        counted = sum(
            _count(summary, key)
            for key in ("passed", "warnings", "failures", "not_applicable")
        )
        assert counted == 8
        assert summary["risk_level"] in ("critical", "attention_required", "ready")


class TestTransparencyControl:
    """GOV-TRA-01: instructions for use, a declared profile, interpretability."""

    def test_full_state_passes(self, audit_log: AuditLog, tmp_path: Path) -> None:
        """Docs, the production profile and a populated log pass."""
        (tmp_path / "README.md").write_text("# Guide", encoding="utf-8")
        (tmp_path / "docs").mkdir()
        (tmp_path / "docs" / "PRODUCTION_CHECKLIST.md").write_text(
            "# Checklist", encoding="utf-8"
        )
        report = compute_governance_controls(
            config=DirectorConfig(
                use_nli=False, scorer_backend="lite", profile="production"
            ),
            audit_log=audit_log,
            evidence_root=tmp_path,
        )
        control = _control(report, "GOV-TRA-01")
        assert control.status is ReadinessStatus.PASS
        assert _signal(control, "instructions_for_use_present").satisfied is True
        assert _signal(control, "operating_profile_declared").satisfied is True
        assert _signal(control, "interpretability_metadata_recorded").satisfied is True

    def test_missing_docs_fail_instructions_signal(
        self, audit_log: AuditLog, tmp_path: Path
    ) -> None:
        """Without the production checklist, the instructions signal fails."""
        (tmp_path / "README.md").write_text("# Guide", encoding="utf-8")
        report = compute_governance_controls(
            audit_log=audit_log, evidence_root=tmp_path
        )
        control = _control(report, "GOV-TRA-01")
        docs = _signal(control, "instructions_for_use_present")
        assert docs.satisfied is False
        assert "not found under evidence root" in docs.observed
        assert control.status is ReadinessStatus.WARNING

    def test_blank_profile_fails_profile_signal(self, tmp_path: Path) -> None:
        """A blank profile fails the declared-profile signal."""
        report = compute_governance_controls(
            config=DirectorConfig(use_nli=False, scorer_backend="lite", profile=""),
            evidence_root=tmp_path,
        )
        control = _control(report, "GOV-TRA-01")
        assert _signal(control, "operating_profile_declared").satisfied is False

    def test_no_audit_log_degrades_interpretability_signal(
        self, tmp_path: Path
    ) -> None:
        """Without an audit log there is no interpretability metadata."""
        report = compute_governance_controls(evidence_root=tmp_path)
        control = _control(report, "GOV-TRA-01")
        signal = _signal(control, "interpretability_metadata_recorded")
        assert signal.satisfied is False
        assert "no audit log attached" in signal.observed

    def test_crosswalk_references(self, tmp_path: Path) -> None:
        """GOV-TRA-01 cites Article 13, MAP 3 and GOVERN 4, and Annex A.8."""
        control = _control(
            compute_governance_controls(evidence_root=tmp_path), "GOV-TRA-01"
        )
        assert control.eu_ai_act_refs == ("Article 13(1)", "Article 13(3)")
        assert control.nist_ai_rmf_refs == ("MAP 3", "GOVERN 4")
        assert control.iso42001_refs == ("A.8",)


class TestPostMarketMonitoringControl:
    """GOV-PMM-01: drift analysis, recorded data and metrics export."""

    def test_full_state_passes(self, audit_log: AuditLog, tmp_path: Path) -> None:
        """Metrics on and a populated log pass."""
        report = compute_governance_controls(
            config=DirectorConfig(
                use_nli=False, scorer_backend="lite", metrics_enabled=True
            ),
            audit_log=audit_log,
            evidence_root=tmp_path,
        )
        control = _control(report, "GOV-PMM-01")
        assert control.status is ReadinessStatus.PASS
        assert _signal(control, "drift_analysis_available").satisfied is True
        recorded = _signal(control, "monitoring_data_recorded")
        assert recorded.satisfied is True
        assert "2 recorded interactions" in recorded.observed
        assert _signal(control, "metrics_export_configured").satisfied is True

    def test_empty_audit_log_is_warning(self, tmp_path: Path) -> None:
        """An empty log leaves monitoring data unrecorded: a warning."""
        log = AuditLog(str(tmp_path / "empty.sqlite"), hmac_secret=_SECRET)
        try:
            report = compute_governance_controls(
                config=DirectorConfig(
                    use_nli=False, scorer_backend="lite", metrics_enabled=True
                ),
                audit_log=log,
                evidence_root=tmp_path,
            )
            control = _control(report, "GOV-PMM-01")
            assert _signal(control, "drift_analysis_available").satisfied is True
            assert _signal(control, "monitoring_data_recorded").satisfied is False
            assert control.status is ReadinessStatus.WARNING
        finally:
            log.close()

    def test_no_inputs_fails_every_signal(self, tmp_path: Path) -> None:
        """Without inputs every monitoring signal fails, and says why."""
        control = _control(
            compute_governance_controls(evidence_root=tmp_path), "GOV-PMM-01"
        )
        assert control.status is ReadinessStatus.FAIL
        drift = _signal(control, "drift_analysis_available")
        assert "no audit log attached" in drift.observed
        assert (
            _signal(control, "monitoring_data_recorded").observed
            == "0 recorded interactions available to monitoring windows"
        )

    def test_metrics_disabled_fails_metrics_signal(
        self, audit_log: AuditLog, tmp_path: Path
    ) -> None:
        """Metrics off fails the metrics-export signal."""
        report = compute_governance_controls(
            config=DirectorConfig(
                use_nli=False, scorer_backend="lite", metrics_enabled=False
            ),
            audit_log=audit_log,
            evidence_root=tmp_path,
        )
        control = _control(report, "GOV-PMM-01")
        assert _signal(control, "metrics_export_configured").satisfied is False

    def test_crosswalk_references(self, tmp_path: Path) -> None:
        """GOV-PMM-01 cites Article 72, MEASURE 3 and MANAGE 4, Clause 9.1 and A.6."""
        control = _control(
            compute_governance_controls(evidence_root=tmp_path), "GOV-PMM-01"
        )
        assert control.eu_ai_act_refs == ("Article 72(1)", "Article 72(2)")
        assert control.nist_ai_rmf_refs == ("MEASURE 3", "MANAGE 4")
        assert control.iso42001_refs == ("Clause 9.1", "A.6")

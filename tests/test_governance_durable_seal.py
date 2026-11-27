# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — record-keeping is not satisfied by a seal no restart can verify
"""GOV-LOG-01 requires a durable chain key.

An audit log opened without ``hmac_secret`` or ``DIRECTOR_AUDIT_HMAC_SECRET``
keys its chain with a per-process random key. The chain verifies in the
process that wrote it and fails in every later one. The record-keeping control
used to pass on such a seal, because it verified the chain only in the writing
process. Now it reports the key's durability as a signal of its own, so an
ephemeral key leaves the control at a warning.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from director_ai.compliance import (
    AuditEntry,
    AuditLog,
    ControlSignal,
    GovernanceControl,
    ReadinessStatus,
    compute_governance_controls,
)

SECRET = "durable-seal-test-secret"
SECRET_ENV = "DIRECTOR_AUDIT_HMAC_SECRET"


def _entry() -> AuditEntry:
    """Return one audited interaction."""
    return AuditEntry(
        prompt="What colour is the sky?",
        response="Blue.",
        model="mock-model",
        provider="test",
        score=0.9,
        approved=True,
        verdict_confidence=0.8,
        task_type="chat",
        domain="",
        latency_ms=12.0,
        timestamp=time.time(),
    )


def _record_keeping(audit_log: AuditLog | None, root: Path) -> GovernanceControl:
    """Return the GOV-LOG-01 control computed over ``audit_log``."""
    report = compute_governance_controls(audit_log=audit_log, evidence_root=root)
    return next(c for c in report.controls if c.control_id == "GOV-LOG-01")


def _durable(control: GovernanceControl) -> ControlSignal:
    """Return the control's durable-key signal."""
    return next(s for s in control.signals if s.name == "durable_seal_key")


def test_an_ephemeral_key_does_not_satisfy_record_keeping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A verified chain with entries, but a per-process key, is a warning."""
    monkeypatch.delenv(SECRET_ENV, raising=False)
    log = AuditLog(str(tmp_path / "audit.sqlite"))
    try:
        log.log(_entry())
        control = _record_keeping(log, tmp_path)

        assert log.seal_is_durable is False
        assert _durable(control).satisfied is False
        assert "per-process random key" in _durable(control).observed
        assert control.status is ReadinessStatus.WARNING
    finally:
        log.close()


def test_a_configured_secret_satisfies_record_keeping(tmp_path: Path) -> None:
    """With ``hmac_secret`` the same log passes."""
    log = AuditLog(str(tmp_path / "audit.sqlite"), hmac_secret=SECRET)
    try:
        log.log(_entry())
        control = _record_keeping(log, tmp_path)

        assert log.seal_is_durable is True
        assert _durable(control).satisfied is True
        assert control.status is ReadinessStatus.PASS
    finally:
        log.close()


def test_the_environment_secret_is_durable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``DIRECTOR_AUDIT_HMAC_SECRET`` makes the key durable too."""
    monkeypatch.setenv(SECRET_ENV, SECRET)
    log = AuditLog(str(tmp_path / "audit.sqlite"))
    try:
        assert log.seal_is_durable is True
    finally:
        log.close()


def test_only_a_durable_chain_verifies_after_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An untampered ephemeral chain fails in a later process; a durable one verifies."""
    monkeypatch.delenv(SECRET_ENV, raising=False)
    for secret, verifies in ((None, False), (SECRET, True)):
        path = tmp_path / f"audit-{verifies}.sqlite"
        writer = AuditLog(str(path), hmac_secret=secret)
        writer.log(_entry())
        writer.close()
        reopened = AuditLog(str(path), hmac_secret=secret)
        try:
            assert reopened.verify_chain()[0] is verifies
        finally:
            reopened.close()


def test_without_an_audit_log_the_key_is_not_durable(tmp_path: Path) -> None:
    """No audit log leaves the durable-key signal unsatisfied, and says why."""
    durable = _durable(_record_keeping(None, tmp_path))

    assert durable.satisfied is False
    assert durable.observed == "no audit log attached"

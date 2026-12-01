# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Audit log contracts
"""Behavioural tests for compliance audit log persistence."""

from __future__ import annotations

import gc
import sqlite3
import time
import warnings
from contextlib import closing
from pathlib import Path

import pytest

from director_ai.compliance.audit_log import AuditEntry, AuditLog


def _entry(
    prompt: str = "What is 2+2?",
    *,
    model: str = "test-model",
    domain: str = "math",
    tenant_id: str = "",
    timestamp: float | None = None,
    human_override: bool | None = None,
) -> AuditEntry:
    return AuditEntry(
        prompt=prompt,
        response="4",
        model=model,
        provider="test-provider",
        score=0.95,
        approved=True,
        verdict_confidence=0.99,
        task_type="qa",
        domain=domain,
        latency_ms=1.0,
        timestamp=time.time() if timestamp is None else timestamp,
        tenant_id=tenant_id,
        human_override=human_override,
    )


def test_audit_log_rejects_unsafe_chain_column_identifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DDL identifiers are strictly validated before f-string composition."""
    from director_ai.compliance import audit_log as audit_log_mod

    monkeypatch.setattr(
        audit_log_mod,
        "_CHAIN_COLUMNS",
        ("prev_hash; drop table audit_log",),
    )
    with pytest.raises(ValueError, match="unsafe SQL column identifier"):
        AuditLog(str(tmp_path / "audit.db"))


def test_verify_anchors_recovers_from_existing_index_named_audit_anchor(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Release both SQLite handles after the real anchor schema collision."""
    from director_ai.cli import main as cli_main

    db = tmp_path / "audit.db"
    with closing(sqlite3.connect(db)) as connection:
        connection.execute("CREATE TABLE legacy_anchors (tag INTEGER)")
        connection.execute("CREATE INDEX audit_anchor ON legacy_anchors (tag)")
        connection.commit()

    command = ["compliance", "verify-anchors", "--db", str(db)]
    gc.collect()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", ResourceWarning)
        with pytest.raises(
            sqlite3.OperationalError, match="already an index named audit_anchor"
        ):
            cli_main(command)
        gc.collect()
    assert not any(item.category is ResourceWarning for item in captured)

    with closing(sqlite3.connect(db)) as connection:
        connection.execute("DROP INDEX audit_anchor")
        connection.commit()

    cli_main(command)
    assert "No timestamp anchors recorded" in capsys.readouterr().out


class _MaskRedactor:
    """Redactor double that masks every payload it sees."""

    def redact(self, text: str) -> str:
        del text
        return "[MASKED]"


class TestStrictMode:
    """KIMI2-C: strict_mode makes the confidentiality posture fail-closed."""

    def test_strict_without_redactor_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Require an explicit raw-storage or redaction choice in strict mode."""
        monkeypatch.delenv("DIRECTOR_AUDIT_HMAC_SECRET", raising=False)
        with pytest.raises(ValueError, match="redactor"):
            AuditLog(str(tmp_path / "strict.db"), strict_mode=True)

    def test_strict_with_redactor_but_no_hmac_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Require a durable audit key in strict mode."""
        monkeypatch.delenv("DIRECTOR_AUDIT_HMAC_SECRET", raising=False)
        with pytest.raises(ValueError, match="HMAC"):
            AuditLog(
                str(tmp_path / "strict.db"),
                redactor=_MaskRedactor(),
                strict_mode=True,
            )

    def test_strict_with_redactor_and_secret_stores_redacted_content(
        self, tmp_path: Path, request: pytest.FixtureRequest
    ) -> None:
        """Persist the redacted data and verify the durable audit chain."""
        log = AuditLog(
            str(tmp_path / "strict.db"),
            hmac_secret="durable-secret",
            redactor=_MaskRedactor(),
            strict_mode=True,
        )
        request.addfinalizer(log.close)
        log.log(_entry("patient SSN 123-45-6789"))

        entries = log.query(limit=1)
        assert entries[0].prompt == "[MASKED]"
        assert entries[0].response == "[MASKED]"

    def test_strict_allow_raw_stores_raw_content_explicitly(
        self, tmp_path: Path, request: pytest.FixtureRequest
    ) -> None:
        """Persist the original text when raw storage is explicitly authorised."""
        log = AuditLog(
            str(tmp_path / "raw.db"),
            hmac_secret="durable-secret",
            strict_mode=True,
            allow_raw=True,
        )
        request.addfinalizer(log.close)
        log.log(_entry("raw prompt"))

        assert log.query(limit=1)[0].prompt == "raw prompt"

    def test_strict_accepts_env_hmac_secret(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        request: pytest.FixtureRequest,
    ) -> None:
        """Read the durable audit key from the supported environment setting."""
        monkeypatch.setenv("DIRECTOR_AUDIT_HMAC_SECRET", "env-secret")
        log = AuditLog(
            str(tmp_path / "env.db"),
            redactor=_MaskRedactor(),
            strict_mode=True,
        )
        request.addfinalizer(log.close)
        log.log(_entry())

        assert log.count() == 1

    def test_non_strict_default_behaviour_is_unchanged(
        self, tmp_path: Path, request: pytest.FixtureRequest
    ) -> None:
        """Persist an ordinary audit entry under the default configuration."""
        log = AuditLog(str(tmp_path / "default.db"))
        request.addfinalizer(log.close)
        log.log(_entry("raw"))

        assert log.query(limit=1)[0].prompt == "raw"

    def test_production_profile_carries_audit_strict_mode(self) -> None:
        """Enable strict audit settings in the production profile."""
        from director_ai.core.config_profiles import PROFILE_DEFINITIONS

        assert PROFILE_DEFINITIONS["production"]["audit_strict_mode"] is True


def test_audit_log_persists_and_queries_entries(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Persist an audit entry and retrieve its recorded metadata."""
    log = AuditLog(str(tmp_path / "audit.db"))
    request.addfinalizer(log.close)

    log.log(_entry())
    entries = log.query(limit=10)

    assert len(entries) == 1
    assert entries[0].prompt == "What is 2+2?"
    assert entries[0].approved is True


def test_audit_log_count_tracks_recorded_entries(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Count the entries committed to the audit store."""
    log = AuditLog(str(tmp_path / "count.db"))
    request.addfinalizer(log.close)

    assert log.count() == 0
    log.log(_entry("first"))
    log.log(_entry("second"))

    assert log.count() == 2


def test_audit_log_empty_query_is_stable(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Return an empty result for a new audit database."""
    log = AuditLog(str(tmp_path / "empty.db"))
    request.addfinalizer(log.close)

    assert log.query(limit=10) == []


def test_audit_log_query_filters_by_time_model_domain_and_tenant(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Apply every requested audit query filter."""
    log = AuditLog(str(tmp_path / "filters.db"))
    request.addfinalizer(log.close)
    log.log(
        _entry(
            "old tenant",
            model="alpha",
            domain="math",
            tenant_id="tenant-a",
            timestamp=10.0,
        )
    )
    log.log(
        _entry(
            "selected",
            model="beta",
            domain="science",
            tenant_id="tenant-b",
            timestamp=20.0,
            human_override=True,
        )
    )
    log.log(
        _entry(
            "new wrong tenant",
            model="beta",
            domain="science",
            tenant_id="tenant-c",
            timestamp=30.0,
        )
    )

    entries = log.query(
        since=15.0,
        until=25.0,
        model="beta",
        domain="science",
        tenant_id="tenant-b",
        limit=5,
    )
    unbounded = log.query(model="beta", domain="science")

    assert [entry.prompt for entry in entries] == ["selected"]
    assert entries[0].tenant_id == "tenant-b"
    assert entries[0].human_override is True
    assert [entry.prompt for entry in unbounded] == ["new wrong tenant", "selected"]


def test_audit_log_count_filters_by_since_and_model(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Count only entries matching the cutoff and model."""
    log = AuditLog(str(tmp_path / "count_filters.db"))
    request.addfinalizer(log.close)
    log.log(_entry("old alpha", model="alpha", timestamp=10.0))
    log.log(_entry("new alpha", model="alpha", timestamp=20.0))
    log.log(_entry("new beta", model="beta", timestamp=30.0))

    assert log.count(since=15.0, model="alpha") == 1
    assert log.count(since=15.0) == 2
    assert log.count(model="beta") == 1


def test_audit_log_closed_connection_paths_are_noops(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Exercise the read and write boundaries after explicit close."""
    log = AuditLog(str(tmp_path / "closed.db"))
    request.addfinalizer(log.close)
    log.close()

    log.log(_entry())

    assert log.query() == []
    assert log.count() == 0
    assert log.verify_chain() == (True, None)
    # Contract: a closed log serves the genesis hash instead of touching sqlite.
    assert log._load_chain_head() == "0" * 64
    log.close()


# --- Tamper-evident hash chain ----------------------------------------------


def test_audit_log_seals_entries_into_verifiable_chain(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Persist audit chain links and tags that verify through the public API."""
    path = str(tmp_path / "seal.db")
    log = AuditLog(path, hmac_secret="s")
    request.addfinalizer(log.close)
    log.log(_entry("a"))
    log.log(_entry("b"))

    assert log.verify_chain() == (True, None)

    with closing(sqlite3.connect(path)) as con:
        rows = con.execute(
            "SELECT prev_hash, entry_hash, chain_tag FROM audit_log ORDER BY id"
        ).fetchall()
    assert rows[0][0] == "0" * 64  # genesis parent
    assert len(rows[0][1]) == 64 and len(rows[0][2]) == 64
    assert rows[1][0] == rows[0][1]  # second.prev_hash == first.entry_hash


def test_audit_log_empty_chain_verifies(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Verify the empty chain state after opening its database."""
    log = AuditLog(str(tmp_path / "empty_chain.db"), hmac_secret="s")
    request.addfinalizer(log.close)
    assert log.verify_chain() == (True, None)


def test_audit_log_verify_detects_payload_tamper(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Detect a changed durable audit payload during verification."""
    path = str(tmp_path / "tamper.db")
    log = AuditLog(path, hmac_secret="s")
    request.addfinalizer(log.close)
    log.log(_entry("original"))
    log.log(_entry("second"))

    with closing(sqlite3.connect(path)) as con:
        con.execute("UPDATE audit_log SET prompt = 'forged' WHERE id = 1")
        con.commit()

    assert log.verify_chain() == (False, 1)


def test_audit_log_verify_detects_deleted_row(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Detect a missing chain entry after a row is deleted."""
    path = str(tmp_path / "delete.db")
    log = AuditLog(path, hmac_secret="s")
    request.addfinalizer(log.close)
    for prompt in ("a", "b", "c"):
        log.log(_entry(prompt))

    with closing(sqlite3.connect(path)) as con:
        con.execute("DELETE FROM audit_log WHERE id = 2")
        con.commit()

    # id 3's prev_hash no longer matches the running chain head after 2 is gone.
    assert log.verify_chain() == (False, 3)


def test_audit_log_verify_detects_forged_tag(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Reject a modified durable chain tag."""
    path = str(tmp_path / "tag.db")
    log = AuditLog(path, hmac_secret="s")
    request.addfinalizer(log.close)
    log.log(_entry("a"))

    with closing(sqlite3.connect(path)) as con:
        con.execute("UPDATE audit_log SET chain_tag = 'deadbeef' WHERE id = 1")
        con.commit()

    assert log.verify_chain() == (False, 1)


def test_audit_log_wrong_secret_fails_tag_verification(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Reject a persisted tag when reopening with a different key."""
    path = str(tmp_path / "wrongkey.db")
    writer = AuditLog(path, hmac_secret="right")
    request.addfinalizer(writer.close)
    writer.log(_entry("a"))
    writer.close()

    # The content hash and linkage still check out, but the HMAC tag needs the
    # original secret — a reader with the wrong key cannot forge or verify it.
    reader = AuditLog(path, hmac_secret="wrong")
    request.addfinalizer(reader.close)
    assert reader.verify_chain() == (False, 1)


def test_audit_log_chain_continues_across_restart(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Extend the same verifiable chain after reopening the database."""
    path = str(tmp_path / "restart.db")
    first = AuditLog(path, hmac_secret="s")
    request.addfinalizer(first.close)
    first.log(_entry("a"))
    first.log(_entry("b"))
    first.close()

    reopened = AuditLog(path, hmac_secret="s")
    request.addfinalizer(reopened.close)
    reopened.log(_entry("c"))

    assert reopened.count() == 3
    assert reopened.verify_chain() == (True, None)


def test_audit_log_seals_new_rows_on_legacy_unsealed_database(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Extend legacy audit records with new sealed entries."""
    path = str(tmp_path / "legacy.db")
    # A pre-seal database: the original schema with no chain columns.
    with closing(sqlite3.connect(path)) as con:
        con.execute(
            "CREATE TABLE audit_log ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, prompt TEXT NOT NULL, "
            "response TEXT NOT NULL, model TEXT NOT NULL DEFAULT '', "
            "provider TEXT NOT NULL DEFAULT '', score REAL NOT NULL, "
            "approved INTEGER NOT NULL, verdict_confidence REAL NOT NULL DEFAULT 0.0, "
            "task_type TEXT NOT NULL DEFAULT '', domain TEXT NOT NULL DEFAULT '', "
            "latency_ms REAL NOT NULL DEFAULT 0.0, tenant_id TEXT NOT NULL DEFAULT '', "
            "human_override INTEGER, timestamp REAL NOT NULL)"
        )
        con.execute(
            "INSERT INTO audit_log (prompt, response, score, approved, timestamp) "
            "VALUES ('legacy', 'x', 0.5, 1, 5.0)"
        )
        con.commit()

    # Opening migrates the schema (ALTER TABLE adds the chain columns) and seals
    # subsequent rows; the legacy NULL-hash row is skipped by verify_chain.
    log = AuditLog(path, hmac_secret="s")
    request.addfinalizer(log.close)
    log.log(_entry("sealed"))

    assert log.count() == 2
    assert log.verify_chain() == (True, None)

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — audit sink failure semantics (fail closed in production)
"""An audit record that could not be written is never silent, and never in production.

These are the witnesses of the design ruling on DEF-DAI-007: a sink that cannot
connect or migrate refuses construction in production and reports itself
degraded elsewhere; a failed write is counted, reported and, in production,
answered with 503 and no verdict; one lost connection is retried once; the
schema migration is keyed by table, locked, and idempotent.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from director_ai.core.config import DirectorConfig
from director_ai.core.metrics import metrics
from director_ai.core.safety.audit import (
    AuditEntry,
    AuditLogger,
    AuditSinkError,
    SinkHealth,
)
from director_ai.enterprise.audit_pg import (
    DEFAULT_TABLE,
    SCHEMA_VERSION,
    PostgresAuditSink,
    migration_lock_key,
)
from director_ai.server import create_app

_REVIEW = {"prompt": "What is the capital of France?", "response": "Paris."}


def _entry(tenant: str = "t") -> AuditEntry:
    """Return one audit entry."""
    return AuditEntry(
        timestamp="2026-11-25T00:00:00Z",
        query_hash="0" * 16,
        response_length=5,
        approved=True,
        score=0.9,
        h_logical=0.1,
        h_factual=0.1,
        policy_violations=[],
        tenant_id=tenant,
        halt_reason="",
        latency_ms=1.0,
    )


def _counter(name: str) -> float:
    """Return a counter's total, 0 when it was never incremented."""
    counters: dict[str, dict[str, float]] = metrics.get_metrics()["counters"]
    return float(counters[name]["total"]) if name in counters else 0.0


def _rows(path: Path, sql: str) -> list[tuple[object, ...]]:
    """Run ``sql`` on the SQLite file and return its rows."""
    conn = sqlite3.connect(path)
    try:
        return list(conn.execute(sql).fetchall())
    finally:
        conn.close()


class _DeadSink:
    """A required sink whose every write fails, as a lost database would."""

    required = True

    def write(self, entry: AuditEntry) -> None:
        """Refuse the entry."""
        raise AuditSinkError("_DeadSink", "write_failed", "database gone")


@dataclass
class _Server:
    """A fast server app and its test client."""

    app: FastAPI
    client: TestClient

    def install_dead_audit(self, *, production_mode: bool) -> None:
        """Give the app an audit logger whose one required sink always fails."""
        audit = AuditLogger(production_mode=production_mode, hmac_secret="k" * 32)
        audit.add_sink(_DeadSink())
        self.app.state._state["audit"] = audit


@pytest.fixture
def server() -> Iterator[_Server]:
    """Yield a fast server with its lifespan running."""
    app = create_app(DirectorConfig.from_profile("fast"))
    with TestClient(app) as client:
        yield _Server(app, client)


@pytest.fixture
def sinks() -> Iterator[ExitStack]:
    """Close audit sinks opened by the test before releasing its temp directory."""
    with ExitStack() as stack:
        yield stack


# --- witness 1: production refuses a sink that cannot connect or migrate ----


def test_production_refuses_a_sink_that_cannot_connect(tmp_path: Path) -> None:
    """A connect failure raises AuditSinkError naming the key to fix."""
    url = f"sqlite:///{tmp_path}/missing-directory/audit.db"

    with pytest.raises(AuditSinkError, match="connect_failed") as caught:
        PostgresAuditSink(url, production_mode=True)

    assert caught.value.config_key == "audit_postgres_url"


def test_production_refuses_a_sink_that_cannot_migrate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A migration failure raises AuditSinkError; nothing runs half-migrated."""

    def broken(self: PostgresAuditSink, cur: object) -> None:
        """Fail the first migration step."""
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(PostgresAuditSink, "_apply_v1", broken)

    with pytest.raises(AuditSinkError, match="migration_failed"):
        PostgresAuditSink(f"sqlite:///{tmp_path}/audit.db", production_mode=True)


def test_outside_production_a_broken_sink_is_degraded_not_silent(
    tmp_path: Path,
    sinks: ExitStack,
) -> None:
    """The sink still builds, reports degraded, and refuses every write."""
    sink = sinks.enter_context(
        closing(PostgresAuditSink(f"sqlite:///{tmp_path}/missing/audit.db"))
    )

    assert sink.health() == SinkHealth(
        "PostgresAuditSink", status="degraded", reason="connect_failed"
    )
    with pytest.raises(AuditSinkError, match="disconnected"):
        sink.write(_entry())


# --- witness 2: production answers 503 with no verdict and claims nothing ---


@pytest.mark.parametrize("path", ["/v1/review", "/v1/process"])
def test_production_answers_503_with_no_verdict(server: _Server, path: str) -> None:
    """A review its audit sink could not record is a 503, never a verdict."""
    server.install_dead_audit(production_mode=True)
    approved_before = _counter("reviews_approved")
    rejected_before = _counter("reviews_rejected")
    body = _REVIEW if path == "/v1/review" else {"prompt": _REVIEW["prompt"]}

    response = server.client.post(path, json=body)

    assert response.status_code == 503
    payload = response.json()
    assert payload["detail"] == {
        "error": "audit_unavailable",
        "sink": "_DeadSink",
        "reason": "write_failed",
    }
    for verdict in ("approved", "coherence", "output", "halted"):
        assert verdict not in payload
    assert _counter("reviews_approved") == approved_before
    assert _counter("reviews_rejected") == rejected_before


def test_an_optional_sink_does_not_fail_a_production_review(server: _Server) -> None:
    """Only an explicit ``required = False`` lets production carry on."""
    audit = AuditLogger(production_mode=True, hmac_secret="k" * 32)
    optional = _DeadSink()
    optional.required = False
    audit.add_sink(optional)
    server.app.state._state["audit"] = audit

    response = server.client.post("/v1/review", json=_REVIEW)

    assert response.status_code == 200
    assert audit.degraded


class _FlakySink:
    """A required sink that keeps what it records and refuses its second write."""

    required = True

    def __init__(self) -> None:
        """Start with no rows."""
        self.rows: list[AuditEntry] = []
        self.writes = 0

    def write(self, entry: AuditEntry) -> None:
        """Record ``entry``, except on the second write."""
        self.writes += 1
        if self.writes == 2:
            raise AuditSinkError("_FlakySink", "write_failed", "database gone")
        self.rows.append(entry)


def _three_reviews(audit: AuditLogger) -> list[bool]:
    """Log an approved, an approved and a rejected review; return which raised.

    Each review asks a different question, so the three entry hashes differ.
    """
    raised: list[bool] = []
    for index, approved in enumerate((True, True, False)):
        try:
            audit.log_review(
                query=f"question {index}", response="r", approved=approved, score=0.9
            )
        except AuditSinkError:
            raised.append(True)
        else:
            raised.append(False)
    return raised


def _jsonl(path: Path) -> list[dict[str, object]]:
    """Return the JSONL file's records."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_production_appends_and_chains_only_what_the_required_sink_recorded(
    tmp_path: Path,
) -> None:
    """The JSONL equals the sink's rows, and both chains link with no break."""
    path = tmp_path / "audit.jsonl"
    audit = AuditLogger(path, hmac_secret="k" * 32, production_mode=True)
    sink = _FlakySink()
    audit.add_sink(sink)

    assert _three_reviews(audit) == [False, True, False]

    lines = _jsonl(path)
    assert [line["entry_hash"] for line in lines] == [r.entry_hash for r in sink.rows]
    assert [line["approved"] for line in lines] == [True, False]
    assert sink.rows[1].prev_hash == sink.rows[0].entry_hash
    assert audit.verify_chain(path) == (True, None)


def test_outside_production_the_jsonl_keeps_an_entry_the_sink_missed(
    tmp_path: Path,
) -> None:
    """Today's order: the JSONL has all three; the sink's chain has a gap."""
    path = tmp_path / "audit.jsonl"
    audit = AuditLogger(path, hmac_secret="k" * 32, production_mode=False)
    sink = _FlakySink()
    audit.add_sink(sink)

    assert _three_reviews(audit) == [False, False, False]

    lines = _jsonl(path)
    assert [line["approved"] for line in lines] == [True, True, False]
    assert [r.entry_hash for r in sink.rows] == [
        lines[0]["entry_hash"],
        lines[2]["entry_hash"],
    ]
    assert sink.rows[1].prev_hash == lines[1]["entry_hash"]
    assert sink.rows[1].prev_hash != sink.rows[0].entry_hash
    assert audit.verify_chain(path) == (True, None)
    assert [state.failures for state in audit.health()] == [1]


def test_a_503_review_moves_no_sector_policy_metric(server: _Server) -> None:
    """Findings are counted only for a review whose audit record was written."""
    body = {
        "prompt": "What is the standard FDIC limit?",
        "response": "FDIC insurance covers up to $500,000 per depositor.",
        "sector_policy": "banking",
        "evidence_refs": ["policy://fdic/deposit-insurance/current"],
        "numeric_evidence_refs": ["policy://fdic/deposit-insurance/current#limit"],
        "policy_refs": ["policy://financial-services/deposit-disclosures"],
    }
    server.install_dead_audit(production_mode=True)
    before = _counter("sector_policy_findings_total")

    refused = server.client.post("/v1/review", json=body)

    assert refused.status_code == 503
    assert _counter("sector_policy_findings_total") == before

    server.install_dead_audit(production_mode=False)
    answered = server.client.post("/v1/review", json=body)

    assert answered.status_code == 200
    assert _counter("sector_policy_findings_total") == before + 1


# --- witness 4: outside production, counted, degraded, still answered -------


def test_outside_production_a_failed_write_is_counted_and_degraded(
    server: _Server,
) -> None:
    """The review answers; the failure is counted and health says why."""
    server.install_dead_audit(production_mode=False)
    failures_before = _counter("audit_write_failures_total")

    review = server.client.post("/v1/review", json=_REVIEW)
    health = server.client.get("/v1/health")

    assert review.status_code == 200
    assert "approved" in review.json()
    assert _counter("audit_write_failures_total") == failures_before + 1
    assert 'reason="write_failed"' in metrics.prometheus_format()
    assert health.json()["status"] == "degraded"
    assert health.json()["audit"] == [
        {
            "sink": "_DeadSink",
            "status": "degraded",
            "reason": "write_failed",
            "failures": 1,
            "last_success_unix": None,
        }
    ]


# --- witness 5: one lost connection is retried once, nothing else is --------


def test_a_lost_connection_is_retried_once_and_the_record_written(
    tmp_path: Path,
    sinks: ExitStack,
) -> None:
    """A closed connection is replaced, the write lands, and the retry is counted."""
    db = tmp_path / "audit.db"
    sink = sinks.enter_context(closing(PostgresAuditSink(f"sqlite:///{db}")))
    retries_before = _counter("audit_write_retries_total")
    sink._conn.close()

    sink.write(_entry())

    assert _counter("audit_write_retries_total") == retries_before + 1
    assert _rows(db, f"SELECT COUNT(*) FROM {DEFAULT_TABLE}") == [(1,)]
    assert sink.health().status == "ok"


def test_any_other_error_is_not_retried(tmp_path: Path, sinks: ExitStack) -> None:
    """A missing table fails at once, uncounted as a retry."""
    db = tmp_path / "audit.db"
    sink = sinks.enter_context(closing(PostgresAuditSink(f"sqlite:///{db}")))
    sink._conn.execute(f"DROP TABLE {DEFAULT_TABLE}")
    retries_before = _counter("audit_write_retries_total")

    with pytest.raises(AuditSinkError, match="write_failed"):
        sink.write(_entry())

    assert _counter("audit_write_retries_total") == retries_before
    assert sink.health() == SinkHealth(
        "PostgresAuditSink", status="degraded", reason="write_failed"
    )


def test_a_connection_lost_twice_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sinks: ExitStack
) -> None:
    """The retry is bounded: a second loss raises instead of looping."""

    class _AlwaysClosed:
        """A connection whose cursor reports a closed database every time."""

        def cursor(self) -> object:
            """Fail as a closed SQLite connection does."""
            raise sqlite3.ProgrammingError("Cannot operate on a closed database.")

        def close(self) -> None:
            """Accept the close."""

    sink = sinks.enter_context(
        closing(PostgresAuditSink(f"sqlite:///{tmp_path}/audit.db"))
    )
    sink.close()
    monkeypatch.setattr(sink, "_sqlite_connection", _AlwaysClosed)
    sink._conn = _AlwaysClosed()

    with pytest.raises(AuditSinkError, match="connection_lost"):
        sink.write(_entry())


def test_a_connection_that_cannot_roll_back_is_replaced(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, sinks: ExitStack
) -> None:
    """A failed write whose rollback also fails leaves a fresh connection behind."""

    class _FailingCursor:
        """A cursor whose statement fails as a constraint violation does."""

        def execute(self, sql: str, params: tuple[object, ...] = ()) -> None:
            """Fail, but not as a lost connection."""
            raise sqlite3.IntegrityError("constraint failed")

        def close(self) -> None:
            """Accept the close."""

    class _Broken:
        """A connection whose statement fails and whose rollback fails too."""

        def __init__(self) -> None:
            """Start unclosed."""
            self.closed = False

        def cursor(self) -> _FailingCursor:
            """Return a cursor whose statement fails."""
            return _FailingCursor()

        def rollback(self) -> None:
            """Fail the rollback as well."""
            raise sqlite3.OperationalError("cannot rollback - no transaction")

        def close(self) -> None:
            """Record the close."""
            self.closed = True

    db = tmp_path / "audit.db"
    sink = sinks.enter_context(closing(PostgresAuditSink(f"sqlite:///{db}")))
    sink.close()
    broken = _Broken()
    sink._conn = broken

    with pytest.raises(AuditSinkError, match="write_failed"):
        sink.write(_entry())

    assert broken.closed
    assert sink._conn is not broken
    assert "could not roll back" in caplog.text
    sink.write(_entry())
    assert _rows(db, f"SELECT COUNT(*) FROM {DEFAULT_TABLE}") == [(1,)]


# --- witness 6: a second table migrates on its own --------------------------


def test_a_second_sink_on_another_table_is_migrated(
    tmp_path: Path, sinks: ExitStack
) -> None:
    """Each table has its own version rows, so neither shadows the other."""
    url = f"sqlite:///{tmp_path}/audit.db"
    sinks.enter_context(closing(PostgresAuditSink(url)))
    second = sinks.enter_context(
        closing(PostgresAuditSink(url, table_name="tenant_b_audit"))
    )

    second.write(_entry())

    versions = _rows(
        tmp_path / "audit.db",
        "SELECT table_name, MAX(version) FROM _schema_version GROUP BY table_name",
    )
    assert sorted(versions) == [
        (DEFAULT_TABLE, SCHEMA_VERSION),
        ("tenant_b_audit", SCHEMA_VERSION),
    ]


def test_legacy_version_rows_are_adopted_by_the_default_table(
    tmp_path: Path,
    sinks: ExitStack,
) -> None:
    """Rows written before table names existed belong to the default table."""
    db = tmp_path / "audit.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE _schema_version (id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "version INT NOT NULL, applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
    )
    conn.execute("INSERT INTO _schema_version (version) VALUES (1)")
    conn.commit()
    conn.close()

    sinks.enter_context(closing(PostgresAuditSink(f"sqlite:///{db}")))

    assert (
        _rows(db, "SELECT version FROM _schema_version WHERE table_name IS NULL") == []
    )
    assert (1,) in _rows(
        db, f"SELECT version FROM _schema_version WHERE table_name = '{DEFAULT_TABLE}'"
    )


# --- witness 7: the PostgreSQL migration order, pinned on a recording double -


class _Recorder:
    """A DB-API connection double that records every statement in order."""

    def __init__(self) -> None:
        """Start with no statements."""
        self.log: list[str] = []
        self.next_row: tuple[object, ...] = ("public",)

    def cursor(self) -> _Recorder:
        """Return itself as the cursor."""
        return self

    def execute(self, sql: str, params: tuple[object, ...] = ()) -> None:
        """Record the statement, with the lock key when there is one."""
        if "pg_advisory_xact_lock" in sql:
            self.log.append(f"LOCK {params[0]}")
        else:
            self.log.append(" ".join(sql.split()))
        self.next_row = ("public",) if "current_schema" in sql else (0,)

    def fetchone(self) -> tuple[object, ...]:
        """Return the schema name, or version 0."""
        return self.next_row

    def commit(self) -> None:
        """Record the commit."""
        self.log.append("COMMIT")

    def rollback(self) -> None:
        """Record a rollback."""
        self.log.append("ROLLBACK")

    def close(self) -> None:
        """Accept the close."""


def _recorded_migration(table: str) -> list[str]:
    """Run the PostgreSQL migration of ``table`` against the recorder."""
    with closing(PostgresAuditSink("sqlite://", table_name=table)) as sink:
        sink.close()
        recorder = _Recorder()
        sink._is_sqlite = False
        sink._conn = recorder
        sink._migrate()
        return recorder.log


def _transactions(log: list[str]) -> list[list[str]]:
    """Split a statement log at its commits."""
    groups: list[list[str]] = [[]]
    for statement in log:
        if statement == "COMMIT":
            groups.append([])
        else:
            groups[-1].append(statement)
    return [group for group in groups if group]


def test_the_lock_key_is_sha256_over_the_domain_and_table() -> None:
    """The key is the same on every server: SHA-256, first eight bytes, signed."""
    domain = "director-ai/audit-schema-migration/v1:public.director_audit_logs"
    expected = int.from_bytes(
        hashlib.sha256(domain.encode()).digest()[:8], "big", signed=True
    )

    assert migration_lock_key("public", "director_audit_logs") == expected
    assert migration_lock_key("public", "a") != migration_lock_key("public", "b")


def test_each_table_migration_takes_its_lock_before_reading_its_version() -> None:
    """BEGIN, lock, version read, DDL, version write, COMMIT, in that order."""
    schema_txn, version_table_txn, table_txn = _transactions(
        _recorded_migration(DEFAULT_TABLE)
    )

    assert schema_txn == ["SELECT current_schema()"]
    assert (
        version_table_txn[0]
        == f"LOCK {migration_lock_key('public', '_schema_version')}"
    )
    assert table_txn[0] == f"LOCK {migration_lock_key('public', DEFAULT_TABLE)}"
    assert table_txn[1].startswith(
        "SELECT COALESCE(MAX(version), 0) FROM _schema_version"
    )
    assert table_txn[2].startswith(f'CREATE TABLE IF NOT EXISTS "{DEFAULT_TABLE}"')
    assert table_txn[-1].startswith("INSERT INTO _schema_version (version, table_name)")
    assert all(
        statement.startswith(("LOCK", "SELECT", "INSERT", "CREATE", "ALTER"))
        for statement in table_txn
    )
    alters = [s for s in version_table_txn + table_txn if s.startswith("ALTER")]
    assert alters
    assert all("ADD COLUMN IF NOT EXISTS" in statement for statement in alters)


def test_two_tables_lock_different_keys() -> None:
    """Two sinks on two tables never wait on each other's table lock."""
    first = _transactions(_recorded_migration("table_a"))[2][0]
    second = _transactions(_recorded_migration("table_b"))[2][0]

    assert first != second


# --- witness 8: re-running a migration step succeeds ------------------------


def test_rerunning_v3_on_a_migrated_table_succeeds(
    tmp_path: Path, sinks: ExitStack
) -> None:
    """A v3 whose version row was lost re-runs over its existing columns."""
    db = tmp_path / "audit.db"
    sinks.enter_context(closing(PostgresAuditSink(f"sqlite:///{db}")))
    conn = sqlite3.connect(db)
    conn.execute("DELETE FROM _schema_version WHERE version = 3")
    conn.commit()
    conn.close()

    sink = sinks.enter_context(
        closing(PostgresAuditSink(f"sqlite:///{db}", production_mode=True))
    )
    sink.write(_entry())

    assert _rows(
        db,
        f"SELECT MAX(version) FROM _schema_version WHERE table_name = '{DEFAULT_TABLE}'",
    ) == [(SCHEMA_VERSION,)]

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — the audit failure paths the sink-failure tests left unexercised
"""The audit paths a changed-line coverage run found unexercised.

The sink-failure tests drove every path of the audit change but six:
- a required sink failing with a plain exception;
- a sink that reports its own degraded state;
- the PostgreSQL sink returning its construction connection to a pool;
- a schema error other than a duplicate column;
- a lost connection whose return to the pool fails;
- a lost connection whose close fails.

Each is driven here. The cleanup failures are logged, never raised, so
the write's own error is the one a caller sees.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

from director_ai.core.safety.audit import (
    AuditEntry,
    AuditLogger,
    AuditSinkError,
    SinkHealth,
)
from director_ai.enterprise.audit_pg import PostgresAuditSink


class _DiskFull:
    """A required sink whose write fails with a plain operating-system error."""

    required = True

    def write(self, entry: AuditEntry) -> None:
        """Fail as a full disk would."""
        raise OSError("disk full")


class _SelfReporting:
    """An optional sink that reports its own state."""

    required = False

    def __init__(self, status: str, reason: str = "") -> None:
        """Hold the state ``health`` reports."""
        self.state = SinkHealth("ignored", status=status, reason=reason)

    def write(self, entry: AuditEntry) -> None:
        """Accept the entry."""

    def health(self) -> SinkHealth:
        """Report the held state."""
        return self.state


class _Pool:
    """A connection pool double that records each returned connection."""

    def __init__(self, *, fail: bool = False) -> None:
        """Start with nothing returned; ``fail`` makes every return fail."""
        self.fail = fail
        self.returned: list[tuple[object, bool]] = []

    def putconn(self, conn: object, close: bool = False) -> None:
        """Record the connection and whether it was closed, or fail."""
        if self.fail:
            raise RuntimeError("pool already closed")
        self.returned.append((conn, close))


class _Unclosable:
    """A lost connection whose close fails."""

    def close(self) -> None:
        """Fail the close."""
        raise sqlite3.ProgrammingError("Cannot operate on a closed database.")


class _SchemaErrorCursor:
    """A cursor whose ALTER fails for a reason other than a duplicate column."""

    def execute(self, sql: str, params: tuple[object, ...] = ()) -> None:
        """Fail as a missing table does."""
        raise sqlite3.OperationalError("no such table: missing_table")


@pytest.fixture
def sink(tmp_path: Path) -> Iterator[PostgresAuditSink]:
    """Open a SQLite-backed sink and release it after the test."""
    with closing(PostgresAuditSink(f"sqlite:///{tmp_path}/audit.db")) as audit_sink:
        yield audit_sink


def test_a_required_sinks_plain_error_fails_the_review_as_write_failed() -> None:
    """In production the review raises AuditSinkError, caused by the original error."""
    audit = AuditLogger(production_mode=True, hmac_secret="k" * 32)
    audit.add_sink(_DiskFull())

    with pytest.raises(AuditSinkError) as raised:
        audit.log_review("What is the capital of France?", "Paris.", True, 0.9)

    assert raised.value.sink == "_DiskFull"
    assert raised.value.reason == "write_failed"
    assert "disk full" in str(raised.value)
    assert isinstance(raised.value.__cause__, OSError)


def test_a_sinks_own_degraded_state_is_reported() -> None:
    """A sink that says it is degraded is reported so; one that says ok keeps the logger's view."""
    audit = AuditLogger(hmac_secret="k" * 32)
    audit.add_sink(_SelfReporting("degraded", "replica_lag"))

    assert audit.health() == [
        SinkHealth("_SelfReporting", status="degraded", reason="replica_lag")
    ]
    assert audit.degraded

    healthy = AuditLogger(hmac_secret="k" * 32)
    healthy.add_sink(_SelfReporting("ok"))
    assert healthy.health() == [SinkHealth("_SelfReporting")]
    assert not healthy.degraded


def test_the_construction_connection_returns_to_its_pool(
    sink: PostgresAuditSink, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pooled sink hands its migration connection back, and keeps none."""
    pool, conn = _Pool(), object()
    with monkeypatch.context() as patch:
        patch.setattr(sink, "_pool", pool)
        patch.setattr(sink, "_conn", conn)
        sink._release_construction_connection()
        assert pool.returned == [(conn, False)]
        assert sink._conn is None


def test_a_schema_error_other_than_a_duplicate_column_is_raised(
    sink: PostgresAuditSink,
) -> None:
    """Only "duplicate column name" means the column exists; anything else fails."""
    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        sink._add_column(_SchemaErrorCursor(), "missing_table", "extra", "TEXT")


def test_a_lost_pooled_connection_is_closed_in_the_pool(
    sink: PostgresAuditSink, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pool closes a lost connection rather than lending it again."""
    pool, conn = _Pool(), object()
    with monkeypatch.context() as patch:
        patch.setattr(sink, "_pool", pool)
        sink._drop_connection(conn, lost=True)

    assert pool.returned == [(conn, True)]


def test_a_failed_pool_return_is_logged_not_raised(
    sink: PostgresAuditSink,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The write's own error stays the one the caller sees."""
    with monkeypatch.context() as patch:
        patch.setattr(sink, "_pool", _Pool(fail=True))
        sink._drop_connection(object(), lost=True)

    assert "could not close a lost connection" in caplog.text
    assert "pool already closed" in caplog.text


def test_a_failed_close_is_logged_not_raised(
    sink: PostgresAuditSink, caplog: pytest.LogCaptureFixture
) -> None:
    """Without a pool the lost connection is closed; a failed close is only logged."""
    live_connection = sink._conn
    sink._drop_connection(_Unclosable(), lost=True)

    assert sink._conn is live_connection
    assert "could not close a lost connection" in caplog.text
    assert "closed database" in caplog.text

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — Audit sink lifecycle tests

"""Exercise SQLite audit sink ownership through the server lifespan."""

from __future__ import annotations

import sqlite3
from contextlib import closing, nullcontext
from pathlib import Path

import httpx
import pytest

from director_ai.core.config import DirectorConfig
from director_ai.core.safety.audit import AuditSinkError
from director_ai.enterprise.audit_pg import PostgresAuditSink
from director_ai.server import create_app


class LifespanInterruptedError(RuntimeError):
    """Signal an exception through the running server lifespan."""


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupted", [False, True])
async def test_server_releases_audit_sink(tmp_path: Path, interrupted: bool) -> None:
    """Close the real SQLite database when the server leaves its lifespan."""
    database = tmp_path / "audit.db"
    app = create_app(
        DirectorConfig(use_nli=False, audit_postgres_url=f"sqlite:///{database}")
    )
    exit_context = (
        pytest.raises(LifespanInterruptedError) if interrupted else nullcontext()
    )

    with exit_context:
        async with app.router.lifespan_context(app):
            audit = app.state._state["audit"]
            (sink,) = audit._sinks
            assert isinstance(sink, PostgresAuditSink)
            connection: sqlite3.Connection = sink._conn
            assert sink.count() == 0
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                response = await client.post(
                    "/v1/review",
                    json={"prompt": "What is two plus two?", "response": "Four."},
                )
            assert response.status_code == 200
            entry = audit.log_review("query", "response", True, 0.9)
            assert sink.count() >= 1
            if interrupted:
                raise LifespanInterruptedError

    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        connection.execute("SELECT 1")
    with pytest.raises(AuditSinkError, match="disconnected"):
        sink.write(entry)
    with closing(sqlite3.connect(database)) as reopened:
        assert (
            reopened.execute("SELECT COUNT(*) FROM director_audit_logs").fetchone()[0]
            >= 1
        )
    sink.close()


@pytest.mark.parametrize("close_reports_error", [False, True])
def test_failed_migration_releases_connection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    close_reports_error: bool,
) -> None:
    """Close the real database when the constructor cannot migrate its schema."""
    database = tmp_path / "incompatible.db"
    with closing(sqlite3.connect(database)) as schema:
        schema.execute("CREATE VIEW _schema_version AS SELECT 1 AS version")

    class CloseReportingConnection(sqlite3.Connection):
        """Close SQLite and report an I/O error back to the caller."""

        def close(self) -> None:
            """Release the actual database before reporting the error."""
            super().close()
            raise sqlite3.OperationalError("could not confirm close")

    opened: list[sqlite3.Connection] = []
    open_database = PostgresAuditSink._sqlite_connection

    def record_connection(sink: PostgresAuditSink) -> sqlite3.Connection:
        """Keep a reference to the database opened by the real sink."""
        if close_reports_error:
            connection = sqlite3.connect(database, factory=CloseReportingConnection)
        else:
            connection = open_database(sink)
        assert isinstance(connection, sqlite3.Connection)
        opened.append(connection)
        return connection

    monkeypatch.setattr(PostgresAuditSink, "_sqlite_connection", record_connection)
    with pytest.raises(AuditSinkError, match="migration_failed") as raised:
        PostgresAuditSink(f"sqlite:///{database}", production_mode=True)

    assert isinstance(raised.value.__cause__, sqlite3.OperationalError)
    assert (
        "Failed to close audit sink after construction failure" in caplog.text
    ) is close_reports_error
    (connection,) = opened
    try:
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            connection.execute("SELECT 1")
    finally:
        sqlite3.Connection.close(connection)

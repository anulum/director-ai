# SPDX-License-Identifier: LicenseRef-BUSL-1.1-ANULUM-TDM
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — Enterprise Postgres Audit Sink

"""Immutable audit logging to PostgreSQL (or SQLite for testing).

A sink that cannot connect or migrate is never silently disabled. In
``production_mode`` its construction raises :class:`AuditSinkError`; otherwise
it reports itself ``degraded`` and every write raises, which the audit logger
counts and logs. A write that loses its connection is retried once on a fresh
connection; any other failure is not retried.

Schema migrations run per table, forward only, with their version rows keyed by
table name. On PostgreSQL each table's migration is one transaction whose first
statement is ``pg_advisory_xact_lock`` on :func:`migration_lock_key`, so two
processes starting together apply it once, in turn. Every DDL step is
idempotent. The indexes are built inside that locked transaction, which holds
the table while they build; on a large existing table, create them first by
hand, for example ``CREATE INDEX CONCURRENTLY IF NOT EXISTS
"idx_director_audit_logs_tenant" ON "director_audit_logs" (tenant_id)`` and the
same for ``created_at``, and the migration then finds them.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import sqlite3
import threading
from collections.abc import Callable
from typing import Any

from ..core.metrics import metrics
from ..core.safety.audit import AuditEntry, AuditSinkError, SinkHealth

logger = logging.getLogger("DirectorAI.Audit.PG")

SCHEMA_VERSION = 3
DEFAULT_TABLE = "director_audit_logs"
_LOCK_DOMAIN = "director-ai/audit-schema-migration/v1:"
_VERSION_TABLE = "_schema_version"
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")

_COLUMNS = (
    "timestamp",
    "query_hash",
    "response_length",
    "approved",
    "score",
    "h_logical",
    "h_factual",
    "policy_violations",
    "tenant_id",
    "halt_reason",
    "latency_ms",
    "kb_snapshot_root",
    "kb_snapshot_revision",
    "kb_snapshot_record_count",
    "kb_snapshot_retraction_count",
    "kb_snapshot_replacement_count",
)


def migration_lock_key(schema: str, table: str) -> int:
    """Return the advisory-lock key of one table's schema migration.

    The key is the first eight bytes of SHA-256 over a fixed domain string and
    ``schema.table``, read as a signed 64-bit integer, so it is the same on
    every server and every Python version, unlike PostgreSQL's ``hashtext``.

    Parameters
    ----------
    schema : str
        The schema the table lives in.
    table : str
        The table name.

    Returns
    -------
    int
        A value in the range of PostgreSQL's ``bigint``.
    """
    digest = hashlib.sha256(f"{_LOCK_DOMAIN}{schema}.{table}".encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=True)


def _is_connection_loss(exc: BaseException) -> bool:
    """Return whether ``exc`` is the driver reporting a lost connection."""
    if isinstance(exc, sqlite3.ProgrammingError):
        return "closed" in str(exc).lower()
    return any(
        kind.__module__.split(".")[0] == "psycopg2"
        and kind.__name__ in {"OperationalError", "InterfaceError"}
        for kind in type(exc).__mro__
    )


class PostgresAuditSink:
    """Synchronous Postgres/SQLite sink for immutable audit trails.

    Includes forward-only schema migrations tracked per table in a
    ``_schema_version`` table. Use ``query()`` to retrieve audit records for
    dashboarding.

    Parameters
    ----------
    db_url : str
        ``postgresql://…`` or ``sqlite:///path``.
    table_name : str
        The audit table.
    pool_min, pool_max : int
        The PostgreSQL connection pool's bounds.
    production_mode : bool
        When True, a failed connect or migration raises
        :class:`AuditSinkError` instead of leaving the sink degraded.
    required : bool
        Whether the audit logger must fail a review that this sink could not
        record (in production). Only an explicit ``False`` makes it optional.

    Raises
    ------
    AuditSinkError
        In ``production_mode``, when the connect or the migration fails.
    """

    def __init__(
        self,
        db_url: str,
        table_name: str = DEFAULT_TABLE,
        pool_min: int = 1,
        pool_max: int = 5,
        *,
        production_mode: bool = False,
        required: bool = True,
    ):
        self.db_url = db_url
        self.production_mode = production_mode
        self.required = required
        self._name = type(self).__name__
        self._health = SinkHealth(self._name)
        self._schema = "main"
        self.table_name = _validate_identifier(table_name, "table_name")
        self._table_sql = _quote_identifier(self.table_name)
        self._tenant_index_sql = _quote_identifier(f"idx_{self.table_name}_tenant")
        self._ts_index_sql = _quote_identifier(f"idx_{self.table_name}_ts")
        self._lock = threading.Lock()
        self._conn: Any = None
        self._pool: Any = None
        self._is_sqlite = db_url.startswith("sqlite")
        self._pool_min = pool_min
        self._pool_max = pool_max
        self._connect()

    def _connect(self) -> None:
        """Connect and migrate; a failure is raised in production, reported otherwise."""
        try:
            if self._is_sqlite:
                self._conn = self._sqlite_connection()
            else:
                import psycopg2.pool

                self._pool = psycopg2.pool.ThreadedConnectionPool(
                    self._pool_min,
                    self._pool_max,
                    self.db_url,
                )
                self._conn = self._pool.getconn()
        except Exception as exc:
            self._fail_construction("connect_failed", exc)
            return
        try:
            self._migrate()
        except Exception as exc:
            self._fail_construction("migration_failed", exc)
            return
        self._release_construction_connection()
        logger.info(
            "Audit sink ready: %s (table: %s, schema v%d)",
            "SQLite" if self._is_sqlite else "Postgres",
            self.table_name,
            SCHEMA_VERSION,
        )

    def close(self) -> None:
        """Release the database resources after all sink operations finish.

        Repeated calls are safe. A closed sink refuses writes as disconnected.
        """
        with self._lock:
            pool, self._pool = self._pool, None
            conn, self._conn = self._conn, None
        if pool is not None:
            pool.closeall()
        elif conn is not None:
            conn.close()

    def _sqlite_connection(self) -> Any:
        """Open the SQLite database named by the URL."""
        path = self.db_url.replace("sqlite:///", "").replace("sqlite://", "")
        return sqlite3.connect(path or ":memory:", check_same_thread=False)

    def _release_construction_connection(self) -> None:
        """Return the pooled connection used to migrate; SQLite keeps its own."""
        if self._pool and self._conn is not None:
            self._pool.putconn(self._conn)
            self._conn = None

    def _fail_construction(self, reason: str, exc: BaseException) -> None:
        """Refuse in production; otherwise mark the sink degraded, never silent."""
        try:
            self.close()
        except Exception:
            logger.exception("Failed to close audit sink after construction failure")
        self._health = SinkHealth(self._name, status="degraded", reason=reason)
        logger.error("Audit sink %s %s: %s", self._name, reason, exc)
        if self.production_mode:
            raise AuditSinkError(
                self._name, reason, str(exc), config_key="audit_postgres_url"
            ) from exc

    def health(self) -> SinkHealth:
        """Return the sink's own state: ``ok``, or ``degraded`` with its reason."""
        return self._health

    def _get_conn(self) -> Any:
        """Borrow a connection from pool (Postgres) or return the single conn (SQLite)."""
        if self._pool:
            return self._pool.getconn()
        return self._conn

    def _put_conn(self, conn: Any) -> None:
        """Return a connection to the pool (no-op for SQLite)."""
        if self._pool and conn is not None:
            self._pool.putconn(conn)

    # ── Schema migration ──────────────────────────────────────────────

    def _migrate(self) -> None:
        """Bring the version table, then this table, to the current schema.

        Each step is its own transaction. On PostgreSQL each begins with the
        advisory lock of what it changes, and the table's version is read only
        after that lock, so two processes never both apply a version.
        """
        conn = self._conn
        with self._lock:
            cur = conn.cursor()
            try:
                if not self._is_sqlite:
                    cur.execute("SELECT current_schema()")
                    self._schema = str(cur.fetchone()[0])
                    conn.commit()
                self._lock_migration(cur, _VERSION_TABLE)
                self._ensure_version_table(cur)
                conn.commit()
                self._lock_migration(cur, self.table_name)
                current = self._current_version(cur)
                if current < 1:
                    self._apply_v1(cur)
                if current < 2:
                    self._apply_v2(cur)
                if current < 3:
                    self._apply_v3(cur)
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                cur.close()

    def _lock_migration(self, cur: Any, table: str) -> None:
        """Take the transaction-scoped advisory lock of ``table`` (PostgreSQL)."""
        if not self._is_sqlite:
            cur.execute(
                "SELECT pg_advisory_xact_lock(%s)",
                (migration_lock_key(self._schema, table),),
            )

    def _ensure_version_table(self, cur: Any) -> None:
        """Create the version table, keyed by table name; adopt legacy rows."""
        pk = (
            "INTEGER PRIMARY KEY AUTOINCREMENT"
            if self._is_sqlite
            else "SERIAL PRIMARY KEY"
        )
        cur.execute(
            f"CREATE TABLE IF NOT EXISTS {_VERSION_TABLE} ("
            f"id {pk}, version INT NOT NULL, table_name VARCHAR(63), "
            f"applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)",
        )
        self._add_column(cur, _VERSION_TABLE, "table_name", "VARCHAR(63)")
        cur.execute(
            "UPDATE _schema_version SET table_name = ? WHERE table_name IS NULL"
            if self._is_sqlite
            else "UPDATE _schema_version SET table_name = %s WHERE table_name IS NULL",
            (DEFAULT_TABLE,),
        )

    def _add_column(self, cur: Any, table: str, column: str, definition: str) -> None:
        """Add ``column`` unless it exists, so a re-run migration completes."""
        quoted = _quote_identifier(table)
        if not self._is_sqlite:
            cur.execute(
                f"ALTER TABLE {quoted} ADD COLUMN IF NOT EXISTS {column} {definition}"
            )
            return
        try:
            cur.execute(f"ALTER TABLE {quoted} ADD COLUMN {column} {definition}")
        except sqlite3.OperationalError as exc:
            if "duplicate column name" not in str(exc).lower():
                raise

    def _current_version(self, cur: Any) -> int:
        """Return this table's schema version, 0 when it has none."""
        cur.execute(
            "SELECT COALESCE(MAX(version), 0) FROM _schema_version WHERE table_name = ?"
            if self._is_sqlite
            else "SELECT COALESCE(MAX(version), 0) FROM _schema_version "
            "WHERE table_name = %s",
            (self.table_name,),
        )
        return int(cur.fetchone()[0])

    def _set_version(self, cur: Any, version: int) -> None:
        """Record that this table reached ``version``."""
        cur.execute(
            "INSERT INTO _schema_version (version, table_name) VALUES (?, ?)"
            if self._is_sqlite
            else "INSERT INTO _schema_version (version, table_name) VALUES (%s, %s)",
            (version, self.table_name),
        )

    def _apply_v1(self, cur: Any) -> None:
        bool_type = "INTEGER" if self._is_sqlite else "BOOLEAN"
        pk = (
            "INTEGER PRIMARY KEY AUTOINCREMENT"
            if self._is_sqlite
            else "SERIAL PRIMARY KEY"
        )
        cur.execute(
            f"CREATE TABLE IF NOT EXISTS {self._table_sql} ("
            f"id {pk},"
            f"timestamp VARCHAR(64) NOT NULL,"
            f"query_hash VARCHAR(64) NOT NULL,"
            f"response_length INT NOT NULL,"
            f"approved {bool_type} NOT NULL,"
            f"score FLOAT NOT NULL,"
            f"h_logical FLOAT NOT NULL,"
            f"h_factual FLOAT NOT NULL,"
            f"policy_violations TEXT NOT NULL,"
            f"tenant_id VARCHAR(128) NOT NULL,"
            f"halt_reason TEXT NOT NULL,"
            f"latency_ms FLOAT NOT NULL,"
            f"created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)",
        )
        self._set_version(cur, 1)

    def _apply_v2(self, cur: Any) -> None:
        cur.execute(
            f"CREATE INDEX IF NOT EXISTS {self._tenant_index_sql} "
            f"ON {self._table_sql} (tenant_id)",
        )
        cur.execute(
            f"CREATE INDEX IF NOT EXISTS {self._ts_index_sql} "
            f"ON {self._table_sql} (created_at)",
        )
        self._set_version(cur, 2)

    def _apply_v3(self, cur: Any) -> None:
        for column, definition in (
            ("kb_snapshot_root", "VARCHAR(64) NOT NULL DEFAULT ''"),
            ("kb_snapshot_revision", "INT NOT NULL DEFAULT 0"),
            ("kb_snapshot_record_count", "INT NOT NULL DEFAULT 0"),
            ("kb_snapshot_retraction_count", "INT NOT NULL DEFAULT 0"),
            ("kb_snapshot_replacement_count", "INT NOT NULL DEFAULT 0"),
        ):
            self._add_column(cur, self.table_name, column, definition)
        self._set_version(cur, 3)

    # ── Write ─────────────────────────────────────────────────────────

    def write(self, entry: AuditEntry) -> None:
        """Write a single AuditEntry immutably.

        Raises
        ------
        AuditSinkError
            When the entry was not recorded: the sink is disconnected, the
            write failed, or the connection was lost twice.
        """
        ph = "?" if self._is_sqlite else "%s"
        placeholders = ", ".join([ph] * len(_COLUMNS))
        sql = f"INSERT INTO {self._table_sql} ({', '.join(_COLUMNS)}) VALUES ({placeholders})"  # nosec B608
        values = (
            entry.timestamp,
            entry.query_hash,
            entry.response_length,
            int(entry.approved) if self._is_sqlite else entry.approved,
            entry.score,
            entry.h_logical,
            entry.h_factual,
            json.dumps(entry.policy_violations),
            entry.tenant_id,
            entry.halt_reason,
            entry.latency_ms,
            entry.kb_snapshot_root,
            entry.kb_snapshot_revision,
            entry.kb_snapshot_record_count,
            entry.kb_snapshot_retraction_count,
            entry.kb_snapshot_replacement_count,
        )
        self._run_write(lambda cur: cur.execute(sql, values))

    def _run_write(self, operation: Callable[[Any], object]) -> None:
        """Run one write transaction; retry once, only after a lost connection.

        A lost connection is a closed SQLite connection, or psycopg2's
        ``OperationalError`` or ``InterfaceError``. psycopg2's
        ``OperationalError`` also covers deadlocks, serialisation failures
        (``TransactionRollbackError``) and cancelled statements, so those are
        retried once too. The retry uses a fresh connection and is counted in
        ``audit_write_retries_total``. Any other error is not retried, and a
        second failure raises.
        """
        for attempt in (1, 2):
            conn = self._get_conn()
            if conn is None:
                raise AuditSinkError(
                    self._name,
                    "disconnected",
                    self._health.reason,
                    config_key="audit_postgres_url",
                )
            try:
                cur = conn.cursor()
                try:
                    operation(cur)
                finally:
                    cur.close()
                conn.commit()
            except Exception as exc:
                lost = _is_connection_loss(exc)
                self._drop_connection(conn, lost)
                if lost and attempt == 1:
                    metrics.inc_labeled(
                        "audit_write_retries_total", {"sink": self._name}
                    )
                    continue
                reason = "connection_lost" if lost else "write_failed"
                self._health = SinkHealth(self._name, status="degraded", reason=reason)
                raise AuditSinkError(self._name, reason, str(exc)) from exc
            self._put_conn(conn)
            self._health = SinkHealth(self._name)
            return

    def _drop_connection(self, conn: Any, lost: bool) -> None:
        """Roll back and return ``conn``; replace it when its connection was lost.

        A connection that cannot even roll back is replaced too. A failure
        here is logged, never raised: the write's own error is the one the
        caller must see.
        """
        if not lost:
            try:
                conn.rollback()
            except Exception as exc:
                logger.warning(
                    "Audit sink %s could not roll back; replacing the connection: %s",
                    self._name,
                    exc,
                )
            else:
                self._put_conn(conn)
                return
        if self._pool:
            try:
                self._pool.putconn(conn, close=True)
            except Exception as exc:
                logger.warning(
                    "Audit sink %s could not close a lost connection: %s",
                    self._name,
                    exc,
                )
            return
        try:
            conn.close()
        except Exception as exc:
            logger.warning(
                "Audit sink %s could not close a lost connection: %s", self._name, exc
            )
        with self._lock:
            if conn is self._conn:
                self._conn = self._sqlite_connection()

    async def async_write(self, entry: AuditEntry) -> None:
        """Non-blocking write for async callers (FastAPI handlers)."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self.write, entry)

    async def async_write_batch(self, entries: list[AuditEntry]) -> int:
        """Non-blocking batch write for async callers."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.write_batch, entries)

    def write_batch(self, entries: list[AuditEntry]) -> int:
        """Write multiple entries in a single transaction. Returns count written.

        Raises
        ------
        AuditSinkError
            When the batch was not recorded; see :meth:`write`.
        """
        if not entries:
            return 0
        ph = "?" if self._is_sqlite else "%s"
        placeholders = ", ".join([ph] * len(_COLUMNS))
        sql = f"INSERT INTO {self._table_sql} ({', '.join(_COLUMNS)}) VALUES ({placeholders})"  # nosec B608
        rows = [
            (
                e.timestamp,
                e.query_hash,
                e.response_length,
                int(e.approved) if self._is_sqlite else e.approved,
                e.score,
                e.h_logical,
                e.h_factual,
                json.dumps(e.policy_violations),
                e.tenant_id,
                e.halt_reason,
                e.latency_ms,
                e.kb_snapshot_root,
                e.kb_snapshot_revision,
                e.kb_snapshot_record_count,
                e.kb_snapshot_retraction_count,
                e.kb_snapshot_replacement_count,
            )
            for e in entries
        ]
        self._run_write(lambda cur: cur.executemany(sql, rows))
        return len(rows)

    # ── Query ─────────────────────────────────────────────────────────

    def query(
        self,
        tenant_id: str | None = None,
        approved: bool | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Retrieve audit records with optional filters."""
        conn = self._get_conn()
        if conn is None:
            return []
        cur: Any | None = None
        ph = "?" if self._is_sqlite else "%s"
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id is not None:
            clauses.append(f"tenant_id = {ph}")
            params.append(tenant_id)
        if approved is not None:
            val = int(approved) if self._is_sqlite else approved
            clauses.append(f"approved = {ph}")
            params.append(val)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT {', '.join(_COLUMNS)}, created_at FROM {self._table_sql}"  # nosec B608
            f"{where} ORDER BY created_at DESC LIMIT {ph}"
        )
        params.append(limit)
        try:
            cur = conn.cursor()
            cur.execute(sql, params)
            cols = list(_COLUMNS) + ["created_at"]
            return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]
        except Exception as e:
            logger.error("Audit query failed: %s", e)
            return []
        finally:
            if cur is not None:
                cur.close()
            self._put_conn(conn)

    def count(self, tenant_id: str | None = None) -> int:
        """Count audit records, optionally filtered by tenant."""
        conn = self._get_conn()
        if conn is None:
            return 0
        cur: Any | None = None
        ph = "?" if self._is_sqlite else "%s"
        if tenant_id is not None:
            sql = f"SELECT COUNT(*) FROM {self._table_sql} WHERE tenant_id = {ph}"  # nosec B608
            params: tuple[Any, ...] = (tenant_id,)
        else:
            sql = f"SELECT COUNT(*) FROM {self._table_sql}"  # nosec B608
            params = ()
        try:
            cur = conn.cursor()
            cur.execute(sql, params)
            return int(cur.fetchone()[0])
        except Exception as e:
            logger.error("Audit count failed: %s", e)
            return 0
        finally:
            if cur is not None:
                cur.close()
            self._put_conn(conn)


def _validate_identifier(value: str, label: str) -> str:
    if not _IDENTIFIER_RE.fullmatch(value):
        raise ValueError(
            f"Invalid {label}: {value!r}. Use 1-63 ASCII letters, numbers, "
            "or underscores, starting with a letter or underscore.",
        )
    return value


def _quote_identifier(value: str) -> str:
    return f'"{_validate_identifier(value, "identifier")}"'

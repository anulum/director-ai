# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
"""Multi-angle tests for feedback store (online calibration pipeline).

Covers: empty store, report/retrieve, multiple reports, domain filtering,
limit, disagreement detection, training data export, parametrised
domains/limits, pipeline integration with calibrator, and performance.
"""

from __future__ import annotations

import sqlite3
import sys
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

import director_ai.core.calibration.feedback_store as feedback_store_mod
from director_ai.core.calibration.feedback_store import FeedbackStore


class TestFeedbackStoreBasic:
    """Check the persistent correction store's basic lifecycle and queries."""

    def test_empty_store(self, tmp_path: Path) -> None:
        """Read an empty store before any correction is reported."""
        store = FeedbackStore(tmp_path / "test.db")
        assert store.count() == 0
        assert store.get_corrections() == []
        store.close()

    def test_report_and_retrieve(self, tmp_path: Path) -> None:
        """Round-trip correction, domain and review metadata."""
        store = FeedbackStore(tmp_path / "test.db")
        store.report(
            "What is X?",
            "X is Y.",
            True,
            False,
            0.7,
            review_id="rev-1",
            tenant_id="tenant-a",
        )
        assert store.count() == 1
        corrections = store.get_corrections()
        assert len(corrections) == 1
        assert corrections[0].prompt == "What is X?"
        assert corrections[0].guardrail_approved is True
        assert corrections[0].human_approved is False
        assert corrections[0].guardrail_score == 0.7
        assert corrections[0].review_id == "rev-1"
        assert corrections[0].tenant_id == "tenant-a"
        store.close()

    def test_multiple_reports(self, tmp_path: Path) -> None:
        """Retain every correction across repeated inserts."""
        store = FeedbackStore(tmp_path / "test.db")
        for i in range(10):
            store.report(f"q{i}", f"a{i}", i % 2 == 0, i % 3 == 0, i / 10)
        assert store.count() == 10
        store.close()

    def test_domain_filter(self, tmp_path: Path) -> None:
        """Filter corrections and counts by domain."""
        store = FeedbackStore(tmp_path / "test.db")
        store.report("q1", "a1", True, True, domain="medical")
        store.report("q2", "a2", True, False, domain="finance")
        store.report("q3", "a3", False, False, domain="medical")
        assert store.count(domain="medical") == 2
        assert store.count(domain="finance") == 1
        medical = store.get_corrections(domain="medical")
        assert len(medical) == 2
        store.close()

    def test_limit(self, tmp_path: Path) -> None:
        """Limit the returned correction rows."""
        store = FeedbackStore(tmp_path / "test.db")
        for i in range(20):
            store.report(f"q{i}", f"a{i}", True, True)
        assert len(store.get_corrections(limit=5)) == 5
        store.close()

    def test_closed_store_rejects_operations(self, tmp_path: Path) -> None:
        """Reject queries after close and allow repeated close."""
        store = FeedbackStore(tmp_path / "test.db")
        store.close()

        with pytest.raises(RuntimeError, match="closed"):
            store.count()

        store.close()


class TestDisagreements:
    """Check retrieval of disagreements between the guard and human review."""

    def test_get_disagreements(self, tmp_path: Path) -> None:
        """Return only rows where human and guard decisions disagree."""
        store = FeedbackStore(tmp_path / "test.db")
        store.report("q1", "a1", True, True)  # agree
        store.report("q2", "a2", True, False)  # disagree (FP)
        store.report("q3", "a3", False, True)  # disagree (FN)
        store.report("q4", "a4", False, False)  # agree
        disagreements = store.get_disagreements()
        assert len(disagreements) == 2
        store.close()

    def test_disagreements_limit(self, tmp_path: Path) -> None:
        """Apply the requested limit to disagreements."""
        store = FeedbackStore(tmp_path / "test.db")
        for i in range(10):
            store.report(f"q{i}", f"a{i}", True, False)
        assert len(store.get_disagreements(limit=3)) == 3
        store.close()


class TestExport:
    """Check portable correction exports and artifact logging contracts."""

    def test_export_training_data(self, tmp_path: Path) -> None:
        """Export feedback in the training row format."""
        store = FeedbackStore(tmp_path / "test.db")
        store.report("q1", "a1", True, True, domain="med")
        store.report("q2", "a2", True, False, domain="fin")
        data = store.export_training_data()
        assert len(data) == 2
        assert data[0]["label"] in (0, 1)
        assert "prompt" in data[0]
        assert "response" in data[0]
        assert "domain" in data[0]
        store.close()

    def test_export_calibration_rows_preserve_operational_fields(
        self, tmp_path: Path
    ) -> None:
        """Retain scoring, review and tenant fields in calibration rows."""
        store = FeedbackStore(tmp_path / "test.db")
        store.report(
            "q1",
            "a1",
            True,
            False,
            guardrail_score=0.41,
            domain="medical",
            review_id="rev-1",
            tenant_id="tenant-a",
        )

        rows = store.export_calibration_rows()

        assert rows == [
            {
                "schema_version": "director-ai.calibration-feedback.v1",
                "prompt": "q1",
                "response": "a1",
                "guardrail_score": 0.41,
                "guardrail_approved": True,
                "human_approved": False,
                "label": 0,
                "disagreement": True,
                "domain": "medical",
                "review_id": "rev-1",
                "tenant_id": "tenant-a",
                "timestamp": pytest.approx(rows[0]["timestamp"]),
            }
        ]
        store.close()

    def test_export_parquet_uses_optional_pyarrow_and_atomic_replace(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Write parquet through a temporary file before exposing the result."""
        writes: list[tuple[object, Path]] = []

        class FakeTable:
            @classmethod
            def from_pylist(
                cls, rows: list[dict[str, object]]
            ) -> dict[str, list[dict[str, object]]]:
                """Retain input rows for the fake parquet writer."""
                assert rows[0]["prompt"] == "q1"
                return {"rows": rows}

        def write_table(table: object, path: Path) -> None:
            """Record the temporary write and create its test artifact."""
            writes.append((table, path))
            path.write_bytes(b"PAR1")

        monkeypatch.setitem(
            sys.modules,
            "pyarrow",
            SimpleNamespace(Table=FakeTable),
        )
        monkeypatch.setitem(
            sys.modules,
            "pyarrow.parquet",
            SimpleNamespace(write_table=write_table),
        )
        store = FeedbackStore(tmp_path / "test.db")
        store.report("q1", "a1", True, True, 0.9, domain="medical")

        output = store.export_parquet(tmp_path / "feedback.parquet", domain="medical")

        assert output == tmp_path / "feedback.parquet"
        assert output.read_bytes() == b"PAR1"
        assert writes[0][1].name.endswith(".tmp")
        store.close()

    def test_export_parquet_missing_dependency_is_actionable(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Report the optional dependency when parquet export is unavailable."""
        monkeypatch.setitem(sys.modules, "pyarrow", None)
        monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
        store = FeedbackStore(tmp_path / "test.db")

        with pytest.raises(ImportError, match="pyarrow"):
            store.export_parquet(tmp_path / "feedback.parquet")

        store.close()

    def test_export_parquet_rejects_masked_optional_modules(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Reject a partially available parquet dependency."""

        class FakeTable:
            pass

        def import_masked_module(name: str) -> SimpleNamespace | None:
            """Expose the table module while keeping its writer unavailable."""
            if name == "pyarrow":
                return SimpleNamespace(Table=FakeTable)
            return None

        monkeypatch.setattr(feedback_store_mod, "import_module", import_masked_module)
        store = FeedbackStore(tmp_path / "test.db")

        with pytest.raises(ImportError, match="pyarrow"):
            store.export_parquet(tmp_path / "feedback.parquet")

        store.close()

    def test_log_export_artifact_to_mlflow_requires_explicit_run(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Log the export with its metadata inside an active MLflow run."""
        artifact = tmp_path / "feedback.parquet"
        artifact.write_bytes(b"PAR1")
        logged: list[tuple[str, object]] = []

        fake_mlflow = SimpleNamespace(
            active_run=lambda: object(),
            log_artifact=lambda path, artifact_path=None: logged.append(
                (path, artifact_path),
            ),
            log_params=lambda params: logged.append(("params", params)),
        )
        monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
        store = FeedbackStore(tmp_path / "test.db")

        result = store.log_export_artifact(
            artifact,
            backend="mlflow",
            artifact_name="calibration-feedback",
            metadata={"rows": 1},
        )

        assert result == {
            "backend": "mlflow",
            "artifact_name": "calibration-feedback",
            "path": str(artifact),
        }
        assert logged[0] == (str(artifact), "calibration-feedback")
        assert logged[1] == ("params", {"calibration_rows": 1})
        store.close()

    def test_log_export_artifact_to_mlflow_allows_empty_metadata(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Log an MLflow artifact without a metadata payload."""
        artifact = tmp_path / "feedback.parquet"
        artifact.write_bytes(b"PAR1")
        logged: list[tuple[str, object]] = []
        fake_mlflow = SimpleNamespace(
            active_run=lambda: object(),
            log_artifact=lambda path, artifact_path=None: logged.append(
                (path, artifact_path),
            ),
            log_params=lambda params: logged.append(("params", params)),
        )
        monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
        store = FeedbackStore(tmp_path / "test.db")

        store.log_export_artifact(artifact, backend="mlflow")

        assert logged == [(str(artifact), "director-ai-calibration-feedback")]
        store.close()

    def test_log_export_artifact_to_mlflow_requires_active_run(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Reject artifact logging outside an active MLflow run."""
        artifact = tmp_path / "feedback.parquet"
        artifact.write_bytes(b"PAR1")
        monkeypatch.setitem(
            sys.modules,
            "mlflow",
            SimpleNamespace(active_run=lambda: None),
        )
        store = FeedbackStore(tmp_path / "test.db")

        with pytest.raises(RuntimeError, match="active MLflow run"):
            store.log_export_artifact(artifact, backend="mlflow")

        store.close()

    def test_log_export_artifact_to_wandb_logs_with_active_run(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Forward the artifact, path and metadata to the active W&B run."""
        artifact_path = tmp_path / "feedback.parquet"
        artifact_path.write_bytes(b"PAR1")

        class FakeArtifact:
            def __init__(
                self, name: str, type: str, metadata: dict[str, object] | None = None
            ) -> None:
                """Store the artifact metadata forwarded by the export."""
                self.name = name
                self.type = type
                self.metadata = metadata

            def add_file(self, path: str) -> None:
                """Record the exact artifact file submitted for logging."""
                files.append(path)

        files: list[FakeArtifact | str] = []
        fake_run = SimpleNamespace(log_artifact=lambda artifact: files.append(artifact))
        fake_wandb = SimpleNamespace(run=fake_run, Artifact=FakeArtifact)
        monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
        store = FeedbackStore(tmp_path / "test.db")

        result = store.log_export_artifact(
            artifact_path,
            backend="wandb",
            artifact_name="calibration-feedback",
            metadata={"rows": 2},
        )

        assert result == {
            "backend": "wandb",
            "artifact_name": "calibration-feedback",
            "path": str(artifact_path),
        }
        assert files[0] == str(artifact_path)
        assert isinstance(files[1], FakeArtifact)
        assert files[1].metadata == {"rows": 2}
        store.close()

    def test_log_export_artifact_to_wandb_requires_active_run(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Reject artifact logging outside an active W&B run."""
        artifact_path = tmp_path / "feedback.parquet"
        artifact_path.write_bytes(b"PAR1")
        monkeypatch.setitem(
            sys.modules,
            "wandb",
            SimpleNamespace(run=None),
        )
        store = FeedbackStore(tmp_path / "test.db")

        with pytest.raises(RuntimeError, match="active wandb run"):
            store.log_export_artifact(artifact_path, backend="wandb")

        store.close()

    def test_log_export_artifact_rejects_missing_file(self, tmp_path: Path) -> None:
        """Reject an export path whose artifact does not exist."""
        store = FeedbackStore(tmp_path / "test.db")

        with pytest.raises(FileNotFoundError):
            store.log_export_artifact(tmp_path / "missing.parquet", backend="mlflow")

        store.close()

    def test_log_export_artifact_rejects_unknown_backend(self, tmp_path: Path) -> None:
        """Reject a logging backend that the store does not support."""
        artifact_path = tmp_path / "feedback.parquet"
        artifact_path.write_bytes(b"PAR1")
        store = FeedbackStore(tmp_path / "test.db")

        with pytest.raises(ValueError, match="backend"):
            store.log_export_artifact(artifact_path, backend="unknown")

        store.close()

    def test_existing_database_gets_legacy_columns_added(self, tmp_path: Path) -> None:
        """Add review and tenant columns to a real legacy database."""
        db_path = tmp_path / "legacy.db"
        with closing(sqlite3.connect(db_path)) as conn, conn:
            conn.execute("""
                CREATE TABLE corrections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt TEXT NOT NULL,
                    response TEXT NOT NULL,
                    guardrail_score REAL NOT NULL DEFAULT 0.0,
                    guardrail_approved INTEGER NOT NULL,
                    human_approved INTEGER NOT NULL,
                    domain TEXT NOT NULL DEFAULT '',
                    timestamp REAL NOT NULL
                )
            """)

        store = FeedbackStore(db_path)

        with closing(sqlite3.connect(db_path)) as conn:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(corrections)")}
        assert {"review_id", "tenant_id"} <= columns
        store.close()


class TestFeedbackStoreParametrised:
    """Parametrised feedback store tests."""

    @pytest.mark.parametrize("n_reports", [1, 5, 10, 50])
    def test_various_report_counts(self, tmp_path: Path, n_reports: int) -> None:
        """Persist the requested range of correction counts."""
        store = FeedbackStore(tmp_path / f"test_{n_reports}.db")
        for i in range(n_reports):
            store.report(f"q{i}", f"a{i}", True, True)
        assert store.count() == n_reports
        store.close()

    @pytest.mark.parametrize("domain", ["medical", "finance", "legal", ""])
    def test_various_domains(self, tmp_path: Path, domain: str) -> None:
        """Round-trip each domain and the empty-domain default."""
        store = FeedbackStore(tmp_path / f"test_{domain}.db")
        store.report("q", "a", True, True, domain=domain)
        corrections = store.get_corrections(domain=domain if domain else None)
        assert len(corrections) >= 1
        store.close()

    @pytest.mark.parametrize("limit", [1, 3, 5, 10])
    def test_various_limits(self, tmp_path: Path, limit: int) -> None:
        """Return the requested number of rows from a larger store."""
        store = FeedbackStore(tmp_path / f"test_lim_{limit}.db")
        for i in range(20):
            store.report(f"q{i}", f"a{i}", True, True)
        result = store.get_corrections(limit=limit)
        assert len(result) == limit
        store.close()


class TestFeedbackStorePerformanceDoc:
    """Document feedback store pipeline performance."""

    def test_report_fast(self, tmp_path: Path) -> None:
        """Measure repeat writes through the persisted feedback store."""
        import time

        store = FeedbackStore(tmp_path / "perf.db")
        t0 = time.perf_counter()
        for i in range(100):
            store.report(f"q{i}", f"a{i}", True, True, guardrail_score=0.8)
        per_call_ms = (time.perf_counter() - t0) / 100 * 1000
        assert per_call_ms < 50, f"report() took {per_call_ms:.1f}ms/call"
        store.close()

    def test_store_integrates_with_calibrator(self, tmp_path: Path) -> None:
        """Feed persisted corrections to the online calibrator."""
        from director_ai.core.calibration.online_calibrator import OnlineCalibrator

        store = FeedbackStore(tmp_path / "cal.db")
        for i in range(25):
            store.report(f"q{i}", f"a{i}", True, True, guardrail_score=0.8)
        cal = OnlineCalibrator(store, min_corrections=20)
        report = cal.calibrate()
        assert report.correction_count == 25
        store.close()

    def test_export_has_required_fields(self, tmp_path: Path) -> None:
        """Include the required training fields in the export."""
        store = FeedbackStore(tmp_path / "export.db")
        store.report("q", "a", True, False, domain="test")
        data = store.export_training_data()
        assert len(data) == 1
        for field in [
            "prompt",
            "response",
            "label",
            "domain",
            "review_id",
            "tenant_id",
        ]:
            assert field in data[0], f"Missing: {field}"
        store.close()


class TestEnsureColumnGuards:
    """KIMI-A: DDL pieces are strictly validated before f-string composition."""

    @pytest.fixture
    def conn(self) -> Iterator[sqlite3.Connection]:
        """Create a fresh corrections table for one migration case."""
        with closing(sqlite3.connect(":memory:")) as connection:
            connection.execute("CREATE TABLE corrections (id INTEGER PRIMARY KEY)")
            yield connection

    def test_rejects_unsafe_identifier(self, conn: sqlite3.Connection) -> None:
        """Reject a non-identifier in the column name."""
        from director_ai.core.calibration.feedback_store import _ensure_column

        with pytest.raises(ValueError, match="unsafe SQL column identifier"):
            _ensure_column(conn, "name; drop table corrections", "TEXT")

    def test_rejects_unsafe_ddl_clause(self, conn: sqlite3.Connection) -> None:
        """Reject an unapproved migration clause."""
        from director_ai.core.calibration.feedback_store import _ensure_column

        with pytest.raises(ValueError, match="unsafe SQL column DDL"):
            _ensure_column(conn, "safe_name", "TEXT); DROP TABLE corrections; --")

    def test_accepts_the_known_migration_shape(self, conn: sqlite3.Connection) -> None:
        """Apply the approved migration idempotently."""
        from director_ai.core.calibration.feedback_store import _ensure_column

        _ensure_column(conn, "tenant_id", "TEXT NOT NULL DEFAULT ''")
        columns = {row[1] for row in conn.execute("PRAGMA table_info(corrections)")}
        assert "tenant_id" in columns
        # Idempotent on re-run.
        _ensure_column(conn, "tenant_id", "TEXT NOT NULL DEFAULT ''")

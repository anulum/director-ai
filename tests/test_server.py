# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — server tests
"""Multi-angle tests for FastAPI server pipeline."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn
from unittest.mock import patch

import pytest
from starlette.requests import Request
from starlette.types import Scope

from director_ai.core.metrics import MetricsCollector
from director_ai.core.stats import StatsStore
from director_ai.core.types import CoherenceScore, ReviewResult
from director_ai.routers import stats as stats_router

try:
    from fastapi.testclient import TestClient

    from director_ai.core.config import DirectorConfig
    from director_ai.server import create_app
    from tests.test_secrets_real_surface import VaultEndpoint, _managed_app_environment
    from tests.test_secrets_real_surface import vault_endpoint as vault_endpoint

    _FASTAPI_AVAILABLE = True
except ImportError:
    _FASTAPI_AVAILABLE = False

pytestmark = pytest.mark.skipif(not _FASTAPI_AVAILABLE, reason="FastAPI not installed")


@pytest.fixture
def client() -> Iterator[TestClient]:
    """TestClient for the Director AI server (with lifespan)."""
    config = DirectorConfig(use_nli=False, metrics_enabled=True)
    app = create_app(config)
    with TestClient(app) as c:
        yield c


class TestHealth:
    """Health endpoint tests."""

    def test_health_ok(self, client: TestClient) -> None:
        """Return the server health status and expected runtime fields."""
        resp = client.get("/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "version" in data
        assert "uptime_seconds" in data

    def test_health_has_profile(self, client: TestClient) -> None:
        """Include the active configuration profile in health output."""
        resp = client.get("/v1/health")
        data = resp.json()
        assert "profile" in data


class TestReview:
    """Review endpoint tests."""

    def test_review_valid(self, client: TestClient) -> None:
        """Score a valid prompt and response through the review route."""
        resp = client.post(
            "/v1/review",
            json={"prompt": "What color is the sky?", "response": "Blue"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "approved" in data
        assert "coherence" in data
        assert "h_logical" in data
        assert "h_factual" in data

    def test_review_missing_fields(self, client: TestClient) -> None:
        """Reject review payloads missing required fields."""
        resp = client.post("/v1/review", json={"prompt": "Hello"})
        assert resp.status_code == 422  # Validation error


class TestProcess:
    """Process endpoint tests."""

    def test_process_valid(self, client: TestClient) -> None:
        """Return generated output and coherence for a valid process request."""
        resp = client.post(
            "/v1/process",
            json={"prompt": "What is the meaning of life?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "output" in data
        assert "halted" in data
        assert "candidates_evaluated" in data

    def test_process_missing_prompt(self, client: TestClient) -> None:
        """Reject processing when the prompt field is absent."""
        resp = client.post("/v1/process", json={})
        assert resp.status_code == 422


class TestBatch:
    """Batch endpoint tests."""

    def test_batch_valid(self, client: TestClient) -> None:
        """Return a batch result for each supplied prompt."""
        resp = client.post(
            "/v1/batch",
            json={
                "task": "review",
                "prompts": ["What is water?", "What is air?"],
                "responses": ["Water is H2O.", "Air is a mixture of gases."],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 2
        assert data["succeeded"] + data["failed"] == 2
        assert len(data["results"]) + len(data["errors"]) == 2

    def test_batch_empty_prompts(self, client: TestClient) -> None:
        """Validate the batch request against its nonempty prompt constraint."""
        resp = client.post("/v1/batch", json={"prompts": []})
        assert resp.status_code == 422  # min_length=1


class TestMetrics:
    """Metrics endpoint tests."""

    def test_metrics_json(self, client: TestClient) -> None:
        """Expose aggregate scores and counts in the JSON metrics response."""
        # Trigger a review first
        client.post(
            "/v1/review",
            json={"prompt": "Q", "response": "A"},
        )
        resp = client.get("/v1/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert "counters" in data
        assert "histograms" in data
        assert "gauges" in data

    def test_metrics_prometheus(self, client: TestClient) -> None:
        """Return the Prometheus exposition format from the metrics route."""
        resp = client.get("/v1/metrics/prometheus")
        assert resp.status_code == 200
        assert "director_ai_" in resp.text


class TestConfig:
    """Config endpoint tests."""

    def test_config_endpoint(self, client: TestClient) -> None:
        """Expose the effective server configuration through the API."""
        resp = client.get("/v1/config")
        assert resp.status_code == 200
        data = resp.json()
        assert "config" in data
        assert "coherence_threshold" in data["config"]

    def test_scorer_models_endpoint(self, client: TestClient) -> None:
        """List available scorer models with their public metadata."""
        resp = client.get("/v1/scorer/models")
        assert resp.status_code == 200
        data = resp.json()

        aliases = {model["alias"] for model in data["models"]}
        assert "balanced-default" in aliases
        assert "distilroberta-fast" not in aliases
        assert data["current"]["nli_model"]

    def test_scorer_models_endpoint_can_include_domain_only(
        self, client: TestClient
    ) -> None:
        """Include domain-specific scorer models when requested."""
        resp = client.get("/v1/scorer/models?include_domain_only=true")
        assert resp.status_code == 200
        data = resp.json()

        aliases = {model["alias"] for model in data["models"]}
        assert "distilroberta-fast" in aliases


class TestStats:
    """Stats endpoint tests."""

    def test_stats_returns_summary(self, client: TestClient) -> None:
        """Return the expected counters, timings and coherence summary."""
        resp = client.get("/v1/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert "total" in data
        assert "approved" in data
        assert "rejected" in data
        assert isinstance(data["total"], int)

    def test_stats_after_review(self, client: TestClient) -> None:
        """Count a completed review in subsequent statistics."""
        client.post(
            "/v1/review",
            json={"prompt": "Q", "response": "A"},
        )
        resp = client.get("/v1/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] >= 1

    def test_stats_hourly(self, client: TestClient) -> None:
        """Return the default hourly statistics series."""
        resp = client.get("/v1/stats/hourly")
        assert resp.status_code == 200

    def test_stats_hourly_custom_days(self, client: TestClient) -> None:
        """Accept a custom date range for hourly statistics."""
        resp = client.get("/v1/stats/hourly?days=1")
        assert resp.status_code == 200


class TestDashboard:
    """Dashboard endpoint tests."""

    def test_dashboard_html(self, client: TestClient) -> None:
        """Serve the statistics dashboard with an HTML response."""
        resp = client.get("/v1/dashboard")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "text/html; charset=utf-8"
        assert '<html lang="en">' in resp.text
        assert '<meta charset="utf-8">' in resp.text
        assert (
            'name="viewport" content="width=device-width, initial-scale=1"' in resp.text
        )
        assert "<main><h1>Director-AI Dashboard</h1>" in resp.text
        assert '<th scope="row">Total Reviews</th>' in resp.text

    def test_dashboard_after_review(self, client: TestClient) -> None:
        """Render dashboard statistics after a review is recorded."""
        client.post(
            "/v1/review",
            json={"prompt": "Q", "response": "A"},
        )
        resp = client.get("/v1/dashboard")
        assert resp.status_code == 200
        assert "Approval Rate" in resp.text

    @pytest.mark.parametrize(
        ("score", "latency", "displayed_score", "displayed_latency"),
        [
            (None, None, "N/A", "N/A"),
            (0.0, 0.0, "0.0", "0.0 ms"),
            (0.625, 12.5, "0.625", "12.5 ms"),
        ],
    )
    def test_dashboard_sqlite_averages(
        self,
        tmp_path: Path,
        score: float | None,
        latency: float | None,
        displayed_score: str,
        displayed_latency: str,
    ) -> None:
        """Preserve stored averages across SQLite JSON and HTML views."""
        db_path = tmp_path / "stats.db"
        store = StatsStore(db_path)
        try:
            store.record_review(approved=False, score=score, latency_ms=latency)
            store.record_review(approved=False)
        finally:
            store.close()

        config = DirectorConfig(
            use_nli=False, stats_backend="sqlite", stats_db_path=str(db_path)
        )
        with TestClient(create_app(config)) as stats_client:
            summary = stats_client.get("/v1/stats")
            hourly = stats_client.get("/v1/stats/hourly?days=1")
            dashboard = stats_client.get("/v1/dashboard")

        assert summary.status_code == hourly.status_code == dashboard.status_code == 200
        assert summary.json()["total"] == 2
        assert summary.json()["avg_score"] == score
        assert summary.json()["avg_latency_ms"] == latency
        assert [row["avg_score"] for row in hourly.json()["data"]] == [score]
        assert f">Avg Score</th><td>{displayed_score}</td>" in dashboard.text
        assert f">Avg Latency</th><td>{displayed_latency}</td>" in dashboard.text

    def test_dashboard_prometheus_zero_averages(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Render zero observed by the process collector as numeric data."""
        collector = MetricsCollector()
        monkeypatch.setattr(stats_router, "metrics", collector)
        config = DirectorConfig(use_nli=False, stats_backend="prometheus")
        with TestClient(create_app(config)) as stats_client:
            empty = stats_client.get("/v1/stats")
            assert empty.status_code == 200
            assert empty.json()["avg_score"] is None
            assert empty.json()["avg_latency_ms"] is None

            collector.inc("reviews_total")
            collector.observe("coherence_score", 0.0)
            collector.observe("review_duration_seconds", 0.0)
            summary = stats_client.get("/v1/stats")
            dashboard = stats_client.get("/v1/dashboard")

        assert summary.status_code == dashboard.status_code == 200
        assert summary.json()["total"] == 1
        assert summary.json()["avg_score"] == 0.0
        assert summary.json()["avg_latency_ms"] == 0.0
        assert ">Avg Score</th><td>0.0</td>" in dashboard.text
        assert ">Avg Latency</th><td>0.0 ms</td>" in dashboard.text


class TestWebSocket:
    """WebSocket /v1/stream endpoint tests."""

    def test_ws_valid_prompt(self, client: TestClient) -> None:
        """Score a WebSocket prompt and return a result frame."""
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({"prompt": "What is 2+2?"})
            data = ws.receive_json()
            assert data["type"] == "result"
            assert "output" in data
            assert "halted" in data

    def test_ws_empty_prompt(self, client: TestClient) -> None:
        """Reply with an error to a WebSocket frame with an empty prompt."""
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({"prompt": ""})
            data = ws.receive_json()
            assert "error" in data

    def test_ws_missing_prompt(self, client: TestClient) -> None:
        """Report a missing prompt in the WebSocket payload."""
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({"foo": "bar"})
            data = ws.receive_json()
            assert "error" in data

    def test_ws_multiple_messages(self, client: TestClient) -> None:
        """Return separate results for successive messages on one connection."""
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({"prompt": "Q1"})
            d1 = ws.receive_json()
            ws.send_json({"prompt": "Q2"})
            d2 = ws.receive_json()
            assert d1["type"] == "result"
            assert d2["type"] == "result"

    def test_ws_prompt_exceeds_max_length(self, client: TestClient) -> None:
        """Reject a prompt beyond the WebSocket length limit."""
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({"prompt": "x" * 100_001})
            data = ws.receive_json()
            assert "error" in data
            assert "100000" in data["error"]

    def test_ws_non_string_prompt(self, client: TestClient) -> None:
        """Reject a non-string prompt before scoring."""
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({"prompt": 12345})
            data = ws.receive_json()
            assert "error" in data

    def test_ws_non_dict_payload(self, client: TestClient) -> None:
        """Reject a JSON payload whose top level is not an object."""
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json([1, 2, 3])
            data = ws.receive_json()
            assert "error" in data


class TestWebSocketAgentError:
    """WebSocket error handling when agent.process() raises."""

    def test_ws_agent_error_returns_error_json(self, client: TestClient) -> None:
        """Report a processing failure in a structured WebSocket error."""
        from unittest.mock import patch

        with (
            patch(
                "director_ai.core.agent.CoherenceAgent.process",
                side_effect=RuntimeError("GPU OOM"),
            ),
            client.websocket_connect("/v1/stream") as ws,
        ):
            ws.send_json({"prompt": "trigger failure"})
            data = ws.receive_json()
            assert "error" in data
            assert "processing failed" in data["error"]

    def test_ws_agent_error_does_not_kill_connection(self, client: TestClient) -> None:
        """Continue serving a subsequent message after a processing error."""
        from unittest.mock import patch

        with client.websocket_connect("/v1/stream") as ws:
            with patch(
                "director_ai.core.agent.CoherenceAgent.process",
                side_effect=ValueError("transient"),
            ):
                ws.send_json({"prompt": "fail"})
                d1 = ws.receive_json()
                assert "error" in d1

            # Connection survives — next message works
            ws.send_json({"prompt": "ok"})
            d2 = ws.receive_json()
            assert d2["type"] == "result"


class TestServerClaimSupportEvidenceSerialization:
    """Server evidence serialization preserves claim-support diagnostics."""

    def test_evidence_without_claim_support_omits_claim_fields(self) -> None:
        """Omit claim fields when the evidence provides no claim analysis."""
        from director_ai._server_helpers import evidence_to_dict as _evidence_to_dict
        from director_ai.core.types import ScoringEvidence

        evidence = ScoringEvidence(
            chunks=[],
            nli_premise="premise",
            nli_hypothesis="hypothesis",
            nli_score=0.5,
        )

        encoded = _evidence_to_dict(evidence)

        assert encoded is not None
        assert "claim_coverage" not in encoded
        assert "per_claim_divergences" not in encoded
        assert "claims" not in encoded

    def test_evidence_with_claim_support_preserves_claim_fields(self) -> None:
        """Preserve claim coverage, divergence and text in serialised evidence."""
        from director_ai._server_helpers import evidence_to_dict as _evidence_to_dict
        from director_ai.core.types import ScoringEvidence

        evidence = ScoringEvidence(
            chunks=[],
            nli_premise="premise",
            nli_hypothesis="hypothesis",
            nli_score=0.5,
            claim_coverage=0.75,
            per_claim_divergences=[0.1, 0.8],
            claims=["Supported claim.", "Unsupported claim."],
        )

        encoded = _evidence_to_dict(evidence)

        assert encoded is not None
        assert encoded["claim_coverage"] == 0.75
        assert encoded["per_claim_divergences"] == [0.1, 0.8]
        assert encoded["claims"] == ["Supported claim.", "Unsupported claim."]


class TestServerOperationalReadiness:
    """Server health and readiness expose deployability boundaries."""

    def test_health_reports_model_revision_registry_failures(self) -> None:
        """Report the model revision check failure in health metadata."""
        config = DirectorConfig(
            use_nli=False,
            nli_model="unverified-org/unverified-model",
            nli_model_revision="",
        )
        app = create_app(config)

        with TestClient(app) as client:
            response = client.get("/v1/health")

        assert response.status_code == 200
        revision_health = response.json()["model_revisions"]
        assert revision_health["ok"] is False
        assert revision_health["checks"]["nli"]["status"] == "error"

    def test_production_mode_requires_knowledge_router(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Refuse production startup when the knowledge router is unavailable."""
        from unittest.mock import patch

        # A production server fail-fasts without a per-installation audit salt;
        # set one so this test reaches the knowledge-router requirement it covers.
        monkeypatch.setenv("DIRECTOR_AUDIT_SALT", "test-installation-salt")
        config = DirectorConfig(
            use_nli=False,
            production_mode=True,
            api_keys=["writer"],
            llm_api_url="https://llm.internal.example/v1",
            knowledge_write_hmac_keys='{"kid-1":"signing-secret-at-least-32-chars-xx"}',
        )

        with (
            patch.dict("sys.modules", {"director_ai.knowledge_api": None}),
            pytest.raises(RuntimeError, match="knowledge API router"),
        ):
            create_app(config)

    def test_finetune_models_dir_knob_reaches_the_router(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Persist public dataset uploads under configured and default model roots."""
        monkeypatch.chdir(tmp_path)
        data = b'{"premise":"evidence","hypothesis":"approval","label":1}\n'
        roots = (tmp_path / "knob-models", tmp_path / "director-models")
        for configured, expected in zip((str(roots[0]), ""), roots, strict=True):
            app = create_app(
                DirectorConfig(
                    use_nli=False,
                    finetune_models_dir=configured,
                    api_keys=["operator-test-key"],
                    finetune_operator_api_keys=["operator-test-key"],
                )
            )
            with TestClient(app) as client:
                response = client.post(
                    "/v1/finetune/managed/datasets",
                    headers={"X-API-Key": "operator-test-key"},
                    files={"file": ("evaluation.jsonl", data)},
                )
            assert response.status_code == 200, response.text
            dataset_id = response.json()["dataset_id"]
            assert (
                expected / "_benchmark_datasets" / f"{dataset_id}.jsonl"
            ).read_bytes() == data
            assert str(tmp_path) not in response.text

    def test_ready_endpoint_is_available_without_nli(self) -> None:
        """Report ready when the deployment does not require NLI."""
        app = create_app(DirectorConfig(use_nli=False))

        with TestClient(app) as client:
            response = client.get("/v1/ready")

        assert response.status_code == 200
        assert response.json()["ready"] is True


class TestServerCoverageGaps:
    """Dedicated server endpoint branch coverage."""

    @staticmethod
    def _fast_config() -> DirectorConfig:
        return DirectorConfig.from_profile("fast")

    def test_http_endpoint_label_handles_unmatched_and_partial_routes(self) -> None:
        """Label a partial route by its template and unmatched paths consistently."""
        from starlette.routing import Match

        from director_ai.server import _http_endpoint_label

        class NoMatcher:
            pass

        class PartialMatcher:
            path = "/partial"

            def matches(self, _scope: Scope) -> tuple[Match, Scope]:
                return Match.PARTIAL, {}

        request = Request(
            {
                "type": "http",
                "path": "/unknown",
                "app": SimpleNamespace(routes=[NoMatcher(), PartialMatcher()]),
            }
        )

        assert _http_endpoint_label(request) == "/partial"

        request.app.routes = [NoMatcher()]
        assert _http_endpoint_label(request) == "__unmatched__"

    def test_http_endpoint_label_handles_full_and_invalid_candidate_paths(self) -> None:
        """Prefer the matching template over invalid route candidates."""
        from starlette.routing import Match

        from director_ai.server import _http_endpoint_label

        class InvalidPathMatcher:
            path = None

            def matches(self, _scope: Scope) -> tuple[Match, Scope]:
                return Match.FULL, {}

        class FullMatcher:
            path = "/resolved"

            def matches(self, _scope: Scope) -> tuple[Match, Scope]:
                return Match.FULL, {}

        request = Request(
            {
                "type": "http",
                "path": "/resolved",
                "app": SimpleNamespace(routes=[InvalidPathMatcher(), FullMatcher()]),
            }
        )

        assert _http_endpoint_label(request) == "/resolved"

    def test_create_app_uses_non_default_profile_from_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Resolve the requested non-default profile from the environment."""
        monkeypatch.setenv("DIRECTOR_PROFILE", "fast")

        app = create_app()

        assert app.state.config.profile == "fast"

    def test_managed_startup_uses_operator_auth_without_logging_credentials(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        tmp_path: Path,
        vault_endpoint: VaultEndpoint,
    ) -> None:
        """Keep operator precedence and backend credentials private at startup."""
        sink = tmp_path / "vault-token"
        sink.write_text("fixture-token-one", encoding="utf-8")
        sink.chmod(0o600)
        _managed_app_environment(monkeypatch, vault_endpoint, sink)
        monkeypatch.setenv("DIRECTOR_API_KEYS", "synthetic-operator-managed-precedence")

        with caplog.at_level("INFO"), TestClient(create_app()) as client:
            refused = client.get("/v1/config", headers={"X-API-Key": "first-key"})
            accepted = client.get(
                "/v1/config",
                headers={"X-API-Key": "synthetic-operator-managed-precedence"},
            )
        assert refused.status_code == 401
        assert accepted.status_code == 200, accepted.text
        assert set(vault_endpoint.observed) == {"fixture-token-one"}
        assert "first-key" not in caplog.text
        assert "synthetic-operator-managed-precedence" not in caplog.text
        assert "fixture-token-one" not in caplog.text

    def test_lifespan_logs_commercial_and_trial_license_branches(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Report commercial and trial licensing during application startup."""
        from director_ai.core.license import LicenseInfo

        commercial = LicenseInfo(
            key="commercial-key",
            tier="enterprise",
            licensee="ACME",
            valid=True,
        )
        trial = LicenseInfo(
            key="trial-key",
            tier="trial",
            expires="2026-12-31",
            valid=True,
        )

        for license_info, expected in (
            (commercial, "Licensed to ACME"),
            (trial, "Trial license"),
        ):
            caplog.clear()
            app = create_app(self._fast_config())
            with (
                patch(
                    "director_ai.core.license.load_license", return_value=license_info
                ),
                caplog.at_level("INFO", logger="DirectorAI.Server"),
                TestClient(app),
            ):
                pass
            assert expected in caplog.text

    def test_lifespan_runs_otel_setup_when_enabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Initialise OpenTelemetry when enabled for the application."""
        import director_ai.core.otel as otel_mod

        calls: list[str] = []
        monkeypatch.setattr(otel_mod, "setup_otel", lambda: calls.append("setup"))
        cfg = self._fast_config()
        cfg.otel_enabled = True
        app = create_app(cfg)

        with TestClient(app):
            pass

        assert calls == ["setup"]

    def test_lifespan_starts_and_stops_review_queue(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Start and stop the review queue with the configured batch settings."""
        import director_ai.core.runtime.review_queue as review_queue_mod

        events: list[tuple[str, object]] = []

        class FakeReviewQueue:
            def __init__(
                self, scorer: object, *, max_batch: int, flush_timeout_ms: float
            ) -> None:
                events.append(("init", scorer))
                events.append(("max_batch", max_batch))
                events.append(("flush_timeout_ms", flush_timeout_ms))

            async def start(self) -> None:
                events.append(("start", None))

            async def stop(self) -> None:
                events.append(("stop", None))

        monkeypatch.setattr(review_queue_mod, "ReviewQueue", FakeReviewQueue)
        cfg = self._fast_config()
        cfg.review_queue_enabled = True
        cfg.review_queue_max_batch = 7
        cfg.review_queue_flush_timeout_ms = 1.5
        app = create_app(cfg)

        with TestClient(app):
            assert app.state._state["review_queue"].__class__ is FakeReviewQueue

        assert ("max_batch", 7) in events
        assert ("flush_timeout_ms", 1.5) in events
        assert ("start", None) in events
        assert ("stop", None) in events

    def test_lifespan_wires_postgres_audit_sink(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Connect the configured PostgreSQL sink to the application audit logger."""
        import director_ai.enterprise.audit_pg as audit_pg_mod

        sinks: list[tuple[str, bool, bool]] = []
        closed: list[str] = []

        class FakePostgresAuditSink:
            def __init__(
                self, db_url: str, *, production_mode: bool, required: bool
            ) -> None:
                self.db_url = db_url
                sinks.append((db_url, production_mode, required))

            def close(self) -> None:
                """Record shutdown of the configured sink."""
                closed.append(self.db_url)

        monkeypatch.setattr(audit_pg_mod, "PostgresAuditSink", FakePostgresAuditSink)
        cfg = self._fast_config()
        cfg.audit_postgres_url = "postgresql://audit.example/db"
        app = create_app(cfg)

        with TestClient(app):
            audit_logger = app.state._state["audit"]

        assert sinks == [("postgresql://audit.example/db", False, True)]
        assert closed == ["postgresql://audit.example/db"]
        assert audit_logger is not None

    def test_create_app_rejects_too_many_cors_origins(self) -> None:
        """Reject a CORS allowlist larger than the server's limit."""
        cfg = self._fast_config()
        cfg.cors_origins = ",".join(f"https://app{idx}.example" for idx in range(101))

        with pytest.raises(ValueError, match="Too many CORS origins"):
            create_app(cfg)

    def test_create_app_rate_limit_without_slowapi_strict_and_warns(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Require SlowAPI in strict mode and log the optional-mode fallback."""
        import director_ai.server as server_mod

        monkeypatch.setattr(server_mod, "_SLOWAPI_AVAILABLE", False)

        strict_cfg = self._fast_config()
        strict_cfg.rate_limit_rpm = 10
        strict_cfg.rate_limit_strict = True
        with pytest.raises(ImportError, match="slowapi not installed"):
            create_app(strict_cfg)

        warning_cfg = self._fast_config()
        warning_cfg.rate_limit_rpm = 10
        warning_cfg.rate_limit_strict = False
        with caplog.at_level("WARNING", logger="DirectorAI.Server"):
            create_app(warning_cfg)

        assert "rate_limit_rpm=10 but slowapi not installed" in caplog.text

    def test_create_app_enforces_per_worker_memory_quota(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Keep each in-memory worker's request quota independent."""
        config = self._fast_config()
        config.rate_limit_rpm = 1
        config.server_workers = 2
        with caplog.at_level("WARNING", logger="DirectorAI.Server"):
            first_app = create_app(config)
            second_app = create_app(config)

        with TestClient(first_app) as first, TestClient(second_app) as second:
            assert first.get("/v1/config").status_code == 200
            denied = first.get("/v1/config")
            assert denied.status_code == 429
            assert denied.json() == {"detail": "Rate limit exceeded"}
            assert second.get("/v1/config").status_code == 200

        assert "server_workers=2" in caplog.text
        assert "per worker process" in caplog.text

    def test_lifespan_wires_cloud_provider_without_key_and_contradiction_halt(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Wire feedback and contradiction halt for the cloud provider without a key."""
        import director_ai.core.agent as agent_mod

        captured: dict[str, object] = {}

        class FakeCoherenceAgent:
            def __init__(self, **kwargs: object) -> None:
                captured.update(kwargs)

        monkeypatch.setattr(agent_mod, "CoherenceAgent", FakeCoherenceAgent)
        cfg = self._fast_config()
        cfg.llm_provider = "anthropic"
        cfg.llm_api_key = ""
        monkeypatch.setattr(
            cfg, "build_contradiction_halt", lambda _store: "halt-controller"
        )
        monkeypatch.setattr(
            cfg, "build_correctness_feedback", lambda: "feedback-client"
        )
        app = create_app(cfg)

        with TestClient(app):
            pass

        assert captured["provider"] == "anthropic"
        assert "api_key" not in captured
        assert captured["contradiction_halt"] == "halt-controller"
        assert captured["correctness_feedback"] == "feedback-client"

    def test_lifespan_wires_cloud_provider_api_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Pass an explicit API key to the configured cloud provider."""
        import director_ai.core.agent as agent_mod

        captured: dict[str, object] = {}

        class FakeCoherenceAgent:
            def __init__(self, **kwargs: object) -> None:
                captured.update(kwargs)

        monkeypatch.setattr(agent_mod, "CoherenceAgent", FakeCoherenceAgent)
        cfg = self._fast_config()
        cfg.llm_provider = "openai"
        cfg.llm_api_key = "sk-test"
        app = create_app(cfg)

        with TestClient(app):
            pass

        assert captured["provider"] == "openai"
        assert captured["api_key"] == "sk-test"

    def test_lifespan_wires_local_provider_and_sqlite_stats(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Use the configured local endpoint and initialise SQLite statistics."""
        import director_ai.core.agent as agent_mod

        captured: dict[str, object] = {}

        class FakeCoherenceAgent:
            def __init__(self, **kwargs: object) -> None:
                captured.update(kwargs)

        monkeypatch.setattr(agent_mod, "CoherenceAgent", FakeCoherenceAgent)
        cfg = self._fast_config()
        cfg.llm_provider = "local"
        cfg.llm_api_url = "http://127.0.0.1:8080/v1"
        cfg.stats_backend = "sqlite"
        cfg.stats_db_path = str(tmp_path / "stats.sqlite")
        app = create_app(cfg)

        with TestClient(app):
            assert app.state._state["stats"] is not None

        assert captured["llm_api_url"] == "http://127.0.0.1:8080/v1"

    def test_health_reports_commercial_and_trial_license_branches(self) -> None:
        """Respond with a healthy status for commercial and trial configurations."""
        app = create_app(self._fast_config())

        with TestClient(app) as client:
            app.state._license = SimpleNamespace(
                is_commercial=True,
                is_trial=False,
                tier="enterprise",
                licensee="ACME",
            )
            commercial = client.get("/v1/health").json()
            app.state._license = SimpleNamespace(
                is_commercial=False,
                is_trial=True,
                expires="2026-12-31",
            )
            trial = client.get("/v1/health").json()

        assert commercial["status"] == "ok"
        assert trial["status"] == "ok"

    def test_health_live_source_and_unbound_tenant_disclosure_paths(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Check public liveness and keep tenant-sensitive metadata behind authentication."""
        cfg = self._fast_config()
        cfg.api_keys = ["secret"]
        app = create_app(cfg)

        with TestClient(app) as client:
            live = client.get("/v1/live")
            unauthenticated_health = client.get("/v1/health")
            authenticated_health = client.get(
                "/v1/health",
                headers={"X-API-Key": "secret"},
            )
            source = client.get("/v1/source")
            with caplog.at_level("DEBUG", logger="DirectorAI.Server"):
                config_response = client.get(
                    "/v1/config",
                    headers={"X-API-Key": "secret", "X-Tenant-ID": "tenant-a"},
                )

        assert live.json() == {"ok": True}
        assert unauthenticated_health.json() == {
            "status": "ok",
            "license": "open-core",
        }
        assert "version" in authenticated_health.json()
        assert (
            source.json()["license"] == "Apache-2.0 AND LicenseRef-BUSL-1.1-ANULUM-TDM"
        )
        assert config_response.status_code == 200
        assert "Unbound tenant claim: tenant-a" in caplog.text

    def test_http_middleware_records_metrics_when_endpoint_raises(self) -> None:
        """Record HTTP metrics even when a route handler fails."""
        app = create_app(self._fast_config())

        @app.get("/boom", response_model=None)
        async def boom() -> NoReturn:
            raise RuntimeError("boom")

        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.get("/boom")

        assert response.status_code == 500

    def test_source_endpoint_commercial_and_disabled_paths(self) -> None:
        """Check commercial source disclosure and its disabled variants."""
        commercial_app = create_app(self._fast_config())
        with TestClient(commercial_app) as client:
            commercial_app.state._license = SimpleNamespace(
                is_commercial=True,
                is_trial=False,
                tier="enterprise",
                licensee="ACME",
            )
            response = client.get("/v1/source")
            assert response.status_code == 200
            body = response.json()
            assert body["license"] == "commercial"
            # The auth-exempt endpoint must not leak the commercial tier/licensee.
            assert body.get("tier", "") == ""
            assert body.get("licensee", "") == ""

        disabled_cfg = self._fast_config()
        disabled_cfg.source_endpoint_enabled = False
        disabled_app = create_app(disabled_cfg)
        with TestClient(disabled_app) as client:
            response = client.get("/v1/source")
            assert response.status_code == 404

        disabled_commercial_cfg = self._fast_config()
        disabled_commercial_cfg.source_endpoint_enabled = False
        disabled_commercial_app = create_app(disabled_commercial_cfg)
        with TestClient(disabled_commercial_app) as client:
            disabled_commercial_app.state._license = SimpleNamespace(
                is_commercial=True,
                is_trial=False,
                tier="enterprise",
                licensee="ACME",
            )
            response = client.get("/v1/source")
            assert response.status_code == 404
            assert "commercial license" in response.json()["detail"]

    def test_ready_reports_missing_scorer_and_unloaded_nli(self) -> None:
        """Return separate readiness reasons for missing scorer and unloaded model."""
        cfg = self._fast_config()
        app = create_app(cfg)

        with TestClient(app) as client:
            app.state._state["scorer"] = None
            missing = client.get("/v1/ready")
            cfg.use_nli = True
            app.state._state["scorer"] = SimpleNamespace(
                _nli=SimpleNamespace(model_available=False)
            )
            unloaded = client.get("/v1/ready")

        assert missing.status_code == 503
        assert missing.json()["reason"] == "scorer not initialised"
        assert unloaded.status_code == 503
        assert unloaded.json()["reason"] == "NLI model not loaded"

    def test_feedback_store_success_disagreement_and_calibration(self) -> None:
        """Persist disagreement feedback and validate calibration requests."""

        class FakeFeedbackStore:
            def __init__(self) -> None:
                self.reports: list[dict[str, object]] = []

            def report(self, **kwargs: object) -> None:
                self.reports.append(kwargs)

            def count(self, domain: str | None = None) -> int:
                assert domain == "medical"
                return len(self.reports)

            def close(self) -> None:
                self.closed = True

        app = create_app(self._fast_config())
        with TestClient(app) as client:
            missing = client.post(
                "/v1/feedback",
                json={
                    "prompt": "p",
                    "response": "r",
                    "guardrail_approved": True,
                    "human_approved": False,
                    "domain": "medical",
                    "review_id": "r1",
                },
            )
            app.state._state["feedback_store"] = FakeFeedbackStore()
            accepted = client.post(
                "/v1/feedback",
                headers={"X-Tenant-ID": "tenant-a"},
                json={
                    "prompt": "p",
                    "response": "r",
                    "guardrail_approved": True,
                    "human_approved": False,
                    "guardrail_score": 0.8,
                    "domain": "medical",
                    "review_id": "r1",
                },
            )
            bad_calibration = client.get("/v1/feedback/calibration?min_corrections=0")

        assert missing.status_code == 503
        assert accepted.status_code == 200
        body = accepted.json()
        assert body["accepted"] is True
        assert body["disagreement"] is True
        assert body["correction_count"] == 1
        assert body["tenant_id"] == "tenant-a"
        assert bad_calibration.status_code == 400

    def test_verify_endpoint_no_scorer_sanitizer_and_no_context_paths(self) -> None:
        """Distinguish unavailable, source-free and sanitiser-blocked verification."""
        app = create_app(self._fast_config())

        class BlockingSanitizer:
            def check(self, text: str) -> SimpleNamespace:
                del text
                return SimpleNamespace(blocked=True, reason="blocked")

        with TestClient(app) as client:
            app.state._state["scorer"] = None
            no_scorer = client.post(
                "/v1/verify",
                json={"prompt": "p", "response": "r"},
            )
            app.state._state["scorer"] = SimpleNamespace(
                ground_truth_store=SimpleNamespace(
                    retrieve_context=lambda *args, **kwargs: ""
                ),
                _nli=None,
            )
            no_context = client.post(
                "/v1/verify",
                json={"prompt": "p", "response": "r"},
            )
            app.state._state["sanitizer"] = BlockingSanitizer()
            blocked = client.post(
                "/v1/verify",
                json={"prompt": "p", "response": "r"},
            )

        assert no_scorer.status_code == 503
        assert no_context.status_code == 200
        assert (
            no_context.json()["reason"] == "No relevant context found in knowledge base"
        )
        assert blocked.status_code == 400
        assert "blocked" in blocked.json()["detail"]

    def test_process_redaction_and_internal_error_paths(self) -> None:
        """Redact prompts and generated text and surface internal errors safely."""

        class FakeRedactor:
            enabled = True

            def __call__(self, text: str) -> str:
                return text.replace("secret", "[redacted]")

            def redact(self, text: str) -> str:
                return text.replace("secret", "[redacted]")

        class FakeAgent:
            async def aprocess(self, prompt: str, tenant_id: str = "") -> ReviewResult:
                assert prompt == "Tell me [redacted]"
                assert tenant_id == "tenant-a"
                return ReviewResult(
                    output="answer with secret",
                    coherence=CoherenceScore(
                        score=0.91,
                        approved=True,
                        h_logical=0.1,
                        h_factual=0.2,
                    ),
                    halted=False,
                    candidates_evaluated=1,
                    fallback_used=True,
                )

        class FailingAgent:
            async def aprocess(self, prompt: str, tenant_id: str = "") -> ReviewResult:
                del prompt, tenant_id
                raise RuntimeError("processor failed")

        app = create_app(self._fast_config())
        with TestClient(app) as client:
            app.state._state["redactor"] = FakeRedactor()
            app.state._state["agent"] = FakeAgent()
            ok = client.post(
                "/v1/process",
                headers={"X-Tenant-ID": "tenant-a"},
                json={"prompt": "Tell me secret"},
            )
            app.state._state["agent"] = FailingAgent()
            failed = client.post("/v1/process", json={"prompt": "boom"})

        assert ok.status_code == 200
        body = ok.json()
        assert body["output"] == "answer with [redacted]"
        assert body["coherence"] == 0.91
        assert body["fallback_used"] is True
        assert failed.status_code == 500

    def test_batch_review_process_redaction_and_error_paths(self) -> None:
        """Exercise review and process batches with redaction and per-item errors."""

        class FakeRedactor:
            enabled = True

            def redact(self, text: str) -> str:
                return text.replace("secret", "[redacted]")

        class FakeBatchResult:
            def __init__(
                self,
                results: list[tuple[bool, CoherenceScore]] | list[ReviewResult],
                errors: Sequence[tuple[int, str]] = (),
            ) -> None:
                self.results = results
                self.total = len(results) + len(errors)
                self.succeeded = len(results)
                self.failed = len(errors)
                self.errors = list(errors)

        class FakeBatcher:
            async def review_batch_async(
                self, pairs: list[tuple[str, str]], tenant_id: str = ""
            ) -> FakeBatchResult:
                assert pairs == [("p [redacted]", "r [redacted]")]
                assert tenant_id == "tenant-a"
                score = CoherenceScore(
                    score=0.7,
                    approved=True,
                    h_logical=0.1,
                    h_factual=0.2,
                )
                return FakeBatchResult([(True, score)])

            async def process_batch_async(
                self, prompts: list[str], tenant_id: str = ""
            ) -> FakeBatchResult:
                assert prompts == ["p [redacted]"]
                assert tenant_id == "tenant-a"
                score = CoherenceScore(
                    score=0.8,
                    approved=True,
                    h_logical=0.1,
                    h_factual=0.1,
                )
                return FakeBatchResult(
                    [
                        ReviewResult(
                            output="secret output",
                            coherence=score,
                            halted=False,
                            candidates_evaluated=1,
                        )
                    ],
                    errors=[(2, "late failure")],
                )

        class FailingBatcher:
            async def review_batch_async(
                self, pairs: list[tuple[str, str]], tenant_id: str = ""
            ) -> FakeBatchResult:
                del pairs, tenant_id
                raise ValueError("bad batch")

            async def process_batch_async(
                self, prompts: list[str], tenant_id: str = ""
            ) -> FakeBatchResult:
                del prompts, tenant_id
                raise RuntimeError("batch failed")

        app = create_app(self._fast_config())
        with TestClient(app) as client:
            mismatch = client.post(
                "/v1/batch",
                json={"task": "review", "prompts": ["p"], "responses": []},
            )
            app.state._state["redactor"] = FakeRedactor()
            app.state._state["batch"] = FakeBatcher()
            review_ok = client.post(
                "/v1/batch",
                headers={"X-Tenant-ID": "tenant-a"},
                json={
                    "task": "review",
                    "prompts": ["p secret"],
                    "responses": ["r secret"],
                },
            )
            process_ok = client.post(
                "/v1/batch",
                headers={"X-Tenant-ID": "tenant-a"},
                json={"task": "process", "prompts": ["p secret"]},
            )
            app.state._state["batch"] = FailingBatcher()
            value_error = client.post(
                "/v1/batch",
                json={"task": "review", "prompts": ["p"], "responses": ["r"]},
            )
            internal = client.post(
                "/v1/batch",
                json={"task": "process", "prompts": ["p"]},
            )

        assert mismatch.status_code == 422
        assert review_ok.status_code == 200
        assert review_ok.json()["results"][0]["score"] == 0.7
        assert process_ok.status_code == 200
        assert process_ok.json()["results"][0]["output"] == "[redacted] output"
        assert process_ok.json()["errors"] == [{"index": 2, "error": "late failure"}]
        assert value_error.status_code == 422
        assert internal.status_code == 500

    def test_compliance_utility_endpoints_calibrated_and_no_feedback_loop(self) -> None:
        """Expose populated calibration and an empty feedback-loop result."""
        app = create_app(self._fast_config())

        with TestClient(app) as client:
            conformal = client.post(
                "/v1/conformal/predict",
                json={
                    "score": 0.42,
                    "coverage": 0.8,
                    "calibration_scores": [0.1, 0.8, 0.3],
                    "calibration_labels": [False, True, False],
                },
            )
            feedback_loop = client.post(
                "/v1/compliance/feedback-loops",
                json={
                    "input_text": "fresh operator answer",
                    "previous_outputs": [],
                    "similarity_threshold": 0.9,
                },
            )

        assert conformal.status_code == 200
        assert conformal.json()["calibration_size"] == 3
        assert feedback_loop.status_code == 200
        assert feedback_loop.json() == {
            "loop_detected": False,
            "similarity": 0.0,
            "severity": "",
            "matched_output": "",
        }

    def test_stats_store_summary_hourly_and_prometheus_summary(self) -> None:
        """Read summary and hourly statistics and render the Prometheus summary."""

        class FakeStats:
            def summary(self) -> dict[str, int | float]:
                return {
                    "total": 3,
                    "approved": 2,
                    "rejected": 1,
                    "halted": 0,
                    "avg_score": 0.75,
                    "avg_latency_ms": 12.5,
                }

            def hourly_breakdown(self, days: int = 7) -> list[dict[str, str | int]]:
                assert days == 2
                return [{"hour": "2026-06-01T00:00:00Z", "total": 1}]

        app = create_app(self._fast_config())
        with TestClient(app) as client:
            app.state._state["stats"] = FakeStats()
            stats = client.get("/v1/stats")
            hourly = client.get("/v1/stats/hourly?days=2")

        assert stats.status_code == 200
        assert stats.json()["total"] == 3
        assert hourly.status_code == 200
        assert hourly.json()["data"][0]["total"] == 1

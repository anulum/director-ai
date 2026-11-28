# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — server authentication tests
"""Real server-surface coverage for HTTP and WebSocket authentication."""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import cast

import pytest

pytest.importorskip("fastapi", reason="fastapi required for server auth tests")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from director_ai.core.config import DirectorConfig
from director_ai.core.metrics import metrics
from director_ai.core.scoring.scorer import CoherenceScorer
from director_ai.finetune_jobs import FinetuneJob, _JobStore
from director_ai.integrations.providers import AnthropicProvider, OpenAIProvider
from director_ai.server import create_app
from tests.test_secrets_real_surface import (
    VaultEndpoint,
    _managed_app_environment,
)
from tests.test_secrets_real_surface import (
    vault_endpoint as vault_endpoint,
)

_API_KEY = "server-auth-real-key"
_TENANT_ID = "tenant-alpha"


def _tenant_bound_server_app() -> FastAPI:
    """Return the production server app with tenant-bound auth enabled."""
    config = DirectorConfig(
        api_key_tenant_map=json.dumps({_API_KEY: _TENANT_ID}),
        llm_provider="mock",
        metrics_require_auth=True,
        profile="fast",
        rate_limit_rpm=0,
        use_nli=False,
    )
    return create_app(config)


def _auth_headers(*, request_id: str = "trace-real-auth-1") -> dict[str, str]:
    """Return headers for the tenant-bound API key."""
    return {
        "X-API-Key": _API_KEY,
        "X-Tenant-ID": _TENANT_ID,
        "X-Request-ID": request_id,
    }


def test_server_auth_http_and_ticket_contract_over_real_app(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The full server should enforce auth while preserving public probes."""
    monkeypatch.setenv("DIRECTOR_FORCE_CPU", "1")
    metrics.reset()
    app = _tenant_bound_server_app()

    with TestClient(app) as client:
        health_response = client.get("/v1/health")
        missing_key_response = client.get("/v1/config")
        wrong_tenant_response = client.get(
            "/v1/config",
            headers={
                "X-API-Key": _API_KEY,
                "X-Tenant-ID": "tenant-beta",
                "X-Request-ID": "trace-wrong-tenant",
            },
        )
        authorized_response = client.get(
            "/v1/config",
            headers=_auth_headers(request_id="trace-authorized"),
        )
        prometheus_without_key = client.get("/v1/metrics/prometheus")
        prometheus_with_key = client.get(
            "/v1/metrics/prometheus",
            headers=_auth_headers(request_id="trace-metrics"),
        )
        telemetry_response = client.get(
            "/v1/metrics",
            headers=_auth_headers(request_id="trace-telemetry"),
        )
        ticket_response = client.post(
            "/v1/stream/ticket",
            headers=_auth_headers(request_id="trace-ticket"),
        )

        assert ticket_response.status_code == 200, ticket_response.text
        ticket_payload = cast(dict[str, object], ticket_response.json())
        ticket = cast(str, ticket_payload["ticket"])
        assert ticket

        with client.websocket_connect(f"/v1/stream?ticket={ticket}") as websocket:
            websocket.send_json({"prompt": "What is 2+2?"})
            websocket_payload = cast(dict[str, object], websocket.receive_json())

    assert health_response.status_code == 200
    health_payload = cast(dict[str, object], health_response.json())
    assert health_payload["status"] == "ok"
    assert "license" in health_payload
    assert "version" not in health_payload
    assert "model_revisions" not in health_payload

    assert missing_key_response.status_code == 401
    assert missing_key_response.json() == {"detail": "Invalid or missing API key"}
    assert missing_key_response.headers["X-Request-ID"]

    assert wrong_tenant_response.status_code == 403
    assert wrong_tenant_response.json() == {
        "detail": "API key not authorized for this tenant"
    }
    assert wrong_tenant_response.headers["X-Request-ID"] == "trace-wrong-tenant"

    assert authorized_response.status_code == 200, authorized_response.text
    assert authorized_response.headers["X-Request-ID"] == "trace-authorized"
    authorized_payload = cast(dict[str, object], authorized_response.json())
    config_payload = cast(dict[str, object], authorized_payload["config"])
    assert config_payload["api_keys"] == []
    assert config_payload["api_key_tenant_map"] == "***"

    assert prometheus_without_key.status_code == 401
    assert prometheus_with_key.status_code == 200
    assert "director_ai_" in prometheus_with_key.text
    assert prometheus_with_key.headers["X-Request-ID"] == "trace-metrics"
    assert telemetry_response.status_code == 200
    telemetry_payload = cast(dict[str, object], telemetry_response.json())
    telemetry_counters = cast(dict[str, object], telemetry_payload["counters"])
    http_total = cast(dict[str, object], telemetry_counters["http_requests_total"])
    route_labels = cast(dict[str, float], http_total["multi_labels"])
    assert 'endpoint="/v1/config",method="GET",status="401"' in route_labels
    assert 'endpoint="/v1/config",method="GET",status="403"' in route_labels

    expires_in = cast(float, ticket_payload["expires_in"])
    assert expires_in > 0
    assert websocket_payload["type"] == "result"
    assert "output" in websocket_payload
    assert "halted" in websocket_payload


@pytest.mark.parametrize(
    ("backend", "judge", "decomposition", "reasoning", "operator_key"),
    [
        ("lite", "openai", "anthropic", "openai", ""),
        ("lite", "anthropic", "openai", "anthropic", ""),
        ("hybrid", "openai", "", "openai", "synthetic-explicit-agent-key"),
    ],
)
def test_managed_scorer_clients_keep_private_credentials_after_swap(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    vault_endpoint: VaultEndpoint,
    backend: str,
    judge: str,
    decomposition: str,
    reasoning: str,
    operator_key: str,
) -> None:
    """Drive the app's real SDK clients before and after HTTP model activation."""
    sink = tmp_path / "vault-token"
    sink.write_text("fixture-token-one", encoding="utf-8")
    sink.chmod(0o600)
    _managed_app_environment(monkeypatch, vault_endpoint, sink)
    tokens = {
        "openai": "synthetic-openai-input",
        "anthropic": "synthetic-anthropic-input",
    }
    vault_endpoint.values["fixture-token-one"].update(
        {
            "OPENAI_API_KEY": tokens["openai"],
            "ANTHROPIC_API_KEY": tokens["anthropic"],
        }
    )
    received: list[tuple[str, str, str]] = []
    replies = {
        "fixture-judge": '{"verdict":"YES","confidence":97}',
        "fixture-decompose": '{"claims":["One fixture fact."]}',
        "fixture-reason": '{"verdict":"APPROVE","confidence":95,"rationale":"Fixture"}',
        "gpt-4o-mini": "One fixture completion.",
        "claude-sonnet-4-5-20250929": "One fixture completion.",
    }

    class LLMHandler(BaseHTTPRequestHandler):
        """Observe the real SDK protocol without using upstream services."""

        def do_POST(self) -> None:
            """Record provider authentication and produce a typed SDK reply."""
            length = int(self.headers["Content-Length"])
            request = json.loads(self.rfile.read(length))
            model = request["model"]
            if self.path == "/v1/chat/completions":
                received.append(
                    ("openai", model, self.headers.get("Authorization", ""))
                )
                payload: dict[str, object] = {
                    "choices": [{"message": {"content": replies[model]}}]
                }
            else:
                assert self.path == "/v1/messages"
                received.append(("anthropic", model, self.headers.get("x-api-key", "")))
                payload = {
                    "content": [{"type": "text", "text": replies[model]}],
                    "model": model,
                    "role": "assistant",
                    "type": "message",
                    "id": "fixture-message",
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

        def log_message(self, format: str, *args: object) -> None:
            """Keep all synthetic request values outside captured logs."""

    def exercise(
        scorer: CoherenceScorer, generator: OpenAIProvider | AnthropicProvider, url: str
    ) -> None:
        """Exercise the public operations of the actual app-wired components."""
        # The agent's pluggable HTTP adapters have explicit endpoint attributes.
        # Redirect the constructed adapter after startup to observe its real key.
        generator.base_url = url + "/v1" if judge == "openai" else url
        candidates = generator.generate_candidates("A synthetic prompt.", n=1)
        assert candidates[0]["text"] == "One fixture completion."
        assert scorer._judge.check("Fixture premise", "Fixture answer", 0.5) != 0.5
        if decomposition:
            assert scorer._nli is not None
            assert scorer._nli.decompose_claims("A compound synthetic passage.") == [
                "One fixture fact."
            ]
        verdict = scorer._reasoning.reason("Fixture premise", "Fixture answer", 0.5)
        assert verdict is not None and verdict.approved

    path = tmp_path / "finetune-models"
    config = DirectorConfig(
        api_keys=["synthetic-operator-key"],
        use_nli=False,
        llm_provider=judge,
        llm_api_key=operator_key,
        scorer_backend=backend,
        llm_judge_enabled=backend != "hybrid",
        llm_judge_provider=judge,
        llm_judge_model="fixture-judge",
        claim_decomposition_provider=decomposition,
        claim_decomposition_model="fixture-decompose" if decomposition else "",
        reasoning_enabled=True,
        reasoning_provider=reasoning,
        reasoning_model="fixture-reason",
        rate_limit_rpm=0,
        finetune_models_dir=str(path),
    )
    auth = {"X-API-Key": "synthetic-operator-key"}
    with ThreadingHTTPServer(("127.0.0.1", 0), LLMHandler) as listener:
        daemon = Thread(target=listener.serve_forever, daemon=True)
        daemon.start()
        try:
            url = f"http://127.0.0.1:{listener.server_port}"
            monkeypatch.setenv("OPENAI_BASE_URL", url + "/v1")
            monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
            app = create_app(config)
            with pytest.warns(UserWarning, match="LLM"), TestClient(app) as client:
                original = cast(CoherenceScorer, app.state._state["scorer"])
                generator = app.state._state["agent"].generator
                assert isinstance(generator, (OpenAIProvider, AnthropicProvider))
                exercise(original, generator, url)
                job = FinetuneJob(
                    job_id="fixture-complete",
                    state="completed",
                    model_path="fixture-replacement-model",
                )
                _JobStore(path / "finetune_jobs.sqlite3").save(job)
                provider_call_count = len(vault_endpoint.observed)
                swapped = client.post(
                    "/v1/finetune/fixture-complete/activate", headers=auth
                )
                assert swapped.status_code == 200, swapped.text
                assert swapped.json()["hot_swapped"] is True
                replacement = cast(CoherenceScorer, app.state._state["scorer"])
                assert replacement is not original
                replacement_generator = app.state._state["agent"].generator
                assert isinstance(
                    replacement_generator, (OpenAIProvider, AnthropicProvider)
                )
                assert replacement_generator is not generator
                exercise(replacement, replacement_generator, url)
                assert len(vault_endpoint.observed) == provider_call_count
        finally:
            listener.shutdown()
            daemon.join(timeout=5)

    agent_model = "gpt-4o-mini" if judge == "openai" else "claude-sonnet-4-5-20250929"
    selections = [(judge, agent_model), (judge, "fixture-judge")]
    if decomposition:
        selections.append((decomposition, "fixture-decompose"))
    selections.append((reasoning, "fixture-reason"))
    expected = [
        (
            provider,
            model,
            f"Bearer {tokens[provider]}" if provider == "openai" else tokens[provider],
        )
        for provider, model in selections
    ]
    if operator_key:
        expected[0] = (judge, agent_model, f"Bearer {operator_key}")
    assert received == expected + expected
    assert "OPENAI_API_KEY" not in os.environ
    assert "ANTHROPIC_API_KEY" not in os.environ

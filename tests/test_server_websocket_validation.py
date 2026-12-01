# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — WebSocket input validation before scoring
"""Verify WebSocket input validation before scoring."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from director_ai.core.config import DirectorConfig

try:
    from fastapi.testclient import TestClient

    from director_ai.server import create_app

    _FASTAPI_AVAILABLE = True
except ImportError:
    _FASTAPI_AVAILABLE = False


@pytest.mark.skipif(not _FASTAPI_AVAILABLE, reason="FastAPI not installed")
class TestWebSocketValidation:
    """Verify WebSocket input validation on /v1/stream."""

    @pytest.fixture
    def client(self) -> Iterator[TestClient]:
        """Start the real application with model loading disabled."""
        config = DirectorConfig(use_nli=False)
        app = create_app(config)
        with TestClient(app) as c:
            yield c

    def test_ws_non_dict_rejected(self, client: TestClient) -> None:
        """Reject a WebSocket message that is not an object."""
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json("just a string")
            resp = ws.receive_json()
            assert "error" in resp
            assert "JSON object" in resp["error"]

    def test_ws_missing_prompt_rejected(self, client: TestClient) -> None:
        """Reject a WebSocket message without a prompt."""
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({"not_prompt": "value"})
            resp = ws.receive_json()
            assert "error" in resp
            assert "non-empty" in resp["error"]

    def test_ws_empty_prompt_rejected(self, client: TestClient) -> None:
        """Reject an empty prompt before scoring."""
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({"prompt": ""})
            resp = ws.receive_json()
            assert "error" in resp

    def test_ws_whitespace_prompt_rejected(self, client: TestClient) -> None:
        """Reject a request containing only whitespace."""
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({"prompt": "   \t  "})
            resp = ws.receive_json()
            assert "error" in resp

    def test_ws_numeric_prompt_rejected(self, client: TestClient) -> None:
        """Reject a numeric prompt."""
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({"prompt": 12345})
            resp = ws.receive_json()
            assert "error" in resp

    def test_ws_valid_prompt_returns_result(self, client: TestClient) -> None:
        """Return the scoring fields for a valid WebSocket request."""
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({"prompt": "What is the sky?"})
            resp = ws.receive_json()
            assert resp["type"] == "result"
            assert "output" in resp
            assert "halted" in resp

    def test_ws_oversized_prompt_rejected(self, client: TestClient) -> None:
        """Reject a prompt that exceeds the WebSocket input limit."""
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({"prompt": "x" * 200_000})
            resp = ws.receive_json()
            assert "error" in resp
            assert "exceeds" in resp["error"]

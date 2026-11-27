# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — a browser can preflight a key-protected server
"""CORS wraps authentication, so a browser can preflight and read refusals.

The server added its CORS middleware before its authentication middleware,
which made authentication the outer layer. With API keys configured, a
browser's preflight ``OPTIONS`` got a bare 401 and every refusal lacked the
CORS headers, so a browser could neither call the API nor read why it was
refused. These tests drive a real application with a key and one allowed
origin.
"""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from director_ai.core.config import DirectorConfig
from director_ai.server import create_app

ORIGIN = "https://app.example"
KEY = "cors-witness-key"


def _client() -> TestClient:
    """Return a client of a server with one key and one allowed origin."""
    config = DirectorConfig(use_nli=False, api_keys=[KEY], cors_origins=ORIGIN)
    return TestClient(create_app(config))


def _preflight(client: TestClient, origin: str) -> httpx.Response:
    """Send the preflight a browser sends before a keyed ``GET /v1/config``."""
    response: httpx.Response = client.options(
        "/v1/config",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "X-API-Key",
        },
    )
    return response


def test_a_preflight_is_answered_before_authentication() -> None:
    """The allowed origin's preflight succeeds without a key."""
    with _client() as client:
        response = _preflight(client, ORIGIN)
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == ORIGIN


def test_a_refusal_carries_the_cors_headers() -> None:
    """A request without a key is refused, and the browser may read the refusal."""
    with _client() as client:
        response = client.get("/v1/config", headers={"Origin": ORIGIN})
    assert response.status_code == 401
    assert response.headers["access-control-allow-origin"] == ORIGIN


def test_the_key_is_still_required_and_accepted() -> None:
    """CORS grants no access: the key decides, as before."""
    with _client() as client:
        refused = client.get("/v1/config", headers={"Origin": ORIGIN, "X-API-Key": "x"})
        allowed = client.get("/v1/config", headers={"Origin": ORIGIN, "X-API-Key": KEY})
    assert refused.status_code == 401
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == ORIGIN


def test_an_unlisted_origin_gets_no_grant() -> None:
    """Another origin's preflight is not granted."""
    with _client() as client:
        response = _preflight(client, "https://other.example")
    assert "access-control-allow-origin" not in response.headers
    assert response.status_code == 400


def test_more_than_a_hundred_origins_are_refused() -> None:
    """The server refuses to start with more than 100 allowed origins."""
    origins = ",".join(f"https://app{index}.example" for index in range(101))
    config = DirectorConfig(use_nli=False, api_keys=[KEY], cors_origins=origins)
    with pytest.raises(ValueError, match="Too many CORS origins: 101"):
        create_app(config)

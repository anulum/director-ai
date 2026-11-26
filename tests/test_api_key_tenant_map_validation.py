# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — every entry of the key-to-tenant map is checked at startup
"""A malformed entry of ``api_key_tenant_map`` refuses startup.

The map binds each API key to its tenant. It used to be loaded with
``json.loads`` alone, so a key bound to ``""`` reached every tenant of a
multi-tenant store, and a malformed tenant id was accepted as it was. The REST
app and the gRPC server now check every entry with the tenant-id format the
fine-tuning API already enforced for ``X-Tenant-ID``. A bad entry refuses
startup, naming its position and never the key.
"""

from __future__ import annotations

import json

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from director_ai.core.config import DirectorConfig
from director_ai.finetune_api import _tenant_from_request
from director_ai.grpc_server import create_grpc_server
from director_ai.server import create_app

_SECRET_KEY = "key-secret-a"

_BAD_MAPS = {
    "empty tenant": json.dumps({_SECRET_KEY: ""}),
    "blank tenant": json.dumps({_SECRET_KEY: "  "}),
    "non-string tenant": json.dumps({_SECRET_KEY: 42}),
    "200-character tenant": json.dumps({_SECRET_KEY: "t" * 200}),
    "bad character": json.dumps({_SECRET_KEY: "acme/evil"}),
    "blank key": json.dumps({"  ": "acme"}),
}


def _config(raw_map: str) -> DirectorConfig:
    """Return a mock-backed configuration with the given tenant map."""
    return DirectorConfig(
        llm_provider="mock", use_nli=False, api_key_tenant_map=raw_map
    )


@pytest.mark.parametrize("raw_map", list(_BAD_MAPS.values()), ids=list(_BAD_MAPS))
def test_the_app_refuses_a_malformed_entry(raw_map: str) -> None:
    """The REST app refuses to start, naming the entry and not the key."""
    with pytest.raises(RuntimeError, match="api_key_tenant_map entry 0") as error:
        create_app(_config(raw_map))

    assert _SECRET_KEY not in str(error.value)


def test_the_refusal_names_the_position_of_the_bad_entry() -> None:
    """A bad second entry is named by its position."""
    raw_map = json.dumps({"key-good": "acme", "key-bad": ""})

    with pytest.raises(RuntimeError, match="api_key_tenant_map entry 1"):
        create_app(_config(raw_map))


@pytest.mark.parametrize(
    ("raw_map", "message"),
    [('["acme"]', "must be a JSON object"), ("{", "not valid JSON")],
    ids=["not an object", "not JSON"],
)
def test_the_app_refuses_a_map_that_is_not_an_object(
    raw_map: str, message: str
) -> None:
    """A map that is not a JSON object refuses startup."""
    with pytest.raises(RuntimeError, match=message):
        create_app(_config(raw_map))


@pytest.mark.parametrize("raw_map", list(_BAD_MAPS.values()), ids=list(_BAD_MAPS))
def test_the_grpc_server_refuses_a_malformed_entry(raw_map: str) -> None:
    """The gRPC server checks the same map the same way."""
    with pytest.raises(RuntimeError, match="api_key_tenant_map entry 0") as error:
        create_grpc_server(config=_config(raw_map), port=0)

    assert _SECRET_KEY not in str(error.value)


def test_a_valid_map_keeps_its_bindings() -> None:
    """A valid map starts, serves its keys, and refuses a mismatched claim."""
    raw_map = json.dumps({_SECRET_KEY: "acme", "key-b": "globex.eu:prod"})
    with TestClient(create_app(_config(raw_map))) as client:
        bound = client.post(
            "/v1/review",
            json={"prompt": "What is the refund window?", "response": "30 days."},
            headers={"X-API-Key": _SECRET_KEY},
        )
        mismatched = client.post(
            "/v1/review",
            json={"prompt": "What is the refund window?", "response": "30 days."},
            headers={"X-API-Key": _SECRET_KEY, "X-Tenant-ID": "globex.eu:prod"},
        )

    assert bound.status_code == 200
    assert mismatched.status_code == 403
    assert mismatched.json()["detail"] == "API key not authorized for this tenant"


def _header_tenant(tenant_id: str) -> str:
    """Return what the fine-tuning API makes of an ``X-Tenant-ID`` header."""
    scope = {
        "type": "http",
        "headers": [(b"x-tenant-id", tenant_id.encode())],
        "state": {},
    }
    return _tenant_from_request(Request(scope))


@pytest.mark.parametrize(
    "tenant_id",
    [
        "acme",
        "globex.eu:prod",
        "a",
        "t" * 128,
        "t" * 129,
        "acme/evil",
        "-acme",
        " acme",
    ],
)
def test_the_header_and_the_map_accept_the_same_ids(tenant_id: str) -> None:
    """The fine-tuning header check and the map share one tenant-id format."""
    try:
        _header_tenant(tenant_id)
    except HTTPException as error:
        assert error.status_code == 400
        header_ok = False
    else:
        header_ok = True
    try:
        create_app(_config(json.dumps({_SECRET_KEY: tenant_id})))
    except RuntimeError:
        map_ok = False
    else:
        map_ok = True

    assert header_ok == map_ok

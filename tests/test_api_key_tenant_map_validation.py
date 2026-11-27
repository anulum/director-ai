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
startup, naming its position and never the key. A repeated key is refused too,
because JSON would keep only its last tenant. In production the configuration
parses the map with the same loader, so a malformed or empty map fails there.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from director_ai.core.config import DirectorConfig
from director_ai.core.tenant_ids import load_api_key_tenant_map
from director_ai.finetune_api import create_finetune_router
from director_ai.grpc_server import create_grpc_server
from director_ai.server import create_app

_SECRET_KEY = "key-secret-a"
_OPERATOR_KEY = "operator-key-a"

_BAD_MAPS = {
    "empty tenant": json.dumps({_SECRET_KEY: ""}),
    "blank tenant": json.dumps({_SECRET_KEY: "  "}),
    "non-string tenant": json.dumps({_SECRET_KEY: 42}),
    "200-character tenant": json.dumps({_SECRET_KEY: "t" * 200}),
    "bad character": json.dumps({_SECRET_KEY: "acme/evil"}),
    "leading space": json.dumps({_SECRET_KEY: " acme"}),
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


def _header_accepted(tenant_id: str, models_dir: Path) -> bool:
    """Return whether the fine-tuning API accepts ``tenant_id`` as ``X-Tenant-ID``.

    The request goes through the mounted router's managed-jobs route, with an
    operator key, and that route reads the header with the check every
    fine-tuning route shares: 400 for a malformed id, otherwise the tenant's
    (empty) job list.
    """
    app = FastAPI()
    router = create_finetune_router(models_dir, operator_api_keys=(_OPERATOR_KEY,))
    app.include_router(router, prefix="/v1/finetune")
    with TestClient(app) as client:
        response = client.get(
            "/v1/finetune/managed/jobs",
            headers={"X-API-Key": _OPERATOR_KEY, "X-Tenant-ID": tenant_id},
        )
    assert response.status_code in (200, 400), response.text
    if response.status_code == 400:
        return False
    assert response.json()["tenant_id"] == tenant_id
    return True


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
        "acme:",
    ],
)
def test_the_header_and_the_map_accept_the_same_ids(
    tenant_id: str, tmp_path: Path
) -> None:
    """The fine-tuning header check and the map share one tenant-id format.

    An id with surrounding spaces cannot be sent: HTTP strips a header value's
    surrounding whitespace. The map's refusal of one is pinned by the
    ``leading space`` entry of ``_BAD_MAPS``.
    """
    header_ok = _header_accepted(tenant_id, tmp_path)
    try:
        create_app(_config(json.dumps({_SECRET_KEY: tenant_id})))
    except RuntimeError:
        map_ok = False
    else:
        map_ok = True

    assert header_ok == map_ok


_REPEATED = '{"key-secret-a": "tenant-a", "key-secret-a": "tenant-b"}'


def test_a_repeated_key_is_refused_by_position() -> None:
    """JSON keeps only the last of two equal keys, so a repeat is refused."""
    with pytest.raises(RuntimeError, match="entry 1: the API key repeats") as caught:
        load_api_key_tenant_map(_REPEATED)

    assert _SECRET_KEY not in str(caught.value)


def test_the_servers_refuse_a_repeated_key() -> None:
    """Both servers load the map through the shared loader."""
    with pytest.raises(RuntimeError, match="repeats an earlier entry"):
        create_app(_config(_REPEATED))
    with pytest.raises(RuntimeError, match="repeats an earlier entry"):
        create_grpc_server(_config(_REPEATED))


@pytest.mark.parametrize(
    ("raw_map", "position"),
    [
        ('{" key-secret-a": "tenant-a"}', 0),
        ('{"key-secret-a\\t": "tenant-a"}', 0),
        ('{"key-secret-a": "tenant-a", " key-secret-a": "tenant-b"}', 1),
    ],
    ids=["leading space", "trailing tab", "padded repeat"],
)
def test_a_padded_key_is_refused(raw_map: str, position: int) -> None:
    """The server strips a presented key, so a padded map key could never match."""
    with pytest.raises(
        RuntimeError, match=f"entry {position}: the API key has leading or trailing"
    ) as caught:
        load_api_key_tenant_map(raw_map)

    assert _SECRET_KEY not in str(caught.value)


def test_distinct_keys_may_share_a_tenant() -> None:
    """Only a repeated key is refused, not a repeated tenant."""
    loaded = load_api_key_tenant_map('{"key-1": "tenant-a", "key-2": "tenant-a"}')

    assert loaded == {"key-1": "tenant-a", "key-2": "tenant-a"}


def _production(
    raw_map: str, *, api_keys: list[str] | None = None, tenant_routing: bool = True
) -> DirectorConfig:
    """Build a production configuration with the given map, routing by default."""
    return DirectorConfig(
        production_mode=True,
        tenant_routing=tenant_routing,
        api_keys=["key-1"] if api_keys is None else api_keys,
        llm_api_url="http://127.0.0.1:1/v1",
        knowledge_write_hmac_keys='{"kid-1":"signing-secret-at-least-32-chars-xx"}',
        api_key_tenant_map=raw_map,
    )


@pytest.mark.parametrize("raw_map", ["{}", "{ }", " {}\n"], ids=["{}", "{ }", "padded"])
def test_production_refuses_an_empty_map_with_tenant_routing(raw_map: str) -> None:
    """An empty map binds nobody, so tenant routing would trust the header."""
    with pytest.raises(ValueError, match="tenant_routing=True requires"):
        _production(raw_map)


def test_production_refuses_an_empty_map_as_the_only_credential() -> None:
    """Without API keys an empty map leaves no credential at all."""
    with pytest.raises(ValueError, match="requires api_keys or api_key_tenant_map"):
        _production("{}", api_keys=[])


@pytest.mark.parametrize(
    "raw_map",
    [_REPEATED, json.dumps({_SECRET_KEY: ""}), "[]", "not json"],
    ids=["repeated key", "empty tenant", "array", "not JSON"],
)
def test_production_refuses_a_malformed_map_at_configuration(raw_map: str) -> None:
    """Production checks the map when it is configured, not first at startup."""
    with pytest.raises(
        ValueError, match="production_mode: api_key_tenant_map"
    ) as caught:
        _production(raw_map)

    assert _SECRET_KEY not in str(caught.value)


def test_production_accepts_a_valid_map() -> None:
    """A real binding passes, and the map is kept as configured."""
    config = _production(json.dumps({"key-1": "tenant-a"}))

    assert config.production_mode
    assert load_api_key_tenant_map(config.api_key_tenant_map) == {"key-1": "tenant-a"}


def test_outside_production_an_empty_map_is_still_allowed() -> None:
    """Development keeps accepting an empty map; the servers load it as empty."""
    assert load_api_key_tenant_map(_config("{}").api_key_tenant_map) == {}


def test_production_without_a_map_relies_on_api_keys() -> None:
    """With no map configured at all, API keys alone satisfy production."""
    config = _production("", tenant_routing=False)

    assert config.production_mode
    assert config.api_key_tenant_map == ""


def test_production_without_a_map_refuses_tenant_routing() -> None:
    """Tenant routing without any map is refused, as before."""
    with pytest.raises(ValueError, match="tenant_routing=True requires"):
        _production("")

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — secrets backend client and response contracts
"""The managed secrets backends check their clients and read responses by shape."""

from __future__ import annotations

import json
import sys
import types

import pytest

from director_ai.core.secrets import (
    AWSSecretsManagerBackend,
    AzureKeyVaultBackend,
    VaultSecretsBackend,
)


class _SecretsManager:
    """A Secrets Manager client that returns one response per SecretId."""

    def __init__(self, responses: dict[str, object]) -> None:
        """Keep the response returned for each SecretId."""
        self._responses = responses

    def get_secret_value(self, **kwargs: str) -> object:
        """Return the response stored for ``SecretId``."""
        return self._responses[kwargs["SecretId"]]


class _KeyVault:
    """A Key Vault client whose secrets carry the given values."""

    def __init__(self, values: dict[str, object]) -> None:
        """Keep the value of each secret name."""
        self._values = values

    def get_secret(self, name: str, /) -> object:
        """Return a secret object whose ``value`` is the stored value."""
        return types.SimpleNamespace(value=self._values[name])


class _NotCallable:
    """A client whose expected method is a plain attribute."""

    get_secret_value = "not a method"
    get_secret = "not a method"


class _NotCallableVaultEngine:
    """A KV v2 engine whose ``read_secret_version`` is a plain attribute."""

    read_secret_version = "not a method"


class _VaultKV2:
    """The KV v2 engine of a Vault client that returns a fixed response."""

    def __init__(self, response: object) -> None:
        """Keep the response for every read."""
        self._response = response

    def read_secret_version(
        self, *, path: str, mount_point: str, raise_on_deleted_version: bool
    ) -> object:
        """Return the fixed response."""
        return self._response


def _vault(monkeypatch: pytest.MonkeyPatch, response: object) -> VaultSecretsBackend:
    """Return a Vault backend whose ``hvac`` client reads ``response``."""

    def client(url: str, token: str) -> object:
        """Build a client with the engine chain ``secrets.kv.v2``."""
        kv = types.SimpleNamespace(v2=_VaultKV2(response))
        return types.SimpleNamespace(secrets=types.SimpleNamespace(kv=kv))

    module = types.ModuleType("hvac")
    monkeypatch.setattr(module, "Client", client, raising=False)
    monkeypatch.setitem(sys.modules, "hvac", module)
    return VaultSecretsBackend(url="http://vault", token="t")


def _aws_blob(blob: object) -> AWSSecretsManagerBackend:
    """Return an AWS backend whose JSON blob response holds ``blob``."""
    client = _SecretsManager({"director-ai": {"SecretString": blob}})
    return AWSSecretsManagerBackend(client=client)


@pytest.mark.parametrize(
    "blob",
    ["42", "[1, 2]", '"text"', "null", "true"],
    ids=["number", "list", "string", "null", "bool"],
)
def test_an_aws_blob_that_is_no_json_object_gives_none(blob: str) -> None:
    """Valid JSON that is not an object holds no named secret."""
    assert _aws_blob(blob).get_secret("DIRECTOR_ADMIN_KEY") is None


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ("aws-secret", "aws-secret"),
        (42, "42"),
        (0.5, "0.5"),
        ("", None),
        (None, None),
        (True, None),
        ({"nested": "x"}, None),
        (["x"], None),
    ],
    ids=["string", "int", "float", "empty", "null", "bool", "object", "list"],
)
def test_an_aws_blob_field_is_a_secret_only_as_text_or_number(
    stored: object, expected: str | None
) -> None:
    """A string or number is the secret; anything else is no secret."""
    blob = json.dumps({"DIRECTOR_ADMIN_KEY": stored})

    assert _aws_blob(blob).get_secret("DIRECTOR_ADMIN_KEY") == expected


@pytest.mark.parametrize(
    "response",
    [
        {},
        {"SecretString": None},
        {"SecretString": ""},
        {"SecretString": b'{"DIRECTOR_ADMIN_KEY": "x"}'},
        {"SecretBinary": b"x"},
        [],
    ],
    ids=["empty", "null", "empty-string", "bytes", "binary-secret", "not-a-mapping"],
)
def test_an_aws_response_without_secret_text_gives_none(response: object) -> None:
    """A response without a non-empty ``SecretString`` str holds no secret."""
    client = _SecretsManager({"director-ai": response, "admin-arn": response})
    blob_backend = AWSSecretsManagerBackend(client=client)
    flat_backend = AWSSecretsManagerBackend(
        client=client, secret_id_map={"DIRECTOR_ADMIN_KEY": "admin-arn"}
    )

    assert blob_backend.get_secret("DIRECTOR_ADMIN_KEY") is None
    assert flat_backend.get_secret("DIRECTOR_ADMIN_KEY") is None


def test_an_aws_flat_secret_is_returned_as_stored() -> None:
    """A mapped SecretId returns its ``SecretString`` unchanged."""
    client = _SecretsManager({"admin-arn": {"SecretString": "flat-secret"}})
    backend = AWSSecretsManagerBackend(
        client=client, secret_id_map={"DIRECTOR_ADMIN_KEY": "admin-arn"}
    )

    assert backend.get_secret("DIRECTOR_ADMIN_KEY") == "flat-secret"


@pytest.mark.parametrize(
    "client",
    [object(), _NotCallable(), "client"],
    ids=["object", "not-callable", "string"],
)
def test_an_aws_client_without_get_secret_value_is_refused(client: object) -> None:
    """An injected client is checked when the backend is built."""
    with pytest.raises(TypeError, match="callable get_secret_value"):
        AWSSecretsManagerBackend(client=client)


def test_a_boto3_client_without_get_secret_value_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The lazily built boto3 client is checked before its first call."""

    def client(service: str, region_name: str | None = None) -> object:
        """Return a client without the method the backend calls."""
        return object()

    module = types.ModuleType("boto3")
    monkeypatch.setattr(module, "client", client, raising=False)
    monkeypatch.setitem(sys.modules, "boto3", module)
    backend = AWSSecretsManagerBackend(region_name="eu-central-1")

    with pytest.raises(TypeError, match="callable get_secret_value"):
        backend.get_secret("DIRECTOR_ADMIN_KEY")


@pytest.mark.parametrize(
    "client",
    [object(), _NotCallable(), 7],
    ids=["object", "not-callable", "int"],
)
def test_an_azure_client_without_get_secret_is_refused(client: object) -> None:
    """An injected Key Vault client is checked when the backend is built."""
    with pytest.raises(TypeError, match="callable get_secret"):
        AzureKeyVaultBackend(client=client)


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ("azure-secret", "azure-secret"),
        (7, "7"),
        ("", None),
        (None, None),
        (False, None),
        ({"nested": "x"}, None),
    ],
    ids=["string", "int", "empty", "null", "bool", "object"],
)
def test_an_azure_secret_value_is_a_secret_only_as_text_or_number(
    stored: object, expected: str | None
) -> None:
    """The Key Vault value follows the same text rule as the other backends."""
    backend = AzureKeyVaultBackend(client=_KeyVault({"director-admin-key": stored}))

    assert backend.get_secret("DIRECTOR_ADMIN_KEY") == expected


@pytest.mark.parametrize(
    "response",
    [
        [],
        {"data": []},
        {"data": {"data": "not a mapping"}},
        {"data": {"data": {"OTHER": "x"}}},
        {},
    ],
    ids=["list", "data-list", "inner-string", "field-missing", "empty"],
)
def test_a_vault_response_of_another_shape_gives_none(
    monkeypatch: pytest.MonkeyPatch, response: object
) -> None:
    """A Vault response without the field at ``data.data`` holds no secret."""
    assert _vault(monkeypatch, response).get_secret("DIRECTOR_ADMIN_KEY") is None


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ("vaulted", "vaulted"),
        (123, "123"),
        ("", None),
        (True, None),
        ({"nested": "x"}, None),
        (["x"], None),
    ],
    ids=["string", "int", "empty", "bool", "object", "list"],
)
def test_a_vault_field_is_a_secret_only_as_text_or_number(
    monkeypatch: pytest.MonkeyPatch, stored: object, expected: str | None
) -> None:
    """The Vault field follows the same text rule as the other backends."""
    response = {"data": {"data": {"DIRECTOR_ADMIN_KEY": stored}}}

    assert _vault(monkeypatch, response).get_secret("DIRECTOR_ADMIN_KEY") == expected


@pytest.mark.parametrize(
    "client",
    [
        object(),
        types.SimpleNamespace(secrets=types.SimpleNamespace(kv=object())),
        types.SimpleNamespace(
            secrets=types.SimpleNamespace(
                kv=types.SimpleNamespace(v2=_NotCallableVaultEngine())
            )
        ),
    ],
    ids=["no-secrets", "no-v2", "not-callable"],
)
def test_an_hvac_client_without_kv_v2_reads_is_refused(
    monkeypatch: pytest.MonkeyPatch, client: object
) -> None:
    """The client hvac builds is checked before its first read."""

    def build(url: str, token: str) -> object:
        """Return the client under test."""
        return client

    module = types.ModuleType("hvac")
    monkeypatch.setattr(module, "Client", build, raising=False)
    monkeypatch.setitem(sys.modules, "hvac", module)
    backend = VaultSecretsBackend(url="http://vault", token="t")

    with pytest.raises(TypeError, match="secrets.kv.v2.read_secret_version"):
        backend.get_secret("DIRECTOR_ADMIN_KEY")


class _CountingVaultClient:
    """An hvac client that counts each walk of its ``secrets.kv.v2`` chain."""

    def __init__(self, response: object) -> None:
        """Keep the KV namespace and start the count at zero."""
        self.walks = 0
        self._kv = types.SimpleNamespace(v2=_VaultKV2(response))

    @property
    def secrets(self) -> object:
        """Return the ``secrets`` namespace and count the walk."""
        self.walks += 1
        return types.SimpleNamespace(kv=self._kv)


def test_the_vault_kv_engine_is_checked_once_for_every_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two reads use the engine checked at the first; the chain is walked once."""
    client = _CountingVaultClient({"data": {"data": {"DIRECTOR_ADMIN_KEY": "v"}}})

    def build(url: str, token: str) -> object:
        """Return the counting client."""
        return client

    module = types.ModuleType("hvac")
    monkeypatch.setattr(module, "Client", build, raising=False)
    monkeypatch.setitem(sys.modules, "hvac", module)
    backend = VaultSecretsBackend(url="http://vault", token="t")

    assert backend.get_secret("DIRECTOR_ADMIN_KEY") == "v"
    assert backend.get_secret("DIRECTOR_ADMIN_KEY") == "v"
    assert client.walks == 1


def test_an_azure_sdk_client_without_get_secret_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The client the Azure SDK builds is checked before its first call."""

    class _Credential:
        """A stand-in for ``DefaultAzureCredential``."""

    def secret_client(vault_url: str, credential: object) -> object:
        """Return a client without ``get_secret``."""
        return object()

    identity = types.ModuleType("azure.identity")
    monkeypatch.setattr(identity, "DefaultAzureCredential", _Credential, raising=False)
    secrets_module = types.ModuleType("azure.keyvault.secrets")
    monkeypatch.setattr(secrets_module, "SecretClient", secret_client, raising=False)
    monkeypatch.setitem(sys.modules, "azure", types.ModuleType("azure"))
    monkeypatch.setitem(sys.modules, "azure.identity", identity)
    monkeypatch.setitem(
        sys.modules, "azure.keyvault", types.ModuleType("azure.keyvault")
    )
    monkeypatch.setitem(sys.modules, "azure.keyvault.secrets", secrets_module)
    backend = AzureKeyVaultBackend(vault_url="https://v.vault.azure.net")

    with pytest.raises(TypeError, match="callable get_secret"):
        backend.get_secret("DIRECTOR_ADMIN_KEY")

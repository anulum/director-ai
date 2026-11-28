# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
"""Real-surface coverage for Director managed-secret environment hydration."""

from __future__ import annotations

import json
import logging
import os
import ssl
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
from fastapi.testclient import TestClient

from director_ai.compliance.audit_log import AuditLog
from director_ai.core import license as licence
from director_ai.core import polar_license
from director_ai.core.config import DirectorConfig
from director_ai.core.license import generate_license
from director_ai.core.safety.audit import AuditLogger
from director_ai.core.secrets import (
    MANAGED_SECRET_NAMES,
    AzureKeyVaultBackend,
    EnvSecretsBackend,
    SecretsProvider,
    VaultSecretsBackend,
    build_backend_from_env,
)
from director_ai.server import create_app
from tools.generate_license_keypair import generate_keypair


def _clear_env(monkeypatch: pytest.MonkeyPatch, names: Iterable[str]) -> None:
    """Remove ``names`` from the process environment for an isolated test."""
    for name in names:
        monkeypatch.delenv(name, raising=False)


def test_prefixed_env_provider_hydrates_only_present_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prefixed env backend hydrates real process env vars without fakes."""
    managed_names = (
        "DIRECTOR_ADMIN_KEY",
        "DIRECTOR_API_KEYS",
        "OPENAI_API_KEY",
    )
    _clear_env(monkeypatch, managed_names)
    _clear_env(monkeypatch, (f"PROD_{name}" for name in managed_names))
    monkeypatch.setenv("PROD_DIRECTOR_ADMIN_KEY", "admin-secret")
    monkeypatch.setenv("PROD_DIRECTOR_API_KEYS", "api-key-a,api-key-b")
    monkeypatch.setenv("PROD_OPENAI_API_KEY", "")

    provider = SecretsProvider(
        EnvSecretsBackend(prefix="PROD_"),
        cache_ttl_seconds=0,
    )

    loaded = provider.hydrate_environ(managed_names)

    assert loaded == ["DIRECTOR_ADMIN_KEY", "DIRECTOR_API_KEYS"]
    assert os.environ["DIRECTOR_ADMIN_KEY"] == "admin-secret"
    assert os.environ["DIRECTOR_API_KEYS"] == "api-key-a,api-key-b"
    assert "OPENAI_API_KEY" not in os.environ


def test_hydration_preserves_existing_env_unless_overwrite_is_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing env values remain authoritative unless overwrite is explicit."""
    _clear_env(monkeypatch, ("DIRECTOR_ADMIN_KEY", "PROD_DIRECTOR_ADMIN_KEY"))
    monkeypatch.setenv("DIRECTOR_ADMIN_KEY", "existing-admin")
    monkeypatch.setenv("PROD_DIRECTOR_ADMIN_KEY", "managed-admin")
    provider = SecretsProvider(EnvSecretsBackend(prefix="PROD_"))

    assert provider.hydrate_environ(("DIRECTOR_ADMIN_KEY",)) == []
    assert os.environ["DIRECTOR_ADMIN_KEY"] == "existing-admin"

    loaded = provider.hydrate_environ(("DIRECTOR_ADMIN_KEY",), overwrite=True)

    assert loaded == ["DIRECTOR_ADMIN_KEY"]
    assert os.environ["DIRECTOR_ADMIN_KEY"] == "managed-admin"


def test_build_backend_from_env_selects_prefixed_env_surface(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The env backend factory honors the configured managed-secret prefix."""
    _clear_env(
        monkeypatch,
        (
            "DIRECTOR_SECRETS_BACKEND",
            "DIRECTOR_SECRETS_PREFIX",
            "MANAGED_DIRECTOR_LICENSE_SIGNING_KEY",
        ),
    )
    monkeypatch.setenv("DIRECTOR_SECRETS_BACKEND", " env ")
    monkeypatch.setenv("DIRECTOR_SECRETS_PREFIX", "MANAGED_")
    monkeypatch.setenv("MANAGED_DIRECTOR_LICENSE_SIGNING_KEY", "license-secret")

    backend = build_backend_from_env()

    assert isinstance(backend, EnvSecretsBackend)
    assert backend.get_secret("DIRECTOR_LICENSE_SIGNING_KEY") == "license-secret"


def test_env_provider_refetches_rotated_values_after_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalidation refreshes a cached environment-backed managed secret."""
    _clear_env(monkeypatch, ("DIRECTOR_API_KEYS",))
    monkeypatch.setenv("DIRECTOR_API_KEYS", "old-key")
    provider = SecretsProvider(EnvSecretsBackend(), cache_ttl_seconds=300)

    assert provider.get("DIRECTOR_API_KEYS") == "old-key"

    monkeypatch.setenv("DIRECTOR_API_KEYS", "new-key")

    assert provider.get("DIRECTOR_API_KEYS") == "old-key"

    provider.invalidate("DIRECTOR_API_KEYS")

    assert provider.get("DIRECTOR_API_KEYS") == "new-key"


@dataclass
class VaultEndpoint:
    """Address, synthetic fixture values and observed request tokens."""

    url: str
    observed: list[str]
    values: dict[str, dict[str, str]]


@pytest.fixture
def vault_endpoint() -> Iterator[VaultEndpoint]:
    """Serve a real local KV v2 endpoint and observe its synthetic token."""
    observed: list[str] = []
    values = {
        "fixture-token-one": {"DIRECTOR_API_KEYS": "first-key"},
        "fixture-token-two": {"DIRECTOR_API_KEYS": "second-key"},
    }

    class VaultHandler(BaseHTTPRequestHandler):
        """Return one managed field for each recognised fixture token."""

        def do_GET(self) -> None:
            """Check the actual authentication header emitted by hvac."""
            token = self.headers.get("X-Vault-Token", "")
            observed.append(token)
            if self.path != "/v1/testing/data/director" or token not in values:
                self.send_response(403)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"errors":["fixture credential refused"]}')
                return
            payload = json.dumps(
                {"data": {"data": values[token], "metadata": {"version": 1}}}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            """Keep the fixture's request log empty."""

    with ThreadingHTTPServer(("127.0.0.1", 0), VaultHandler) as listener:
        worker = Thread(target=listener.serve_forever, daemon=True)
        worker.start()
        try:
            yield VaultEndpoint(
                f"http://127.0.0.1:{listener.server_port}", observed, values
            )
        finally:
            listener.shutdown()
            worker.join(timeout=5)


def test_vault_token_file_refreshes_after_invalidation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    vault_endpoint: VaultEndpoint,
) -> None:
    """Read the current sink with the normal cached provider and real KV client."""
    sink = tmp_path / "vault-token"
    sink.write_text("fixture-token-one\n", encoding="utf-8")
    sink.chmod(0o600)
    monkeypatch.setenv("DIRECTOR_SECRETS_BACKEND", "vault")
    monkeypatch.setenv("DIRECTOR_VAULT_TOKEN_FILE", str(sink))
    monkeypatch.setenv("VAULT_TOKEN", "fixture-static-fallback")
    monkeypatch.setenv("VAULT_ADDR", vault_endpoint.url)
    monkeypatch.setenv("DIRECTOR_VAULT_MOUNT", "testing")
    monkeypatch.setenv("DIRECTOR_VAULT_PATH", "director")
    provider = SecretsProvider(build_backend_from_env())
    assert provider.get("DIRECTOR_API_KEYS") == "first-key"

    replacement = tmp_path / "new-token"
    replacement.write_bytes(b"fixture-token-two\r\n")
    replacement.chmod(0o600)
    replacement.replace(sink)
    assert provider.get("DIRECTOR_API_KEYS") == "first-key"
    provider.invalidate("DIRECTOR_API_KEYS")
    assert provider.get("DIRECTOR_API_KEYS") == "second-key"
    assert vault_endpoint.observed == ["fixture-token-one", "fixture-token-two"]


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b" leading-space",
        b"line-one\r\nline-two",
        b"zero\x00byte",
        b"c1\xc2\x8fcontrol",
        b"\xff",
        b'{"wrapped":"example"}',
        b"x" * 8193,
    ],
)
def test_vault_refuses_malformed_private_sink(tmp_path: Path, content: bytes) -> None:
    """Reject unsafe token material before connecting or reporting its contents."""
    sink = tmp_path / "vault-token"
    sink.write_bytes(content)
    sink.chmod(0o600)
    with pytest.raises(
        ValueError, match="Invalid or inaccessible Vault token file"
    ) as raised:
        VaultSecretsBackend(url="http://127.0.0.1:1", token_file=sink)
    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None


def test_vault_refuses_symlink_fifo_and_shared_mode(tmp_path: Path) -> None:
    """Reject unsafe actual file types and modes before any provider call."""
    sink = tmp_path / "private"
    sink.write_text("fixture-vault-token", encoding="utf-8")
    sink.chmod(0o600)
    symlink = tmp_path / "symlink"
    symlink.symlink_to(sink)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    shared = tmp_path / "shared"
    shared.write_text("fixture-vault-token", encoding="utf-8")
    shared.chmod(0o640)
    for path in (symlink, fifo, shared, tmp_path / "missing"):
        with pytest.raises(
            ValueError, match="Invalid or inaccessible Vault token file"
        ):
            VaultSecretsBackend(url="http://127.0.0.1:1", token_file=path)


def test_vault_file_mode_refuses_blank_and_conflicting_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep explicit bad file selection from falling back to another token."""
    monkeypatch.setenv("DIRECTOR_SECRETS_BACKEND", "vault")
    monkeypatch.setenv("DIRECTOR_VAULT_TOKEN_FILE", "  ")
    monkeypatch.setenv("VAULT_TOKEN", "fixture-static-fallback")
    monkeypatch.setenv("VAULT_ADDR", "http://127.0.0.1:1")
    with pytest.raises(ValueError, match="token-file path"):
        build_backend_from_env()
    with pytest.raises(ValueError, match="mutually exclusive"):
        VaultSecretsBackend(token="fixture-static", token_file="fixture-path")


def _managed_app_environment(
    monkeypatch: pytest.MonkeyPatch, endpoint: VaultEndpoint, sink: Path
) -> None:
    """Select the real Vault client with isolated server operator settings."""
    _clear_env(monkeypatch, MANAGED_SECRET_NAMES)
    monkeypatch.setenv("DIRECTOR_SECRETS_BACKEND", "vault")
    monkeypatch.setenv("DIRECTOR_VAULT_TOKEN_FILE", str(sink))
    monkeypatch.setenv("VAULT_ADDR", endpoint.url)
    monkeypatch.setenv("DIRECTOR_VAULT_MOUNT", "testing")
    monkeypatch.setenv("DIRECTOR_VAULT_PATH", "director")
    monkeypatch.setenv("DIRECTOR_PROFILE", "default")
    monkeypatch.setenv("DIRECTOR_USE_NLI", "false")
    monkeypatch.setenv("DIRECTOR_LLM_PROVIDER", "mock")
    monkeypatch.setenv("DIRECTOR_FORCE_CPU", "1")
    monkeypatch.setenv("DIRECTOR_AUDIT_SALT", "synthetic-test-salt")
    monkeypatch.setenv("DIRECTOR_RATE_LIMIT_RPM", "0")
    monkeypatch.setenv("DIRECTOR_ENFORCE_LICENSE_TIER", "false")


def test_managed_factory_keeps_app_auth_isolated(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    vault_endpoint: VaultEndpoint,
) -> None:
    """Give real app instances separate auth without mutating operator state."""
    sink = tmp_path / "vault-token"
    sink.write_text("fixture-token-one", encoding="utf-8")
    sink.chmod(0o600)
    _managed_app_environment(monkeypatch, vault_endpoint, sink)
    monkeypatch.setenv("DIRECTOR_PROFILE", "fast")
    vault_endpoint.values["fixture-token-one"] = {
        "DIRECTOR_API_KEY_TENANT_MAP": json.dumps({"first-key": "tenant-one"})
    }
    vault_endpoint.values["fixture-token-two"]["DIRECTOR_API_KEYS"] = '["second-key"]'
    snapshot = dict(os.environ)
    first_app = create_app()
    with TestClient(first_app) as first:
        assert first.get("/v1/config").status_code == 401
        bad_tenant = {"X-API-Key": "first-key", "X-Tenant-ID": "tenant-two"}
        assert first.get("/v1/config", headers=bad_tenant).status_code == 403
        good = {"X-API-Key": "first-key", "X-Tenant-ID": "tenant-one"}
        response = first.get("/v1/config", headers=good)
        assert response.status_code == 200, response.text
        assert "first-key" not in response.text
        assert response.json()["config"]["profile"] == "fast"
        sink.write_text("fixture-token-two", encoding="utf-8")
        second_app = create_app()
        with TestClient(second_app) as second:
            assert second.get("/v1/config", headers=good).status_code == 401
            other = second.get("/v1/config", headers={"X-API-Key": "second-key"})
            assert other.status_code == 200, other.text
            assert first.get("/v1/config", headers=good).status_code == 200
    assert dict(os.environ) == snapshot


@pytest.mark.parametrize("file_token", [True, False])
def test_worker_builds_backend_from_config_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    vault_endpoint: VaultEndpoint,
    file_token: bool,
) -> None:
    """Switch operator settings between snapshot and genuine backend creation."""
    sink = tmp_path / "vault-token"
    sink.write_text("fixture-token-one", encoding="utf-8")
    sink.chmod(0o600)
    _managed_app_environment(monkeypatch, vault_endpoint, sink)
    if not file_token:
        monkeypatch.delenv("DIRECTOR_VAULT_TOKEN_FILE")
        monkeypatch.setenv("VAULT_TOKEN", "fixture-token-one")

    copy_environment = os.environ.copy
    changed = False

    def capture_then_change() -> dict[str, str]:
        """Read the real environment and advance its settings after capture."""
        nonlocal changed
        snapshot = copy_environment()
        if changed:
            return snapshot
        changed = True
        for name, value in {
            "DIRECTOR_SECRETS_BACKEND": "fixture-wrong-backend",
            "DIRECTOR_VAULT_TOKEN_FILE": str(tmp_path / "not-the-snapshotted-file"),
            "DIRECTOR_VAULT_MOUNT": "not-the-snapshotted-mount",
            "DIRECTOR_VAULT_PATH": "not-the-snapshotted-path",
            "VAULT_ADDR": "http://127.0.0.1:1",
            "VAULT_TOKEN": "fixture-incorrect-vault-token",
            "DIRECTOR_API_KEYS": "fixture-external-env-change",
        }.items():
            monkeypatch.setenv(name, value)
        return snapshot

    monkeypatch.setattr(os.environ, "copy", capture_then_change)
    with TestClient(create_app()) as client:
        accepted = client.get("/v1/config", headers={"X-API-Key": "first-key"})
        assert accepted.status_code == 200, accepted.text
        late_env = client.get(
            "/v1/config", headers={"X-API-Key": "fixture-external-env-change"}
        )
        assert late_env.status_code == 401
    assert changed
    assert set(vault_endpoint.observed) == {"fixture-token-one"}


def test_managed_factory_preserves_supplied_authority(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    vault_endpoint: VaultEndpoint,
) -> None:
    """Use the caller's actual auth configuration instead of managed defaults."""
    sink = tmp_path / "vault-token"
    sink.write_text("fixture-token-one", encoding="utf-8")
    sink.chmod(0o600)
    _managed_app_environment(monkeypatch, vault_endpoint, sink)
    cfg = DirectorConfig(
        api_keys=["explicit-operator"],
        use_nli=False,
        llm_provider="mock",
        rate_limit_rpm=0,
    )
    with TestClient(create_app(cfg)) as client:
        assert (
            client.get("/v1/config", headers={"X-API-Key": "first-key"}).status_code
            == 401
        )
        expected = client.get("/v1/config", headers={"X-API-Key": "explicit-operator"})
        assert expected.status_code == 200, expected.text
        assert "explicit-operator" not in expected.text


@pytest.mark.parametrize(
    ("name", "value", "managed"),
    [
        ("DIRECTOR_API_KEY_TENANT_MAP", '{"synthetic-invalid-value":', True),
        ("DIRECTOR_API_KEYS", '["synthetic-invalid-value"', True),
        ("DIRECTOR_API_KEYS", '["synthetic-invalid-value",42]', True),
        ("DIRECTOR_MAX_CANDIDATES", "synthetic-invalid-value", False),
        ("DIRECTOR_SECRETS_BACKEND", "synthetic-invalid-value", False),
    ],
)
def test_invalid_worker_configuration_has_no_raw_exception(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    vault_endpoint: VaultEndpoint,
    name: str,
    value: str,
    managed: bool,
) -> None:
    """Refuse invalid managed startup settings without exposing parser input."""
    sink = tmp_path / "vault-token"
    sink.write_text("fixture-token-one", encoding="utf-8")
    sink.chmod(0o600)
    _managed_app_environment(monkeypatch, vault_endpoint, sink)
    if managed:
        vault_endpoint.values["fixture-token-one"][name] = value
    else:
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name) as error:
        create_app()
    assert error.value.__context__ is None
    assert error.value.__cause__ is None
    assert "synthetic-invalid-value" not in str(error.value)
    if managed:
        assert name not in os.environ


@pytest.mark.parametrize(
    ("legacy_enabled", "key_present"), [(True, True), (False, True), (True, False)]
)
def test_managed_legacy_license_is_lazy_and_value_free(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    vault_endpoint: VaultEndpoint,
    caplog: pytest.LogCaptureFixture,
    legacy_enabled: bool,
    key_present: bool,
) -> None:
    """Follow the real legacy licence guard and expose commercial status only."""
    sink = tmp_path / "vault-token"
    sink.write_text("fixture-token-one", encoding="utf-8")
    sink.chmod(0o600)
    _managed_app_environment(monkeypatch, vault_endpoint, sink)
    signing_key = "synthetic-legacy-signing-material"
    monkeypatch.delenv("DIRECTOR_LICENSE_PRIVATE_KEY", raising=False)
    monkeypatch.setenv("DIRECTOR_LICENSE_ALLOW_LEGACY_HMAC", "1")
    monkeypatch.setenv("DIRECTOR_LICENSE_SIGNING_KEY", signing_key)
    signed = generate_license("pro", "", "fixture@example.invalid")
    licence_file = tmp_path / "signed.json"
    licence_file.write_text(json.dumps(signed), encoding="utf-8")
    monkeypatch.delenv("DIRECTOR_LICENSE_SIGNING_KEY")
    monkeypatch.setenv("DIRECTOR_LICENSE_FILE", str(licence_file))
    if not legacy_enabled:
        monkeypatch.delenv("DIRECTOR_LICENSE_ALLOW_LEGACY_HMAC")
    if key_present:
        vault_endpoint.values["fixture-token-one"]["DIRECTOR_LICENSE_SIGNING_KEY"] = (
            signing_key
        )

    cfg = DirectorConfig(
        api_keys=["explicit-fixture-key"],
        license_key="conflicting-config-fixture",
        llm_provider="mock",
        use_nli=False,
        rate_limit_rpm=0,
    )
    with caplog.at_level(logging.INFO), TestClient(create_app(cfg)) as client:
        health = client.get("/v1/health")
        assert health.status_code == 200
        expected = "commercial" if legacy_enabled and key_present else "open-core"
        assert health.json()["license"] == expected
        report = client.get("/v1/config", headers={"X-API-Key": "explicit-fixture-key"})
        assert report.status_code == 200
        assert "conflicting-config-fixture" not in report.text
    assert len(vault_endpoint.observed) == (2 if legacy_enabled else 1)
    assert signing_key not in caplog.text
    assert str(signed["key"])[:20] not in caplog.text
    assert "DIRECTOR_LICENSE_SIGNING_KEY" not in os.environ


def test_managed_default_ed25519_licence_never_fetches_legacy_signer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, vault_endpoint: VaultEndpoint
) -> None:
    """Verify an actual default-path Ed25519 licence with legacy opt-in set."""
    sink = tmp_path / "vault-token"
    sink.write_text("fixture-token-one", encoding="utf-8")
    sink.chmod(0o600)
    _managed_app_environment(monkeypatch, vault_endpoint, sink)
    private_hex, public_hex = generate_keypair()
    monkeypatch.setattr(licence, "_LICENSE_ED25519_PUBLIC_KEY_HEX", public_hex)
    monkeypatch.setenv("DIRECTOR_LICENSE_PRIVATE_KEY", private_hex)
    monkeypatch.setenv("DIRECTOR_LICENSE_ALLOW_LEGACY_HMAC", "1")
    monkeypatch.delenv("DIRECTOR_LICENSE_FILE", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    signed = generate_license("pro", "Synthetic fixture", "fixture@example.invalid")
    licence_path = tmp_path / ".director-ai" / "license.json"
    licence_path.parent.mkdir()
    licence_path.write_text(json.dumps(signed), encoding="utf-8")
    monkeypatch.delenv("DIRECTOR_LICENSE_PRIVATE_KEY")
    cfg = DirectorConfig(use_nli=False, llm_provider="mock")
    with TestClient(create_app(cfg)) as client:
        assert client.get("/v1/health").json()["license"] == "commercial"
    assert vault_endpoint.observed == ["fixture-token-one"]


@pytest.mark.parametrize(
    ("endpoint_mode", "bearer_source", "invalid_json"),
    [
        ("explicit", "managed", True),
        ("server-default", "managed", False),
        ("portal", "managed", False),
        ("public-default", "absent", False),
        ("server-default", "operator", False),
        ("server-default", "alias", False),
        ("transport", "managed", False),
    ],
)
def test_managed_polar_uses_app_local_bearer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    vault_endpoint: VaultEndpoint,
    caplog: pytest.LogCaptureFixture,
    endpoint_mode: str,
    bearer_source: str,
    invalid_json: bool,
) -> None:
    """Verify the actual Polar request and the server's private error boundary."""
    sink = tmp_path / "vault-token"
    sink.write_text("fixture-token-one", encoding="utf-8")
    sink.chmod(0o600)
    _managed_app_environment(monkeypatch, vault_endpoint, sink)
    supplied_key = "DAI-synthetic-unknown-tier-material"
    tokens = {
        "managed": "synthetic-polar-bearer",
        "operator": "synthetic-operator-polar-bearer",
        "alias": "synthetic-legacy-polar-bearer",
        "absent": "",
    }
    values = vault_endpoint.values["fixture-token-one"]
    values["DIRECTOR_LICENSE_KEY"] = supplied_key
    monkeypatch.delenv("POLAR_ACCESS_TOKEN", raising=False)
    if bearer_source in ("managed", "operator"):
        values["DIRECTOR_AI_POLAR_ACCESS_TOKEN"] = tokens["managed"]
    if bearer_source == "operator":
        monkeypatch.setenv("DIRECTOR_AI_POLAR_ACCESS_TOKEN", tokens["operator"])
    if bearer_source != "absent":
        monkeypatch.setenv("POLAR_ACCESS_TOKEN", tokens["alias"])
    received: list[tuple[str, str, str]] = []

    class PolarHandler(BaseHTTPRequestHandler):
        """Return a compact local validation response."""

        def do_POST(self) -> None:
            """Observe the real request's authorization and operational key."""
            length = int(self.headers["Content-Length"])
            request = json.loads(self.rfile.read(length))
            received.append(
                (self.path, self.headers.get("Authorization", ""), request["key"])
            )
            if endpoint_mode == "transport":
                # Close the connection without sending any HTTP response.
                return
            payload = (
                b'{"synthetic-invalid-json":'
                if invalid_json
                else b'{"status":"granted","metadata":{"tier":"pro"}}'
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            """Avoid incidental request logging."""

    with ThreadingHTTPServer(("127.0.0.1", 0), PolarHandler) as listener:
        daemon = Thread(target=listener.serve_forever, daemon=True)
        daemon.start()
        try:
            url = f"http://127.0.0.1:{listener.server_port}"
            monkeypatch.setattr(
                polar_license, "POLAR_SERVER_VALIDATE_URL", url + "/server"
            )
            monkeypatch.setattr(polar_license, "POLAR_VALIDATE_URL", url + "/portal")
            monkeypatch.delenv("DIRECTOR_AI_POLAR_VALIDATE_URL", raising=False)
            explicit_paths = {
                "explicit": "/validate",
                "portal": "/portal",
                "transport": "/close",
            }
            if endpoint_mode in explicit_paths:
                monkeypatch.setenv(
                    "DIRECTOR_AI_POLAR_VALIDATE_URL",
                    url + explicit_paths[endpoint_mode],
                )
            monkeypatch.setenv("DIRECTOR_AI_POLAR_ORG_ID", "fixture-org")
            cfg = DirectorConfig(
                api_keys=["explicit-fixture-key"],
                license_key="ignored-config-fixture",
                llm_provider="mock",
                use_nli=False,
                rate_limit_rpm=0,
            )
            with caplog.at_level(logging.INFO), TestClient(create_app(cfg)) as client:
                response = client.get("/v1/health")
                refused = invalid_json or endpoint_mode == "transport"
                expected = "open-core" if refused else "commercial"
                assert response.json()["license"] == expected
        finally:
            listener.shutdown()
            daemon.join(timeout=5)
    expected_paths = {
        "explicit": "/validate",
        "server-default": "/server",
        "portal": "/portal",
        "public-default": "/portal",
        "transport": "/close",
    }
    authorization = (
        ""
        if endpoint_mode in ("portal", "public-default")
        else f"Bearer {tokens[bearer_source]}"
    )
    assert received == [(expected_paths[endpoint_mode], authorization, supplied_key)]
    assert supplied_key not in caplog.text
    assert all(token not in caplog.text for token in tokens.values() if token)
    assert "RemoteDisconnected" not in caplog.text
    assert "synthetic-invalid-json" not in caplog.text
    assert "ignored-config-fixture" not in caplog.text
    assert "DIRECTOR_LICENSE_KEY" not in os.environ


def test_managed_audit_key_seals_both_persistent_trails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    vault_endpoint: VaultEndpoint,
) -> None:
    """Verify a real review's JSONL and SQLite audit seals with the worker key."""
    sink = tmp_path / "vault-token"
    sink.write_text("fixture-token-one", encoding="utf-8")
    sink.chmod(0o600)
    _managed_app_environment(monkeypatch, vault_endpoint, sink)
    audit_path = tmp_path / "audit.jsonl"
    compliance_path = tmp_path / "compliance.db"
    monkeypatch.setenv("DIRECTOR_AUDIT_LOG_PATH", str(audit_path))
    monkeypatch.setenv("DIRECTOR_COMPLIANCE_DB_PATH", str(compliance_path))
    monkeypatch.setenv("DIRECTOR_REDACT_PII", "true")
    monkeypatch.setenv("DIRECTOR_AUDIT_STRICT_MODE", "true")
    key = "fixture-managed-audit-material"
    vault_endpoint.values["fixture-token-one"]["DIRECTOR_AUDIT_HMAC_SECRET"] = key

    with TestClient(create_app()) as client:
        response = client.post(
            "/v1/review",
            headers={"X-API-Key": "first-key"},
            json={"prompt": "What colour is the sky?", "response": "The sky is blue."},
        )
        assert response.status_code == 200, response.text

    assert audit_path.read_text(encoding="utf-8").count("\n") == 1
    for candidate, expected in ((key, True), ("fixture-wrong-audit-material", False)):
        assert (
            AuditLogger(path=audit_path, hmac_secret=candidate).verify_chain()[0]
            is expected
        )
        compliance = AuditLog(compliance_path, hmac_secret=candidate)
        try:
            assert compliance.verify_chain()[0] is expected
        finally:
            compliance.close()
    assert "DIRECTOR_AUDIT_HMAC_SECRET" not in os.environ


def test_managed_azure_distinguishes_missing_secret_from_provider_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Send real Key Vault SDK requests to a TLS endpoint with synthetic errors."""
    from azure.core.exceptions import HttpResponseError, ServiceRequestError
    from azure.identity import DefaultAzureCredential
    from azure.keyvault.secrets import SecretClient

    env_keys = (*MANAGED_SECRET_NAMES, "DIRECTOR_PROFILE", "DIRECTOR_HARDENED")
    _clear_env(monkeypatch, env_keys)
    monkeypatch.setenv("DIRECTOR_SECRETS_BACKEND", "azure")
    monkeypatch.setenv("DIRECTOR_USE_NLI", "false")
    monkeypatch.setenv("DIRECTOR_LLM_PROVIDER", "mock")
    monkeypatch.setenv("DIRECTOR_AUDIT_SALT", "synthetic-azure-audit-salt")
    monkeypatch.setenv("DIRECTOR_ENFORCE_LICENSE_TIER", "false")
    certificate = tmp_path / "azure-fixture.pem"
    private_key = tmp_path / "azure-fixture.key"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(private_key),
            "-out",
            str(certificate),
            "-days",
            "1",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
        ],
        check=True,
        capture_output=True,
        timeout=10,
    )
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(certificate, private_key)
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(certificate))
    status, code = 404, "SecretNotFound"
    observed: list[str] = []

    class AzureHandler(BaseHTTPRequestHandler):
        """Serve genuine HTTP status and Azure error envelopes."""

        def do_GET(self) -> None:
            """Record the Azure-mapped path and emit a typed provider error."""
            observed.append(self.path)
            payload = json.dumps(
                {"error": {"code": code, "message": "synthetic-azure-error-detail"}}
            ).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            """Leave the fixture request log empty."""

    with ThreadingHTTPServer(("127.0.0.1", 0), AzureHandler) as listener:
        listener.socket = tls.wrap_socket(listener.socket, server_side=True)
        worker = Thread(target=listener.serve_forever, daemon=True)
        worker.start()
        try:
            url = f"https://127.0.0.1:{listener.server_port}"
            monkeypatch.setenv("AZURE_KEY_VAULT_URL", url)
            app = create_app()
            assert app.state.config.api_keys == []
            assert any(
                path.startswith("/secrets/director-api-keys/") for path in observed
            )
            for status, code in ((403, "Forbidden"), (404, "VaultNotFound")):
                with pytest.raises(ValueError, match="DIRECTOR_API_KEYS") as error:
                    create_app()
                assert error.value.__cause__ is None
                assert error.value.__context__ is None
                assert "synthetic-azure-error-detail" not in str(error.value)
                legacy = AzureKeyVaultBackend(vault_url=url)
                assert legacy.get_secret("DIRECTOR_API_KEYS") is None
                strict = AzureKeyVaultBackend(vault_url=url, strict_not_found=True)
                with pytest.raises(HttpResponseError) as sdk_error:
                    strict.get_secret("DIRECTOR_API_KEYS")
                assert sdk_error.value.status_code == status
                assert getattr(sdk_error.value.error, "code", None) == code

            # The certificate is valid for the fixture IP only. This request
            # fails in the normal SDK transport before reaching the handler.
            before = len(observed)
            with (
                DefaultAzureCredential() as credential,
                SecretClient(
                    vault_url=f"https://localhost:{listener.server_port}",
                    credential=credential,
                    retry_total=0,
                ) as client,
            ):
                strict = AzureKeyVaultBackend(client=client, strict_not_found=True)
                with pytest.raises(ServiceRequestError):
                    strict.get_secret("DIRECTOR_API_KEYS")
            assert len(observed) == before
        finally:
            listener.shutdown()
            worker.join(timeout=5)

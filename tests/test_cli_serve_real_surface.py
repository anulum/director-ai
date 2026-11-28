# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
"""Real subprocess coverage for the serve CLI boundary."""

from __future__ import annotations

import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from director_ai.cli import main
from tests.test_secrets_real_surface import (
    VaultEndpoint,
)
from tests.test_secrets_real_surface import (
    vault_endpoint as vault_endpoint,
)


def test_serve_help_dispatcher_prints_transport_options(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The public CLI dispatcher should expose serve options without side effects."""
    main(["serve", "--help"])

    captured = capsys.readouterr()
    assert "Usage: director-ai serve" in captured.out
    assert "--transport http|grpc" in captured.out
    assert "Starting Director AI server" not in captured.out


def test_serve_help_exits_without_starting_server() -> None:
    """Serve help must print transport options without importing server runtime."""
    env = {
        **os.environ,
        "DIRECTOR_AUDIT_SALT": "test-serve-help-salt",
        "DIRECTOR_FORCE_CPU": "1",
    }

    result = subprocess.run(
        [sys.executable, "-m", "director_ai.cli", "serve", "--help"],
        check=False,
        capture_output=True,
        env=env,
        text=True,
        timeout=8,
    )

    assert result.returncode == 0
    assert "Usage: director-ai serve" in result.stdout
    assert "--transport http|grpc" in result.stdout
    assert "Starting Director AI server" not in result.stdout
    assert "Started server process" not in result.stderr


def test_serve_invalid_port_exits_before_runtime_start() -> None:
    """Invalid serve ports should fail through the installed CLI boundary."""
    env = {
        **os.environ,
        "DIRECTOR_AUDIT_SALT": "test-serve-invalid-port-salt",
        "DIRECTOR_FORCE_CPU": "1",
    }

    result = subprocess.run(
        [sys.executable, "-m", "director_ai.cli", "serve", "--port", "not-a-port"],
        check=False,
        capture_output=True,
        env=env,
        text=True,
        timeout=8,
    )

    assert result.returncode == 1
    assert "invalid port number: not-a-port" in result.stdout
    assert "Starting Director AI server" not in result.stdout
    assert "Started server process" not in result.stderr


def _managed_cli_environment(endpoint: VaultEndpoint, sink: Path) -> dict[str, str]:
    """Build an isolated operator environment for a real CLI process."""
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("DIRECTOR_", "VAULT_", "OPENAI_", "ANTHROPIC_"))
    }
    return {
        **env,
        "DIRECTOR_SECRETS_BACKEND": "vault",
        "DIRECTOR_VAULT_TOKEN_FILE": str(sink),
        "DIRECTOR_VAULT_MOUNT": "testing",
        "DIRECTOR_VAULT_PATH": "director",
        "VAULT_ADDR": endpoint.url,
        "VAULT_TOKEN": "fixture-ambient-should-not-be-used",
        "DIRECTOR_USE_NLI": "false",
        "DIRECTOR_LLM_PROVIDER": "mock",
        "DIRECTOR_FORCE_CPU": "1",
        "DIRECTOR_AUDIT_SALT": "synthetic-cli-audit-salt",
        "DIRECTOR_RATE_LIMIT_RPM": "0",
    }


@pytest.mark.parametrize(("workers", "production"), [(1, False), (2, False), (1, True)])
def test_managed_http_cli_runs_actual_workers(
    tmp_path: Path, vault_endpoint: VaultEndpoint, workers: int, production: bool
) -> None:
    """Exercise authenticated requests through Uvicorn's real worker entry point."""
    sink = tmp_path / "vault-token"
    sink.write_text("fixture-token-one", encoding="utf-8")
    sink.chmod(0o600)
    env = _managed_cli_environment(vault_endpoint, sink)
    if production:
        env.update(
            DIRECTOR_SANITIZE_INPUTS="true",
            DIRECTOR_RERANKER_ENABLED="false",
            DIRECTOR_LLM_PROVIDER="local",
            DIRECTOR_LLM_API_URL="http://127.0.0.1:1/v1",
        )
        vault_endpoint.values["fixture-token-one"].update(
            DIRECTOR_API_KEY_TENANT_MAP='{"first-key":"fixture-tenant"}',
            DIRECTOR_KNOWLEDGE_WRITE_HMAC_KEYS='{"fixture-tenant":"synthetic-cli-knowledge-key"}',
        )
    with socket.socket() as port_reservation:
        port_reservation.bind(("127.0.0.1", 0))
        port = port_reservation.getsockname()[1]
    trace = tmp_path / "uvicorn.log"
    with trace.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "director_ai.cli",
                "serve",
                "--production" if production else "--dev",
                "--workers",
                str(workers),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            start_new_session=True,
        )
        try:
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}", timeout=1, trust_env=False
            ) as client:
                deadline = time.monotonic() + 30
                pids: set[str] = set()
                while time.monotonic() < deadline and process.poll() is None:
                    text = trace.read_text(encoding="utf-8")
                    pids = set(re.findall(r"Started server process \[(\d+)\]", text))
                    if len(pids) == workers:
                        try:
                            if client.get("/v1/health").status_code == 200:
                                break
                        except httpx.TransportError:
                            pass
                    time.sleep(0.1)
                else:
                    pytest.fail(trace.read_text(encoding="utf-8"))

                assert client.get("/v1/config").status_code == 401
                authorised = client.get(
                    "/v1/config", headers={"X-API-Key": "first-key"}
                )
                assert authorised.status_code == 200, authorised.text
                assert "first-key" not in authorised.text
                assert authorised.json()["config"]["server_workers"] == workers
                assert authorised.json()["config"]["production_mode"] is production
                assert set(vault_endpoint.observed) == {"fixture-token-one"}
                for pid in pids:
                    inherited = Path(f"/proc/{pid}/environ").read_bytes()
                    assert b"DIRECTOR_API_KEYS=" not in inherited
                    assert b"first-key" not in inherited
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
    assert "first-key" not in trace.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("arguments", "configured", "message"),
    [
        (["--profile", "production"], {}, "requires explicit --production"),
        ([], {"DIRECTOR_PRODUCTION_MODE": "true"}, "requires explicit --production"),
        ([], {"DIRECTOR_HARDENED": "true"}, "requires explicit --production"),
        (["--dev"], {"DIRECTOR_HARDENED": "true"}, "requires explicit --production"),
        (["--profile", "unrecognised-profile"], {}, "Unknown profile"),
        ([], {"DIRECTOR_MODE": "synthetic-invalid-value"}, "Invalid managed HTTP mode"),
        (
            [],
            {"DIRECTOR_HARDENED": "synthetic-invalid-value"},
            "Invalid value for env var DIRECTOR_HARDENED",
        ),
    ],
)
def test_managed_cli_refuses_invalid_launch_before_provider(
    tmp_path: Path,
    vault_endpoint: VaultEndpoint,
    arguments: list[str],
    configured: dict[str, str],
    message: str,
) -> None:
    """Reject invalid launch settings before any backend request."""
    env = _managed_cli_environment(vault_endpoint, tmp_path / "missing-token-file")
    result = subprocess.run(
        [sys.executable, "-m", "director_ai.cli", "serve", *arguments],
        env={**env, **configured},
        check=False,
        capture_output=True,
        text=True,
        timeout=12,
    )
    assert result.returncode == 1
    assert message in result.stdout
    assert "synthetic-invalid-value" not in result.stdout + result.stderr
    assert "token file" not in result.stderr
    assert vault_endpoint.observed == []

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — the Go gateway in front of the real server
"""A client of the Go gateway cannot choose the address the server limits.

The gateway relayed the client's own ``X-Forwarded-For`` upstream and added the
peer only when the client sent none. ``serve`` runs under uvicorn, which trusts
``X-Forwarded-For`` from 127.0.0.1, the address of a gateway on the same host,
and takes its rightmost untrusted hop. So a client chose the address the
server's rate limiter keyed it by, and a new header bought a new quota. The
gateway now sends the address it resolved itself, and trusts a forwarded header
only from ``DIRECTOR_TRUSTED_PROXIES``.

These tests build the gateway, start it in front of the real ``serve`` with a
rate limit of one request a minute, and send requests carrying spoofed headers.
"""

from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATEWAY = ROOT / "gateway" / "go"


def _free_port() -> int:
    """Return a port nothing listens on now."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
    return port


def _status(url: str, forwarded_for: str | None = None) -> int:
    """Return the HTTP status of a GET, sending ``forwarded_for`` as X-Forwarded-For."""
    request = urllib.request.Request(url)
    if forwarded_for is not None:
        request.add_header("X-Forwarded-For", forwarded_for)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            status: int = response.status
            return status
    except urllib.error.HTTPError as error:
        return error.code


def _status_or_none(url: str) -> int | None:
    """Return the status of a GET, or None while nothing answers."""
    try:
        return _status(url)
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return None


def _environment(**variables: str) -> dict[str, str]:
    """Return this process's environment without ``DIRECTOR_*`` and uvicorn's proxy list, plus ``variables``."""
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("DIRECTOR_") and name != "FORWARDED_ALLOW_IPS"
    }
    env.update(variables)
    return env


@contextmanager
def _running(
    command: list[str], env: dict[str, str], ready: str, status: int, cwd: Path
) -> Iterator[None]:
    """Run ``command`` until the block ends, once ``ready`` answers ``status``."""
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 120
        while _status_or_none(ready) != status:
            if process.poll() is not None or time.monotonic() > deadline:
                pytest.fail(f"{command[0]} did not come up (exit {process.poll()})")
            time.sleep(0.25)
        yield
    finally:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=30)


@pytest.fixture(scope="module")
def gateway_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the gateway command from this checkout."""
    go = shutil.which("go")
    assert go is not None, "Go is required to build the gateway"
    binary = tmp_path_factory.mktemp("gateway") / "director-gateway"
    built = subprocess.run(
        [go, "build", "-o", str(binary), "./cmd/director-gateway"],
        cwd=GATEWAY,
        capture_output=True,
        text=True,
        check=False,
    )
    assert built.returncode == 0, built.stderr
    return binary


@pytest.fixture
def stack(gateway_binary: Path, tmp_path: Path) -> Iterator[Callable[[str], str]]:
    """Return a starter of the real ``serve`` behind the gateway.

    The starter takes the gateway's ``DIRECTOR_TRUSTED_PROXIES`` and returns the
    gateway's base URL. The server allows one request a minute per client and
    the gateway's own limiter is off, so every 429 is the server's.
    """
    with ExitStack() as running:

        def start(trusted_proxies: str) -> str:
            """Start the server and the gateway in front of it."""
            server_port, gateway_port = _free_port(), _free_port()
            server = f"http://127.0.0.1:{server_port}"
            gateway = f"http://127.0.0.1:{gateway_port}"
            running.enter_context(
                _running(
                    [
                        sys.executable,
                        "-m",
                        "director_ai.cli",
                        "serve",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(server_port),
                    ],
                    _environment(
                        DIRECTOR_RATE_LIMIT_RPM="1",
                        DIRECTOR_RATE_LIMIT_STRICT="1",
                        DIRECTOR_FORCE_CPU="1",
                        HF_HUB_OFFLINE="1",
                        PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT)]),
                    ),
                    # An unmatched path is never rate-limited, so waiting on it
                    # spends none of 127.0.0.1's quota.
                    f"{server}/not-a-route",
                    404,
                    tmp_path,
                )
            )
            running.enter_context(
                _running(
                    [str(gateway_binary)],
                    _environment(
                        DIRECTOR_LISTEN_ADDR=f"127.0.0.1:{gateway_port}",
                        DIRECTOR_UPSTREAM_URL=server,
                        DIRECTOR_ALLOW_HTTP_UPSTREAM="1",
                        DIRECTOR_AUDIT_SALT="gateway-forwarded-for-test",
                        DIRECTOR_RATE_LIMIT_RPM="0",
                        DIRECTOR_TRUSTED_PROXIES=trusted_proxies,
                    ),
                    f"{gateway}/healthz",
                    200,
                    tmp_path,
                )
            )
            return gateway

        yield start


def test_a_spoofed_forwarded_for_buys_no_new_quota(stack: Callable[[str], str]) -> None:
    """With no trusted proxy, a new spoofed header is the same client to the server."""
    gateway = stack("")

    first = _status(f"{gateway}/v1/config", "203.0.113.1")
    second = _status(f"{gateway}/v1/config", "203.0.113.2")

    assert (first, second) == (200, 429)


def test_behind_a_trusted_proxy_each_client_has_its_own_quota(
    stack: Callable[[str], str],
) -> None:
    """Trusting the test's own address, the server limits each forwarded client."""
    gateway = stack("127.0.0.1/32")

    statuses = [
        _status(f"{gateway}/v1/config", f"6.6.6.6, {client}")
        for client in ("203.0.113.1", "203.0.113.2", "203.0.113.1")
    ]

    assert statuses == [200, 200, 429]

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — a server started with a profile still reads its environment
"""``serve --profile`` applies every ``DIRECTOR_*`` variable ``from_env`` reads.

``serve`` built its configuration with ``from_profile(profile)``, which read
``DIRECTOR_API_KEYS`` only for a profile that sets ``production_mode``. So
``serve --profile fast`` with keys in the environment ran with no key
authentication at all, and every other ``DIRECTOR_*`` variable was dropped too.
Now ``from_profile(..., with_environment=True)`` applies the environment through
the same step ``from_env`` uses, and both the single-worker ``serve`` path and
the multi-worker server factory call it.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

from director_ai.core.config import DirectorConfig
from tests.serve_subprocess_coverage import covered_serve_environment

ROOT = Path(__file__).resolve().parents[1]
KEY = "serve-profile-test-key"
_SET = {
    "DIRECTOR_API_KEYS": json.dumps(["key-a", "key-b"]),
    "DIRECTOR_API_KEY_TENANT_MAP": json.dumps({"key-a": "tenant-a"}),
    "DIRECTOR_KNOWLEDGE_WRITE_HMAC_KEYS": "writer-1:0123456789abcdef0123456789abcdef",
    "DIRECTOR_COHERENCE_THRESHOLD": "0.71",
    "DIRECTOR_RATE_LIMIT_RPM": "42",
    "DIRECTOR_METRICS_ENABLED": "false",
    "DIRECTOR_METRICS_REQUIRE_AUTH": "true",
    "DIRECTOR_CORS_ORIGINS": "https://app.example",
}


@pytest.fixture
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every ``DIRECTOR_*`` variable the test process inherited."""
    for name in [name for name in os.environ if name.startswith("DIRECTOR_")]:
        monkeypatch.delenv(name)


def test_profile_and_environment_agree_with_from_env_field_by_field(
    clean_environment: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each set variable resolves to the same value through either path."""
    for name, value in _SET.items():
        monkeypatch.setenv(name, value)

    profiled = DirectorConfig.from_profile("fast", with_environment=True)
    environment = DirectorConfig.from_env()

    for name in _SET:
        field = name.removeprefix("DIRECTOR_").lower()
        assert getattr(profiled, field) == getattr(environment, field), field
    assert profiled.api_keys == ["key-a", "key-b"]
    assert profiled.coherence_threshold == pytest.approx(0.71)


def test_the_profile_name_stays_the_profile(
    clean_environment: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``DIRECTOR_PROFILE`` cannot relabel a configuration built from another profile."""
    monkeypatch.setenv("DIRECTOR_PROFILE", "thorough")

    assert DirectorConfig.from_profile("fast", with_environment=True).profile == "fast"


def test_without_the_flag_a_profile_stays_pure(
    clean_environment: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Library callers of ``from_profile(name)`` still get the profile alone."""
    monkeypatch.setenv("DIRECTOR_RATE_LIMIT_RPM", "42")

    assert DirectorConfig.from_profile("fast").rate_limit_rpm != 42


def _free_port() -> int:
    """Return a port nothing listens on now."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
    return port


def _status(url: str, key: str | None = None) -> int:
    """Return the HTTP status of a GET, sending ``key`` as ``X-API-Key``."""
    request = urllib.request.Request(url)
    if key is not None:
        request.add_header("X-API-Key", key)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            status: int = response.status
            return status
    except urllib.error.HTTPError as error:
        return error.code


@pytest.fixture(params=[1, 2], ids=["one-worker", "two-workers"])
def served(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[str]:
    """Start the real ``serve --profile fast`` with a key in the environment."""
    workers: int = request.param
    port = _free_port()
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("DIRECTOR_")
    }
    env.update(
        {
            "DIRECTOR_API_KEYS": KEY,
            "DIRECTOR_FORCE_CPU": "1",
            "HF_HUB_OFFLINE": "1",
            "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)]),
        }
    )
    command = [
        sys.executable,
        "-m",
        "director_ai.cli",
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--workers",
        str(workers),
        "--profile",
        "fast",
    ]
    with covered_serve_environment(tmp_path, env) as child_env:
        process = subprocess.Popen(
            command,
            cwd=tmp_path,
            env=child_env,
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        base = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + 120
            while _status_or_none(f"{base}/v1/live") != 200:
                if process.poll() is not None or time.monotonic() > deadline:
                    pytest.fail(f"serve did not come up (exit {process.poll()})")
                time.sleep(0.5)
            yield base
        finally:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=30)


def _status_or_none(url: str) -> int | None:
    """Return the status of a GET, or None while nothing answers."""
    try:
        return _status(url)
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return None


def test_serve_with_a_profile_enforces_the_environments_keys(served: str) -> None:
    """``/v1/config`` without a key is 401; with the key it answers."""
    assert _status(f"{served}/v1/config") == 401
    assert _status(f"{served}/v1/config", KEY) == 200

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — several workers serve the configuration one worker would
"""``serve --workers N`` gives every worker the options from its command line.

With more than one worker, ``serve`` starts uvicorn with the app factory, and
each worker builds its configuration from the environment. ``serve`` exported
only the profile, host and port, so the workers lost ``--mode``, the ``--dev``
or ``--production`` run mode and ``--cors-origins``: two workers served another
configuration than one. These tests start the real ``serve`` with one and with
two workers for the same command line and compare the effective configuration
each reports on ``/v1/config``.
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
from pathlib import Path

import pytest

from tests.serve_subprocess_coverage import covered_serve_environment

ROOT = Path(__file__).resolve().parents[1]
KEY = "serve-workers-test-key"

CASES = {
    "profile-mode-dev-cors": (
        [
            "--profile",
            "fast",
            "--mode",
            "grounded",
            "--dev",
            "--cors-origins",
            "https://app.example",
        ],
        {},
        {
            "profile": "fast",
            "mode": "grounded",
            "production_mode": False,
            "cors_origins": "https://app.example",
        },
    ),
    "default-profile-mode": (
        ["--mode", "grounded", "--dev"],
        {},
        {"profile": "default", "mode": "grounded", "production_mode": False},
    ),
    "dev-over-a-production-environment": (
        ["--profile", "fast", "--dev"],
        {
            "DIRECTOR_PRODUCTION_MODE": "true",
            "DIRECTOR_LLM_API_URL": "http://127.0.0.1:9/v1",
            "DIRECTOR_KNOWLEDGE_WRITE_HMAC_KEYS": "writer-1:0123456789abcdef0123456789abcdef",
        },
        {"profile": "fast", "production_mode": False},
    ),
}


def _comparable(config: dict[str, object]) -> dict[str, object]:
    """Return ``config`` without its port, with the redacted-field list in order.

    Each run listens on its own free port, and the redacted-field names come
    from a set, so their order varies between processes.
    """
    comparable = {
        name: value for name, value in config.items() if name != "server_port"
    }
    redacted = comparable.get("_REDACTED_FIELDS")
    if isinstance(redacted, list):
        comparable["_REDACTED_FIELDS"] = sorted(str(name) for name in redacted)
    return comparable


def _free_port() -> int:
    """Return a port nothing listens on now."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
    return port


def _get(url: str) -> tuple[int, bytes]:
    """Return the status and body of a GET sent with the test key."""
    request = urllib.request.Request(url, headers={"X-API-Key": KEY})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            status: int = response.status
            return status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def _served_config(
    tmp_path: Path, workers: int, args: list[str], extra_env: dict[str, str]
) -> dict[str, object]:
    """Start the real ``serve`` and return the configuration it reports."""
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
            **extra_env,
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
        *args,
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
            deadline = time.monotonic() + 180
            while True:
                try:
                    if _get(f"{base}/v1/live")[0] == 200:
                        break
                except (urllib.error.URLError, ConnectionError, TimeoutError):
                    pass
                if process.poll() is not None or time.monotonic() > deadline:
                    pytest.fail(
                        f"serve with {workers} worker(s) did not come up (exit {process.poll()})"
                    )
                time.sleep(0.5)
            status, body = _get(f"{base}/v1/config")
            assert status == 200, body[:200]
            config = json.loads(body)["config"]
            assert isinstance(config, dict)
            return config
        finally:
            _stop(process)


def _stop(process: subprocess.Popen[bytes]) -> None:
    """Stop the server's whole process group, which may already have exited."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=30)
    except ProcessLookupError:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=30)


@pytest.mark.parametrize("case", sorted(CASES))
def test_two_workers_serve_the_configuration_of_one(tmp_path: Path, case: str) -> None:
    """The effective configuration is the same with one worker and with two."""
    args, extra_env, expected = CASES[case]
    one = _served_config(tmp_path, 1, args, extra_env)
    two = _served_config(tmp_path, 2, args, extra_env)
    assert {name: one[name] for name in expected} == expected
    assert _comparable(two) == _comparable(one)

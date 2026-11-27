# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — a profile that turns NLI off keeps it off when rebuilt
"""A profile's ``use_nli=False`` survives every rebuild of its configuration.

Normalisation forces ``use_nli=True`` in the auto and grounded modes whenever
hybrid retrieval or the reranker is on, and both are on by default.
``from_profile`` set its profile's values back after normalising, so a fresh
``fast`` profile had NLI off; but any rebuild of that config ran the
normalisation again and turned NLI on: ``dataclasses.replace``, and ``serve``'s
``--mode``, ``--dev`` and ``--production``, which rebuild the config. ``serve
--profile fast --dev`` then loaded the NLI model. Now the normalisation keeps a
profile's explicit ``use_nli=False``.
"""

from __future__ import annotations

import dataclasses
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

from director_ai.core.config import DirectorConfig
from director_ai.core.config_profiles import PROFILE_DEFINITIONS

ROOT = Path(__file__).resolve().parents[1]

NLI_OFF_PROFILES = sorted(
    name
    for name, values in PROFILE_DEFINITIONS.items()
    if values.get("use_nli") is False
)


def test_the_profiles_that_turn_nli_off_are_known() -> None:
    """The witnesses cover every profile that sets ``use_nli=False``."""
    assert NLI_OFF_PROFILES == [
        "creative",
        "customer_support",
        "embed",
        "fast",
        "lite",
        "rules",
    ]


@pytest.mark.parametrize("name", NLI_OFF_PROFILES)
def test_dataclasses_replace_keeps_nli_off(name: str) -> None:
    """Replacing an unrelated field keeps the profile's NLI choice."""
    config = DirectorConfig.from_profile(name)
    assert config.use_nli is False
    assert (
        dataclasses.replace(config, cors_origins="https://app.example").use_nli is False
    )


@pytest.mark.parametrize("name", NLI_OFF_PROFILES)
@pytest.mark.parametrize("mode", ["auto", "grounded"])
def test_rebuilding_with_another_mode_keeps_nli_off(name: str, mode: str) -> None:
    """``serve --mode`` rebuilds the config from its fields; NLI stays off."""
    config = DirectorConfig.from_profile(name)
    assert DirectorConfig(**{**config.__dict__, "mode": mode}).use_nli is False


def test_general_mode_still_turns_nli_on() -> None:
    """General mode requires NLI whatever the profile says, as before."""
    config = DirectorConfig.from_profile("fast")
    assert DirectorConfig(**{**config.__dict__, "mode": "general"}).use_nli is True


def test_a_caller_who_asks_for_nli_gets_it() -> None:
    """The profile's choice only resists the normalisation, not the caller."""
    config = DirectorConfig.from_profile("fast")
    assert dataclasses.replace(config, use_nli=True).use_nli is True


def test_without_a_profile_choice_the_coupling_holds() -> None:
    """The default profile still turns NLI on with the retrieval defaults."""
    assert DirectorConfig(use_nli=False).use_nli is True
    assert dataclasses.replace(DirectorConfig.from_profile("thorough")).use_nli is True


def _free_port() -> int:
    """Return a port nothing listens on now."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
    return port


def _get(url: str) -> tuple[int, bytes]:
    """Return the status and body of a GET."""
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            status: int = response.status
            return status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def _served_config(tmp_path: Path, args: list[str]) -> dict[str, object]:
    """Start the real ``serve`` with ``args`` and return its ``/v1/config``."""
    port = _free_port()
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("DIRECTOR_")
    }
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "DIRECTOR_FORCE_CPU": "1",
            "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)]),
        }
    )
    command = [
        sys.executable,
        "-m",
        "director_ai.cli",
        "serve",
        "--port",
        str(port),
        *args,
    ]
    process = subprocess.Popen(
        command,
        cwd=tmp_path,
        env=env,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 120
        while True:
            try:
                if _get(f"{base}/v1/live")[0] == 200:
                    break
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            if process.poll() is not None or time.monotonic() > deadline:
                pytest.fail(f"serve did not come up (exit {process.poll()})")
            time.sleep(0.5)
        status, body = _get(f"{base}/v1/config")
        assert status == 200, body[:200]
        payload = json.loads(body)
        config = payload["config"]
        assert isinstance(config, dict)
        return config
    finally:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=30)


@pytest.mark.parametrize(
    "extra",
    [["--dev"], ["--mode", "auto", "--dev"], ["--mode", "grounded", "--dev"]],
)
def test_serve_with_the_fast_profile_keeps_nli_off(
    tmp_path: Path, extra: list[str]
) -> None:
    """The real ``serve --profile fast`` reports NLI off in its effective config."""
    config = _served_config(tmp_path, ["--profile", "fast", *extra])
    assert (config["profile"], config["use_nli"]) == ("fast", False)

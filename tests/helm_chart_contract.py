# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — the Helm chart's contract with the server it deploys
"""The Helm chart renders a deployment the server actually supports.

Each test renders ``deploy/helm/director-ai`` with ``helm template`` and checks
the result against the real server: the probe paths are served routes that
need no key; the key secret reaches the variable the configuration reads, and
the real ``serve``, started with the rendered arguments and environment,
refuses a request without that key; the container arguments are flags
``serve`` parses; production renders only with every variable it needs; every
writable path of the read-only root, and every path a profile writes, is a
mounted volume; and the GPU limit adds to the CPU and memory limits instead of
replacing them.

This module needs the ``helm`` binary, from ``DIRECTOR_HELM`` or ``PATH``. Its
name does not match ``test_*.py``, so the main suite does not collect it; the
CI type-check job installs a checksum-pinned helm and runs it by path. Without
helm it fails rather than skips.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path, PurePosixPath

import pytest
import yaml
from fastapi.testclient import TestClient

from director_ai.core.config import DirectorConfig
from director_ai.core.config_profiles import PROFILE_DEFINITIONS
from director_ai.server import create_app

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "deploy" / "helm" / "director-ai"


def _helm() -> str:
    """Return the helm binary; fail, never skip, when it is missing."""
    found = os.environ.get("DIRECTOR_HELM") or shutil.which("helm")
    assert found, "helm is required: set DIRECTOR_HELM or put helm on PATH"
    return found


def _mapping(value: object) -> dict[str, object]:
    """Return ``value`` as a string-keyed mapping, failing on anything else."""
    assert isinstance(value, dict), f"expected a mapping, got {value!r}"
    return {str(key): item for key, item in value.items()}


def _sequence(value: object) -> list[object]:
    """Return ``value`` as a list, failing on anything else."""
    assert isinstance(value, list), f"expected a list, got {value!r}"
    return list(value)


def _render(*settings: str) -> list[dict[str, object]]:
    """Render the chart with ``--set`` ``settings`` and return its documents."""
    command = [_helm(), "template", "rel", str(CHART)]
    for setting in settings:
        command += ["--set", setting]
    done = subprocess.run(
        command, capture_output=True, text=True, check=False, timeout=120
    )
    assert done.returncode == 0, done.stderr
    return [_mapping(doc) for doc in yaml.safe_load_all(done.stdout) if doc is not None]


def _render_error(*settings: str) -> str:
    """Render the chart expecting a refusal; return helm's error text."""
    command = [_helm(), "template", "rel", str(CHART)]
    for setting in settings:
        command += ["--set", setting]
    done = subprocess.run(
        command, capture_output=True, text=True, check=False, timeout=120
    )
    assert done.returncode != 0, "the chart rendered although it must refuse"
    return done.stderr


def _kind(documents: list[dict[str, object]], kind: str) -> dict[str, object]:
    """Return the one rendered document of ``kind``."""
    found = [doc for doc in documents if doc.get("kind") == kind]
    assert len(found) == 1, f"{len(found)} documents of kind {kind}"
    return found[0]


def _container(documents: list[dict[str, object]]) -> dict[str, object]:
    """Return the deployment's one container."""
    spec = _mapping(
        _mapping(_mapping(_kind(documents, "Deployment")["spec"])["template"])["spec"]
    )
    containers = _sequence(spec["containers"])
    assert len(containers) == 1
    return _mapping(containers[0])


def _pod_spec(documents: list[dict[str, object]]) -> dict[str, object]:
    """Return the deployment's pod spec."""
    return _mapping(
        _mapping(_mapping(_kind(documents, "Deployment")["spec"])["template"])["spec"]
    )


def _status_without_a_key(paths: tuple[str, ...]) -> dict[str, int]:
    """GET each path, with no key, from a running server that requires keys.

    ``/v1/config`` is fetched too: its 401 shows that key auth is on, so a
    probe path's answer is that of a key-free route, not of an open server.
    """
    config = replace(DirectorConfig.from_profile("fast"), api_keys=["probe-test-key"])
    with TestClient(create_app(config)) as client:
        return {path: client.get(path).status_code for path in (*paths, "/v1/config")}


def test_the_chart_lints_strictly() -> None:
    """``helm lint --strict`` accepts the chart."""
    done = subprocess.run(
        [_helm(), "lint", "--strict", str(CHART)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_probes_target_served_routes_that_need_no_key() -> None:
    """Liveness and readiness hit routes the server serves without a key."""
    container = _container(_render())
    liveness = _mapping(_mapping(container["livenessProbe"])["httpGet"])
    readiness = _mapping(_mapping(container["readinessProbe"])["httpGet"])

    assert liveness["path"] == "/v1/live"
    assert readiness["path"] == "/v1/ready"
    status = _status_without_a_key(("/v1/live", "/v1/ready"))
    assert status["/v1/config"] == 401
    assert status["/v1/live"] == 200
    assert status["/v1/ready"] in (200, 503)
    assert liveness["port"] == readiness["port"] == "http"


def test_the_key_secret_reaches_the_variable_the_configuration_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Secret's key is mounted as DIRECTOR_API_KEYS, which ``from_env`` parses."""
    container = _container(_render("server.secret=director-secrets"))
    env = [_mapping(item) for item in _sequence(container["env"])]
    names = [item["name"] for item in env]
    assert names == ["DIRECTOR_API_KEYS"]
    reference = _mapping(_mapping(env[0]["valueFrom"])["secretKeyRef"])
    assert reference == {"name": "director-secrets", "key": "api-keys"}

    monkeypatch.setenv("DIRECTOR_API_KEYS", "key-one,key-two")
    assert DirectorConfig.from_env().api_keys == ["key-one", "key-two"]


def _free_port() -> int:
    """Return a port nothing listens on now."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
    return port


def _status(url: str, key: str | None = None) -> int | None:
    """Return a GET's status, with ``key`` as ``X-API-Key``; None while nothing answers."""
    request = urllib.request.Request(url)
    if key is not None:
        request.add_header("X-API-Key", key)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            status: int = response.status
            return status
    except urllib.error.HTTPError as error:
        return error.code
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return None


def _container_environment(
    container: dict[str, object], secret: dict[str, str]
) -> dict[str, str]:
    """Resolve the container's ``env`` as Kubernetes would, with ``secret`` as the Secret."""
    resolved: dict[str, str] = {}
    for item in _sequence(container.get("env", [])):
        entry = _mapping(item)
        if "value" in entry:
            resolved[str(entry["name"])] = str(entry["value"])
            continue
        reference = _mapping(_mapping(entry["valueFrom"])["secretKeyRef"])
        resolved[str(entry["name"])] = secret[str(reference["key"])]
    return resolved


@pytest.mark.parametrize("workers", [1, 2], ids=["one-worker", "two-workers"])
def test_serve_with_the_rendered_arguments_enforces_the_secret_key(
    tmp_path: Path, workers: int
) -> None:
    """The real ``serve``, started with the chart's args and env, refuses a request without a key.

    One worker builds the app from ``serve``'s own configuration; several
    workers build it in the app factory. Both must apply the key.
    """
    key = "chart-contract-key"
    port = _free_port()
    container = _container(
        _render(
            "server.secret=director-secrets",
            f"server.port={port}",
            f"server.workers={workers}",
        )
    )
    args = [str(arg) for arg in _sequence(container["args"])]
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("DIRECTOR_")
    }
    environment.update(_container_environment(container, {"api-keys": key}))
    environment.update(
        {
            "DIRECTOR_FORCE_CPU": "1",
            "HF_HUB_OFFLINE": "1",
            "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)]),
        }
    )
    process = subprocess.Popen(
        [sys.executable, "-m", "director_ai.cli", *args],
        cwd=tmp_path,
        env=environment,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 120
        while _status(f"{base}/v1/live") != 200:
            assert process.poll() is None, f"serve exited {process.poll()}"
            assert time.monotonic() < deadline, "serve did not come up"
            time.sleep(0.5)
        assert _status(f"{base}/v1/config") == 401
        assert _status(f"{base}/v1/config", key) == 200
    finally:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=30)


def test_without_a_secret_or_extra_variables_there_is_no_env() -> None:
    """No key secret and no extra variables render no ``env`` at all."""
    assert "env" not in _container(_render())


def test_the_arguments_are_flags_serve_parses() -> None:
    """Port, workers and profile reach ``serve``; the port matches the container port."""
    container = _container(
        _render("server.port=9090", "server.workers=3", "server.profile=thorough")
    )
    args = [str(arg) for arg in _sequence(container["args"])]

    assert args == [
        "serve",
        "--host",
        "0.0.0.0",
        "--port",
        "9090",
        "--workers",
        "3",
        "--profile",
        "thorough",
    ]
    ports = [_mapping(port) for port in _sequence(container["ports"])]
    assert ports == [{"name": "http", "containerPort": 9090, "protocol": "TCP"}]
    assert DirectorConfig.from_profile("thorough").profile == "thorough"
    serve_help = (ROOT / "src" / "director_ai" / "_cli_serve.py").read_text(
        encoding="utf-8"
    )
    for flag in ("--host", "--port", "--workers", "--profile", "--production"):
        assert f'args[i] == "{flag}"' in serve_help


def test_the_arguments_follow_the_image_entrypoint() -> None:
    """The image's entrypoint is the CLI, so ``serve`` is its first argument."""
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(
        r'^ENTRYPOINT \["python", "-m", "director_ai\.cli"\]$', dockerfile, re.M
    )
    assert _sequence(_container(_render())["args"])[0] == "serve"


_PRODUCTION_KEYS = (
    "server.secret=director-secrets",
    "server.secretKeys.DIRECTOR_KNOWLEDGE_WRITE_HMAC_KEYS=knowledge-write-hmac-keys",
    "server.secretKeys.DIRECTOR_AUDIT_SALT=audit-salt",
    "server.secretKeys.DIRECTOR_AUDIT_HMAC_SECRET=audit-hmac-secret",
)


def test_production_needs_every_variable_it_requires() -> None:
    """Production renders only when every variable it needs is set, and names the missing."""
    error = _render_error("server.production=true", "server.secret=director-secrets")
    assert (
        "server.production requires DIRECTOR_KNOWLEDGE_WRITE_HMAC_KEYS, "
        "DIRECTOR_AUDIT_SALT, DIRECTOR_AUDIT_HMAC_SECRET"
    ) in error

    container = _container(_render("server.production=true", *_PRODUCTION_KEYS))
    assert _sequence(container["args"])[-1] == "--production"
    names = {str(_mapping(item)["name"]) for item in _sequence(container["env"])}
    assert names == {
        "DIRECTOR_API_KEYS",
        "DIRECTOR_KNOWLEDGE_WRITE_HMAC_KEYS",
        "DIRECTOR_AUDIT_SALT",
        "DIRECTOR_AUDIT_HMAC_SECRET",
    }


def test_the_production_profile_also_needs_the_tenant_map() -> None:
    """The production profile routes by tenant, so it needs the key-to-tenant map."""
    error = _render_error(
        "server.production=true", "server.profile=production", *_PRODUCTION_KEYS
    )
    assert "server.production requires DIRECTOR_API_KEY_TENANT_MAP" in error

    _render(
        "server.production=true",
        "server.profile=production",
        *_PRODUCTION_KEYS,
        "server.secretKeys.DIRECTOR_API_KEY_TENANT_MAP=api-key-tenant-map",
    )


def test_a_production_variable_may_come_through_extra_env() -> None:
    """A variable set through ``server.extraEnv`` counts as set."""
    container = _container(
        _render(
            "server.production=true",
            *_PRODUCTION_KEYS[:3],
            "server.extraEnv[0].name=DIRECTOR_AUDIT_HMAC_SECRET",
            "server.extraEnv[0].value=audit-hmac-from-extra-env",
        )
    )
    names = [str(_mapping(item)["name"]) for item in _sequence(container["env"])]
    assert names.count("DIRECTOR_AUDIT_HMAC_SECRET") == 1


def test_the_gpu_limit_adds_to_the_cpu_and_memory_limits() -> None:
    """``gpu.enabled`` keeps the CPU and memory limits and adds the GPU."""
    resources = _mapping(_container(_render("gpu.enabled=true"))["resources"])

    assert _mapping(resources["limits"]) == {
        "cpu": "2",
        "memory": "2Gi",
        "nvidia.com/gpu": 1,
    }
    assert _mapping(resources["requests"]) == {"cpu": "250m", "memory": "512Mi"}
    without = _mapping(_container(_render())["resources"])
    assert _mapping(without["limits"]) == {"cpu": "2", "memory": "2Gi"}


def test_every_writable_path_of_the_read_only_root_is_a_volume() -> None:
    """The temp, cache and model paths are emptyDir mounts on a read-only root."""
    documents = _render()
    container = _container(documents)
    assert _mapping(container["securityContext"])["readOnlyRootFilesystem"] is True

    mounts = {
        str(_mapping(m)["name"]): str(_mapping(m)["mountPath"])
        for m in _sequence(container["volumeMounts"])
    }
    assert sorted(mounts.values()) == [
        "/app/audit",
        "/app/chroma",
        "/app/director-models",
        "/home/appuser/.cache",
        "/tmp",
    ]
    volumes = [_mapping(v) for v in _sequence(_pod_spec(documents)["volumes"])]
    assert {str(v["name"]) for v in volumes} == set(mounts)
    assert all("emptyDir" in v for v in volumes)

    claimed = _pod_spec(_render("writableVolumes.audit.existingClaim=director-audit"))
    audit = [
        _mapping(v)
        for v in _sequence(claimed["volumes"])
        if _mapping(v)["name"] == "audit"
    ]
    assert audit == [
        {"name": "audit", "persistentVolumeClaim": {"claimName": "director-audit"}}
    ]


def test_every_path_a_profile_writes_is_on_a_writable_volume() -> None:
    """Each profile's file and directory paths, under the working directory /app, are mounted."""
    mounts = [
        PurePosixPath(str(_mapping(m)["mountPath"]))
        for m in _sequence(_container(_render())["volumeMounts"])
    ]
    unmounted: list[str] = []
    for profile, fields in PROFILE_DEFINITIONS.items():
        for field, value in fields.items():
            if not isinstance(value, str) or not value:
                continue
            if not field.endswith(("_path", "_dir")):
                continue
            path = PurePosixPath("/app") / value
            directory = path.parent if field.endswith("_path") else path
            if not any(directory == m or m in directory.parents for m in mounts):
                unmounted.append(f"{profile}.{field}={value}")

    assert unmounted == []
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert (
        "WORKDIR /app" in dockerfile
        and "adduser" in dockerfile
        and "appuser" in dockerfile
    )


def test_a_rollout_keeps_ready_capacity_and_drains() -> None:
    """No ready pod goes before its replacement, and a pod drains before it stops."""
    documents = _render()
    strategy = _mapping(_mapping(_kind(documents, "Deployment")["spec"])["strategy"])
    rolling = _mapping(strategy["rollingUpdate"])
    assert strategy["type"] == "RollingUpdate"
    assert rolling == {"maxUnavailable": 0, "maxSurge": 1}

    pre_stop = _mapping(_mapping(_container(documents)["lifecycle"])["preStop"])
    assert _sequence(_mapping(pre_stop["exec"])["command"]) == ["sleep", "5"]
    grace = _pod_spec(documents)["terminationGracePeriodSeconds"]
    assert isinstance(grace, int) and grace > 5


def test_the_optional_objects_render_and_point_at_the_release() -> None:
    """HPA, Ingress and PDB appear only when enabled, and target this release."""
    plain = {str(doc["kind"]) for doc in _render()}
    assert plain == {"Deployment", "Service"}

    documents = _render(
        "autoscaling.enabled=true",
        "ingress.enabled=true",
        "podDisruptionBudget.enabled=true",
    )
    assert {str(doc["kind"]) for doc in documents} == {
        "Deployment",
        "Service",
        "HorizontalPodAutoscaler",
        "Ingress",
        "PodDisruptionBudget",
    }
    name = _mapping(_kind(documents, "Deployment")["metadata"])["name"]
    assert "replicas" not in _mapping(_kind(documents, "Deployment")["spec"])
    target = _mapping(
        _mapping(_kind(documents, "HorizontalPodAutoscaler")["spec"])["scaleTargetRef"]
    )
    assert target == {"apiVersion": "apps/v1", "kind": "Deployment", "name": name}
    rules = _sequence(_mapping(_kind(documents, "Ingress")["spec"])["rules"])
    paths = _sequence(_mapping(_mapping(rules[0])["http"])["paths"])
    backend = _mapping(_mapping(_mapping(paths[0])["backend"])["service"])
    assert backend == {"name": name, "port": {"name": "http"}}
    service_ports = _sequence(_mapping(_kind(documents, "Service")["spec"])["ports"])
    assert [_mapping(p)["name"] for p in service_ports] == ["http"]
    selector = _mapping(
        _mapping(_kind(documents, "PodDisruptionBudget")["spec"])["selector"]
    )
    labels = _mapping(
        _mapping(
            _mapping(_mapping(_kind(documents, "Deployment")["spec"])["template"])[
                "metadata"
            ]
        )["labels"]
    )
    assert _mapping(selector["matchLabels"]) == labels


def test_the_app_version_is_the_package_version() -> None:
    """The default image tag is the package version being released."""
    with (ROOT / "pyproject.toml").open("rb") as handle:
        version = str(tomllib.load(handle)["project"]["version"])
    chart = _mapping(yaml.safe_load((CHART / "Chart.yaml").read_text(encoding="utf-8")))

    assert chart["appVersion"] == version
    image = str(_container(_render())["image"])
    assert image == f"ghcr.io/anulum/director-ai:{version}"

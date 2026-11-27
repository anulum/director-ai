# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
"""Focused serve/proxy CLI path tests.

The server, uvicorn, the proxy, the gRPC server and the streaming kernel are
replaced by stand-in modules, so each test checks only how the CLI wires them.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from typing import ClassVar

import pytest

from director_ai import _cli_serve
from director_ai.core.config import DirectorConfig


@dataclass
class FakeDirectorConfig:
    """A configuration stand-in that records how the CLI built it.

    Like the real configuration, it applies the ``DIRECTOR_<FIELD>`` variables
    when it is built from the environment, so serve's multi-worker export can
    rebuild it.
    """

    from_env_calls: ClassVar[int] = 0
    from_profile_calls: ClassVar[list[tuple[str, bool]]] = []

    profile: str = "default"
    mode: str = "general"
    server_host: str = ""
    server_port: int = 0
    cors_origins: str = ""

    def _with_environment(self) -> FakeDirectorConfig:
        """Apply the ``DIRECTOR_*`` variable of every field but the profile."""
        for name in ("mode", "server_host", "cors_origins"):
            value = os.environ.get(f"DIRECTOR_{name.upper()}")
            if value is not None:
                setattr(self, name, value)
        port = os.environ.get("DIRECTOR_SERVER_PORT")
        if port is not None:
            self.server_port = int(port)
        return self

    @classmethod
    def from_env(cls) -> FakeDirectorConfig:
        """Count the call and return an environment configuration."""
        cls.from_env_calls += 1
        return cls(profile="env-profile")._with_environment()

    @classmethod
    def from_profile(
        cls, profile: str, *, with_environment: bool = False
    ) -> FakeDirectorConfig:
        """Record the profile and whether the environment was asked for."""
        cls.from_profile_calls.append((profile, with_environment))
        config = cls(profile=profile)
        return config._with_environment() if with_environment else config


def _module(monkeypatch: pytest.MonkeyPatch, name: str, **members: object) -> None:
    """Install a stand-in module ``name`` with ``members`` for this test."""
    module = ModuleType(name)
    for member, value in members.items():
        monkeypatch.setattr(module, member, value, raising=False)
    monkeypatch.setitem(sys.modules, name, module)


def _install_fake_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the CLI's configuration import return :class:`FakeDirectorConfig`."""
    FakeDirectorConfig.from_env_calls = 0
    FakeDirectorConfig.from_profile_calls = []
    _module(monkeypatch, "director_ai.core.config", DirectorConfig=FakeDirectorConfig)


def _recording_uvicorn(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, object]]:
    """Install a uvicorn stand-in; return the list its ``run`` calls append to."""
    calls: list[dict[str, object]] = []

    def run(app: object, **kwargs: object) -> None:
        """Record the app and the keyword arguments."""
        calls.append({"app": app, **kwargs})

    _module(monkeypatch, "uvicorn", run=run)
    return calls


def test_serve_rejects_invalid_mode(capsys: pytest.CaptureFixture[str]) -> None:
    """An unknown ``--mode`` exits 1 and names the valid modes."""
    with pytest.raises(SystemExit) as exc_info:
        _cli_serve._cmd_serve(["--mode", "unsafe"])

    assert exc_info.value.code == 1
    assert "general" in capsys.readouterr().out


def test_serve_http_applies_mode_cors_and_single_worker(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One worker serves the app built from the environment, with the flags applied."""
    _install_fake_config(monkeypatch)
    uvicorn_calls = _recording_uvicorn(monkeypatch)
    created_configs: list[FakeDirectorConfig] = []

    def fake_create_app(config: FakeDirectorConfig) -> dict[str, str]:
        """Record the configuration and return a recognisable app."""
        created_configs.append(config)
        return {"profile": config.profile, "mode": config.mode}

    _module(monkeypatch, "director_ai.server", create_app=fake_create_app)

    _cli_serve._cmd_serve(
        [
            "--mode",
            "grounded",
            "--host",
            "127.0.0.1",
            "--port",
            "9099",
            "--cors-origins",
            "https://console.example",
            "--ignored-token",
        ],
    )

    assert FakeDirectorConfig.from_env_calls == 1
    config = created_configs[0]
    assert config.mode == "grounded"
    assert config.server_host == "127.0.0.1"
    assert config.server_port == 9099
    assert config.cors_origins == "https://console.example"
    assert uvicorn_calls == [
        {
            "app": {"profile": "env-profile", "mode": "grounded"},
            "host": "127.0.0.1",
            "port": 9099,
        },
    ]
    assert "env-profile" in capsys.readouterr().out


def test_serve_dev_flag_forces_dataclass_config_to_dev(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--dev`` turns production off and binds loopback."""

    @dataclass
    class DataclassConfig:
        """A dataclass configuration that starts in production mode."""

        profile: str = "dataclass-profile"
        mode: str = "general"
        server_host: str = ""
        server_port: int = 0
        cors_origins: str = ""
        production_mode: bool = True

        @classmethod
        def from_env(cls) -> DataclassConfig:
            """Return the default configuration."""
            return cls()

    def fake_create_app(config: DataclassConfig) -> dict[str, object]:
        """Return what the dev flag must have changed."""
        return {"production_mode": config.production_mode, "host": config.server_host}

    _module(monkeypatch, "director_ai.core.config", DirectorConfig=DataclassConfig)
    uvicorn_calls = _recording_uvicorn(monkeypatch)
    _module(monkeypatch, "director_ai.server", create_app=fake_create_app)

    _cli_serve._cmd_serve(["--dev"])

    assert uvicorn_calls == [
        {
            "app": {"production_mode": False, "host": "127.0.0.1"},
            "host": "127.0.0.1",
            "port": 8080,
        },
    ]


def test_serve_production_flag_refuses_unhardened_config(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--production`` on a configuration that cannot harden exits 1."""
    _install_fake_config(monkeypatch)

    with pytest.raises(SystemExit) as exc_info:
        _cli_serve._cmd_serve(["--production"])

    assert exc_info.value.code == 1
    assert "--production requires a hardened config" in capsys.readouterr().out


def test_serve_rejects_invalid_port_worker_and_transport(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A bad port, worker count or transport exits 1 with its reason."""
    with pytest.raises(SystemExit) as port_exc:
        _cli_serve._cmd_serve(["--port", "not-a-port"])

    assert port_exc.value.code == 1
    assert "invalid port number: not-a-port" in capsys.readouterr().out

    with pytest.raises(SystemExit) as worker_exc:
        _cli_serve._cmd_serve(["--workers", "0"])

    assert worker_exc.value.code == 1
    assert "invalid worker count: 0" in capsys.readouterr().out

    with pytest.raises(SystemExit) as transport_exc:
        _cli_serve._cmd_serve(["--transport", "udp"])

    assert transport_exc.value.code == 1
    assert "http" in capsys.readouterr().out


_WORKER_VARIABLES = (
    "DIRECTOR_PROFILE",
    "DIRECTOR_SERVER_HOST",
    "DIRECTOR_SERVER_PORT",
    "DIRECTOR_MODE",
    "DIRECTOR_CORS_ORIGINS",
    "DIRECTOR_PRODUCTION_MODE",
)
"""The variables serve may export for its workers in these tests."""


def _forget_worker_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset the worker variables now, and restore them after the test."""
    for name in _WORKER_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def test_serve_multi_worker_sets_environment_and_factory_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Several workers use the app factory and get serve's resolved bind address."""
    _install_fake_config(monkeypatch)
    calls = _recording_uvicorn(monkeypatch)

    def fake_create_app(config: FakeDirectorConfig) -> dict[str, object]:
        """Return the configuration inside a recognisable app."""
        return {"config": config}

    _module(monkeypatch, "director_ai.server", create_app=fake_create_app)
    _forget_worker_variables(monkeypatch)

    _cli_serve._cmd_serve(
        [
            "--profile",
            "fast",
            "--host",
            "localhost",
            "--port",
            "9100",
            "--workers",
            "3",
        ],
    )

    assert set(FakeDirectorConfig.from_profile_calls) == {("fast", True)}
    assert calls == [
        {
            "app": "director_ai.server:create_app",
            "factory": True,
            "host": "localhost",
            "port": 9100,
            "workers": 3,
        },
    ]
    assert os.environ["DIRECTOR_PROFILE"] == "fast"
    assert os.environ["DIRECTOR_SERVER_HOST"] == "localhost"
    assert os.environ["DIRECTOR_SERVER_PORT"] == "9100"
    assert "DIRECTOR_MODE" not in os.environ
    assert "DIRECTOR_CORS_ORIGINS" not in os.environ


def test_serve_multi_worker_exports_mode_and_cors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--mode`` and ``--cors-origins`` reach the workers' environment."""
    _install_fake_config(monkeypatch)
    _recording_uvicorn(monkeypatch)
    _module(monkeypatch, "director_ai.server", create_app=lambda config: config)
    _forget_worker_variables(monkeypatch)

    _cli_serve._cmd_serve(
        [
            "--profile",
            "fast",
            "--mode",
            "grounded",
            "--cors-origins",
            "https://app.example",
            "--workers",
            "2",
        ],
    )

    assert os.environ["DIRECTOR_MODE"] == "grounded"
    assert os.environ["DIRECTOR_CORS_ORIGINS"] == "https://app.example"


def _clear_director_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset every ``DIRECTOR_*`` variable for this test."""
    for name in [name for name in os.environ if name.startswith("DIRECTOR_")]:
        monkeypatch.delenv(name)


def test_worker_environment_rebuilds_the_resolved_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exported variables make a worker's build equal serve's configuration."""
    _clear_director_environment(monkeypatch)
    monkeypatch.setenv("DIRECTOR_MODE", "auto")
    config = DirectorConfig.from_profile("fast", with_environment=True)
    config = DirectorConfig(**{**config.__dict__, "mode": "grounded"})
    config.server_host = "127.0.0.1"
    config.server_port = 9100
    config.cors_origins = "https://app.example"

    variables = _cli_serve._worker_environment(config, "fast")

    assert variables["DIRECTOR_PROFILE"] == "fast"
    assert variables["DIRECTOR_MODE"] == "grounded"
    assert variables["DIRECTOR_SERVER_PORT"] == "9100"
    assert variables["DIRECTOR_CORS_ORIGINS"] == "https://app.example"
    assert os.environ["DIRECTOR_MODE"] == "auto"
    assert "DIRECTOR_PROFILE" not in os.environ
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    assert _cli_serve._worker_config("fast") == config


def test_each_variable_is_written_as_the_environment_reads_it() -> None:
    """Flags are lower-case words; numbers and text are written as they print."""
    assert _cli_serve._as_variable("production_mode", True) == "true"
    assert _cli_serve._as_variable("production_mode", False) == "false"
    assert _cli_serve._as_variable("server_port", 9100) == "9100"
    assert _cli_serve._as_variable("coherence_threshold", 0.71) == "0.71"
    assert _cli_serve._as_variable("mode", "grounded") == "grounded"


def test_a_field_no_variable_can_carry_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A differing list stops serve rather than leaving the workers without it."""
    _clear_director_environment(monkeypatch)
    monkeypatch.setattr(_cli_serve, "_worker_config", lambda profile: DirectorConfig())
    with pytest.raises(ValueError, match="cannot hand api_keys"):
        _cli_serve._worker_environment(DirectorConfig(api_keys=["key-a"]), "default")


def test_a_worker_build_that_never_matches_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the rebuilt configuration still differs, serve refuses to start."""
    _clear_director_environment(monkeypatch)
    monkeypatch.setattr(
        _cli_serve, "_worker_config", lambda profile: DirectorConfig(mode="general")
    )
    with pytest.raises(ValueError, match="still differs from serve's in mode"):
        _cli_serve._worker_environment(DirectorConfig(mode="grounded"), "default")


def test_serve_grpc_starts_and_waits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The gRPC transport builds, starts and waits on its server."""
    _install_fake_config(monkeypatch)
    events: list[str] = []

    class FakeServer:
        """A gRPC server stand-in that records its lifecycle."""

        def start(self) -> None:
            """Record the start."""
            events.append("start")

        def wait_for_termination(self) -> None:
            """Record the wait."""
            events.append("wait")

    def create_grpc_server(
        config: FakeDirectorConfig, max_workers: int, port: int
    ) -> FakeServer:
        """Record the arguments and return the stand-in server."""
        events.append(f"{config.profile}:{max_workers}:{port}")
        return FakeServer()

    _module(
        monkeypatch, "director_ai.grpc_server", create_grpc_server=create_grpc_server
    )

    _cli_serve._cmd_serve(["--transport", "grpc", "--workers", "2", "--port", "50051"])

    assert events == ["env-profile:2:50051", "start", "wait"]
    assert "gRPC server" in capsys.readouterr().out


def test_proxy_rejects_unknown_failure_mode(capsys: pytest.CaptureFixture[str]) -> None:
    """An unknown ``--on-fail`` exits 1 and names the valid modes."""
    with pytest.raises(SystemExit) as exc_info:
        _cli_serve._cmd_proxy(["--on-fail", "panic"])

    assert exc_info.value.code == 1
    assert "reject" in capsys.readouterr().out


def _recording_proxy(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """Install a proxy stand-in; return the list its app factory appends to."""
    calls: list[dict[str, object]] = []

    def create_proxy_app(**kwargs: object) -> dict[str, bool]:
        """Record the keyword arguments and return a recognisable app."""
        calls.append(kwargs)
        return {"proxy": True}

    _module(monkeypatch, "director_ai.proxy", create_proxy_app=create_proxy_app)
    return calls


def test_proxy_builds_app_from_flags_and_config_env(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every proxy flag reaches the app factory; the bind defaults to loopback."""
    _install_fake_config(monkeypatch)
    uvicorn_calls = _recording_uvicorn(monkeypatch)
    proxy_calls = _recording_proxy(monkeypatch)
    monkeypatch.delenv("DIRECTOR_SERVER_HOST", raising=False)

    _cli_serve._cmd_proxy(
        [
            "--port",
            "8088",
            "--threshold",
            "0.42",
            "--facts",
            "facts.jsonl",
            "--facts-root",
            "/kb",
            "--upstream-url",
            "http://upstream.local",
            "--on-fail",
            "warn",
            "--api-keys",
            "k1, k2 ,,",
            "--allow-http-upstream",
            "--audit-db",
            "audit.sqlite",
            "--config-env",
        ],
    )

    assert proxy_calls == [
        {
            "threshold": 0.42,
            "facts_path": "facts.jsonl",
            "facts_root": "/kb",
            "upstream_url": "http://upstream.local",
            "on_fail": "warn",
            "api_keys": ["k1", "k2"],
            "allow_http_upstream": True,
            "audit_db": "audit.sqlite",
            "config": proxy_calls[0]["config"],
            "moderations": "local",
            "stream_disclosure": "immediate",
        },
    ]
    assert isinstance(proxy_calls[0]["config"], FakeDirectorConfig)
    # DIR-G03: without an explicit --host or DIRECTOR_SERVER_HOST the proxy
    # binds loopback, never all interfaces.
    assert uvicorn_calls == [
        {"app": {"proxy": True}, "host": "127.0.0.1", "port": 8088},
    ]
    out = capsys.readouterr().out
    assert "threshold=0.42" in out
    assert "127.0.0.1:8088" in out


def _install_fake_proxy_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, object]]:
    """Fake uvicorn + proxy app; returns the uvicorn call list."""
    uvicorn_calls = _recording_uvicorn(monkeypatch)
    _recording_proxy(monkeypatch)
    monkeypatch.delenv("DIRECTOR_SERVER_HOST", raising=False)
    return uvicorn_calls


def test_proxy_defaults_to_loopback_bind(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no host given, the proxy binds loopback on port 8080."""
    uvicorn_calls = _install_fake_proxy_stack(monkeypatch)

    _cli_serve._cmd_proxy([])

    assert uvicorn_calls == [
        {"app": {"proxy": True}, "host": "127.0.0.1", "port": 8080},
    ]


def test_proxy_explicit_host_flag_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    """``--host`` wins over ``DIRECTOR_SERVER_HOST``."""
    uvicorn_calls = _install_fake_proxy_stack(monkeypatch)
    monkeypatch.setenv("DIRECTOR_SERVER_HOST", "10.0.0.9")

    _cli_serve._cmd_proxy(["--host", "0.0.0.0", "--port", "9001"])  # noqa: S104

    assert uvicorn_calls == [
        {"app": {"proxy": True}, "host": "0.0.0.0", "port": 9001},  # noqa: S104
    ]


def test_proxy_honours_container_host_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without ``--host``, ``DIRECTOR_SERVER_HOST`` sets the bind."""
    uvicorn_calls = _install_fake_proxy_stack(monkeypatch)
    monkeypatch.setenv("DIRECTOR_SERVER_HOST", "0.0.0.0")  # noqa: S104

    _cli_serve._cmd_proxy([])

    assert uvicorn_calls == [
        {"app": {"proxy": True}, "host": "0.0.0.0", "port": 8080},  # noqa: S104
    ]


def test_proxy_rejects_unknown_moderations_mode(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An unknown ``--moderations`` exits 1 and names the valid modes."""
    with pytest.raises(SystemExit) as exc_info:
        _cli_serve._cmd_proxy(["--moderations", "panic"])

    assert exc_info.value.code == 1
    assert "local" in capsys.readouterr().out


def test_proxy_moderations_flag_is_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    """``--moderations`` reaches the app factory."""
    _install_fake_config(monkeypatch)
    _recording_uvicorn(monkeypatch)
    proxy_calls = _recording_proxy(monkeypatch)

    _cli_serve._cmd_proxy(["--moderations", "upstream"])

    assert proxy_calls[0]["moderations"] == "upstream"


def test_proxy_defaults_do_not_load_environment_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without ``--config-env`` the proxy reads no configuration and no keys."""
    _install_fake_config(monkeypatch)
    _recording_uvicorn(monkeypatch)
    proxy_calls = _recording_proxy(monkeypatch)

    _cli_serve._cmd_proxy(["--ignored-token"])

    assert FakeDirectorConfig.from_env_calls == 0
    assert proxy_calls[0]["config"] is None
    assert proxy_calls[0]["api_keys"] is None
    assert proxy_calls[0]["on_fail"] == "reject"


def test_stress_test_json_uses_streaming_kernel_and_reports_halts(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The JSON report counts streams, tokens and the halt rate."""
    calls: list[list[str]] = []

    class FakeStreamingKernel:
        """A kernel that halts the first stream only."""

        def stream_tokens(
            self, tokens: list[str], coherence_cb: Callable[[str], float]
        ) -> SimpleNamespace:
            """Record the tokens; halt the first stream if its score is positive."""
            calls.append(tokens)
            score = coherence_cb(tokens[0])
            return SimpleNamespace(
                halted=len(calls) == 1 and score > 0,
                token_count=len(tokens),
            )

    _module(
        monkeypatch,
        "director_ai.core.runtime.streaming",
        StreamingKernel=FakeStreamingKernel,
    )

    _cli_serve._cmd_stress_test(
        [
            "--streams",
            "2",
            "--tokens-per-stream",
            "3",
            "--concurrency",
            "1",
            "--json",
            "--ignored-token",
        ],
    )

    assert calls == [["tok0", "tok1", "tok2"], ["tok0", "tok1", "tok2"]]
    out = capsys.readouterr().out
    assert '"streams": 2' in out
    assert '"tokens_per_stream": 3' in out
    assert '"halt_rate": 0.5' in out


def test_stress_test_text_report(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The text report shows the streams, the halt rate and the p95 latency."""

    class FakeStreamingKernel:
        """A kernel that never halts."""

        def stream_tokens(
            self, tokens: list[str], _coherence_cb: Callable[[str], float]
        ) -> SimpleNamespace:
            """Return an unhalted session over ``tokens``."""
            return SimpleNamespace(halted=False, token_count=len(tokens))

    _module(
        monkeypatch,
        "director_ai.core.runtime.streaming",
        StreamingKernel=FakeStreamingKernel,
    )

    _cli_serve._cmd_stress_test(
        ["--streams", "1", "--tokens-per-stream", "2", "--concurrency", "1"],
    )

    out = capsys.readouterr().out
    assert "Streams:     1" in out
    assert "Halt rate:   0.00%" in out
    assert "Latency p95:" in out


def _hardened(
    *, production_mode: bool = False, server_host: str | None = None
) -> DirectorConfig:
    """Return a configuration that can run in production.

    ``server_host`` is passed only when given, so the default keeps the
    configuration's own default bind host.
    """
    signing = '{"kid-1":"signing-secret-at-least-32-chars-xx"}'
    if server_host is None:
        return DirectorConfig(
            production_mode=production_mode,
            api_keys=["sk-test"],
            llm_api_url="https://llm.internal.example/v1",
            knowledge_write_hmac_keys=signing,
        )
    return DirectorConfig(
        production_mode=production_mode,
        server_host=server_host,
        api_keys=["sk-test"],
        llm_api_url="https://llm.internal.example/v1",
        knowledge_write_hmac_keys=signing,
    )


class TestRunMode:
    """Explicit --dev/--production run-mode enforcement (real DirectorConfig)."""

    def test_dev_forces_production_off(self) -> None:
        """``--dev`` turns a production configuration off."""
        resolved = _cli_serve._apply_run_mode(_hardened(production_mode=True), "dev")
        assert resolved.production_mode is False

    def test_production_with_keys(self) -> None:
        """``--production`` on a hardened configuration turns production on."""
        resolved = _cli_serve._apply_run_mode(_hardened(), "production")
        assert resolved.production_mode is True

    def test_production_without_keys_exits(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """``--production`` without keys exits 1."""
        cfg = DirectorConfig()
        with pytest.raises(SystemExit) as exc:
            _cli_serve._apply_run_mode(cfg, "production")
        assert exc.value.code == 1
        assert "--production requires a hardened config" in capsys.readouterr().out

    def test_implicit_production_refused(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A production configuration without ``--production`` exits 1."""
        with pytest.raises(SystemExit) as exc:
            _cli_serve._apply_run_mode(_hardened(production_mode=True), "")
        assert exc.value.code == 1
        assert "Refusing to start in production implicitly" in capsys.readouterr().out

    def test_dev_config_passes_through(self) -> None:
        """A development configuration with no flag is unchanged."""
        resolved = _cli_serve._apply_run_mode(DirectorConfig(), "")
        assert resolved.production_mode is False


class TestResolveBindHost:
    """The dev server binds to loopback unless a host is given or it is prod."""

    def test_dev_defaults_to_loopback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A development server with no host binds loopback."""
        monkeypatch.delenv("DIRECTOR_SERVER_HOST", raising=False)
        cfg = DirectorConfig()  # production_mode False, secure loopback default
        assert _cli_serve._resolve_bind_host(cfg, "", False) == "127.0.0.1"

    def test_explicit_host_wins_in_dev(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An explicit host is used in development."""
        monkeypatch.delenv("DIRECTOR_SERVER_HOST", raising=False)
        cfg = DirectorConfig()
        assert (
            _cli_serve._resolve_bind_host(cfg, "0.0.0.0", True) == "0.0.0.0"  # noqa: S104
        )

    def test_explicit_host_wins_for_custom_address(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An explicit custom address is used."""
        monkeypatch.delenv("DIRECTOR_SERVER_HOST", raising=False)
        cfg = DirectorConfig()
        assert _cli_serve._resolve_bind_host(cfg, "192.0.2.10", True) == "192.0.2.10"

    def test_env_host_honoured_in_dev(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``DIRECTOR_SERVER_HOST`` is honoured in development."""
        # The container image sets DIRECTOR_SERVER_HOST=0.0.0.0; a dev-mode server
        # must honour it (a container binds all interfaces; exposure is the port
        # mapping's job) rather than overriding it with loopback.
        monkeypatch.setenv("DIRECTOR_SERVER_HOST", "0.0.0.0")  # noqa: S104
        cfg = DirectorConfig()
        assert _cli_serve._resolve_bind_host(cfg, "", False) == "0.0.0.0"  # noqa: S104

    def test_explicit_host_overrides_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``--host`` wins over ``DIRECTOR_SERVER_HOST``."""
        monkeypatch.setenv("DIRECTOR_SERVER_HOST", "0.0.0.0")  # noqa: S104
        cfg = DirectorConfig()
        assert _cli_serve._resolve_bind_host(cfg, "10.0.0.9", True) == "10.0.0.9"

    def test_production_defaults_to_all_interfaces(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A production server with no host binds every interface."""
        monkeypatch.delenv("DIRECTOR_SERVER_HOST", raising=False)
        cfg = _hardened(production_mode=True)
        # With the secure loopback default config, production still exposes all
        # interfaces for a reverse proxy.
        assert _cli_serve._resolve_bind_host(cfg, "", False) == "0.0.0.0"  # noqa: S104

    def test_production_honours_explicitly_configured_host(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A configured host is used in production."""
        monkeypatch.delenv("DIRECTOR_SERVER_HOST", raising=False)
        cfg = _hardened(production_mode=True, server_host="10.0.0.7")
        assert _cli_serve._resolve_bind_host(cfg, "", False) == "10.0.0.7"

    def test_production_respects_explicit_host(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An explicit host is used in production."""
        monkeypatch.delenv("DIRECTOR_SERVER_HOST", raising=False)
        cfg = _hardened(production_mode=True)
        assert _cli_serve._resolve_bind_host(cfg, "10.0.0.5", True) == "10.0.0.5"

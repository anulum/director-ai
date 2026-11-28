# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — CLI Server/Proxy Commands
"""CLI subcommands for serving, proxy, and stress testing.

Extracted from cli.py to reduce module size.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import fields
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from director_ai.core.config import DirectorConfig


def _apply_run_mode(config: DirectorConfig, run_mode: str) -> DirectorConfig:
    """Apply the explicit ``--dev`` / ``--production`` run mode to ``config``.

    Enforces that production is never entered implicitly: starting in production
    requires the explicit ``--production`` flag, which fails closed (with a clear
    message) when no effective API key is configured. Returns the resolved
    config; calls ``sys.exit(1)`` on a refusal.
    """
    from dataclasses import replace

    if run_mode == "production":
        try:
            config = replace(config, production_mode=True)
        except (ValueError, TypeError) as exc:
            print(f"Error: --production requires a hardened config: {exc}")
            print(
                "       Set DIRECTOR_API_KEYS (or DIRECTOR_API_KEY_TENANT_MAP) "
                "and DIRECTOR_KNOWLEDGE_WRITE_HMAC_KEYS before --production."
            )
            sys.exit(1)
    elif run_mode == "dev":
        config = replace(config, production_mode=False)
    elif getattr(config, "production_mode", False):
        print(
            "Error: config resolves to production_mode but --production was not "
            "given. Refusing to start in production implicitly."
        )
        print("       Pass --production to confirm, or --dev for a dev server.")
        sys.exit(1)
    return config


_WORKER_ENVIRONMENT_ROUNDS = 3
"""How many times :func:`_worker_environment` rebuilds a worker's configuration."""


def _worker_config(profile: str) -> DirectorConfig:
    """Build the configuration the server's app factory builds in a worker.

    This mirrors ``director_ai.server.create_app`` called without a
    configuration: the named profile with the environment applied, or the
    environment alone for the default profile.
    """
    from director_ai.core.config import DirectorConfig

    if profile and profile != "default":
        return DirectorConfig.from_profile(profile, with_environment=True)
    return DirectorConfig.from_env()


def _as_variable(name: str, value: object) -> str:
    """Return ``value`` as the text a ``DIRECTOR_*`` variable carries for it.

    Raises
    ------
    ValueError
        If ``value`` is not a bool, int, float or str.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float | str):
        return str(value)
    raise ValueError(
        f"serve cannot hand {name}={value!r} to its workers through the environment"
    )


@contextmanager
def _environment(variables: Mapping[str, str]) -> Iterator[None]:
    """Set ``variables`` in ``os.environ`` for the block, then restore it exactly."""
    saved = {name: os.environ.get(name) for name in variables}
    os.environ.update(variables)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _worker_environment(config: DirectorConfig, profile: str) -> dict[str, str]:
    """Return the variables that make every worker build ``config``.

    With ``--workers`` above one, uvicorn starts the app factory in each worker,
    and the factory builds its configuration from the environment. ``serve``
    resolves more than the environment holds: the bind address, ``--mode``, the
    ``--dev`` or ``--production`` run mode, ``--cors-origins``, and whatever the
    run mode's validation set on the way. This builds the configuration a
    worker would, exports every field whose value differs from ``config``, and
    rebuilds until the two are equal, so N workers serve what one worker would.

    Parameters
    ----------
    config : DirectorConfig
        The configuration ``serve`` resolved, run mode and bind address applied.
    profile : str
        The ``--profile`` name, ``"default"`` when none was given.

    Returns
    -------
    dict[str, str]
        ``DIRECTOR_PROFILE`` and a ``DIRECTOR_<FIELD>`` for each differing field.

    Raises
    ------
    ValueError
        If a differing field is not a bool, int, float or str, or the worker's
        configuration still differs after the last rebuild.
    """
    exported = {"DIRECTOR_PROFILE": profile}
    differing: list[str] = []
    for _ in range(_WORKER_ENVIRONMENT_ROUNDS):
        with _environment(exported):
            worker = _worker_config(profile)
        differing = [
            item.name
            for item in fields(config)
            if getattr(worker, item.name) != getattr(config, item.name)
        ]
        if not differing:
            return exported
        for name in differing:
            exported[f"DIRECTOR_{name.upper()}"] = _as_variable(
                name, getattr(config, name)
            )
    raise ValueError(
        "the workers' configuration still differs from serve's in "
        f"{', '.join(differing)}"
    )


class _BindOptions(NamedTuple):
    """Non-secret configuration needed for the HTTP bind policy."""

    production_mode: bool
    server_host: str


def _resolve_bind_host(
    config: DirectorConfig | _BindOptions | None, host: str, host_explicit: bool
) -> str:
    """Resolve the server bind host from the ``--host`` flag and run mode.

    Precedence: an explicit ``--host`` wins; then an explicit
    ``DIRECTOR_SERVER_HOST`` environment variable (this is how the container
    image requests an all-interfaces bind, which is correct inside a container
    where exposure is controlled by the port mapping); then a production config
    keeps its configured/all-interfaces bind for a reverse-proxy deployment;
    otherwise a dev server binds to loopback so an unauthenticated ``serve --dev``
    is not exposed on every interface. Operators who want LAN access in dev opt
    in with ``--host 0.0.0.0`` or ``DIRECTOR_SERVER_HOST``. ``config`` may be
    ``None`` (the proxy command without ``--config-env``), which resolves like
    a non-production run.
    """
    if host_explicit:
        return host
    env_host = os.environ.get("DIRECTOR_SERVER_HOST", "").strip()
    if env_host:
        return env_host
    if getattr(config, "production_mode", False):
        # Production serves all interfaces by default for a reverse proxy, but
        # honours a host explicitly configured via profile (anything other than
        # the secure loopback default).
        configured = getattr(config, "server_host", "") or ""
        return "0.0.0.0" if configured in ("", "127.0.0.1") else configured  # nosec B104
    return "127.0.0.1"


def _serve_boolean(name: str, default: bool) -> bool:
    """Read a non-secret startup boolean using the existing coercion."""
    from director_ai.core.config_env import coerce_env_value

    raw = os.environ.get(name)
    if raw is None:
        return default
    parsed: bool | None
    try:
        parsed = bool(coerce_env_value(raw, "bool"))
    except ValueError:
        parsed = None
    if parsed is None:
        raise ValueError(f"Invalid value for env var {name}") from None
    return parsed


def _managed_worker_environment(
    *,
    profile: str,
    mode: str,
    run_mode: str,
    host: str,
    host_explicit: bool,
    port: int,
    workers: int,
    cors_origins: str,
) -> dict[str, str]:
    """Validate the non-secret input the managed HTTP supervisor exports."""
    from director_ai.core.config_profiles import PROFILE_DEFINITIONS

    if profile != "default" and profile not in PROFILE_DEFINITIONS:
        raise ValueError(f"Unknown profile {profile!r}")
    defaults = PROFILE_DEFINITIONS.get(profile, {})
    mode = mode or os.environ.get("DIRECTOR_MODE", str(defaults.get("mode", "auto")))
    if mode not in ("general", "grounded", "auto"):
        raise ValueError("Invalid managed HTTP mode")
    hardened = _serve_boolean("DIRECTOR_HARDENED", bool(defaults.get("hardened")))
    production = (
        _serve_boolean(
            "DIRECTOR_PRODUCTION_MODE", bool(defaults.get("production_mode"))
        )
        or hardened
    )
    if run_mode == "production":
        production = True
    elif run_mode == "dev" and not hardened:
        production = False
    elif production:
        raise ValueError("Managed HTTP production requires explicit --production")
    bind = _BindOptions(production, str(defaults.get("server_host", "127.0.0.1")))
    return {
        "DIRECTOR_PROFILE": profile,
        "DIRECTOR_MODE": mode,
        "DIRECTOR_PRODUCTION_MODE": _as_variable("production_mode", production),
        "DIRECTOR_SERVER_HOST": _resolve_bind_host(bind, host, host_explicit),
        "DIRECTOR_SERVER_PORT": str(port),
        "DIRECTOR_SERVER_WORKERS": str(workers),
        "DIRECTOR_CORS_ORIGINS": cors_origins
        or os.environ.get(
            "DIRECTOR_CORS_ORIGINS", str(defaults.get("cors_origins", ""))
        ),
    }


def _run_managed_http(launch: Mapping[str, str], *, port: int, workers: int) -> None:
    """Serve one or more managed HTTP workers through the ordinary factory."""
    try:
        import uvicorn
    except ImportError:
        print("uvicorn is required: pip install director-ai[server]")
        sys.exit(1)
    host = launch["DIRECTOR_SERVER_HOST"]
    print(
        f"Starting Director AI server on {host}:{port} "
        f"(profile={launch['DIRECTOR_PROFILE']}, workers={workers})"
    )
    with _environment(launch):
        uvicorn.run(
            "director_ai.server:create_app",
            factory=True,
            host=host,
            port=port,
            workers=workers,
        )


def _cmd_serve(args: list[str]) -> None:
    if args and args[0] in ("-h", "--help", "help"):
        _print_serve_help()
        return

    port = 8080
    # Bind host is resolved after the run mode is known: explicit --host wins;
    # otherwise dev binds to loopback and production keeps its configured bind.
    host = ""
    host_explicit = False
    profile = "default"
    mode = ""
    workers = 1
    transport = "http"
    cors_origins = ""
    run_mode = ""  # "" (resolve from config), "dev", or "production"

    i = 0
    while i < len(args):
        if args[i] == "--production":
            run_mode = "production"
            i += 1
        elif args[i] == "--dev":
            run_mode = "dev"
            i += 1
        elif args[i] == "--mode" and i + 1 < len(args):
            mode = args[i + 1]
            if mode not in ("general", "grounded", "auto"):
                print(
                    f"Error: --mode must be 'general', 'grounded', or 'auto', got '{mode}'"
                )
                sys.exit(1)
            i += 2
        elif args[i] == "--port" and i + 1 < len(args):
            try:
                port = int(args[i + 1])
            except ValueError:
                print(f"Error: invalid port number: {args[i + 1]}")
                sys.exit(1)
            i += 2
        elif args[i] == "--host" and i + 1 < len(args):
            host = args[i + 1]
            host_explicit = True
            i += 2
        elif args[i] == "--profile" and i + 1 < len(args):
            profile = args[i + 1]
            i += 2
        elif args[i] == "--workers" and i + 1 < len(args):
            try:
                workers = int(args[i + 1])
                if workers < 1:
                    raise ValueError
            except ValueError:
                print(f"Error: invalid worker count: {args[i + 1]}")
                sys.exit(1)
            i += 2
        elif args[i] == "--cors-origins" and i + 1 < len(args):
            cors_origins = args[i + 1]
            i += 2
        elif args[i] == "--transport" and i + 1 < len(args):
            transport = args[i + 1]
            if transport not in ("http", "grpc"):
                print(f"Error: --transport must be 'http' or 'grpc', got '{transport}'")
                sys.exit(1)
            i += 2
        else:
            i += 1

    if transport == "http":
        from director_ai._server_managed_secrets import managed_backend_selected

        if managed_backend_selected(os.environ):
            try:
                launch = _managed_worker_environment(
                    profile=profile,
                    mode=mode,
                    run_mode=run_mode,
                    host=host,
                    host_explicit=host_explicit,
                    port=port,
                    workers=workers,
                    cors_origins=cors_origins,
                )
            except ValueError as error:
                print(f"Error: {error}")
                sys.exit(1)
            _run_managed_http(launch, port=port, workers=workers)
            return

    from director_ai.core.config import DirectorConfig

    if profile != "default":
        config = DirectorConfig.from_profile(profile, with_environment=True)
    else:
        config = DirectorConfig.from_env()
    if mode:
        config = DirectorConfig(**{**config.__dict__, "mode": mode})
    config = _apply_run_mode(config, run_mode)
    config.server_host = _resolve_bind_host(config, host, host_explicit)
    host = config.server_host
    config.server_port = port
    if cors_origins:
        config.cors_origins = cors_origins

    if transport == "grpc":
        from director_ai.grpc_server import create_grpc_server

        print(f"Starting Director AI gRPC server on port {port} (workers={workers})")
        server = create_grpc_server(config, max_workers=workers, port=port)
        server.start()
        server.wait_for_termination()
        return

    try:
        import uvicorn
    except ImportError:
        print("uvicorn is required: pip install director-ai[server]")
        sys.exit(1)

    from director_ai.server import create_app

    print(
        f"Starting Director AI server on {host}:{port} "
        f"(profile={config.profile}, workers={workers})",
    )

    if workers > 1:
        os.environ.update(_worker_environment(config, profile))
        uvicorn.run(
            "director_ai.server:create_app",
            factory=True,
            host=host,
            port=port,
            workers=workers,
        )
    else:
        app = create_app(config)
        uvicorn.run(app, host=host, port=port)


def _print_serve_help() -> None:
    """Print serve subcommand options without importing server dependencies."""
    print(
        "Usage: director-ai serve [options]\n"
        "\n"
        "Start Director-AI as an HTTP or gRPC service.\n"
        "\n"
        "Options:\n"
        "  --port N                  Bind port (HTTP default: 8080)\n"
        "  --host HOST               Bind host\n"
        "  --profile NAME            Load a named profile\n"
        "  --mode general|grounded|auto\n"
        "  --transport http|grpc     Select HTTP/FastAPI or gRPC transport\n"
        "  --workers W               Worker count (default: 1)\n"
        "  --cors-origins ORIGINS    Comma-separated CORS origins\n"
        "  --dev                     Force development mode\n"
        "  --production              Require and confirm hardened production mode\n"
    )


def _cmd_proxy(args: list[str]) -> None:
    """Start OpenAI-compatible guardrail proxy.

    Binds to loopback by default; LAN/container exposure is an explicit
    opt-in via ``--host`` or ``DIRECTOR_SERVER_HOST`` (same resolution as
    ``serve``), so an unauthenticated dev proxy is never silently exposed
    on every interface.
    """
    port = 8080
    host = ""
    host_explicit = False
    threshold = 0.6
    facts_path = None
    facts_root: str | None = None
    upstream_url = "https://api.openai.com"
    on_fail = "reject"
    api_keys: list[str] = []
    allow_http = False
    audit_db: str | None = None
    config_env = False
    moderations = "local"
    stream_disclosure = "immediate"

    i = 0
    while i < len(args):
        if args[i] == "--port" and i + 1 < len(args):
            port = int(args[i + 1])
            i += 2
        elif args[i] == "--host" and i + 1 < len(args):
            host = args[i + 1]
            host_explicit = True
            i += 2
        elif args[i] == "--threshold" and i + 1 < len(args):
            threshold = float(args[i + 1])
            i += 2
        elif args[i] == "--facts" and i + 1 < len(args):
            facts_path = args[i + 1]
            i += 2
        elif args[i] == "--facts-root" and i + 1 < len(args):
            facts_root = args[i + 1]
            i += 2
        elif args[i] == "--upstream-url" and i + 1 < len(args):
            upstream_url = args[i + 1]
            i += 2
        elif args[i] == "--on-fail" and i + 1 < len(args):
            on_fail = args[i + 1]
            if on_fail not in ("reject", "warn"):
                print(f"Error: --on-fail must be 'reject' or 'warn', got '{on_fail}'")
                sys.exit(1)
            i += 2
        elif args[i] == "--api-keys" and i + 1 < len(args):
            api_keys = [k.strip() for k in args[i + 1].split(",") if k.strip()]
            i += 2
        elif args[i] == "--allow-http-upstream":
            allow_http = True
            i += 1
        elif args[i] == "--audit-db" and i + 1 < len(args):
            audit_db = args[i + 1]
            i += 2
        elif args[i] == "--config-env":
            config_env = True
            i += 1
        elif args[i] == "--moderations" and i + 1 < len(args):
            moderations = args[i + 1]
            if moderations not in ("local", "upstream"):
                print(
                    "Error: --moderations must be 'local' or 'upstream', "
                    f"got '{moderations}'"
                )
                sys.exit(1)
            i += 2
        elif args[i] == "--stream-disclosure" and i + 1 < len(args):
            stream_disclosure = args[i + 1]
            if stream_disclosure not in ("immediate", "buffered"):
                print(
                    "Error: --stream-disclosure must be 'immediate' or "
                    f"'buffered', got '{stream_disclosure}'"
                )
                sys.exit(1)
            i += 2
        else:
            i += 1

    try:
        import uvicorn
    except ImportError:
        print("uvicorn is required: pip install director-ai[server]")
        sys.exit(1)

    from director_ai.proxy import create_proxy_app

    config = None
    if config_env:
        from director_ai.core.config import DirectorConfig

        config = DirectorConfig.from_env()

    app = create_proxy_app(
        threshold=threshold,
        facts_path=facts_path,
        facts_root=facts_root,
        upstream_url=upstream_url,
        on_fail=on_fail,
        api_keys=api_keys or None,
        allow_http_upstream=allow_http,
        audit_db=audit_db,
        config=config,
        moderations=moderations,
        stream_disclosure=stream_disclosure,
    )

    # Same bind resolution as `serve`: explicit --host wins, then
    # DIRECTOR_SERVER_HOST (container opt-in), otherwise loopback.
    bind_host = _resolve_bind_host(config, host, host_explicit)
    print(
        f"Director-AI proxy on {bind_host}:{port} → {upstream_url} "
        f"(threshold={threshold}, on_fail={on_fail})",
    )
    uvicorn.run(app, host=bind_host, port=port)


def _cmd_stress_test(args: list[str]) -> None:
    """Benchmark streaming kernel throughput."""
    import math
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    streams = 100
    tokens_per_stream = 50
    concurrency = 8
    json_output = False

    i = 0
    while i < len(args):
        if args[i] == "--streams" and i + 1 < len(args):
            streams = int(args[i + 1])
            i += 2
        elif args[i] == "--tokens-per-stream" and i + 1 < len(args):
            tokens_per_stream = int(args[i + 1])
            i += 2
        elif args[i] == "--concurrency" and i + 1 < len(args):
            concurrency = int(args[i + 1])
            i += 2
        elif args[i] == "--json":
            json_output = True
            i += 1
        else:
            i += 1

    from director_ai.core.runtime.streaming import StreamingKernel

    def _coherence_cb(token: str) -> float:
        h = hash(token) & 0xFFFFFFFF
        return 0.8 + 0.1 * math.sin(h)

    def _run_one(stream_id: int) -> dict[str, Any]:
        kernel = StreamingKernel()
        tokens = [f"tok{j}" for j in range(tokens_per_stream)]
        t0 = time.monotonic()
        session = kernel.stream_tokens(tokens, _coherence_cb)
        elapsed = time.monotonic() - t0
        return {
            "halted": session.halted,
            "tokens": session.token_count,
            "elapsed": elapsed,
        }

    latencies: list[float] = []
    halts = 0
    total_tokens = 0

    t_start = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(_run_one, sid) for sid in range(streams)]
        for future in as_completed(futures):
            result = future.result()
            latencies.append(result["elapsed"])
            if result["halted"]:
                halts += 1
            total_tokens += result["tokens"]
    t_total = max(time.monotonic() - t_start, 1e-9)

    latencies.sort()

    def _pct(sorted_vals: list[float], q: float) -> float:
        idx = int(q * (len(sorted_vals) - 1))
        return sorted_vals[idx]

    report = {
        "streams": streams,
        "tokens_per_stream": tokens_per_stream,
        "concurrency": concurrency,
        "total_seconds": round(t_total, 4),
        "streams_per_second": round(streams / t_total, 2),
        "tokens_per_second": round(total_tokens / t_total, 2),
        "halt_rate": round(halts / streams, 4),
        "latency_p50": round(_pct(latencies, 0.5), 6),
        "latency_p95": round(_pct(latencies, 0.95), 6),
        "latency_p99": round(_pct(latencies, 0.99), 6),
    }

    if json_output:
        print(json.dumps(report, indent=2))
    else:
        print(f"Streams:     {report['streams']}")
        print(f"Tokens/s:    {report['tokens_per_second']}")
        print(f"Streams/s:   {report['streams_per_second']}")
        print(f"Halt rate:   {report['halt_rate']:.2%}")
        print(f"Latency p50: {report['latency_p50'] * 1000:.2f}ms")
        print(f"Latency p95: {report['latency_p95'] * 1000:.2f}ms")
        print(f"Latency p99: {report['latency_p99'] * 1000:.2f}ms")
        print(f"Total time:  {report['total_seconds']:.2f}s")

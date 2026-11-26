# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — gRPC Transport

"""gRPC server for Director-AI.

Usage::

    from director_ai.grpc_server import create_grpc_server
    server = create_grpc_server(config)
    server.start()
    server.wait_for_termination()

Requires ``pip install director-ai[grpc]``.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Coroutine, Iterator
from concurrent.futures import Future
from contextlib import aclosing
from typing import Any, NoReturn, cast
from weakref import ref

from ._server_lifecycle import _build_coherence_agent
from ._server_streaming import stream_for_transport
from .core.agent import AgentStreamEvent
from .core.config import DirectorConfig
from .core.tenant_ids import load_api_key_tenant_map

logger = logging.getLogger("DirectorAI.gRPC")


class _GrpcTokenBucket:
    """Thread-safe token bucket for expensive gRPC scoring calls."""

    def __init__(self, capacity: int, refill_rate: float) -> None:
        self._capacity = max(1, int(capacity))
        self._tokens = float(self._capacity)
        self._refill_rate = max(float(refill_rate), 1e-9)
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def consume(self, cost: int = 1) -> bool:
        """Consume tokens if capacity is available after refill."""
        cost = max(1, int(cost))
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill
            self._tokens = min(
                self._capacity,
                self._tokens + elapsed * self._refill_rate,
            )
            self._last_refill = now
            if self._tokens >= cost:
                self._tokens -= cost
                return True
            return False


class _GrpcTenantRateLimiter:
    """Per-tenant limiter shared by unary and streaming gRPC methods."""

    def __init__(self, requests_per_minute: int) -> None:
        self._rpm = max(0, int(requests_per_minute))
        self._burst = max(self._rpm // 6, 1)
        self._refill_rate = self._rpm / 60.0 if self._rpm else 0.0
        self._buckets: dict[str, _GrpcTokenBucket] = defaultdict(
            lambda: _GrpcTokenBucket(self._burst, self._refill_rate)
        )
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        """Return whether tenant rate limiting is active."""
        return self._rpm > 0

    def allow(self, tenant_id: str, *, cost: int = 1) -> bool:
        """Return whether a tenant may spend the requested RPC cost."""
        if not self.enabled:
            return True
        key = tenant_id or "anonymous"
        with self._lock:
            bucket = self._buckets[key]
        return bucket.consume(cost)


def create_grpc_server(
    config: DirectorConfig | None = None,
    max_workers: int = 4,
    port: int = 50051,
    tls_cert_path: str | None = None,
    tls_key_path: str | None = None,
) -> Any:
    """Create and return a gRPC server (not yet started).

    Raises ImportError with install instructions if grpcio is missing.

    When *tls_cert_path* and *tls_key_path* are provided, the server
    binds a secure port with TLS.  Otherwise it falls back to an
    insecure port.
    """
    try:
        from concurrent import futures

        import grpc
    except ImportError as exc:
        raise ImportError(
            "gRPC transport requires grpcio. "
            "Install with: pip install director-ai[grpc]",
        ) from exc

    cfg = config or DirectorConfig.from_env()

    store = cfg.build_store()
    scorer = cfg.build_scorer(store=store)
    agent = _build_coherence_agent(cfg, scorer, store)

    _api_key_tenant_map: dict[str, str] = {}
    if cfg.api_key_tenant_map:
        _api_key_tenant_map = load_api_key_tenant_map(cfg.api_key_tenant_map)
    _rate_limiter = _GrpcTenantRateLimiter(cfg.rate_limit_rpm)

    # Resolve proto message factories. director_pb2 is
    # protoc-generated without type stubs; Any-typing at the
    # import boundary documents that the attribute access is
    # trusted.
    try:
        from . import director_pb2 as _director_pb2_raw
    except ImportError as exc:
        raise ImportError(
            "gRPC protobuf stubs not found. "
            "Run: python -m grpc_tools.protoc -Iproto "
            "--python_out=src/director_ai --grpc_python_out=src/director_ai "
            "proto/director.proto",
        ) from exc

    director_pb2: Any = _director_pb2_raw
    review_resp = director_pb2.ReviewResponse
    process_resp = director_pb2.ProcessResponse
    batch_resp = director_pb2.BatchReviewResponse
    token_evt = director_pb2.TokenEvent
    has_proto = True

    stream_loop: asyncio.AbstractEventLoop | None = None
    stream_loop_lock = threading.Lock()
    stream_loop_stopped = False

    def _server_running() -> bool:
        """Check the native server's termination without owning its lifetime."""
        active_server = server_ref()
        return active_server is not None and bool(
            active_server.wait_for_termination(timeout=0)
        )

    async def _wait_for_server_stop() -> None:
        """Observe shutdown on the streaming loop without blocking its tasks."""
        while _server_running():
            await asyncio.sleep(0.2)

    def _run_stream_loop(loop: asyncio.AbstractEventLoop) -> None:
        """Run the shared stream loop and close pending async work at shutdown."""
        nonlocal stream_loop_stopped
        with asyncio.Runner(loop_factory=lambda: loop) as runner:
            try:
                runner.run(_wait_for_server_stop())
            finally:
                with stream_loop_lock:
                    stream_loop_stopped = True

    def _submit_stream(
        produce: Callable[[], Coroutine[Any, Any, None]],
    ) -> Future[None] | None:
        """Start streaming on demand and refuse submissions once shutdown begins."""
        nonlocal stream_loop
        with stream_loop_lock:
            if stream_loop_stopped:
                return None
            if stream_loop is None:
                loop = asyncio.new_event_loop()
                thread = threading.Thread(
                    target=_run_stream_loop,
                    args=(loop,),
                    daemon=True,
                    name="grpc-async",
                )
                try:
                    thread.start()
                except RuntimeError:
                    loop.close()
                    raise
                stream_loop = loop
            return asyncio.run_coroutine_threadsafe(produce(), stream_loop)

    def _tenant_from_context(context: Any) -> str:
        """Resolve the effective tenant from gRPC metadata."""
        metadata = dict(context.invocation_metadata())
        api_key: str = metadata.get("x-api-key", "")
        if _api_key_tenant_map and api_key:
            return _api_key_tenant_map.get(api_key, "")
        return str(metadata.get("x-tenant-id", ""))

    def _enforce_rate_limit(context: Any, tenant_id: str, *, cost: int = 1) -> None:
        """Abort the RPC when the tenant rate limit is exhausted."""
        if _rate_limiter.allow(tenant_id, cost=cost):
            return
        context.abort(
            grpc.StatusCode.RESOURCE_EXHAUSTED,
            "gRPC rate limit exceeded",
        )

    class DirectorServicer:
        """Implements the DirectorService RPC methods.

        The gRPC-generated server stub dispatches by PascalCase
        attribute name (``Review``, ``Process`` etc.). Internal
        implementations are written as snake_case methods to keep
        Python naming conventions, then bound to the PascalCase
        names as class aliases — the pattern avoids inline
        naming-rule suppressions without fighting the protocol
        binding.
        """

        def review(self, request: Any, context: Any) -> Any:
            """Score one prompt/response pair."""
            tid = _tenant_from_context(context)
            _enforce_rate_limit(context, tid)
            approved, score = scorer.review(
                request.prompt,
                request.response,
                tenant_id=tid,
            )
            return review_resp(
                approved=approved,
                coherence=score.score,
                h_logical=score.h_logical,
                h_factual=score.h_factual,
                warning=score.warning,
            )

        def process(self, request: Any, context: Any) -> Any:
            """Generate and score one agent response."""
            tid = _tenant_from_context(context)
            _enforce_rate_limit(context, tid)
            result = agent.process(request.prompt, tenant_id=tid)
            return process_resp(
                output=result.output,
                coherence=result.coherence.score if result.coherence else 0.0,
                halted=result.halted,
                candidates_evaluated=result.candidates_evaluated,
                warning=result.coherence.warning if result.coherence else False,
                fallback_used=result.fallback_used,
            )

        def review_batch(self, request: Any, context: Any) -> Any:
            """Score a bounded batch of prompt/response pairs."""
            if len(request.requests) > 1000:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    f"batch too large: {len(request.requests)} > 1000",
                )
                return batch_resp(responses=[])
            tid = _tenant_from_context(context)
            _enforce_rate_limit(context, tid, cost=len(request.requests))
            responses = []
            for req in request.requests:
                approved, score = scorer.review(
                    req.prompt,
                    req.response,
                    tenant_id=tid,
                )
                responses.append(
                    review_resp(
                        approved=approved,
                        coherence=score.score,
                        h_logical=score.h_logical,
                        h_factual=score.h_factual,
                        warning=score.warning,
                    ),
                )
            return batch_resp(responses=responses)

        def stream_tokens(self, request: Any, context: Any) -> Iterator[Any]:
            """Stream approved tokens and a terminal event when oversight halts."""
            import queue

            abort = cast("Callable[[object, str], NoReturn]", context.abort)
            if not request.prompt.strip():
                abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    "prompt must be a non-empty string",
                )
            tid = _tenant_from_context(context)
            _enforce_rate_limit(context, tid)
            q: queue.Queue[AgentStreamEvent | None] = queue.Queue()

            async def _produce() -> None:
                """Bridge async agent streaming into the synchronous RPC iterator."""
                try:
                    async with aclosing(
                        stream_for_transport(agent, cfg, request.prompt, tid)
                    ) as events:
                        async for event in events:
                            q.put(event)
                finally:
                    q.put(None)

            def _wake_on_termination() -> None:
                """Release a worker waiting for its next provider event."""
                q.put(None)

            if not context.add_callback(_wake_on_termination):
                return
            try:
                future = _submit_stream(_produce)
            except Exception as exc:
                logger.error("gRPC stream startup failed (%s)", type(exc).__name__)
                future = None
            if future is None:
                abort(grpc.StatusCode.UNAVAILABLE, "streaming unavailable")
            try:
                i = 0
                while True:
                    event = q.get()
                    if event is None or not context.is_active():
                        break
                    reason = event.halt_reason
                    if reason == "coherence_halt" and event.coherence < cfg.hard_limit:
                        reason = "hard_limit"
                    yield token_evt(
                        token="" if reason else event.token,
                        coherence=round(event.coherence, 4),
                        index=i,
                        halted=bool(reason),
                        halt_reason=reason,
                    )
                    i += 1
                if context.is_active():
                    future.result()
            except Exception as exc:
                logger.error("gRPC streaming failed (%s)", type(exc).__name__)
                abort(grpc.StatusCode.INTERNAL, "streaming failed")
            finally:
                future.cancel()

        # gRPC dispatch aliases — the generated service stub looks
        # up methods by their PascalCase proto names.
        Review = review
        Process = process
        ReviewBatch = review_batch
        StreamTokens = stream_tokens

    # Auth interceptor
    class _AuthInterceptor(
        grpc.ServerInterceptor  # type: ignore[misc] # grpc ServerInterceptor is Any without grpc stubs.
    ):
        """Validate gRPC API keys before dispatching service handlers."""

        def intercept_service(
            self, continuation: Any, handler_call_details: Any
        ) -> Any:
            """Return an authenticated handler or an aborting RPC handler."""
            if not cfg.api_keys:
                return continuation(handler_call_details)
            metadata = dict(handler_call_details.invocation_metadata)
            provided = metadata.get("x-api-key", "")
            if not any(hmac.compare_digest(provided, k) for k in cfg.api_keys):

                def _abort(req: Any, ctx: Any) -> None:
                    """Abort unauthenticated RPCs with a stable status code."""
                    ctx.abort(grpc.StatusCode.UNAUTHENTICATED, "invalid API key")

                def _abort_stream(req: Any, ctx: Any) -> Iterator[Any]:
                    """Abort an unauthenticated streaming RPC before yielding."""
                    _abort(req, ctx)
                    return iter(())  # pragma: no cover — _abort always raises

                # Detect RPC type from method name to return correct handler
                method = handler_call_details.method or ""
                if "Stream" in method.rsplit("/", 1)[-1]:
                    return grpc.unary_stream_rpc_method_handler(_abort_stream)
                return grpc.unary_unary_rpc_method_handler(_abort)
            return continuation(handler_call_details)

    _mb = 1024 * 1024
    server_options = [
        ("grpc.max_receive_message_length", cfg.grpc_max_message_mb * _mb),
        ("grpc.max_send_message_length", 4 * cfg.grpc_max_message_mb * _mb),
        ("grpc.keepalive_time_ms", 30_000),
        ("grpc.keepalive_timeout_ms", 10_000),
    ]

    interceptors = [_AuthInterceptor()]
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=max_workers),
        interceptors=interceptors,
        options=server_options,
    )
    server_ref = ref(server)

    # Server reflection is an explicit opt-in (KIMI-D 2026-07-15):
    # exposing the full service schema aids reconnaissance, so deployments
    # must enable it deliberately via grpc_reflection_enabled.
    if cfg.grpc_reflection_enabled:
        try:
            from grpc_reflection.v1alpha import reflection

            service_names = []
            if has_proto:
                service_names.append(
                    director_pb2.DESCRIPTOR.services_by_name[
                        "DirectorService"
                    ].full_name,
                )
            service_names.append(reflection.SERVICE_NAME)
            reflection.enable_server_reflection(service_names, server)
            logger.debug("gRPC reflection enabled")
        except (ImportError, AttributeError, KeyError):
            pass

    if has_proto:
        from . import director_pb2_grpc
        from ._grpc_registration import servicer_registration

        # The generated ``*_pb2_grpc`` module is untyped, so its registration
        # function is checked here, where the server is built, before it is
        # called.
        register = servicer_registration(
            director_pb2_grpc, "add_DirectorServiceServicer_to_server", DirectorServicer
        )
        register(DirectorServicer(), server)
    else:
        logger.warning(
            "Proto stubs not found — run scripts/gen_proto.sh. "
            "Server created but service not registered.",
        )

    if tls_cert_path and tls_key_path:
        with open(tls_cert_path, "rb") as cf, open(tls_key_path, "rb") as kf:
            creds = grpc.ssl_server_credentials([(kf.read(), cf.read())])
        server.add_secure_port(f"[::]:{port}", creds)
        logger.info(
            "gRPC server configured on port %d (TLS, workers=%d)",
            port,
            max_workers,
        )
    else:
        server.add_insecure_port(f"[::]:{port}")
        logger.warning(
            "gRPC server on port %d WITHOUT TLS (insecure, workers=%d). "
            "Set tls_cert_path and tls_key_path for production.",
            port,
            max_workers,
        )

    return server

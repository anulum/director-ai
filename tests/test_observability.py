# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — per-token observability tests

"""Tests of the observability package.

Covers the emitter's fan-out, callback failure isolation, the Langfuse-shaped
adapter, ``StreamingKernel`` integration through ``trace_callbacks``, and the
OpenTelemetry path, including its no-op span when no tracer is present.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, Literal, Protocol, runtime_checkable

import pytest

from director_ai.core.observability import (
    LangfuseTokenCallback,
    TokenTraceCallback,
    TokenTraceEmitter,
    TokenTraceEvent,
    trace_token,
    tracing,
)
from director_ai.core.runtime.streaming import StreamingKernel

# --- TokenTraceEvent -------------------------------------------------


class TestTokenTraceEvent:
    """The token hash of a trace event."""

    def test_token_hash_stable_and_short(self) -> None:
        """The token hash is 16 characters and deterministic."""
        e = TokenTraceEvent(index=0, token="hello", coherence=0.9, timestamp=0.0)
        h = e.token_hash()
        assert len(h) == 16
        assert e.token_hash() == h  # deterministic

    def test_different_tokens_different_hashes(self) -> None:
        """Different tokens hash differently."""
        a = TokenTraceEvent(index=0, token="a", coherence=0.9, timestamp=0.0)
        b = TokenTraceEvent(index=0, token="b", coherence=0.9, timestamp=0.0)
        assert a.token_hash() != b.token_hash()


# --- TokenTraceEmitter -----------------------------------------------


class _Recorder(TokenTraceCallback):
    def __init__(self) -> None:
        self.tokens: list[TokenTraceEvent] = []
        self.ends: list[dict[str, Any]] = []

    def on_token(self, event: TokenTraceEvent) -> None:
        self.tokens.append(event)

    def on_stream_end(
        self, *, tenant_id: str, request_id: str, summary: dict[str, Any]
    ) -> None:
        self.ends.append(
            {"tenant_id": tenant_id, "request_id": request_id, "summary": summary}
        )


class _Explosive(TokenTraceCallback):
    def on_token(self, event: TokenTraceEvent) -> None:
        raise RuntimeError("sink broken")

    def on_stream_end(
        self, *, tenant_id: str, request_id: str, summary: dict[str, Any]
    ) -> None:
        raise RuntimeError("end broken")


class _TokenOnlyCallback(TokenTraceCallback):
    def on_token(self, event: TokenTraceEvent) -> None:
        return None


def test_base_on_stream_end_default_is_a_harmless_debug_log() -> None:
    """The inherited ``on_stream_end`` only logs, and never raises."""
    # A callback that only implements on_token inherits the base on_stream_end,
    # whose default body is a debug log and must not raise.
    _TokenOnlyCallback().on_stream_end(
        tenant_id="t", request_id="r", summary={"tokens": 3}
    )


class TestEmitter:
    """Fan-out and failure isolation in ``TokenTraceEmitter``."""

    def test_empty_emitter_reports_disabled(self) -> None:
        """An emitter without callbacks is disabled."""
        e = TokenTraceEmitter()
        assert not e.enabled
        assert len(e) == 0

    def test_fanout_to_every_callback(self) -> None:
        """Every callback receives every event."""
        a, b = _Recorder(), _Recorder()
        e = TokenTraceEmitter([a, b])
        assert e.enabled
        assert len(e) == 2
        ev = TokenTraceEvent(index=0, token="t", coherence=0.5, timestamp=0.0)
        e.emit(ev)
        assert a.tokens == [ev] == b.tokens

    def test_register_and_unregister(self) -> None:
        """Callbacks can be added and removed; removing twice is harmless."""
        a = _Recorder()
        e = TokenTraceEmitter()
        e.register(a)
        assert len(e) == 1
        e.unregister(a)
        assert len(e) == 0
        # unregistering twice is a no-op
        e.unregister(a)

    def test_register_rejects_non_callback(self) -> None:
        """Only ``TokenTraceCallback`` subclasses can register."""
        e = TokenTraceEmitter()
        with pytest.raises(TypeError, match="must subclass"):
            register: Callable[..., None] = e.register
            register(object())

    def test_broken_callback_does_not_break_others(self) -> None:
        """A failing callback does not stop the others."""
        a = _Recorder()
        e = TokenTraceEmitter([_Explosive(), a])
        ev = TokenTraceEvent(index=0, token="t", coherence=0.5, timestamp=0.0)
        e.emit(ev)  # must not raise
        assert a.tokens == [ev]

    def test_end_swallows_exceptions(self) -> None:
        """A failing ``on_stream_end`` does not stop the others."""
        a = _Recorder()
        e = TokenTraceEmitter([_Explosive(), a])
        e.end(tenant_id="t", request_id="r", summary={"halted": False})
        assert a.ends == [
            {"tenant_id": "t", "request_id": "r", "summary": {"halted": False}}
        ]


# --- LangfuseTokenCallback -------------------------------------------


class _FakeLangfuseTrace:
    def __init__(self) -> None:
        self.name = ""
        self.user_id = ""
        self.metadata: dict[str, object] = {}
        self.spans: list[dict[str, Any]] = []
        self.scores: list[dict[str, Any]] = []
        self.updates: list[dict[str, Any]] = []

    def span(self, name: str, metadata: dict[str, Any], start_time: float) -> None:
        self.spans.append(
            {"name": name, "metadata": metadata, "start_time": start_time}
        )

    def score(self, name: str, value: float, comment: str | None = None) -> None:
        self.scores.append({"name": name, "value": value, "comment": comment})

    def update(self, status_message: str, metadata: dict[str, Any]) -> None:
        self.updates.append({"status_message": status_message, "metadata": metadata})


class _FakeLangfuse:
    def __init__(self) -> None:
        self.created_traces: list[_FakeLangfuseTrace] = []

    def trace(
        self, name: str, user_id: str, metadata: dict[str, Any]
    ) -> _FakeLangfuseTrace:
        t = _FakeLangfuseTrace()
        t.name = name
        t.user_id = user_id
        t.metadata = metadata
        self.created_traces.append(t)
        return t


class TestLangfuseAdapter:
    """The Langfuse-shaped callback against a fake client."""

    def test_records_span_and_score_per_token(self) -> None:
        """Each token is one span and one coherence score in one trace."""
        lf = _FakeLangfuse()
        cb = LangfuseTokenCallback(lf)
        cb.on_token(
            TokenTraceEvent(
                index=0,
                token="Paris",
                coherence=0.88,
                timestamp=1.0,
                tenant_id="t1",
                request_id="r1",
            )
        )
        cb.on_token(
            TokenTraceEvent(
                index=1,
                token=" is",
                coherence=0.86,
                timestamp=1.5,
                tenant_id="t1",
                request_id="r1",
            )
        )
        assert len(lf.created_traces) == 1
        trace = lf.created_traces[0]
        assert trace.user_id == "t1"
        assert len(trace.spans) == 2
        assert trace.spans[0]["metadata"]["index"] == 0
        assert trace.spans[0]["metadata"]["coherence"] == pytest.approx(0.88)
        assert "token_hash" in trace.spans[0]["metadata"]
        assert "token" not in trace.spans[0]["metadata"]
        assert [s["name"] for s in trace.scores] == ["coherence", "coherence"]

    def test_on_stream_end_for_unknown_request_is_a_noop(self) -> None:
        """Ending a stream that never started touches nothing."""
        # A completion event for a stream that never emitted a token has no
        # trace to release, so it returns without touching Langfuse.
        lf = _FakeLangfuse()
        cb = LangfuseTokenCallback(lf)
        cb.on_stream_end(
            tenant_id="t1", request_id="never-started", summary={"halted": False}
        )
        assert lf.created_traces == []

    def test_token_extra_metadata_is_attached_to_span(self) -> None:
        """An event's extra metadata reaches its span."""
        lf = _FakeLangfuse()
        cb = LangfuseTokenCallback(lf)
        cb.on_token(
            TokenTraceEvent(
                index=0,
                token="x",
                coherence=0.9,
                timestamp=0.0,
                request_id="r1",
                extra={"layer": "nli"},
            )
        )
        assert lf.created_traces[0].spans[0]["metadata"]["extra"] == {"layer": "nli"}

    def test_record_token_text_is_opt_in(self) -> None:
        """The token text is recorded only on request."""
        lf = _FakeLangfuse()
        cb = LangfuseTokenCallback(lf, record_token_text=True)
        cb.on_token(
            TokenTraceEvent(index=0, token="secret", coherence=0.9, timestamp=0.0)
        )
        assert lf.created_traces[0].spans[0]["metadata"]["token"] == "secret"

    def test_parallel_streams_get_separate_traces(self) -> None:
        """Two requests get two traces."""
        lf = _FakeLangfuse()
        cb = LangfuseTokenCallback(lf)
        cb.on_token(
            TokenTraceEvent(
                index=0, token="a", coherence=0.9, timestamp=0.0, request_id="r1"
            )
        )
        cb.on_token(
            TokenTraceEvent(
                index=0, token="a", coherence=0.9, timestamp=0.0, request_id="r2"
            )
        )
        assert len(lf.created_traces) == 2

    def test_on_stream_end_updates_trace_and_frees_handle(self) -> None:
        """Ending a stream updates its trace, and the next token starts a new one."""
        lf = _FakeLangfuse()
        cb = LangfuseTokenCallback(lf)
        cb.on_token(
            TokenTraceEvent(
                index=0, token="a", coherence=0.9, timestamp=0.0, request_id="r1"
            )
        )
        cb.on_stream_end(
            tenant_id="t",
            request_id="r1",
            summary={"halted": True, "token_count": 1, "halt_reason": "hard_limit"},
        )
        trace = lf.created_traces[0]
        assert trace.updates[0]["status_message"] == "halted"
        # subsequent tokens on the same request spawn a new trace
        cb.on_token(
            TokenTraceEvent(
                index=0, token="b", coherence=0.9, timestamp=0.0, request_id="r1"
            )
        )
        assert len(lf.created_traces) == 2

    def test_rejects_none_client(self) -> None:
        """A missing client is refused."""
        with pytest.raises(ValueError, match="client is required"):
            LangfuseTokenCallback(None)


# --- trace_token no-op path ------------------------------------------


@runtime_checkable
class _AttributeSpan(Protocol):
    """What callers may do with the span ``trace_token`` yields."""

    def set_attribute(self, key: str, value: object) -> object:
        """Set one span attribute."""
        ...


class TestTraceToken:
    """The OpenTelemetry token span and its availability probe."""

    def test_context_manager_yields_span_object(self) -> None:
        """The span supports ``set_attribute``, real or no-op."""
        with trace_token(0, token="t") as span:
            # either a real span or _NoopSpan — both support set_attribute
            assert isinstance(span, _AttributeSpan)
            span.set_attribute("x.y", 1)

    def test_context_manager_yields_noop_without_tracer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without a tracer the span is the no-op span."""
        monkeypatch.setattr(tracing, "_get_tracer", lambda: None)

        with tracing.trace_token(0, token="t") as span:
            assert span.__class__.__name__ == "_NoopSpan"
            assert isinstance(span, _AttributeSpan)
            span.set_attribute("x.y", 1)

    def test_probe_handles_missing_parent_package(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A missing opentelemetry package reads as unavailable."""
        monkeypatch.setattr(tracing, "find_spec", lambda name: None)

        assert tracing._probe_otel_available() is False

    def test_probe_handles_missing_trace_child(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A missing ``opentelemetry.trace`` reads as unavailable."""

        def fake_find_spec(name: str) -> object:
            """Find the parent package but fail on its trace child."""
            if name == "opentelemetry":
                return object()
            raise ModuleNotFoundError(name)

        monkeypatch.setattr(tracing, "find_spec", fake_find_spec)

        assert tracing._probe_otel_available() is False

    def test_trace_token_sets_safe_span_attributes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The span gets the index, tenant, request and token length, never the token."""

        class _Span:
            def __init__(self) -> None:
                self.attributes: dict[str, object] = {}

            def set_attribute(self, key: str, value: object) -> None:
                self.attributes[key] = value

        class _SpanContext:
            def __init__(self) -> None:
                self.span = _Span()

            def __enter__(self) -> _Span:
                return self.span

            def __exit__(self, *_exc: object) -> Literal[False]:
                return False

        class _Tracer:
            def __init__(self) -> None:
                self.context = _SpanContext()

            def start_as_current_span(self, name: str) -> _SpanContext:
                assert name == "director_ai.stream.token"
                return self.context

        tracer = _Tracer()
        monkeypatch.setattr(tracing, "_get_tracer", lambda: tracer)

        with tracing.trace_token(
            7,
            token="redacted",
            tenant_id="tenant-a",
            request_id="request-1",
        ) as span:
            assert span is tracer.context.span

        assert tracer.context.span.attributes == {
            "token.index": 7,
            "tenant.id": "tenant-a",
            "request.id": "request-1",
            "token.length": 8,
        }

    def test_trace_token_with_minimal_metadata_sets_only_index(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without metadata only the index is set."""

        class _Span:
            def __init__(self) -> None:
                self.attributes: dict[str, object] = {}

            def set_attribute(self, key: str, value: object) -> None:
                self.attributes[key] = value

        class _SpanContext:
            def __init__(self) -> None:
                self.span = _Span()

            def __enter__(self) -> _Span:
                return self.span

            def __exit__(self, *_exc: object) -> Literal[False]:
                return False

        context = _SpanContext()
        tracer = SimpleNamespace(
            context=context, start_as_current_span=lambda name: context
        )
        monkeypatch.setattr(tracing, "_get_tracer", lambda: tracer)

        with tracing.trace_token(3):
            pass

        assert tracer.context.span.attributes == {"token.index": 3}

    def test_trace_token_reports_degraded_span_without_leaking_token(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A span that rejects attributes is logged, and the token never is."""

        class _Span:
            def set_attribute(self, key: str, value: object) -> None:
                raise AttributeError("span rejected attributes")

        class _SpanContext:
            def __init__(self) -> None:
                self.span = _Span()

            def __enter__(self) -> _Span:
                return self.span

            def __exit__(self, *_exc: object) -> Literal[False]:
                return False

        context = _SpanContext()
        tracer = SimpleNamespace(
            context=context, start_as_current_span=lambda name: context
        )
        monkeypatch.setattr(tracing, "_get_tracer", lambda: tracer)

        with (
            caplog.at_level(
                "WARNING",
                logger="director_ai.core.observability.tracing",
            ),
            tracing.trace_token(3, token="sensitive-token-value") as span,
        ):
            assert span is tracer.context.span

        assert (
            "OpenTelemetry token span rejected non-sensitive attributes" in caplog.text
        )
        assert "sensitive-token-value" not in caplog.text

    def test_is_otel_available_returns_cached_probe_flag(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``is_otel_available`` reports the cached probe."""
        monkeypatch.setattr(tracing, "_OTEL_AVAILABLE", True)

        assert tracing.is_otel_available() is True


# --- StreamingKernel integration -------------------------------------


class TestStreamingIntegration:
    """Trace callbacks driven by ``StreamingKernel``."""

    def test_callback_fires_for_every_token(self) -> None:
        """The callback sees every token and one end summary."""
        rec = _Recorder()
        kernel = StreamingKernel(hard_limit=0.3)
        tokens = ["a ", "b ", "c"]
        session = kernel.stream_tokens(
            iter(tokens),
            coherence_callback=lambda _acc: 0.9,
            trace_callbacks=[rec],
            tenant_id="tenant-x",
            request_id="req-1",
        )
        assert not session.halted
        assert len(rec.tokens) == len(tokens)
        for i, ev in enumerate(rec.tokens):
            assert ev.index == i
            assert ev.tenant_id == "tenant-x"
            assert ev.request_id == "req-1"
            assert ev.halted is False
        assert len(rec.ends) == 1
        assert rec.ends[0]["summary"]["token_count"] == len(tokens)
        assert rec.ends[0]["summary"]["halted"] is False

    def test_callback_receives_halt_event(self) -> None:
        """The halting token and the summary carry the halt reason."""
        rec = _Recorder()
        kernel = StreamingKernel(hard_limit=0.7)
        # First token scores high, second fails.
        scores = iter([0.9, 0.1])
        session = kernel.stream_tokens(
            iter(["a", "b"]),
            coherence_callback=lambda _acc: next(scores),
            trace_callbacks=[rec],
            request_id="r-1",
        )
        assert session.halted
        assert rec.tokens[-1].halted is True
        assert "hard_limit" in rec.tokens[-1].halt_reason
        assert rec.ends[0]["summary"]["halt_reason"].startswith("hard_limit")

    def test_callback_exception_does_not_break_stream(self) -> None:
        """A failing callback does not halt the stream."""
        kernel = StreamingKernel(hard_limit=0.3)
        session = kernel.stream_tokens(
            iter(["a", "b"]),
            coherence_callback=lambda _acc: 0.9,
            trace_callbacks=[_Explosive()],
        )
        assert not session.halted
        assert session.token_count == 2

    def test_no_callbacks_still_runs(self) -> None:
        """No-callback path is the zero-overhead default."""
        kernel = StreamingKernel(hard_limit=0.3)
        session = kernel.stream_tokens(
            iter(["a", "b"]),
            coherence_callback=lambda _acc: 0.9,
        )
        assert session.token_count == 2

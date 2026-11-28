# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Proxy Audit Log Tests
"""Multi-angle tests for proxy → audit log pipeline.

Covers: audit entry creation, entry fields (model, provider, score,
approved), audit disabled path, multiple requests, parametrised
on_fail modes, threshold effects on approval, and pipeline
performance documentation.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager, closing
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from httpx import ASGITransport

from director_ai.compliance.audit_log import AuditLog
from director_ai.proxy import create_proxy_app


def _upstream_transport(content: str = "The sky is blue.") -> httpx.MockTransport:
    """Return the deterministic upstream response for proxy requests."""

    async def _handler(request: httpx.Request) -> httpx.Response:
        """Answer the request with a compliant completion payload."""
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    },
                ],
            },
        )

    return httpx.MockTransport(_handler)


@asynccontextmanager
async def _make_app(
    *,
    audit_db: str | None = None,
    threshold: float = 0.3,
    on_fail: str = "warn",
) -> AsyncIterator[FastAPI]:
    """Own the running proxy and deliver its real ASGI shutdown."""
    app = create_proxy_app(
        threshold=threshold,
        upstream_url="http://fake-upstream",
        on_fail=on_fail,
        use_nli=False,
        allow_http_upstream=True,
        audit_db=audit_db,
        _transport=_upstream_transport(),
    )
    lifespans = AsyncExitStack()
    await lifespans.enter_async_context(app.router.lifespan_context(app))
    try:
        yield app
    finally:
        # ASGI shutdown is distinct from an exception in a request or assertion.
        await lifespans.aclose()


async def _post(
    app: FastAPI,
    content: str = "What color is the sky?",
    model: str = "gpt-4o-mini",
) -> httpx.Response:
    """Send a completion request through the actual ASGI transport."""
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        return await c.post(
            "/v1/chat/completions",
            json={"model": model, "messages": [{"role": "user", "content": content}]},
        )


# ── Audit entry creation ─────────────────────────────────────────


class TestAuditEntryCreation:
    """Proxy must create audit entries when audit_db configured."""

    @pytest.mark.asyncio
    async def test_creates_audit_entry(self, tmp_path: Path) -> None:
        """Persist one audit row for a real proxy completion."""
        db = str(tmp_path / "audit.db")
        async with _make_app(audit_db=db) as app:
            resp = await _post(app)
            assert resp.status_code == 200

        with closing(AuditLog(db)) as log:
            entries = log.query()
            assert len(entries) == 1

    @pytest.mark.asyncio
    async def test_entry_has_model(self, tmp_path: Path) -> None:
        """Retain the requested model in the durable audit row."""
        db = str(tmp_path / "audit.db")
        async with _make_app(audit_db=db) as app:
            await _post(app, model="gpt-4o-mini")

        with closing(AuditLog(db)) as log:
            entry = log.query()[0]
            assert entry.model == "gpt-4o-mini"

    @pytest.mark.asyncio
    async def test_entry_has_provider(self, tmp_path: Path) -> None:
        """Record the proxy as the completion provider."""
        db = str(tmp_path / "audit.db")
        async with _make_app(audit_db=db) as app:
            await _post(app)

        with closing(AuditLog(db)) as log:
            entry = log.query()[0]
            assert entry.provider == "proxy"

    @pytest.mark.asyncio
    async def test_entry_has_score(self, tmp_path: Path) -> None:
        """Persist the score recorded for the completion."""
        db = str(tmp_path / "audit.db")
        async with _make_app(audit_db=db) as app:
            await _post(app)

        with closing(AuditLog(db)) as log:
            entry = log.query()[0]
            assert entry.score > 0

    @pytest.mark.asyncio
    async def test_entry_approved_with_low_threshold(self, tmp_path: Path) -> None:
        """Persist the approval decision at a permissive threshold."""
        db = str(tmp_path / "audit.db")
        async with _make_app(audit_db=db, threshold=0.1) as app:
            await _post(app)

        with closing(AuditLog(db)) as log:
            entry = log.query()[0]
            assert entry.approved is True


# ── Audit disabled ───────────────────────────────────────────────


class TestAuditDisabled:
    """No audit entries when audit_db not configured."""

    @pytest.mark.asyncio
    async def test_no_audit_when_disabled(self) -> None:
        """Serve a completion when the audit store is disabled."""
        async with _make_app() as app:
            resp = await _post(app)
            assert resp.status_code == 200


# ── Multiple requests ────────────────────────────────────────────


class TestMultipleRequests:
    """Audit log must accumulate entries across requests."""

    @pytest.mark.asyncio
    async def test_multiple_entries(self, tmp_path: Path) -> None:
        """Accumulate multiple completions over one live proxy lifetime."""
        db = str(tmp_path / "audit.db")
        async with _make_app(audit_db=db) as app:
            for _ in range(3):
                await _post(app)

        with closing(AuditLog(db)) as log:
            entries = log.query()
            assert len(entries) == 3


# ── Parametrised on_fail modes ───────────────────────────────────


class TestAuditOnFailModes:
    """Audit must work with all on_fail modes."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("on_fail", ["warn", "reject"])
    async def test_audit_with_on_fail(self, tmp_path: Path, on_fail: str) -> None:
        """Record actual requests across the supported failure modes."""
        db = str(tmp_path / f"audit_{on_fail}.db")
        async with _make_app(audit_db=db, on_fail=on_fail) as app:
            await _post(app)

        with closing(AuditLog(db)) as log:
            entries = log.query()
            assert len(entries) >= 1


# ── Pipeline performance ─────────────────────────────────────────


class TestAuditPerformance:
    """Document proxy → audit pipeline characteristics."""

    @pytest.mark.asyncio
    async def test_audit_entry_has_all_fields(self, tmp_path: Path) -> None:
        """Persist all scored result fields used by audit readers."""
        db = str(tmp_path / "audit.db")
        async with _make_app(audit_db=db) as app:
            await _post(app)

        with closing(AuditLog(db)) as log:
            entry = log.query()[0]
            assert hasattr(entry, "model")
            assert hasattr(entry, "provider")
            assert hasattr(entry, "score")
            assert hasattr(entry, "approved")

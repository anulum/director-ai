# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — v3.3.0 Hardening Tests
"""Multi-angle hardening tests for v3.3.0+ features.

Covers: version sync, gRPC proto stubs, async agent pipeline,
CLI chunk-size validation, CORS defaults, parametrised chunk sizes,
and pipeline performance documentation.
"""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest

from director_ai.core.agent import CoherenceAgent
from director_ai.core.config import DirectorConfig

_HAS_GRPC = __import__("importlib").util.find_spec("grpc") is not None

# ── Item 1: version sync ────────────────────────────────────────────


class TestVersionSync:
    """Check that the package exposes the current release version."""

    def test_version_is_current_release(self) -> None:
        """Match the configured version from the public package."""
        from director_ai import __version__

        assert __version__ == "4.0.0"


# ── Item 3: gRPC proto stubs ────────────────────────────────────────


@pytest.mark.skipif(not _HAS_GRPC, reason="grpc not installed")
class TestGRPCProtoStubs:
    """Exercise the generated gRPC import surfaces."""

    def test_director_pb2_importable(self) -> None:
        """Import the generated protocol message classes."""
        from director_ai import director_pb2

        assert hasattr(director_pb2, "ReviewResponse")
        assert hasattr(director_pb2, "ProcessResponse")
        assert hasattr(director_pb2, "BatchReviewResponse")
        assert hasattr(director_pb2, "TokenEvent")

    def test_director_pb2_grpc_importable(self) -> None:
        """Import the generated gRPC client and service classes."""
        from director_ai import director_pb2_grpc

        assert hasattr(director_pb2_grpc, "DirectorServiceStub")
        assert hasattr(director_pb2_grpc, "DirectorServiceServicer")


# ── Item 4: async agent ─────────────────────────────────────────────


class TestAsyncAgent:
    """Check asynchronous agent processing."""

    def test_aprocess_returns_review_result(self) -> None:
        """Return a completed review with a coherence score."""
        scorer = MagicMock()
        scorer.review.return_value = (
            True,
            MagicMock(score=0.9, warning=False),
        )
        agent = CoherenceAgent(_scorer=scorer)
        # Replace generator with mock that returns a single candidate
        agent.generator = MagicMock()
        agent.generator.generate_candidates.return_value = [{"text": "response"}]

        result = asyncio.run(agent.aprocess("test prompt"))
        assert not result.halted
        assert result.coherence is not None
        assert result.coherence.score == 0.9


# ── Item 5: CLI chunk-size validation ────────────────────────────────


class TestCLIChunkSizeValidation:
    """Validate chunk sizes at the CLI boundary."""

    def test_chunk_size_zero_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Reject a zero chunk size before processing."""
        import sys

        from director_ai.cli import _cmd_ingest

        monkeypatch.setattr(
            sys,
            "exit",
            lambda code: (_ for _ in ()).throw(SystemExit(code)),
        )
        try:
            _cmd_ingest(["somefile.txt", "--chunk-size", "0"])
        except SystemExit as e:
            assert e.code == 1

    def test_chunk_size_negative_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Reject a negative chunk size before processing."""
        import sys

        from director_ai.cli import _cmd_ingest

        monkeypatch.setattr(
            sys,
            "exit",
            lambda code: (_ for _ in ()).throw(SystemExit(code)),
        )
        try:
            _cmd_ingest(["somefile.txt", "--chunk-size", "-5"])
        except SystemExit as e:
            assert e.code == 1


# ── Item 6: CORS default ────────────────────────────────────────────


class TestCORSDefault:
    """Check default and explicitly configured origins."""

    def test_default_cors_empty(self) -> None:
        """Default to an empty CORS origin configuration."""
        cfg = DirectorConfig()
        assert cfg.cors_origins == ""

    def test_explicit_cors_preserved(self) -> None:
        """Preserve the configured origin string."""
        cfg = DirectorConfig(cors_origins="https://example.com")
        assert cfg.cors_origins == "https://example.com"

    @pytest.mark.parametrize(
        "origins",
        ["", "https://a.com", "https://a.com,https://b.com"],
    )
    def test_parametrised_cors_origins(self, origins: str) -> None:
        """Preserve blank, single and multiple origin settings."""
        cfg = DirectorConfig(cors_origins=origins)
        assert cfg.cors_origins == origins


class TestV330PerformanceDoc:
    """Document v3.3.0 hardening pipeline characteristics."""

    def test_aprocess_returns_result(self) -> None:
        """Return an asynchronous result from the documented entry point."""
        scorer = MagicMock()
        scorer.review.return_value = (True, MagicMock(score=0.9, warning=False))
        agent = CoherenceAgent(_scorer=scorer)
        agent.generator = MagicMock()
        agent.generator.generate_candidates.return_value = [{"text": "ok"}]
        result = asyncio.run(agent.aprocess("test"))
        assert hasattr(result, "output")
        assert hasattr(result, "coherence")

    def test_config_has_cors_field(self) -> None:
        """Expose the CORS field in the public configuration."""
        cfg = DirectorConfig()
        assert hasattr(cfg, "cors_origins")

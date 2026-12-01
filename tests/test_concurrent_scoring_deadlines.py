# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Concurrent prompt execution, result handling and deadlines
"""Verify concurrent prompt execution, result handling and deadlines."""

from __future__ import annotations

from importlib import import_module

import pytest


class TestBatchTimeout:
    """Verify batch respects item_timeout."""

    def test_batch_has_timeout_handling(self) -> None:
        """Expose concurrent scoring and timeouts through either import path."""
        from director_ai.core.agent import CoherenceAgent
        from director_ai.core.runtime.batch import BatchProcessor

        assert import_module("director_ai.core.batch").BatchProcessor is BatchProcessor
        agent = CoherenceAgent()
        processor = BatchProcessor(agent, max_concurrency=2, item_timeout=60.0)
        result = processor.process_batch(["Q1", "Q2"])
        assert result.total == 2
        assert result.succeeded == 2

    def test_sync_batch_timeout_field(self) -> None:
        """Retain the timeout option on the synchronous runner."""
        from director_ai.core.agent import CoherenceAgent
        from director_ai.core.runtime.batch import BatchProcessor

        agent = CoherenceAgent()
        processor = BatchProcessor(agent, item_timeout=30.0)
        assert processor.item_timeout == 30.0


class TestConcurrentPromptLoop:
    """Batch async should use get_running_loop (not deprecated get_event_loop)."""

    def test_process_batch_runs(self) -> None:
        """Score the supplied prompt on the active event loop."""
        from unittest.mock import MagicMock

        from director_ai.core.runtime.batch import BatchProcessor
        from director_ai.core.types import CoherenceScore, ReviewResult

        mock_backend = MagicMock()
        mock_backend.process.return_value = ReviewResult(
            output="ok",
            halted=False,
            candidates_evaluated=1,
            coherence=CoherenceScore(
                score=0.9,
                approved=True,
                h_logical=0.05,
                h_factual=0.05,
            ),
        )
        proc = BatchProcessor(mock_backend)
        batch_result = proc.process_batch(["test"])
        assert len(batch_result.results) == 1


class TestUnavailableCoherence:
    """Batch _process_one should not crash when coherence is None."""

    def test_process_one_none_coherence(self) -> None:
        """Handle a result without a coherence assessment."""
        from unittest.mock import MagicMock

        from director_ai.core.runtime.batch import BatchProcessor
        from director_ai.core.types import ReviewResult

        mock_backend = MagicMock()
        mock_backend.process.return_value = ReviewResult(
            output="test",
            halted=True,
            candidates_evaluated=1,
            coherence=None,
        )
        proc = BatchProcessor(mock_backend)
        result = proc._process_one(0, "test")
        assert result.halted is True
        assert result.coherence is None


class TestConcurrentExecutionConfiguration:
    """BatchProcessor should reject invalid item_timeout."""

    def test_negative_timeout_rejected(self) -> None:
        """Reject negative concurrent scoring timeouts."""
        from unittest.mock import MagicMock

        from director_ai.core.runtime.batch import BatchProcessor

        with pytest.raises(ValueError, match="item_timeout"):
            BatchProcessor(MagicMock(), item_timeout=-1)

    def test_zero_timeout_rejected(self) -> None:
        """Reject a concurrent scoring timeout of zero."""
        from unittest.mock import MagicMock

        from director_ai.core.runtime.batch import BatchProcessor

        with pytest.raises(ValueError, match="item_timeout"):
            BatchProcessor(MagicMock(), item_timeout=0)

    def test_valid_timeout_accepted(self) -> None:
        """Retain the explicitly configured positive timeout."""
        from unittest.mock import MagicMock

        from director_ai.core.runtime.batch import BatchProcessor

        proc = BatchProcessor(MagicMock(), item_timeout=30.0)
        assert proc.item_timeout == 30.0

    def test_negative_concurrency_rejected(self) -> None:
        """Reject negative scoring concurrency."""
        from unittest.mock import MagicMock

        from director_ai.core.runtime.batch import BatchProcessor

        with pytest.raises(ValueError, match="max_concurrency"):
            BatchProcessor(MagicMock(), max_concurrency=0)

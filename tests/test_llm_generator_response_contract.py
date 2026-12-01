# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Completion return shapes and handling of remote client errors
"""Verify completion return shapes and handling of remote client errors."""

from __future__ import annotations


class TestLongProviderErrorResponse:
    """LLMGenerator error log should truncate long responses."""

    def test_long_error_response_does_not_crash(self) -> None:
        """Handle a long provider error response within the error boundary."""
        from unittest.mock import MagicMock, patch

        from director_ai.core.actor import LLMGenerator

        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_resp.text = "X" * 10_000
        with patch("director_ai.core.actor.requests.post", return_value=mock_resp):
            gen = LLMGenerator(api_url="http://localhost:8080/completion")
            candidates = gen.generate_candidates("test", n=1)
        assert len(candidates) == 1
        assert "Error" in candidates[0]["text"]


class TestProviderConnectionFailures:
    """LLMGenerator should distinguish timeout from connection errors."""

    def test_timeout_error_handled(self) -> None:
        """Handle a timeout reported by the completion client."""
        from unittest.mock import patch

        import requests.exceptions

        from director_ai.core.actor import LLMGenerator

        gen = LLMGenerator(api_url="http://localhost:8080/completion")
        with patch(
            "director_ai.core.actor.requests.post",
            side_effect=requests.exceptions.Timeout("timed out"),
        ):
            candidates = gen.generate_candidates("test", n=1)
        assert len(candidates) == 1
        assert "Error" in candidates[0]["text"]

    def test_connection_error_handled(self) -> None:
        """Handle a failed connection to the completion provider."""
        from unittest.mock import patch

        from director_ai.core.actor import LLMGenerator

        gen = LLMGenerator(api_url="http://localhost:8080/completion")
        with patch(
            "director_ai.core.actor.requests.post",
            side_effect=ConnectionError("refused"),
        ):
            candidates = gen.generate_candidates("test", n=1)
        assert len(candidates) == 1
        assert "Error" in candidates[0]["text"]


class TestGeneratorReturnTypes:
    """Generators should have return type annotations."""

    def test_mock_generator_return_type(self) -> None:
        """Keep the declared mock generator result type inspectable."""
        from director_ai.core.actor import MockGenerator

        hints = MockGenerator.generate_candidates.__annotations__
        assert "return" in hints

    def test_llm_generator_return_type(self) -> None:
        """Keep the declared completion result type inspectable."""
        from director_ai.core.actor import LLMGenerator

        hints = LLMGenerator.generate_candidates.__annotations__
        assert "return" in hints

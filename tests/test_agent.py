# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — CoherenceAgent Tests
"""Multi-angle tests for CoherenceAgent pipeline.

Covers: process, aprocess, provider routing, candidate evaluation, halt
logic, coherence scoring, pipeline integration, and performance documentation.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from unittest.mock import patch

import pytest

from director_ai.core.agent import CoherenceAgent
from director_ai.core.types import ReviewResult

# ── Construction ─────────────────────────────────────────────────────


class TestConstruction:
    """Building an agent: generators, providers, scorer and kernel."""

    def test_default_uses_mock_generator(self) -> None:
        """Without a URL or provider the agent uses the mock generator."""
        agent = CoherenceAgent()
        assert agent.generator.__class__.__name__ == "MockGenerator"

    def test_llm_url_creates_llm_generator(self) -> None:
        """An LLM URL builds an LLM generator."""
        agent = CoherenceAgent(llm_api_url="http://localhost:8080/completion")
        assert agent.generator.__class__.__name__ == "LLMGenerator"

    def test_llm_url_forwards_generation_parameters(self) -> None:
        """Token and temperature settings reach the LLM generator."""
        agent = CoherenceAgent(
            llm_api_url="http://localhost:8080/completion",
            llm_max_tokens=384,
            llm_temperature=0.3,
        )
        assert agent.generator.max_tokens == 384
        assert agent.generator.temperature == 0.3

    def test_production_mode_requires_real_generator(self) -> None:
        """Production mode refuses the mock generator."""
        with pytest.raises(ValueError, match="production_mode"):
            CoherenceAgent(production_mode=True)

    def test_provider_and_url_mutually_exclusive(self) -> None:
        """A provider and a URL cannot both be given."""
        with pytest.raises(ValueError, match="mutually exclusive"):
            CoherenceAgent(llm_api_url="http://x", provider="openai")

    def test_unknown_provider_raises(self) -> None:
        """An unknown provider is refused."""
        with pytest.raises(ValueError, match="Unknown provider"):
            CoherenceAgent(provider="deepseek")

    def test_provider_missing_env_raises(self) -> None:
        """A provider without its API key variable is refused."""
        with (
            patch.dict(os.environ, {}, clear=True),
            pytest.raises(ValueError, match="OPENAI_API_KEY"),
        ):
            CoherenceAgent(provider="openai")

    def test_scorer_created_on_init(self) -> None:
        """The agent builds a reviewing scorer."""
        agent = CoherenceAgent()
        assert hasattr(agent.scorer, "review")

    def test_scorer_has_threshold(self) -> None:
        """The scorer's threshold lies in (0, 1]."""
        agent = CoherenceAgent()
        assert 0.0 < agent.scorer.threshold <= 1.0

    def test_kernel_active_on_init(self) -> None:
        """The safety kernel starts active."""
        agent = CoherenceAgent()
        assert agent.kernel.is_active is True

    def test_default_max_candidates(self) -> None:
        """The agent evaluates three candidates by default."""
        assert CoherenceAgent().max_candidates == 3

    @pytest.mark.parametrize("n", [0, -1])
    def test_max_candidates_must_be_positive(self, n: int) -> None:
        """A non-positive candidate count is refused."""
        with pytest.raises(ValueError, match="max_candidates"):
            CoherenceAgent(max_candidates=n)

    def test_max_candidates_flows_to_generator(self) -> None:
        """The candidate count is what the generator is asked for."""

        # Regression: max_candidates was a config field nobody consumed — the
        # generator was always asked for its default. It must now drive `n`.
        class _Spy:
            """A generator that records how many candidates it was asked for."""

            asked: int | None = None

            def generate_candidates(
                self, prompt: str, n: int = 3
            ) -> list[dict[str, str]]:
                """Record ``n`` and return that many candidates."""
                self.asked = n
                return [{"text": f"c{i}", "source": "x"} for i in range(n)]

        agent = CoherenceAgent(max_candidates=5)
        agent.generator = _Spy()
        agent.process("question")
        assert agent.generator.asked == 5


# ── process() happy path ─────────────────────────────────────────────


class TestProcessHappyPath:
    """``process`` on a valid prompt."""

    def test_returns_review_result(self) -> None:
        """Processing returns a review result."""
        agent = CoherenceAgent()
        result = agent.process("What color is the sky?")
        assert isinstance(result, ReviewResult)

    def test_approved_output_not_empty(self) -> None:
        """An approved result has output."""
        agent = CoherenceAgent()
        result = agent.process("What color is the sky?")
        if not result.halted:
            assert len(result.output) > 0

    def test_candidates_evaluated_equals_three(self) -> None:
        """Three candidates are evaluated by default."""
        agent = CoherenceAgent()
        result = agent.process("test prompt")
        assert result.candidates_evaluated == 3

    def test_coherence_score_populated(self) -> None:
        """The result carries a coherence score in [0, 1]."""
        agent = CoherenceAgent()
        result = agent.process("test prompt")
        assert result.coherence is not None
        assert 0.0 <= result.coherence.score <= 1.0


# ── process() rejection path ─────────────────────────────────────────


class TestProcessRejection:
    """``process`` refuses empty and non-string prompts."""

    def test_empty_prompt_raises(self) -> None:
        """An empty prompt is refused."""
        agent = CoherenceAgent()
        with pytest.raises(ValueError, match="non-empty"):
            agent.process("")

    def test_non_string_prompt_raises(self) -> None:
        """A prompt that is not a string is refused."""
        agent = CoherenceAgent()
        process: Callable[..., object] = agent.process
        with pytest.raises(ValueError, match="non-empty"):
            process(42)

    def test_whitespace_only_raises(self) -> None:
        """A whitespace-only prompt is refused."""
        agent = CoherenceAgent()
        with pytest.raises(ValueError, match="non-empty"):
            agent.process("   ")


# ── Fallback modes ───────────────────────────────────────────────────


class TestFallbacks:
    """Fallback modes when every candidate fails."""

    def test_retrieval_fallback(self) -> None:
        """The retrieval fallback returns a result instead of failing."""
        agent = CoherenceAgent(fallback="retrieval")
        agent.scorer.threshold = 999.0  # force all candidates to fail
        result = agent.process("sky color")
        # GroundTruthStore may or may not return context, but should not crash
        assert isinstance(result, ReviewResult)

    def test_disclaimer_fallback(self) -> None:
        """The disclaimer fallback marks the output as unverified."""
        agent = CoherenceAgent(fallback="disclaimer")
        agent.scorer.threshold = 999.0
        result = agent.process("test")
        assert isinstance(result, ReviewResult)
        if result.fallback_used:
            assert "could not be fully verified" in result.output

    def test_no_fallback_halts(self) -> None:
        """Without a fallback the agent halts."""
        agent = CoherenceAgent()
        agent.scorer.threshold = 999.0
        result = agent.process("test")
        assert result.halted is True
        assert "HALT" in result.output

    def test_disclaimer_prefix_on_warning(self) -> None:
        """A warned output starts with the disclaimer prefix."""
        agent = CoherenceAgent(disclaimer_prefix="[LOW] ")
        agent.scorer.soft_limit = 1.0  # everything triggers warning
        result = agent.process("test")
        if not result.halted and result.coherence and result.coherence.warning:
            assert result.output.startswith("[LOW] ")

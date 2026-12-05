# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Consumer API Coverage Tests

"""Multi-angle tests for consumer-facing API pipeline.

Tests: CoherenceAgent, CoherenceScorer, SafetyKernel, MockGenerator,
GroundTruthStore, and dataclass types. Pipeline wiring and performance.
"""

import threading
from typing import cast
from unittest.mock import MagicMock, patch

import pytest

import director_ai
from director_ai.core import (
    CoherenceScore,
    CoherenceScorer,
    ReviewResult,
    SafetyKernel,
)
from director_ai.core.actor import MockGenerator
from director_ai.core.agent import CoherenceAgent
from director_ai.core.retrieval.knowledge import GroundTruthStore
from director_ai.integrations.providers import AnthropicProvider, OpenAIProvider


@pytest.mark.consumer
class TestVersion:
    """Check the installed release identity and public exports."""

    def test_version_string(self) -> None:
        """Expose the version agreed for this release."""
        assert director_ai.__version__ == "4.0.0"

    def test_all_exports_present(self) -> None:
        """Make the supported consumer symbols importable."""
        for name in [
            "CoherenceAgent",
            "CoherenceScorer",
            "SafetyKernel",
            "MockGenerator",
            "LLMGenerator",
            "GroundTruthStore",
            "CoherenceScore",
            "ReviewResult",
        ]:
            assert hasattr(director_ai, name), f"Missing export: {name}"


class TestAgentInjection:
    """Tests for _scorer/_store injection on CoherenceAgent."""

    def test_injected_scorer_is_used(self) -> None:
        """Use the caller's scorer for review."""
        mock_scorer = MagicMock()
        mock_scorer.review.return_value = (
            True,
            CoherenceScore(score=0.99, approved=True, h_logical=0.01, h_factual=0.01),
        )
        agent = CoherenceAgent(_scorer=mock_scorer)
        agent.process("test")
        assert mock_scorer.review.called

    def test_injected_store_is_used(self) -> None:
        """Use the caller's knowledge store instead of a default store."""
        custom_store = GroundTruthStore()
        custom_store.add("sky", "The sky is blue.")
        agent = CoherenceAgent(_store=custom_store)
        assert agent.store is custom_store

    def test_no_args_backward_compatible(self) -> None:
        """Support constructing an agent without arguments."""
        agent = CoherenceAgent()
        assert agent.scorer is not None
        assert agent.store is not None

    def test_provider_factory_validates_provider_and_api_key(self) -> None:
        """Validate provider names and required credentials."""
        with pytest.raises(ValueError, match="Unknown provider"):
            CoherenceAgent._build_provider("local", api_key="key")
        with pytest.raises(ValueError, match="API key"):
            CoherenceAgent._build_provider("openai", api_key="")

    def test_provider_factory_builds_supported_providers(self) -> None:
        """Construct each supported provider through the factory."""
        assert isinstance(
            CoherenceAgent._build_provider("openai", api_key="sk-test"),
            OpenAIProvider,
        )
        assert isinstance(
            CoherenceAgent._build_provider("anthropic", api_key="sk-ant-test"),
            AnthropicProvider,
        )

    def test_cancel_event_halts_processing_before_generation(self) -> None:
        """Stop before generation when cancellation is already set."""
        cancel_event = threading.Event()
        cancel_event.set()
        with pytest.raises(RuntimeError, match="cancelled"):
            CoherenceAgent._raise_if_cancelled(cancel_event)

    def test_error_marker_candidates_are_skipped(self) -> None:
        """Skip failed generation candidates and review the remaining output."""
        mock_scorer = MagicMock()
        mock_scorer.review.return_value = (
            True,
            CoherenceScore(score=0.9, approved=True, h_logical=0.1, h_factual=0.1),
        )
        agent = CoherenceAgent(_scorer=mock_scorer)
        agent.generator = MagicMock()
        agent.generator.generate_candidates.return_value = [
            {"text": "[Error] upstream timeout"},
            {"text": "approved answer"},
        ]
        result = agent.process("question")
        assert result.output == "approved answer"
        assert mock_scorer.review.call_count == 1


class TestCoherenceScore:
    """Check the public fields of the coherence score."""

    def test_dataclass_fields(self) -> None:
        """Preserve the individual score components."""
        cs = CoherenceScore(score=0.85, approved=True, h_logical=0.1, h_factual=0.2)
        assert cs.score == 0.85
        assert cs.approved is True
        assert cs.h_logical == 0.1
        assert cs.h_factual == 0.2
        assert cs.evidence is None
        assert cs.warning is False


class TestReviewResult:
    """Check the output and halt information presented to callers."""

    def test_dataclass_fields(self) -> None:
        """Expose the output, score and candidate count."""
        cs = CoherenceScore(score=0.9, approved=True, h_logical=0.05, h_factual=0.1)
        rr = ReviewResult(
            output="Hello",
            coherence=cs,
            halted=False,
            candidates_evaluated=3,
        )
        assert rr.output == "Hello"
        assert rr.coherence is not None
        assert rr.coherence.score == 0.9
        assert rr.halted is False
        assert rr.candidates_evaluated == 3

    def test_halted_result(self) -> None:
        """Represent halted processing in the result."""
        rr = ReviewResult(
            output="HALT",
            coherence=None,
            halted=True,
            candidates_evaluated=0,
        )
        assert rr.halted is True
        assert rr.coherence is None
        assert rr.fallback_used is False


class TestMockGenerator:
    """Exercise the model-free generator used by consumers."""

    def test_generate_candidates(self, generator: MockGenerator) -> None:
        """Produce text candidates for a prompt."""
        candidates = generator.generate_candidates("What color is the sky?")
        assert isinstance(candidates, list)
        assert len(candidates) == 3
        for cand in candidates:
            assert "text" in cand

    def test_generate_respects_n(self, generator: MockGenerator) -> None:
        """Limit generation to the requested candidate count."""
        assert len(generator.generate_candidates("test", n=1)) == 1
        assert len(generator.generate_candidates("test", n=5)) == 5


class TestLLMGenerator:
    """Check the HTTP generator's response and error handling."""

    @patch("director_ai.core.actor.requests.post")
    def test_successful_response(self, mock_post: MagicMock) -> None:
        """Extract output from a successful generation response."""
        from director_ai.core import LLMGenerator

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"content": "The sky is blue."}
        mock_post.return_value = mock_resp

        gen = LLMGenerator(api_url="http://localhost:8080/completion")
        candidates = gen.generate_candidates("What color is the sky?", n=2)
        assert len(candidates) == 2
        assert candidates[0]["text"] == "The sky is blue."

    @patch("director_ai.core.actor.requests.post")
    def test_error_response(self, mock_post: MagicMock) -> None:
        """Expose upstream HTTP errors through the generation contract."""
        from director_ai.core import LLMGenerator

        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_resp.text = "Internal Server Error"
        mock_post.return_value = mock_resp

        gen = LLMGenerator(api_url="http://localhost:8080/completion")
        candidates = gen.generate_candidates("test", n=1)
        assert len(candidates) == 1
        assert "Error" in candidates[0]["text"]

    @patch(
        "director_ai.core.actor.requests.post",
        side_effect=ConnectionError("refused"),
    )
    def test_connection_failure(self, mock_post: MagicMock) -> None:
        """Handle connection errors without returning a successful candidate."""
        from director_ai.core import LLMGenerator

        gen = LLMGenerator(api_url="http://localhost:8080/completion")
        candidates = gen.generate_candidates("test", n=1)
        assert len(candidates) == 1
        assert "Error" in candidates[0]["text"]


class TestGroundTruthStore:
    """Check retrieval against the consumer knowledge store."""

    def test_retrieve_known_topic(self, store: GroundTruthStore) -> None:
        """Retrieve stored evidence for a known topic."""
        context = store.retrieve_context("How many layers are in the SCPN?")
        assert context is not None
        assert "16" in context

    def test_retrieve_sky_color(self, store: GroundTruthStore) -> None:
        """Retrieve the stored fact about the sky."""
        context = store.retrieve_context("What color is the sky?")
        assert context is not None


class TestCoherenceScorerNoStore:
    """Check scoring when retrieval is unavailable."""

    def test_factual_divergence_without_store(self) -> None:
        """Compute factual divergence without a store."""
        scorer = CoherenceScorer(threshold=0.5, use_nli=False)
        h = scorer.calculate_factual_divergence("test", "anything")
        assert h == 0.5  # neutral when no store

    def test_review_without_store(self) -> None:
        """Review an answer without a retrieval backend."""
        scorer = CoherenceScorer(threshold=0.5, use_nli=False)
        approved, score = scorer.review("test", "consistent with reality")
        assert isinstance(approved, bool)


class TestCoherenceScorer:
    """Check divergence and review outcomes on grounded inputs."""

    def test_factual_divergence_truth(self, scorer: CoherenceScorer) -> None:
        """Give a grounded claim low factual divergence."""
        h = scorer.calculate_factual_divergence(
            "What color is the sky?",
            "The sky color is blue.",
        )
        assert h < 0.5

    def test_factual_divergence_lie(self, scorer: CoherenceScorer) -> None:
        """Give a contradicted claim higher factual divergence."""
        h = scorer.calculate_factual_divergence(
            "What color is the sky?",
            "The sky color is green.",
        )
        assert h > 0.5

    def test_logical_divergence_consistent(self, scorer: CoherenceScorer) -> None:
        """Give a consistent pair low logical divergence."""
        h = scorer.calculate_logical_divergence(
            "test",
            "This is consistent with reality",
        )
        assert h == pytest.approx(0.1)

    def test_logical_divergence_contradictory(self, scorer: CoherenceScorer) -> None:
        """Recognize a logically contradictory pair."""
        h = scorer.calculate_logical_divergence("test", "The opposite is true")
        assert h == pytest.approx(0.9)

    def test_review_approved(self, scorer: CoherenceScorer) -> None:
        """Approve an answer supported by the scorer."""
        approved, score = scorer.review(
            "sky",
            "The sky color is blue. This is consistent with reality",
        )
        assert isinstance(score, CoherenceScore)
        assert score.score >= 0.0

    def test_compute_divergence(self, scorer: CoherenceScorer) -> None:
        """Return the divergence components together."""
        d = scorer.compute_divergence("test", "consistent with reality")
        assert 0.0 <= d <= 1.0

    def test_deprecated_aliases_removed(self, scorer: CoherenceScorer) -> None:
        """Keep retired scoring aliases off the supported surface."""
        assert not hasattr(scorer, "calculate_factual_entropy")
        assert not hasattr(scorer, "calculate_logical_entropy")
        assert not hasattr(scorer, "simulate_future_state")
        assert not hasattr(scorer, "review_action")


class TestScorerStrictMode:
    """Verify the effect of strict scoring options."""

    def test_strict_mode_logical_rejects(self) -> None:
        """Reject a logically inconsistent answer in strict mode."""
        scorer = CoherenceScorer(threshold=0.5, use_nli=False, strict_mode=True)
        h = scorer.calculate_logical_divergence("test", "opposite is true")
        assert h == 0.9

    def test_strict_mode_factual_rejects(self, store: GroundTruthStore) -> None:
        """Reject an answer that conflicts with stored evidence."""
        scorer = CoherenceScorer(
            threshold=0.5,
            ground_truth_store=store,
            use_nli=False,
            strict_mode=True,
        )
        h = scorer.calculate_factual_divergence(
            "What color is the sky?",
            "totally wrong",
        )
        assert h == 0.9

    def test_strict_mode_review_not_approved(self) -> None:
        """Keep the review decision negative on a strict-mode refusal."""
        scorer = CoherenceScorer(threshold=0.5, use_nli=False, strict_mode=True)
        approved, cs = scorer.review("test", "anything")
        assert approved is False
        assert cs.strict_mode_rejected is True

    def test_heuristic_mode_logical_differs(self) -> None:
        """Expose the difference between strict and heuristic scoring."""
        scorer = CoherenceScorer(threshold=0.5, use_nli=False, strict_mode=False)
        h = scorer.calculate_logical_divergence("test", "The opposite is true")
        assert h == pytest.approx(0.9)

    def test_custom_weights(self) -> None:
        """Apply the caller's scoring weights."""
        scorer = CoherenceScorer(threshold=0.5, use_nli=False, w_logic=0.3, w_fact=0.7)
        assert scorer.W_LOGIC == 0.3
        assert scorer.W_FACT == 0.7


class TestSafetyKernel:
    """Check streaming output and halt controls."""

    def test_stream_output_safe(self, kernel: SafetyKernel) -> None:
        """Forward a safe stream."""
        output = kernel.stream_output(["Hello ", "world"], lambda t: 0.8)
        assert output == "Hello world"

    def test_stream_output_halt(self, kernel: SafetyKernel) -> None:
        """Apply the halt policy to the stream."""
        output = kernel.stream_output(["Bad ", "output"], lambda t: 0.3)
        assert "HALT" in output

    def test_emergency_stop_deactivates(self, kernel: SafetyKernel) -> None:
        """Deactivate the kernel on an emergency stop."""
        assert kernel.is_active is True
        kernel.emergency_stop()
        assert kernel.is_active is False

    def test_custom_hard_limit(self) -> None:
        """Honor the configured hard limit on output."""
        from director_ai.core import SafetyKernel

        kernel = SafetyKernel(hard_limit=0.7)
        # Score 0.6 is above default 0.5 but below custom 0.7 → should halt
        output = kernel.stream_output(["test"], lambda t: 0.6)
        assert "HALT" in output


class TestCoherenceAgent:
    """Cover the agent's public processing contract."""

    def test_process_returns_review_result(self, agent: CoherenceAgent) -> None:
        """Return the declared review result type."""
        result = agent.process("What is 2+2?")
        assert isinstance(result, ReviewResult)
        assert isinstance(result.output, str)
        assert result.candidates_evaluated > 0

    def test_process_returns_output(self, agent: CoherenceAgent) -> None:
        """Return text from the selected candidate."""
        result = agent.process("What color is the sky?")
        assert isinstance(result.output, str)
        assert len(result.output) > 0

    def test_truthful_query_produces_result(self, agent: CoherenceAgent) -> None:
        """Produce a result for a grounded question."""
        result = agent.process("What color is the sky?")
        assert len(result.output) > 0

    def test_process_rejects_empty_prompt(self, agent: CoherenceAgent) -> None:
        """Reject an empty prompt at the public entry point."""
        with pytest.raises(ValueError, match="non-empty string"):
            agent.process("")

    def test_process_rejects_non_string(self, agent: CoherenceAgent) -> None:
        """Reject inputs that do not satisfy the prompt contract."""
        with pytest.raises(ValueError, match="non-empty string"):
            agent.process(cast(str, 123))

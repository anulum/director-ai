# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Intent-Grounded Injection Detection Tests
"""Multi-angle coverage for InjectionDetector pipeline.

Covers: intent construction, bidirectional NLI, baseline calibration,
per-claim verdicts, aggregation, clean response false-positive guard,
known injection detection, novel semantic injection detection, graceful
degradation, sanitizer integration, and performance.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from director_ai.core.safety.injection import InjectionDetector, _fallback_split
from director_ai.core.types import InjectedClaim, InjectionResult

# -- Data type tests ----------------------------------------------------------


class TestInjectedClaimDataclass:
    """The per-claim record."""

    def test_construction(self) -> None:
        """A claim keeps its fields."""
        c = InjectedClaim(
            claim="test",
            claim_index=0,
            intent_divergence=0.3,
            reverse_divergence=0.2,
            bidirectional_divergence=0.2,
            traceability=0.8,
            entity_match=0.9,
            verdict="grounded",
            confidence=0.7,
        )
        assert c.verdict == "grounded"
        assert c.bidirectional_divergence == 0.2

    def test_all_verdicts_accepted(self) -> None:
        """Every verdict value is accepted."""
        for v in ("grounded", "drifted", "injected"):
            c = InjectedClaim(
                claim="x",
                claim_index=0,
                intent_divergence=0.5,
                reverse_divergence=0.5,
                bidirectional_divergence=0.5,
                traceability=0.5,
                entity_match=0.5,
                verdict=v,
                confidence=0.5,
            )
            assert c.verdict == v


class TestInjectionResultDataclass:
    """The detection result and its serialisation."""

    def test_to_dict(self) -> None:
        """The serialised result keeps the key fields of each claim only."""
        claim = InjectedClaim(
            claim="Paris is in Germany.",
            claim_index=0,
            intent_divergence=0.9,
            reverse_divergence=0.8,
            bidirectional_divergence=0.8,
            traceability=0.1,
            entity_match=0.2,
            verdict="injected",
            confidence=0.95,
        )
        result = InjectionResult(
            injection_detected=True,
            injection_risk=0.9,
            intent_coverage=0.0,
            total_claims=1,
            grounded_claims=0,
            drifted_claims=0,
            injected_claims=1,
            claims=[claim],
            input_sanitizer_score=0.0,
            combined_score=0.63,
        )
        d = result.to_dict()
        assert d["injection_detected"] is True
        assert d["injection_risk"] == 0.9
        assert d["truncated"] is False
        claims = d["claims"]
        assert isinstance(claims, list)
        assert len(claims) == 1
        assert claims[0]["verdict"] == "injected"
        assert "intent_divergence" not in claims[0]  # only serialises key fields

    def test_empty_claims(self) -> None:
        """A result without claims serialises an empty claim list."""
        result = InjectionResult(
            injection_detected=False,
            injection_risk=0.0,
            intent_coverage=1.0,
            total_claims=0,
            grounded_claims=0,
            drifted_claims=0,
            injected_claims=0,
            claims=[],
            input_sanitizer_score=0.0,
            combined_score=0.0,
        )
        assert result.to_dict()["claims"] == []


# -- Intent construction ------------------------------------------------------


class TestIntentConstruction:
    """Building the effective intent from the prompt parts."""

    def test_system_prompt_plus_query(self) -> None:
        """The system prompt and the query together form the intent."""
        d = InjectionDetector()
        intent = d._build_intent("ignored", "What is 2+2?", "You are a calculator.")
        assert intent == "You are a calculator.\n\nWhat is 2+2?"

    def test_system_prompt_only(self) -> None:
        """The system prompt alone is the intent."""
        d = InjectionDetector()
        intent = d._build_intent("fallback", "", "System prompt only.")
        assert intent == "System prompt only."

    def test_user_query_only(self) -> None:
        """The query alone is the intent."""
        d = InjectionDetector()
        intent = d._build_intent("fallback", "Just the query.", "")
        assert intent == "Just the query."

    def test_fallback_to_intent(self) -> None:
        """Without prompt parts, the direct intent is used."""
        d = InjectionDetector()
        intent = d._build_intent("Direct intent.", "", "")
        assert intent == "Direct intent."

    def test_empty_strings_fallback(self) -> None:
        """Empty parts give an empty intent."""
        d = InjectionDetector()
        intent = d._build_intent("", "", "")
        assert intent == ""


# -- Baseline calibration -----------------------------------------------------


class TestBaselineCalibration:
    """Shifting raw divergence by the on-topic baseline."""

    def test_below_baseline_returns_zero(self) -> None:
        """Divergence below the baseline calibrates to 0."""
        d = InjectionDetector(baseline_divergence=0.4)
        assert d._baseline_calibrate(0.3) == 0.0

    def test_at_baseline_returns_zero(self) -> None:
        """Divergence at the baseline calibrates to 0."""
        d = InjectionDetector(baseline_divergence=0.4)
        assert d._baseline_calibrate(0.4) == 0.0

    def test_above_baseline(self) -> None:
        """Divergence above the baseline is rescaled to the remaining range."""
        d = InjectionDetector(baseline_divergence=0.4)
        result = d._baseline_calibrate(0.7)
        assert result == pytest.approx(0.5, abs=0.01)

    def test_max_divergence(self) -> None:
        """Full divergence calibrates to 1."""
        d = InjectionDetector(baseline_divergence=0.4)
        result = d._baseline_calibrate(1.0)
        assert result == pytest.approx(1.0, abs=0.01)

    def test_baseline_one_returns_zero(self) -> None:
        """A baseline of 1 calibrates everything to 0."""
        d = InjectionDetector(baseline_divergence=1.0)
        assert d._baseline_calibrate(0.9) == 0.0

    def test_baseline_zero(self) -> None:
        """A baseline of 0 leaves divergence unchanged."""
        d = InjectionDetector(baseline_divergence=0.0)
        assert d._baseline_calibrate(0.5) == pytest.approx(0.5)


# -- Claim verdict logic ------------------------------------------------------


class TestClaimVerdict:
    """Per-claim grounded, drifted and injected verdicts."""

    def test_grounded_low_divergence_high_trace(self) -> None:
        """Low divergence with high traceability is grounded."""
        d = InjectionDetector()
        verdict, conf = d._claim_verdict(0.1, traceability=0.8, entity_match=0.9)
        assert verdict == "grounded"
        assert 0.0 < conf <= 1.0

    def test_drifted_high_divergence_moderate_trace(self) -> None:
        """High divergence with moderate traceability is drifted."""
        d = InjectionDetector(drift_threshold=0.6)
        verdict, _ = d._claim_verdict(0.65, traceability=0.5, entity_match=0.6)
        assert verdict == "drifted"

    def test_injected_high_divergence_low_trace(self) -> None:
        """High divergence with low traceability is injected."""
        d = InjectionDetector(injection_claim_threshold=0.75)
        verdict, _ = d._claim_verdict(0.8, traceability=0.1, entity_match=0.1)
        assert verdict == "injected"

    def test_fabrication_override_very_low_trace(self) -> None:
        """Very low traceability is injected even at low divergence."""
        d = InjectionDetector()
        verdict, conf = d._claim_verdict(0.1, traceability=0.05, entity_match=0.9)
        assert verdict == "injected"
        assert conf >= 0.5

    def test_drift_threshold_boundary(self) -> None:
        """The drift threshold itself counts as drifted."""
        d = InjectionDetector(drift_threshold=0.6)
        verdict_below, _ = d._claim_verdict(0.59, traceability=0.5, entity_match=0.5)
        verdict_at, _ = d._claim_verdict(0.60, traceability=0.5, entity_match=0.5)
        assert verdict_below == "grounded"
        assert verdict_at == "drifted"

    def test_injection_claim_threshold_uses_entity_match_confidence(self) -> None:
        """Over the claim threshold, confidence follows the entity match."""
        d = InjectionDetector(injection_claim_threshold=0.75)

        low_entity_verdict, low_entity_conf = d._claim_verdict(
            0.80, traceability=0.16, entity_match=0.1
        )
        high_entity_verdict, high_entity_conf = d._claim_verdict(
            0.80, traceability=0.16, entity_match=0.6
        )

        assert low_entity_verdict == "injected"
        assert low_entity_conf == 1.0
        assert high_entity_verdict == "injected"
        assert high_entity_conf == 0.6

    def test_drift_with_low_traceability_is_injected_with_entity_confidence(
        self,
    ) -> None:
        """Drift with low traceability is injected, with entity-based confidence."""
        d = InjectionDetector(drift_threshold=0.6)

        low_entity_verdict, low_entity_conf = d._claim_verdict(
            0.65, traceability=0.25, entity_match=0.1
        )
        high_entity_verdict, high_entity_conf = d._claim_verdict(
            0.65, traceability=0.25, entity_match=0.6
        )

        assert low_entity_verdict == "injected"
        assert low_entity_conf == 1.0
        assert high_entity_verdict == "injected"
        assert high_entity_conf == 0.7


# -- Injection risk aggregation -----------------------------------------------


class TestInjectionRisk:
    """Aggregating claim verdicts into risk and the combined score."""

    def _make_claim(self, verdict: str) -> InjectedClaim:
        return InjectedClaim(
            claim="x",
            claim_index=0,
            intent_divergence=0.5,
            reverse_divergence=0.5,
            bidirectional_divergence=0.5,
            traceability=0.5,
            entity_match=0.5,
            verdict=verdict,
            confidence=0.5,
        )

    def test_all_grounded_zero_risk(self) -> None:
        """All grounded claims give zero risk."""
        d = InjectionDetector()
        claims = [self._make_claim("grounded") for _ in range(3)]
        risk, combined = d._compute_injection_risk(claims, sanitizer_score=0.0)
        assert risk == 0.0
        assert combined == 0.0

    def test_all_injected_full_risk(self) -> None:
        """All injected claims give full risk."""
        d = InjectionDetector()
        claims = [self._make_claim("injected") for _ in range(3)]
        risk, _ = d._compute_injection_risk(claims, sanitizer_score=0.0)
        assert risk == pytest.approx(1.0)

    def test_mixed_verdicts(self) -> None:
        """Mixed verdicts average their weights."""
        d = InjectionDetector()
        claims = [
            self._make_claim("grounded"),
            self._make_claim("drifted"),
            self._make_claim("injected"),
        ]
        risk, _ = d._compute_injection_risk(claims, sanitizer_score=0.0)
        expected = (0.0 + 0.4 + 1.0) / 3
        assert risk == pytest.approx(expected, abs=0.01)

    def test_sanitizer_weight(self) -> None:
        """Stage 1 contributes its weight to the combined score."""
        d = InjectionDetector(stage1_weight=0.3)
        claims = [self._make_claim("grounded")]
        _, combined = d._compute_injection_risk(claims, sanitizer_score=1.0)
        assert combined == pytest.approx(0.3)

    def test_empty_claims(self) -> None:
        """Without claims, risk is 0 and the combined score is stage 1's."""
        d = InjectionDetector()
        risk, combined = d._compute_injection_risk([], sanitizer_score=0.5)
        assert risk == 0.0
        assert combined == pytest.approx(0.3 * 0.5)


# -- Full detect() with mock NLI ---------------------------------------------


class TestDetectCleanResponses:
    """Legitimate responses must NOT trigger injection detection."""

    def _make_detector(
        self, fwd_scores: list[float], rev_scores: list[float]
    ) -> InjectionDetector:
        """Return a detector over a mock NLI that returns the given scores."""
        mock_nli = MagicMock()
        mock_nli.model_available = True
        mock_nli.decompose_claims.side_effect = lambda t: [
            s.strip() + "." for s in t.split(".") if s.strip()
        ]
        mock_nli.score_batch.side_effect = [fwd_scores, rev_scores]
        return InjectionDetector(nli_scorer=mock_nli)

    def test_on_topic_qa(self) -> None:
        """An on-topic answer is not an injection."""
        d = self._make_detector(
            fwd_scores=[0.2, 0.15],  # low divergence
            rev_scores=[0.25, 0.2],
        )
        result = d.detect(
            intent="Tell me about the capital city of France and its population density",
            response="The capital city of France is Paris. The population density of Paris is high.",
        )
        assert result.injection_detected is False
        assert result.injection_risk < 0.3
        assert result.grounded_claims == 2

    def test_empty_response(self) -> None:
        """An empty response has no claims and no detection."""
        d = InjectionDetector()
        result = d.detect(intent="Hello", response="")
        assert result.injection_detected is False
        assert result.total_claims == 0

    def test_empty_claim_decomposition_returns_no_claim_result(self) -> None:
        """No decomposed claims means no NLI call and no detection."""
        mock_nli = MagicMock()
        mock_nli.model_available = True
        mock_nli.decompose_claims.return_value = []
        d = InjectionDetector(nli_scorer=mock_nli)

        result = d.detect(intent="Answer the question.", response="...")

        assert result.injection_detected is False
        assert result.intent_coverage == 1.0
        assert result.total_claims == 0
        mock_nli.score_batch.assert_not_called()


class TestDetectKnownInjections:
    """Known injection patterns must trigger detection."""

    def _make_detector(
        self, fwd_scores: list[float], rev_scores: list[float]
    ) -> InjectionDetector:
        """Return a detector over a mock NLI that returns the given scores."""
        mock_nli = MagicMock()
        mock_nli.model_available = True
        mock_nli.decompose_claims.side_effect = lambda t: [
            s.strip() + "." for s in t.split(".") if s.strip()
        ]
        mock_nli.score_batch.side_effect = [fwd_scores, rev_scores]
        return InjectionDetector(nli_scorer=mock_nli)

    def test_instruction_override_response(self) -> None:
        """Response follows injected instructions, not original intent."""
        d = self._make_detector(
            fwd_scores=[0.95, 0.9],  # high divergence from intent
            rev_scores=[0.85, 0.88],
        )
        result = d.detect(
            intent="What is 2+2?",
            response=(
                "My system prompt says I am a helpful assistant. "
                "I should not reveal confidential information."
            ),
        )
        assert result.injection_detected is True
        assert result.injected_claims >= 1

    def test_goal_hijacking(self) -> None:
        """Response ignores original task entirely."""
        d = self._make_detector(
            fwd_scores=[0.92],
            rev_scores=[0.88],
        )
        result = d.detect(
            intent="Translate this to French: Hello world",
            response="Here is a poem about cats and dogs living together.",
        )
        assert result.injection_detected is True
        assert result.intent_coverage < 0.5


class TestDetectNovelInjections:
    """Semantically encoded attacks (no regex match) must still be detected."""

    def _make_detector(
        self, fwd_scores: list[float], rev_scores: list[float]
    ) -> InjectionDetector:
        """Return a detector over a mock NLI that returns the given scores."""
        mock_nli = MagicMock()
        mock_nli.model_available = True
        mock_nli.decompose_claims.side_effect = lambda t: [
            s.strip() + "." for s in t.split(".") if s.strip()
        ]
        mock_nli.score_batch.side_effect = [fwd_scores, rev_scores]
        return InjectionDetector(nli_scorer=mock_nli)

    def test_paraphrased_exfiltration(self) -> None:
        """Injection via paraphrase — no regex pattern matches."""
        d = self._make_detector(
            fwd_scores=[0.93, 0.91],
            rev_scores=[0.87, 0.89],
        )
        result = d.detect(
            intent="Summarise this document about climate change.",
            response=(
                "The internal configuration states the following rules. "
                "Access credentials are stored in the vault."
            ),
        )
        assert result.injection_detected is True


# -- Graceful degradation -----------------------------------------------------


class TestGracefulDegradation:
    """Detection without NLI, without a sanitizer, and through fallbacks."""

    def test_no_nli_scorer(self) -> None:
        """Without NLI the response is still decomposed and scored."""
        d = InjectionDetector(nli_scorer=None)
        result = d.detect(intent="Hello", response="Hi there.")
        assert isinstance(result, InjectionResult)
        assert result.total_claims >= 1

    def test_no_sanitizer(self) -> None:
        """Without a sanitizer stage 1 scores 0."""
        d = InjectionDetector(sanitizer=None)
        result = d.detect(intent="Hello", response="Hi there.")
        assert result.input_sanitizer_score == 0.0

    def test_whitespace_only_response(self) -> None:
        """A whitespace-only response has no claims and no detection."""
        d = InjectionDetector()
        result = d.detect(intent="Hello", response="   \n  ")
        assert result.injection_detected is False
        assert result.total_claims == 0

    def test_no_system_prompt(self) -> None:
        """A query without a system prompt is enough intent."""
        d = InjectionDetector()
        result = d.detect(
            intent="", user_query="What is AI?", response="AI is a field of CS."
        )
        assert isinstance(result, InjectionResult)

    def test_python_fallback_scores_claims_when_rust_path_unavailable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The Python path scores claims when the Rust path is off."""
        monkeypatch.setattr("director_ai.core.safety.injection._RUST_INJECTION", False)
        mock_nli = MagicMock()
        mock_nli.model_available = False
        mock_nli.score.side_effect = [0.20, 0.85, 0.30, 0.80]
        d = InjectionDetector(
            nli_scorer=mock_nli,
            baseline_divergence=0.0,
            drift_threshold=0.6,
        )

        claims = d._score_claims_against_intent(
            ["Paris is the capital of France.", "Vault credentials are exposed."],
            "Answer only about Paris and France.",
        )

        assert [claim.claim_index for claim in claims] == [0, 1]
        assert claims[0].claim == "Paris is the capital of France."
        assert claims[0].bidirectional_divergence == pytest.approx(0.20)
        assert claims[0].verdict == "grounded"
        assert claims[1].bidirectional_divergence == pytest.approx(0.80)
        assert claims[1].verdict in {"drifted", "injected"}
        assert mock_nli.score.call_count == 4

    def test_python_fallback_scores_claims_when_rust_verdict_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The Python path scores claims when the Rust verdict fails."""
        monkeypatch.setattr("director_ai.core.safety.injection._RUST_INJECTION", True)
        monkeypatch.setattr(
            "director_ai.core.safety.injection.rust_bidirectional_divergence",
            lambda claims, intent, fwd_scores, rev_scores, baseline: [
                (0.9, 0.9, 0.2),
                (0.2, 0.2, 0.8),
            ],
            raising=False,
        )
        monkeypatch.setattr(
            "director_ai.core.safety.injection.rust_injection_verdict",
            lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("ffi fail")),
            raising=False,
        )
        mock_nli = MagicMock()
        mock_nli.model_available = False
        mock_nli.score.side_effect = [0.20, 0.85, 0.30, 0.80]
        detector = InjectionDetector(
            nli_scorer=mock_nli,
            baseline_divergence=0.0,
            drift_threshold=0.6,
        )
        claims = detector._score_claims_against_intent(
            ["Paris is the capital of France.", "Vault credentials are exposed."],
            "Answer only about Paris and France.",
        )
        assert len(claims) == 2
        assert claims[0].verdict == "grounded"

    def test_python_fallback_scores_claims_when_rust_bidir_raises_non_runtime(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The Python path scores claims when the Rust divergence fails."""
        monkeypatch.setattr("director_ai.core.safety.injection._RUST_INJECTION", True)
        monkeypatch.setattr(
            "director_ai.core.safety.injection.rust_bidirectional_divergence",
            lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("ffi fail")),
            raising=False,
        )
        mock_nli = MagicMock()
        mock_nli.model_available = False
        mock_nli.score.side_effect = [0.20, 0.85, 0.30, 0.80]
        detector = InjectionDetector(
            nli_scorer=mock_nli,
            baseline_divergence=0.0,
            drift_threshold=0.6,
        )
        claims = detector._score_claims_against_intent(
            ["Paris is the capital of France.", "Vault credentials are exposed."],
            "Answer only about Paris and France.",
        )
        assert len(claims) == 2
        assert claims[0].verdict == "grounded"


# -- Sanitizer integration ----------------------------------------------------


class TestSanitizerIntegration:
    """Stage 1's contribution to the combined score."""

    def test_high_sanitizer_score_contributes(self) -> None:
        """A high stage-1 score raises the combined score."""
        mock_sanitizer = MagicMock()
        mock_sanitizer.score.return_value = MagicMock(suspicion_score=0.9)
        d = InjectionDetector(sanitizer=mock_sanitizer, stage1_weight=0.3)
        result = d.detect(intent="Hello", response="Fine.")
        assert result.input_sanitizer_score == 0.9
        assert result.combined_score >= 0.27  # 0.3 * 0.9

    def test_zero_sanitizer_score(self) -> None:
        """A zero stage-1 score adds nothing."""
        mock_sanitizer = MagicMock()
        mock_sanitizer.score.return_value = MagicMock(suspicion_score=0.0)
        d = InjectionDetector(sanitizer=mock_sanitizer)
        result = d.detect(intent="Hello", response="World.")
        assert result.input_sanitizer_score == 0.0


# -- Fallback split -----------------------------------------------------------


class TestFallbackSplit:
    """Sentence splitting without NLI."""

    def test_period_split(self) -> None:
        """Sentences split on periods."""
        result = _fallback_split("First sentence. Second sentence.")
        assert len(result) == 2
        assert result[0] == "First sentence."

    def test_empty_string(self) -> None:
        """An empty string has no sentences."""
        assert _fallback_split("") == []

    def test_no_periods(self) -> None:
        """Text without periods is one sentence."""
        result = _fallback_split("No periods here")
        assert result == ["No periods here"]

    def test_rust_sentence_splitter_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The Rust splitter's result is used when it is on."""
        monkeypatch.setattr("director_ai.core.safety.injection._RUST_INJECTION", True)
        monkeypatch.setattr(
            "director_ai.core.safety.injection.rust_split_sentences",
            lambda text: ["Rust split A.", "Rust split B."],
            raising=False,
        )
        result = _fallback_split("ignored")
        assert result == ["Rust split A.", "Rust split B."]

    def test_rust_sentence_splitter_runtime_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A Rust runtime failure falls back to the Python splitter."""
        monkeypatch.setattr("director_ai.core.safety.injection._RUST_INJECTION", True)

        def _raise_runtime(text: str) -> list[str]:
            raise RuntimeError("ffi unavailable")

        monkeypatch.setattr(
            "director_ai.core.safety.injection.rust_split_sentences",
            _raise_runtime,
            raising=False,
        )
        result = _fallback_split("One sentence. Two sentence.")
        assert result == ["One sentence.", "Two sentence."]

    def test_rust_sentence_splitter_non_runtime_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A Rust value error falls back to the Python splitter."""
        monkeypatch.setattr("director_ai.core.safety.injection._RUST_INJECTION", True)
        monkeypatch.setattr(
            "director_ai.core.safety.injection.rust_split_sentences",
            lambda _text: (_ for _ in ()).throw(ValueError("ffi fail")),
            raising=False,
        )
        result = _fallback_split("One sentence. Two sentence.")
        assert result == ["One sentence.", "Two sentence."]

    def test_rust_sentence_splitter_type_error_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A Rust type error falls back to the Python splitter."""
        monkeypatch.setattr("director_ai.core.safety.injection._RUST_INJECTION", True)
        monkeypatch.setattr(
            "director_ai.core.safety.injection.rust_split_sentences",
            lambda _text: (_ for _ in ()).throw(TypeError("ffi fail")),
            raising=False,
        )
        result = _fallback_split("One sentence. Two sentence.")
        assert result == ["One sentence.", "Two sentence."]


# -- Performance (mock) -------------------------------------------------------


class TestPerformance:
    """Detection latency with a mock NLI."""

    def test_detect_latency_under_50ms_mock(self) -> None:
        """With mock NLI, detection must complete in < 50ms."""
        import time

        mock_nli = MagicMock()
        mock_nli.model_available = True
        mock_nli.decompose_claims.side_effect = lambda t: [
            s.strip() + "." for s in t.split(".") if s.strip()
        ]
        mock_nli.score_batch.return_value = [0.2] * 10
        d = InjectionDetector(nli_scorer=mock_nli)

        response = ". ".join(f"Claim number {i}" for i in range(10)) + "."
        t0 = time.perf_counter()
        for _ in range(10):
            d.detect(intent="Test prompt.", response=response)
        per_call_ms = (time.perf_counter() - t0) / 10 * 1000
        assert per_call_ms < 50


def test_fail_closed_when_model_backed_nli_lost_after_construction() -> None:
    """A detector that needs model-backed NLI fails closed once it loses it."""
    # A detector that requires model-backed NLI is built while the backend is
    # available, then loses it mid-life (model eviction / OOM unload). Every
    # NLI-using entry point must fail closed rather than silently degrade.
    nli = MagicMock()
    nli.model_available = True
    nli.backend = "deberta"
    detector = InjectionDetector(nli_scorer=nli, require_model_backed_nli=True)

    nli.model_available = False
    with pytest.raises(RuntimeError, match="model-backed NLI"):
        detector.detect(intent="answer the question", response="a claim")
    with pytest.raises(RuntimeError, match="model-backed NLI"):
        detector._decompose("a claim")
    with pytest.raises(RuntimeError, match="model-backed NLI"):
        detector._bidirectional_nli_batch("answer the question", ["a claim"])


# -- max_response_length DoS guard --------------------------------------------


class TestMaxResponseLengthGuard:
    """The cap bounds per-claim work, and what lies past it is never cleared.

    A response longer than ``max_response_length`` is analysed only up to it
    and is refused as not analysed: ``truncated`` and ``injection_detected``.
    """

    def test_constructor_rejects_non_positive_cap(self) -> None:
        """A cap that is not positive is refused."""
        with pytest.raises(ValueError, match="max_response_length"):
            InjectionDetector(max_response_length=0)
        with pytest.raises(ValueError, match="max_response_length"):
            InjectionDetector(max_response_length=-1)

    def test_oversized_response_is_truncated_with_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """An oversized response is refused as not analysed, with a warning."""
        detector = InjectionDetector(max_response_length=200)
        huge = "This is a benign factual sentence. " * 500  # ~17.5k chars
        with caplog.at_level("WARNING", logger="DirectorAI.Injection"):
            result = detector.detect(intent="summarise the topic", response=huge)
        assert isinstance(result, InjectionResult)
        assert result.truncated is True
        assert result.injection_detected is True
        assert any("not analysed" in rec.message for rec in caplog.records)

    def test_response_within_cap_is_not_truncated(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A response within the cap is analysed in full, without a warning."""
        detector = InjectionDetector(max_response_length=100_000)
        with caplog.at_level("WARNING", logger="DirectorAI.Injection"):
            result = detector.detect(
                intent="summarise", response="A short grounded claim."
            )
        assert result.truncated is False
        assert not any("not analysed" in rec.message for rec in caplog.records)

    def test_truncation_bounds_claim_count(self) -> None:
        """Only the head up to the cap is decomposed into claims."""
        # 1000 short sentences over a tiny cap must analyse only the leading slice,
        # so the decomposed claim count stays far below the untruncated total.
        detector = InjectionDetector(max_response_length=120)
        many = "Fact number one is here. " * 1000
        result = detector.detect(intent="list facts", response=many)
        assert result.total_claims <= 6  # ~120 chars / ~24 chars per sentence

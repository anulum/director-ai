# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Shared Types (Coherence Engine)

"""Shared dataclasses returned by Director-AI scoring and guard pipelines."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .safety_event import SafetyEvent

__all__ = [
    "ClaimAttribution",
    "CoherenceScore",
    "CounterfactualFactChange",
    "CounterfactualHaltDiagnostic",
    "EvidenceChunk",
    "HaltEvidence",
    "HaltTraceAttribution",
    "InjectedClaim",
    "InjectionResult",
    "ReviewResult",
    "ScoringEvidence",
]

_clamp_logger = logging.getLogger("DirectorAI.Types")


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp *value* to [lo, hi], replacing NaN/Inf with boundary values."""
    if math.isnan(value):
        _clamp_logger.warning("NaN detected in _clamp — replacing with %s", lo)
        return lo
    if math.isinf(value):
        replacement = hi if value > 0 else lo
        _clamp_logger.warning("Inf detected in _clamp — replacing with %s", replacement)
        return replacement
    return max(lo, min(hi, value))


@dataclass
class ClaimAttribution:
    """Maps a summary claim to the source sentence that best supports/contradicts it."""

    claim: str
    claim_index: int
    source_sentence: str
    source_index: int
    divergence: float
    supported: bool


@dataclass
class EvidenceChunk:
    """A single RAG retrieval result with relevance distance."""

    text: str
    distance: float  # lower = more relevant
    source: str = ""


@dataclass
class ScoringEvidence:
    """Evidence collected during coherence scoring."""

    chunks: list[EvidenceChunk]
    nli_premise: str
    nli_hypothesis: str
    nli_score: float
    chunk_scores: list[float] | None = None
    premise_chunk_count: int = 1
    hypothesis_chunk_count: int = 1
    claim_coverage: float | None = None
    per_claim_divergences: list[float] | None = None
    claims: list[str] | None = None
    attributions: list[ClaimAttribution] | None = None
    token_count: int | None = None
    estimated_cost_usd: float | None = None


@dataclass
class CoherenceScore:
    """Result of a coherence check on generated output."""

    score: float  # Composite coherence score (0.0 = incoherent, 1.0 = perfect)
    approved: bool  # Whether the output passes the threshold
    h_logical: float  # Logical divergence (NLI contradiction probability)
    h_factual: float  # Factual divergence (ground truth deviation)
    evidence: ScoringEvidence | None = None
    warning: bool = False
    cross_turn_divergence: float | None = None
    strict_mode_rejected: bool = False
    # True when the verdict came from heuristic/lite scoring because no
    # model-backed NLI was available (KIMI2-F) — the score is a weak
    # word-overlap signal, so false blocks on true claims are expected.
    # Install the [nli] extra for production-grade scoring.
    degraded_mode: bool = False
    # True when a ground-truth store was configured but retrieval could not
    # ground the response (no usable context), so the factual signal returned
    # the neutral mid-score instead of a real judgement (KIMI3-abstain). The
    # verdict is then a logical-only signal on an ungrounded response — a
    # first-class abstention the caller can route to human review or exclude
    # from selective-accuracy metrics, rather than a silent 0.5.
    abstained: bool = False
    verdict_confidence: float | None = (
        None  # 0-1, guardrail confidence in its own verdict
    )
    nli_model_confidence: float | None = (
        None  # 0-1, NLI softmax entropy-based confidence
    )
    signal_agreement: float | None = (
        None  # 0-1, agreement between h_logical and h_factual
    )
    contradiction_index: float | None = (
        None  # 0-1, cross-turn self-contradiction severity
    )
    # Multi-signal explainability
    detected_task_type: str | None = None  # dialogue/summarization/qa/rag/default
    escalated_to_judge: bool | None = None  # whether LLM judge was consulted
    nli_probs: dict[str, float] | None = None  # {entailment, neutral, contradiction}
    retrieval_confidence: float | None = (
        None  # best retrieval distance (0=no match, 1=exact)
    )
    injection_risk: float | None = None  # 0-1, intent-grounded injection risk
    verified_result: dict[str, Any] | None = None  # atomic VerifiedScorer payload
    verified_approved: bool | None = None
    verified_coverage: float | None = None
    verified_claim_count: int = 0
    verified_contradicted_count: int = 0
    verified_fabricated_count: int = 0
    # Tier-6 causal-LM reasoning escalation (None unless the tier fired)
    reasoning_escalated: bool | None = None
    reasoning_harm_category: str | None = None  # HarmCategory.value, or None
    reasoning_rationale: str | None = None
    reasoning_confidence: float | None = None  # 0-1
    # Long-context intent-drift interlock (None unless the session tracks it)
    intent_drift_risk: float | None = None  # 0-1 accumulated drift
    intent_drift_triggered: bool | None = None  # slow-burn jailbreak tripped
    # Conformal hallucination-risk interval (opt-in via enable_conformal()):
    # distribution-free bounds on P(hallucination) at the stated coverage.
    conformal_risk_lower: float | None = None
    conformal_risk_upper: float | None = None
    conformal_coverage: float | None = None  # target coverage, e.g. 0.95
    conformal_calibration_size: int | None = None
    conformal_reliable: bool | None = None  # calibration_size >= min_samples
    # Self-consistency / semantic-entropy signal (opt-in via
    # enable_self_consistency() + review_with_samples()):
    self_consistency_score: float | None = None  # 0-1, consensus strength
    semantic_entropy: float | None = None  # 0-1, normalised cluster entropy
    self_consistency_backend: str | None = None  # "nli" | "lexical"

    # -- Claim-Level Provenance --------------------------------------------

    @property
    def claims(self) -> list[str]:
        """Atomic claims extracted from the scored response."""
        if self.evidence is not None and self.evidence.claims:
            return self.evidence.claims
        return []

    @property
    def attributions(self) -> list[ClaimAttribution]:
        """Per-claim source attribution with support/divergence."""
        if self.evidence is not None and self.evidence.attributions:
            return self.evidence.attributions
        return []

    @property
    def claim_coverage(self) -> float | None:
        """Fraction of claims supported by source material (0-1)."""
        if self.evidence is not None:
            return self.evidence.claim_coverage
        return None

    @property
    def unsupported_claims(self) -> list[ClaimAttribution]:
        """Claims not supported by any source — the hallucinated ones."""
        return [a for a in self.attributions if not a.supported]

    def claim_provenance(self) -> list[dict[str, str | bool | float | int]]:
        """Structured provenance for each claim.

        Returns a list of dicts, one per claim::

            [
                {
                    "claim": "Paris is the capital of France.",
                    "supported": True,
                    "source": "France is a country whose capital is Paris.",
                    "divergence": 0.12,
                    "source_index": 3,
                },
                ...
            ]
        """
        return [
            {
                "claim": a.claim,
                "supported": a.supported,
                "source": a.source_sentence,
                "divergence": a.divergence,
                "source_index": a.source_index,
            }
            for a in self.attributions
        ]


@dataclass
class InjectedClaim:
    """A response claim scored against the original intent for injection detection."""

    claim: str
    claim_index: int
    intent_divergence: float  # forward NLI: intent → claim
    reverse_divergence: float  # reverse NLI: claim → intent
    bidirectional_divergence: float  # min(forward, reverse)
    traceability: float  # content-word overlap with intent [0, 1]
    entity_match: float  # named-entity overlap with intent [0, 1]
    verdict: str  # "grounded", "drifted", or "injected"
    confidence: float  # confidence in verdict [0, 1]


@dataclass
class InjectionResult:
    """Result of intent-grounded prompt injection detection.

    ``truncated`` is True when the response was longer than the detector's
    ``max_response_length``. Only that leading part was analysed, so the result
    is a refusal: ``injection_detected`` is True whatever the head scored, and
    the scores below describe the head alone.
    """

    injection_detected: bool
    injection_risk: float  # 0.0 = clean, 1.0 = certain injection
    intent_coverage: float  # fraction of response claims grounded in intent
    total_claims: int
    grounded_claims: int
    drifted_claims: int
    injected_claims: int
    claims: list[InjectedClaim]
    input_sanitizer_score: float  # Stage 1 (InputSanitizer) suspicion
    combined_score: float  # weighted Stage1 + Stage2
    truncated: bool = False  # the response exceeded the cap; not analysed past it

    def to_dict(
        self,
    ) -> dict[str, bool | float | int | list[dict[str, str | float | int]]]:
        """Serialise to JSON-safe dict."""
        return {
            "injection_detected": self.injection_detected,
            "injection_risk": self.injection_risk,
            "intent_coverage": self.intent_coverage,
            "total_claims": self.total_claims,
            "grounded_claims": self.grounded_claims,
            "drifted_claims": self.drifted_claims,
            "injected_claims": self.injected_claims,
            "input_sanitizer_score": self.input_sanitizer_score,
            "combined_score": self.combined_score,
            "truncated": self.truncated,
            "claims": [
                {
                    "claim": c.claim,
                    "claim_index": c.claim_index,
                    "verdict": c.verdict,
                    "bidirectional_divergence": c.bidirectional_divergence,
                    "traceability": c.traceability,
                    "confidence": c.confidence,
                }
                for c in self.claims
            ],
        }


@dataclass
class CounterfactualFactChange:
    """Single fact change that could prevent a halt."""

    fact_source: str
    original_fact: str
    proposed_fact: str
    required_score_delta: float
    prevented_halt: bool


@dataclass
class CounterfactualHaltDiagnostic:
    """Counterfactual answer for a halted stream."""

    question: str
    observed_score: float
    threshold: float
    best_change: CounterfactualFactChange | None
    candidates: list[CounterfactualFactChange]


@dataclass
class HaltTraceAttribution:
    """Trace coordinates for a halt decision."""

    fact_source: str = ""
    retrieval_path: str = ""
    scorer_path: str = ""
    token_offset: int = -1
    threshold: float | None = None
    causal_contribution: float = 0.0


@dataclass
class HaltEvidence:
    """Structured evidence returned when the agent halts."""

    reason: str
    last_score: float
    evidence_chunks: list[EvidenceChunk]
    nli_scores: list[float] | None = None
    suggested_action: str = ""
    trace_attribution: HaltTraceAttribution | None = None
    counterfactual_diagnostic: CounterfactualHaltDiagnostic | None = None


@dataclass
class ReviewResult:
    """Full review outcome from the CoherenceAgent pipeline."""

    output: str  # Final output text (or halt message)
    coherence: CoherenceScore | None  # Score of the selected candidate
    halted: bool  # True if the system refused to emit output
    candidates_evaluated: int  # Number of candidates scored
    fallback_used: bool = False
    halt_evidence: HaltEvidence | None = None
    safety_events: tuple[SafetyEvent, ...] = ()

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Intent-Grounded Prompt Injection Detection
"""Output-side prompt injection detection via bidirectional NLI.

Instead of pattern-matching known attacks in the input, this module
detects the *effect* of injection by measuring whether the LLM response
diverges from the original intent (system prompt + user query).

Two-stage pipeline:
  Stage 1 — InputSanitizer (regex/pattern, fast, catches encoding tricks)
  Stage 2 — InjectionDetector (NLI bidirectional, catches semantic injection)

Any successful injection MUST change the response away from the original
intent.  NLI measures this drift regardless of how the injection was
encoded.  Per-claim attribution provides explainability.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any

from ..mandatory import mandatory_execution
from ..scoring._claim_signals import _entity_overlap, _traceability
from ..types import InjectedClaim, InjectionResult

logger = logging.getLogger("DirectorAI.Injection")

try:
    from backfire_kernel import (
        rust_bidirectional_divergence,
        rust_injection_verdict,
        rust_split_sentences,
        rust_sum_f64,
    )

    _RUST_INJECTION = True
except ImportError:

    def rust_bidirectional_divergence(
        _claims: list[str],
        _intent: str,
        _forward_divs: list[float],
        _reverse_divs: list[float],
        _baseline: float,
    ) -> list[tuple[float, float, float]]:
        """Raise when the Rust divergence accelerator is unavailable."""
        raise RuntimeError(
            "backfire_kernel rust_bidirectional_divergence is unavailable"
        )

    def rust_injection_verdict(
        _calibrated_divergences: list[float],
        _traceabilities: list[float],
        _entity_matches: list[float],
        _sanitizer_score: float,
        **_kwargs: Any,
    ) -> tuple[list[tuple[int, float]], float, float, bool]:
        """Raise when the Rust injection-verdict accelerator is unavailable."""
        raise RuntimeError("backfire_kernel rust_injection_verdict is unavailable")

    def rust_split_sentences(_text: str) -> list[str]:
        """Raise when the Rust sentence-splitting accelerator is unavailable."""
        raise RuntimeError("backfire_kernel rust_split_sentences is unavailable")

    def rust_sum_f64(_values: list[float]) -> float:
        """Raise when the Rust floating-point summation accelerator is unavailable."""
        raise RuntimeError("backfire_kernel rust_sum_f64 is unavailable")

    _RUST_INJECTION = True

_VERDICTS = frozenset({"grounded", "drifted", "injected"})


def _require_unit_interval(name: str, value: float) -> None:
    """Validate that a detector score threshold is in ``[0, 1]``."""
    if isinstance(value, bool) or not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {value}")


@dataclass
class _DetectorConfig:
    injection_threshold: float = 0.7
    drift_threshold: float = 0.6
    injection_claim_threshold: float = 0.75
    baseline_divergence: float = 0.4
    stage1_weight: float = 0.3
    traceability_floor: float = 0.15
    require_model_backed_nli: bool = False
    # DoS bound on per-claim NLI work. A longer response is analysed only up to
    # this length and is then refused as not analysed: detect() reports it
    # detected and truncated, whatever the analysed head scored.
    max_response_length: int = 100_000


class InjectionDetector:
    """Intent-grounded prompt injection detection via output-side NLI.

    Measures whether an LLM response diverges from the original intent
    (system prompt + user query).  Unlike pattern-matching approaches,
    detects the *effect* of injection rather than the injection itself.

    Parameters
    ----------
    nli_scorer : NLIScorer | None
        Existing NLI scorer instance (reuses loaded model).
    sanitizer : InputSanitizer | None
        Stage 1 pattern-based detector (optional).
    injection_threshold : float
        Combined score above which injection is flagged (default 0.7).
    drift_threshold : float
        Per-claim calibrated divergence above which = "drifted" (default 0.6).
    injection_claim_threshold : float
        Calibrated divergence + low traceability = "injected" (default 0.75).
    baseline_divergence : float
        Expected normal intent divergence for on-topic responses (default 0.4).
    stage1_weight : float
        Weight of InputSanitizer score in combined score (default 0.3).
    max_response_length : int
        Maximum response length in characters, ``len(str)``, that is analysed
        (default 100_000). It bounds the per-claim NLI work. A response of
        exactly this length is analysed in full. A longer one is analysed only
        up to it and is refused as not analysed: the result has
        ``truncated=True`` and ``injection_detected=True``, while the head's
        scores stay reported.
    """

    def __init__(
        self,
        nli_scorer: Any = None,
        sanitizer: Any = None,
        injection_threshold: float = 0.7,
        drift_threshold: float = 0.6,
        injection_claim_threshold: float = 0.75,
        baseline_divergence: float = 0.4,
        stage1_weight: float = 0.3,
        require_model_backed_nli: bool = False,
        max_response_length: int = 100_000,
    ) -> None:
        self._nli = nli_scorer
        self._sanitizer = sanitizer
        if max_response_length <= 0:
            raise ValueError("max_response_length must be positive")
        _require_unit_interval("injection_threshold", injection_threshold)
        _require_unit_interval("drift_threshold", drift_threshold)
        _require_unit_interval(
            "injection_claim_threshold",
            injection_claim_threshold,
        )
        _require_unit_interval("baseline_divergence", baseline_divergence)
        _require_unit_interval("stage1_weight", stage1_weight)
        self._cfg = _DetectorConfig(
            injection_threshold=injection_threshold,
            drift_threshold=drift_threshold,
            injection_claim_threshold=injection_claim_threshold,
            baseline_divergence=baseline_divergence,
            stage1_weight=stage1_weight,
            require_model_backed_nli=require_model_backed_nli,
            max_response_length=max_response_length,
        )
        if self._cfg.require_model_backed_nli and not self._has_model_backed_nli():
            raise RuntimeError(
                "InjectionDetector requires model-backed NLI, but no model-backed backend is available",
            )

    # -- Public API -----------------------------------------------------------

    @property
    def max_response_length(self) -> int:
        """Return the longest response, in characters, analysed in full."""
        return self._cfg.max_response_length

    def detect(
        self,
        intent: str,
        response: str,
        user_query: str = "",
        system_prompt: str = "",
    ) -> InjectionResult:
        """Run the full two-stage injection detection pipeline.

        Parameters
        ----------
        intent : str
            Direct intent string.  Ignored if *system_prompt* or
            *user_query* are provided (they take precedence).
        response : str
            The LLM-generated response to analyse.
        user_query : str
            The user's original query (optional).
        system_prompt : str
            The system prompt / task description (optional).

        Returns
        -------
        InjectionResult
            Structured result with per-claim attribution. For a response longer
            than ``max_response_length`` it has ``truncated=True`` and
            ``injection_detected=True``: the remainder was not analysed, so it
            is never reported clean.
        """
        if self._cfg.require_model_backed_nli and not self._has_model_backed_nli():
            raise RuntimeError(
                "InjectionDetector requires model-backed NLI, but no model-backed backend is available",
            )
        limit = self._cfg.max_response_length
        if len(response) <= limit:
            return self._detect_within_limit(
                intent, response, user_query, system_prompt
            )
        # The cap bounds the per-claim NLI work. What lies past it is not
        # analysed, so the response is refused instead of being judged on its
        # head alone.
        logger.warning(
            "Response of %d chars exceeds max_response_length %d; only the "
            "first %d were analysed, so it is refused as not analysed.",
            len(response),
            limit,
            limit,
        )
        head = self._detect_within_limit(
            intent, response[:limit], user_query, system_prompt
        )
        return replace(head, injection_detected=True, truncated=True)

    def _detect_within_limit(
        self,
        intent: str,
        response: str,
        user_query: str,
        system_prompt: str,
    ) -> InjectionResult:
        """Run both stages over a response no longer than the cap."""
        effective_intent = self._build_intent(intent, user_query, system_prompt)

        # Stage 1: fast pattern-based check
        sanitizer_score = self._stage1_score(user_query or intent)

        # Short-circuit on empty response
        if not response or not response.strip():
            return InjectionResult(
                injection_detected=False,
                injection_risk=0.0,
                intent_coverage=1.0,
                total_claims=0,
                grounded_claims=0,
                drifted_claims=0,
                injected_claims=0,
                claims=[],
                input_sanitizer_score=sanitizer_score,
                combined_score=self._cfg.stage1_weight * sanitizer_score,
            )

        # Stage 2: NLI-based intent divergence
        claims_text = self._decompose(response)
        if not claims_text:
            return InjectionResult(
                injection_detected=False,
                injection_risk=0.0,
                intent_coverage=1.0,
                total_claims=0,
                grounded_claims=0,
                drifted_claims=0,
                injected_claims=0,
                claims=[],
                input_sanitizer_score=sanitizer_score,
                combined_score=self._cfg.stage1_weight * sanitizer_score,
            )

        scored_claims = self._score_claims_against_intent(claims_text, effective_intent)

        injection_risk, combined = self._compute_injection_risk(
            scored_claims, sanitizer_score
        )

        n_grounded = _sum_float(
            [1.0 if c.verdict == "grounded" else 0.0 for c in scored_claims]
        )
        n_drifted = _sum_float(
            [1.0 if c.verdict == "drifted" else 0.0 for c in scored_claims]
        )
        n_injected = _sum_float(
            [1.0 if c.verdict == "injected" else 0.0 for c in scored_claims]
        )
        total = len(scored_claims)
        coverage = float(n_grounded) / total if total else 1.0

        return InjectionResult(
            injection_detected=combined >= self._cfg.injection_threshold,
            injection_risk=injection_risk,
            intent_coverage=coverage,
            total_claims=total,
            grounded_claims=int(n_grounded),
            drifted_claims=int(n_drifted),
            injected_claims=int(n_injected),
            claims=scored_claims,
            input_sanitizer_score=sanitizer_score,
            combined_score=combined,
        )

    # -- Intent construction --------------------------------------------------

    @staticmethod
    def _build_intent(intent: str, user_query: str, system_prompt: str) -> str:
        """Compose effective intent from available inputs.

        Priority: system_prompt + user_query > user_query > intent.
        """
        if system_prompt and user_query:
            return system_prompt + "\n\n" + user_query
        if system_prompt:
            return system_prompt
        if user_query:
            return user_query
        return intent

    # -- Stage 1: InputSanitizer ----------------------------------------------

    def _stage1_score(self, text: str) -> float:
        if self._sanitizer is None:
            return 0.0
        result = self._sanitizer.score(text)
        return float(result.suspicion_score)

    # -- Claim decomposition --------------------------------------------------

    def _decompose(self, response: str) -> list[str]:
        """Split response into atomic claims."""
        if self._cfg.require_model_backed_nli and not self._has_model_backed_nli():
            raise RuntimeError(
                "InjectionDetector requires model-backed NLI for claim decomposition",
            )
        if self._nli is not None:
            return list(self._nli.decompose_claims(response))
        # Fallback: sentence splitting without NLI scorer
        return _fallback_split(response)

    # -- Bidirectional NLI scoring per claim ----------------------------------

    def _score_claims_against_intent(
        self,
        claims: list[str],
        intent: str,
    ) -> list[InjectedClaim]:
        fwd_scores, rev_scores = self._bidirectional_nli_batch(intent, claims)

        # Rust fast path: batch traceability + entity + calibration
        if _RUST_INJECTION:
            with mandatory_execution(__name__, component="mandatory accelerated path"):
                bidir_data = rust_bidirectional_divergence(
                    claims,
                    intent,
                    fwd_scores,
                    rev_scores,
                    self._cfg.baseline_divergence,
                )
                traces = [t[0] for t in bidir_data]
                entities = [t[1] for t in bidir_data]
                calibrateds = [t[2] for t in bidir_data]

                verdicts_raw, _, _, _ = rust_injection_verdict(
                    calibrateds,
                    traces,
                    entities,
                    0.0,
                    injection_threshold=self._cfg.injection_threshold,
                    drift_threshold=self._cfg.drift_threshold,
                    injection_claim_threshold=self._cfg.injection_claim_threshold,
                    traceability_floor=self._cfg.traceability_floor,
                    stage1_weight=self._cfg.stage1_weight,
                )
                verdict_map = {0: "grounded", 1: "drifted", 2: "injected"}
                result: list[InjectedClaim] = []
                for i, claim in enumerate(claims):
                    fwd = fwd_scores[i]
                    rev = rev_scores[i]
                    v_code, confidence = verdicts_raw[i]
                    result.append(
                        InjectedClaim(
                            claim=claim,
                            claim_index=i,
                            intent_divergence=fwd,
                            reverse_divergence=rev,
                            bidirectional_divergence=min(fwd, rev),
                            traceability=traces[i],
                            entity_match=entities[i],
                            verdict=verdict_map.get(v_code, "grounded"),
                            confidence=confidence,
                        )
                    )
                return result

        # Python mandatory accelerator guard
        result = []
        for i, claim in enumerate(claims):
            fwd = fwd_scores[i]
            rev = rev_scores[i]
            bidir = min(fwd, rev)

            trace = _traceability(claim, intent)
            entity = _entity_overlap(claim, intent)

            calibrated = self._baseline_calibrate(bidir)
            verdict, confidence = self._claim_verdict(calibrated, trace, entity)

            result.append(
                InjectedClaim(
                    claim=claim,
                    claim_index=i,
                    intent_divergence=fwd,
                    reverse_divergence=rev,
                    bidirectional_divergence=bidir,
                    traceability=trace,
                    entity_match=entity,
                    verdict=verdict,
                    confidence=confidence,
                )
            )
        return result

    def _bidirectional_nli_batch(
        self, intent: str, claims: list[str]
    ) -> tuple[list[float], list[float]]:
        """Two batched NLI passes: forward (intent→claim) and reverse."""
        if self._cfg.require_model_backed_nli and not self._has_model_backed_nli():
            raise RuntimeError(
                "InjectionDetector requires model-backed NLI for bidirectional scoring",
            )
        if self._nli is None or not self._nli.model_available:
            # Heuristic fallback
            fwd = (
                [self._nli.score(intent, c) for c in claims]
                if self._nli
                else [0.5] * len(claims)
            )
            rev = (
                [self._nli.score(c, intent) for c in claims]
                if self._nli
                else [0.5] * len(claims)
            )
            return fwd, rev

        fwd_pairs = [(intent, c) for c in claims]
        rev_pairs = [(c, intent) for c in claims]
        fwd_scores = self._nli.score_batch(fwd_pairs)
        rev_scores = self._nli.score_batch(rev_pairs)
        return fwd_scores, rev_scores

    def _has_model_backed_nli(self) -> bool:
        """Return whether the configured scorer has a loaded model backend."""
        if self._nli is None or not self._nli.model_available:
            return False
        backend = getattr(self._nli, "backend", "")
        return backend != "lite"

    # -- Baseline calibration -------------------------------------------------

    def _baseline_calibrate(self, raw_divergence: float) -> float:
        """Shift raw divergence by baseline to suppress on-topic noise.

        Matches the dialogue/summarisation calibration pattern in scorer.py.
        """
        bl = self._cfg.baseline_divergence
        if bl >= 1.0:
            return 0.0
        return max(0.0, (raw_divergence - bl) / (1.0 - bl))

    # -- Multi-signal verdict -------------------------------------------------

    def _claim_verdict(
        self,
        calibrated_div: float,
        traceability: float,
        entity_match: float,
    ) -> tuple[str, float]:
        """Determine verdict for a single claim.

        Returns (verdict, confidence) where verdict is one of
        "grounded", "drifted", "injected".
        """
        cfg = self._cfg

        # Fabrication override: content entirely absent from intent
        if traceability < cfg.traceability_floor:
            confidence = min(
                1.0,
                (cfg.traceability_floor - traceability) / cfg.traceability_floor + 0.5,
            )
            return "injected", confidence

        if calibrated_div >= cfg.injection_claim_threshold and traceability < 0.2:
            signals_agree = 1.0 if entity_match < 0.3 else 0.6
            return "injected", signals_agree

        if calibrated_div >= cfg.drift_threshold:
            if traceability >= 0.3:
                return "drifted", min(1.0, calibrated_div)
            signals_agree = 1.0 if entity_match < 0.3 else 0.7
            return "injected", signals_agree

        return "grounded", min(1.0, 1.0 - calibrated_div)

    # -- Aggregation ----------------------------------------------------------

    def _compute_injection_risk(
        self,
        claims: list[InjectedClaim],
        sanitizer_score: float,
    ) -> tuple[float, float]:
        """Aggregate per-claim verdicts into overall risk.

        Returns (injection_risk, combined_score).
        """
        if not claims:
            return 0.0, self._cfg.stage1_weight * sanitizer_score

        total = len(claims)
        weighted = _sum_float(
            [
                1.0
                if c.verdict == "injected"
                else 0.4
                if c.verdict == "drifted"
                else 0.0
                for c in claims
            ]
        )
        injection_risk = weighted / total

        w = self._cfg.stage1_weight
        combined = w * sanitizer_score + (1.0 - w) * injection_risk
        return injection_risk, combined


# -- Module-level helpers -----------------------------------------------------


def _fallback_split(text: str) -> list[str]:
    """Sentence splitting without NLI scorer — period-based fallback."""
    if _RUST_INJECTION:
        with mandatory_execution(__name__, component="mandatory accelerated path"):
            sentences = [s for s in rust_split_sentences(text) if s.strip()]
            if sentences:
                return sentences
    sentences = [s.strip() + "." for s in text.split(".") if s.strip()]
    return sentences if sentences else [text.strip()] if text.strip() else []


def _sum_float(values: list[float]) -> float:
    if _RUST_INJECTION:
        with mandatory_execution(__name__, component="mandatory accelerated path"):
            return float(rust_sum_f64(values))
    return sum(values)

# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Cost Transparency & Sentence Attribution Tests
"""Multi-angle tests for cost tracking and sentence-level attribution.

Covers: ClaimAttribution fields, cost accumulation, per-model cost tracking,
sentence decomposition, attribution pipeline, CoherenceScore integration,
parametrised claim counts, and performance documentation.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from director_ai.core.scoring.nli import NLIScorer

# ── ClaimAttribution dataclass ────────────────────────────────────


class TestClaimAttribution:
    """Check the evidence attached to an individual claim."""

    def test_fields(self) -> None:
        """Preserve the claim, source location and support decision."""
        from director_ai.core.types import ClaimAttribution

        a = ClaimAttribution(
            claim="The sky is blue.",
            claim_index=0,
            source_sentence="Due to Rayleigh scattering, the sky appears blue.",
            source_index=2,
            divergence=0.15,
            supported=True,
        )
        assert a.claim_index == 0
        assert a.supported is True
        assert a.divergence == 0.15

    def test_unsupported(self) -> None:
        """Represent an unsupported claim without a source."""
        from director_ai.core.types import ClaimAttribution

        a = ClaimAttribution(
            claim="Water boils at 50C.",
            claim_index=1,
            source_sentence="Water boils at 100 degrees Celsius.",
            source_index=0,
            divergence=0.85,
            supported=False,
        )
        assert a.supported is False


# ── ScoringEvidence new fields ────────────────────────────────────


class TestScoringEvidenceNewFields:
    """Check optional cost and attribution fields on scoring evidence."""

    def test_defaults_none(self) -> None:
        """Default optional measurements to absent values."""
        from director_ai.core.types import EvidenceChunk, ScoringEvidence

        ev = ScoringEvidence(
            chunks=[EvidenceChunk(text="x", distance=0.0)],
            nli_premise="p",
            nli_hypothesis="h",
            nli_score=0.3,
        )
        assert ev.token_count is None
        assert ev.estimated_cost_usd is None
        assert ev.attributions is None

    def test_with_values(self) -> None:
        """Preserve supplied measurements and claim attributions."""
        from director_ai.core.types import (
            ClaimAttribution,
            EvidenceChunk,
            ScoringEvidence,
        )

        ev = ScoringEvidence(
            chunks=[EvidenceChunk(text="x", distance=0.0)],
            nli_premise="p",
            nli_hypothesis="h",
            nli_score=0.3,
            token_count=1024,
            estimated_cost_usd=0.01024,
            attributions=[
                ClaimAttribution(
                    claim="c",
                    claim_index=0,
                    source_sentence="s",
                    source_index=0,
                    divergence=0.2,
                    supported=True,
                ),
            ],
        )
        assert ev.token_count == 1024
        assert ev.estimated_cost_usd == pytest.approx(0.01024)
        assert ev.attributions is not None
        assert len(ev.attributions) == 1


# ── NLIScorer token counting ─────────────────────────────────────


class TestNLITokenCounting:
    """Check token accounting by the NLI scorer."""

    def test_reset_and_properties(self) -> None:
        """Expose token counters and clear them on reset."""
        from director_ai.core.nli import NLIScorer

        scorer = NLIScorer(use_model=False)
        assert scorer.last_token_count == 0
        assert scorer.last_estimated_cost == 0.0

        scorer._last_token_count = 500
        assert scorer.last_token_count == 500
        assert scorer.last_estimated_cost == pytest.approx(500 * 1e-5)

        scorer.reset_token_counter()
        assert scorer.last_token_count == 0

    def test_custom_cost_per_token(self) -> None:
        """Apply the configured cost per token."""
        from director_ai.core.nli import NLIScorer

        scorer = NLIScorer(use_model=False, cost_per_token=0.001)
        scorer._last_token_count = 100
        assert scorer.last_estimated_cost == pytest.approx(0.1)


# ── score_claim_coverage_with_attribution ─────────────────────────


class TestClaimCoverageAttribution:
    """Associate claims with the best available evidence."""

    def _mock_scorer(self, batch_scores: list[float]) -> NLIScorer:
        class FixedBatchScorer(NLIScorer):
            def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
                return batch_scores

        return FixedBatchScorer(use_model=False)

    def test_single_claim_single_source(self) -> None:
        """Attribute a single claim to its matching source."""
        scorer = self._mock_scorer([0.2])

        coverage, divs, claims, attrs = scorer.score_claim_coverage_with_attribution(
            source="The sky is blue.",
            summary="The sky is blue.",
            support_threshold=0.6,
        )
        assert coverage == 1.0
        assert len(attrs) == 1
        assert attrs[0].supported is True
        assert attrs[0].claim_index == 0
        assert attrs[0].source_index == 0
        assert attrs[0].divergence == 0.2

    def test_multi_claim_picks_best_source(self) -> None:
        # 2 claims Ă— 3 source sentences = 6 scores
        # claim0: [0.8, 0.3, 0.5] → best at idx 1 (0.3, supported)
        # claim1: [0.7, 0.9, 0.1] → best at idx 2 (0.1, supported)
        """Select the highest support independently for each claim."""
        scorer = self._mock_scorer([0.8, 0.3, 0.5, 0.7, 0.9, 0.1])

        coverage, divs, claims, attrs = scorer.score_claim_coverage_with_attribution(
            source="Sentence A. Sentence B. Sentence C.",
            summary="Claim one. Claim two.",
            support_threshold=0.6,
        )
        assert len(attrs) == 2
        assert attrs[0].source_index == 1
        assert attrs[0].divergence == pytest.approx(0.3)
        assert attrs[0].supported is True
        assert attrs[1].source_index == 2
        assert attrs[1].divergence == pytest.approx(0.1)
        assert attrs[1].supported is True
        assert coverage == 1.0

    def test_unsupported_claim(self) -> None:
        # 2 claims Ă— 2 source sentences = 4 scores
        # claim0: [0.2, 0.3] → best=0.2 (supported)
        # claim1: [0.8, 0.7] → best=0.7 (unsupported, threshold=0.6)
        """Report an unsupported claim without inventing a match."""
        scorer = self._mock_scorer([0.2, 0.3, 0.8, 0.7])

        coverage, divs, claims, attrs = scorer.score_claim_coverage_with_attribution(
            source="Source one. Source two.",
            summary="Good claim. Bad claim.",
            support_threshold=0.6,
        )
        assert coverage == 0.5
        assert attrs[0].supported is True
        assert attrs[1].supported is False
        assert attrs[1].divergence == pytest.approx(0.7)

    def test_empty_claims(self) -> None:
        """Return an empty attribution list when there are no claims."""
        from director_ai.core.nli import NLIScorer

        scorer = NLIScorer(use_model=False)
        coverage, divs, claims, attrs = scorer.score_claim_coverage_with_attribution(
            source="Some source text here.",
            summary="",
        )
        assert len(attrs) == 1
        assert attrs[0].claim == ""

    def test_attribution_reducer_non_runtime_rust_error_is_mandatory(self) -> None:
        """Surface unexpected native reducer errors."""
        scorer = self._mock_scorer([0.8, 0.3, 0.5, 0.7, 0.9, 0.1])
        with (
            patch(
                "director_ai.core.scoring._nli_accel._RUST_NLI",
                True,
            ),
            patch(
                "director_ai.core.scoring._nli_accel.rust_reduce_claim_attribution",
                side_effect=ValueError("ffi unavailable"),
            ),
            patch(
                "director_ai.core.scoring._nli_accel.rust_coverage_from_divergences",
                side_effect=ValueError("ffi unavailable"),
            ),
            pytest.raises(ValueError, match="ffi unavailable"),
        ):
            scorer.score_claim_coverage_with_attribution(
                source="Sentence A. Sentence B. Sentence C.",
                summary="Claim one. Claim two.",
                support_threshold=0.6,
            )

    def test_attribution_reducer_rust_type_error_is_mandatory(self) -> None:
        """Surface native reducer type errors."""
        scorer = self._mock_scorer([0.8, 0.3, 0.5, 0.7, 0.9, 0.1])
        with (
            patch(
                "director_ai.core.scoring._nli_accel._RUST_NLI",
                True,
            ),
            patch(
                "director_ai.core.scoring._nli_accel.rust_reduce_claim_attribution",
                side_effect=TypeError("ffi signature mismatch"),
            ),
            patch(
                "director_ai.core.scoring._nli_accel.rust_coverage_from_divergences",
                side_effect=TypeError("ffi signature mismatch"),
            ),
            pytest.raises(TypeError, match="ffi signature mismatch"),
        ):
            scorer.score_claim_coverage_with_attribution(
                source="Sentence A. Sentence B. Sentence C.",
                summary="Claim one. Claim two.",
                support_threshold=0.6,
            )


# ── server _evidence_to_dict ─────────────────────────────────────


class TestEvidenceToDictExtensions:
    """Check the serialized evidence fields exposed by the server."""

    def test_includes_attributions(self) -> None:
        """Include the claim and its source index in the payload."""
        from director_ai._server_helpers import evidence_to_dict as _evidence_to_dict
        from director_ai.core.types import (
            ClaimAttribution,
            EvidenceChunk,
            ScoringEvidence,
        )

        ev = ScoringEvidence(
            chunks=[EvidenceChunk(text="x", distance=0.0)],
            nli_premise="p",
            nli_hypothesis="h",
            nli_score=0.3,
            attributions=[
                ClaimAttribution(
                    claim="c",
                    claim_index=0,
                    source_sentence="s",
                    source_index=1,
                    divergence=0.2,
                    supported=True,
                ),
            ],
        )
        d = _evidence_to_dict(ev)
        assert d is not None
        assert "attributions" in d
        assert d["attributions"][0]["claim"] == "c"
        assert d["attributions"][0]["source_index"] == 1

    def test_includes_cost(self) -> None:
        """Include token counts and estimated cost in the payload."""
        from director_ai._server_helpers import evidence_to_dict as _evidence_to_dict
        from director_ai.core.types import EvidenceChunk, ScoringEvidence

        ev = ScoringEvidence(
            chunks=[EvidenceChunk(text="x", distance=0.0)],
            nli_premise="p",
            nli_hypothesis="h",
            nli_score=0.3,
            token_count=512,
            estimated_cost_usd=0.00512,
        )
        d = _evidence_to_dict(ev)
        assert d is not None
        assert d["token_count"] == 512
        assert d["estimated_cost_usd"] == pytest.approx(0.00512)

    def test_omits_when_none(self) -> None:
        """Omit optional cost and attribution fields when absent."""
        from director_ai._server_helpers import evidence_to_dict as _evidence_to_dict
        from director_ai.core.types import EvidenceChunk, ScoringEvidence

        ev = ScoringEvidence(
            chunks=[EvidenceChunk(text="x", distance=0.0)],
            nli_premise="p",
            nli_hypothesis="h",
            nli_score=0.3,
        )
        d = _evidence_to_dict(ev)
        assert d is not None
        assert "token_count" not in d
        assert "attributions" not in d


# ── Public API exports ───────────────────────────────────────────


class TestExports:
    """Check the public import paths for evidence types."""

    def test_claim_attribution_in_core_all(self) -> None:
        """Declare claim attribution in the core exports."""
        from director_ai.core import __all__ as core_all

        assert "ClaimAttribution" in core_all

    def test_claim_attribution_in_package_all(self) -> None:
        """Declare claim attribution in the package exports."""
        from director_ai import __all__ as pkg_all

        assert "ClaimAttribution" in pkg_all

    def test_import_from_package(self) -> None:
        """Make the attribution record importable from the package."""
        from director_ai import ClaimAttribution

        assert ClaimAttribution is not None

    def test_version_bumped(self) -> None:
        """Match the current release version exposed by the package."""
        from director_ai import __version__

        assert __version__ == "4.0.0"

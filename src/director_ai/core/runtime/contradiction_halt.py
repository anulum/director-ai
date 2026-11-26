# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — contradiction-driven streaming halt

"""Halt a stream when a completed claim contradicts the retrieved grounding.

This is the working streaming-halt mechanism. The coherence-based halt failed
because its score folds "unsupported" into "divergence" and false-halts correct
text; this fires only when a claim's ``P(contradiction)`` against the retrieved
knowledge-base facts crosses a threshold. A correct-but-unsupported claim is
neutral, not a contradiction, so it does not halt; only a claim that the model
judges to *contradict* governed facts does.

The claim is scored against each retrieved fact and the strongest contradiction
decides — a claim that contradicts any one governed fact halts. When retrieval
returns nothing the claim is ungrounded and is allowed (an absent fact is not a
contradiction). Pair with :class:`StreamingCoherenceGate` so only complete
claims, not half-finished sentences, reach the scorer.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

__all__ = [
    "ClaimContradictionScorer",
    "ClaimHalt",
    "ContradictionHalt",
    "ContradictionHaltDecision",
    "GroundingStore",
]

# A retriever maps a claim to its grounding: a list of facts, a single
# semicolon-joined context string (the GroundTruthStore format), or None.
Retriever = Callable[[str], "str | Sequence[str] | None"]
ScopedRetriever = Callable[[str, str], "str | Sequence[str] | None"]


@dataclass(frozen=True)
class ContradictionHaltDecision:
    """Outcome of checking one claim against its grounding."""

    halt: bool
    contradiction: float
    fact: str = ""


def _as_facts(grounding: str | Sequence[str] | None) -> list[str]:
    if grounding is None:
        return []
    if isinstance(grounding, str):
        return [part.strip() for part in grounding.split(";") if part.strip()]
    return [str(f).strip() for f in grounding if str(f).strip()]


class ClaimContradictionScorer(Protocol):
    """The part of a contradiction scorer the halt uses.

    ``ContradictionScorer`` satisfies it.
    """

    @property
    def threshold(self) -> float:
        """Return the ``P(contradiction)`` at or above which to halt."""
        ...

    def contradiction_batch(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Return ``P(contradiction)`` for each (premise, hypothesis) pair."""
        ...


class GroundingStore(Protocol):
    """A store the halt can retrieve a claim's grounding from.

    ``GroundTruthStore`` satisfies it.
    """

    def retrieve_context(
        self, query: str, top_k: int = ..., tenant_id: str = ...
    ) -> str | Sequence[str] | None:
        """Return the grounding for *query* visible to *tenant_id*."""
        ...


class ContradictionHalt:
    """Decide whether a completed claim should halt the stream.

    Parameters
    ----------
    scorer:
        A :class:`ContradictionScorer` exposing ``contradiction_batch``.
    retrieve:
        ``retrieve(claim)`` returning the grounding facts for the claim
        (typically ``GroundTruthStore.retrieve_context``).
    threshold:
        ``P(contradiction)`` at or above which to halt. Defaults to the
        scorer's own threshold.
    retrieve_scoped:
        ``retrieve_scoped(claim, tenant_id)`` returning the grounding visible
        to the tenant. Required for tenant-scoped claims.
    """

    def __init__(
        self,
        scorer: ClaimContradictionScorer,
        retrieve: Retriever,
        *,
        threshold: float | None = None,
        retrieve_scoped: ScopedRetriever | None = None,
    ) -> None:
        self._scorer = scorer
        self._retrieve = retrieve
        self._retrieve_scoped = retrieve_scoped
        self._threshold = (
            float(threshold) if threshold is not None else scorer.threshold
        )

    def should_halt(
        self, claim: str, *, tenant_id: str = ""
    ) -> ContradictionHaltDecision:
        """Halt when *claim* contradicts any grounding visible to the tenant.

        An empty tenant ID uses the unscoped retriever. A nonempty tenant ID
        requires scoped retrieval. Whitespace-only IDs raise ``ValueError``.
        """
        if not claim or not claim.strip():
            return ContradictionHaltDecision(halt=False, contradiction=0.0)
        if tenant_id:
            if not tenant_id.strip():
                raise ValueError("tenant_id must not be blank")
            if self._retrieve_scoped is None:
                raise ValueError(
                    "tenant-scoped contradiction halt requires retrieve_scoped"
                )
            grounding = self._retrieve_scoped(claim, tenant_id)
        else:
            grounding = self._retrieve(claim)
        facts = _as_facts(grounding)
        if not facts:
            # Ungrounded claim: not a contradiction, so never halt on it here.
            return ContradictionHaltDecision(halt=False, contradiction=0.0)
        scores = self._scorer.contradiction_batch([(f, claim) for f in facts])
        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        best = scores[best_idx]
        return ContradictionHaltDecision(
            halt=best >= self._threshold,
            contradiction=best,
            fact=facts[best_idx] if best >= self._threshold else "",
        )

    @property
    def threshold(self) -> float:
        """Return the contradiction-divergence halt threshold."""
        return self._threshold


class ClaimHalt(Protocol):
    """What a streaming agent needs from a claim halt.

    ``ContradictionHalt`` satisfies it.
    """

    def should_halt(
        self, claim: str, *, tenant_id: str = ...
    ) -> ContradictionHaltDecision:
        """Decide whether *claim* should halt the stream."""
        ...

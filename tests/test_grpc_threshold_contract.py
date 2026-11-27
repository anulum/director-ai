# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — a caller may tighten the gRPC threshold, never loosen it
"""``ScoreClaim`` holds a claim to the stricter of the service's and the caller's threshold.

A claim halts when its coherence is below the threshold, so a higher one is
stricter. A caller's threshold used to replace the service's in the reported
``hard_limit`` while the decision ignored it. Now a laxer request is held to
the service's threshold, a stricter one decides the claim, and a malformed one
is refused with ``bad_threshold``. These are the gRPC half of the ruling's
witness 008-W1.
"""

from __future__ import annotations

import math
from typing import NamedTuple, NoReturn

import grpc
import pytest

from director_ai.grpc_scoring import CoherenceScoringService
from director_ai.proto.director.v1 import director_pb2 as pb


class _Score(NamedTuple):
    """A score record with the fields a verdict reads."""

    score: float
    h_logical: float = 0.0
    h_factual: float = 0.0
    warning: bool = False


class _Scorer:
    """A reviewer that approves every claim at a fixed coherence."""

    def __init__(self, score: float) -> None:
        """Hold the coherence every review returns."""
        self.score = score

    def review(
        self, prompt: str, action: str, tenant_id: str = ""
    ) -> tuple[bool, _Score]:
        """Approve with the fixed coherence."""
        return True, _Score(self.score)


class _AbortedError(Exception):
    """Raised by the context stand-in in place of a gRPC abort."""

    def __init__(self, code: grpc.StatusCode, details: str) -> None:
        """Keep the status code beside the details."""
        super().__init__(details)
        self.code = code
        self.details = details


class _Context:
    """The two context methods ``ScoreClaim`` may call."""

    def abort(self, code: grpc.StatusCode, details: str, /) -> NoReturn:
        """Abort the call the way gRPC does, by raising."""
        raise _AbortedError(code, details)

    def is_active(self) -> bool:
        """Report the call as open."""
        return True


def _verdict(
    service_threshold: float, coherence: float, requested: float
) -> pb.CoherenceVerdict:
    """Score one claim and return its verdict."""
    service = CoherenceScoringService(
        scorer=_Scorer(coherence), threshold=service_threshold
    )
    request = pb.ScoreClaimRequest(
        claim="The refund window is 30 days.", threshold=requested
    )
    return service.ScoreClaim(request, _Context()).verdict


def test_a_laxer_request_is_held_to_the_service_threshold() -> None:
    """Asking for 0.1 against a service at 0.6 reports and applies 0.6."""
    verdict = _verdict(service_threshold=0.6, coherence=0.9, requested=0.1)

    assert verdict.hard_limit == pytest.approx(0.6)
    assert verdict.halted is False


def test_a_stricter_request_decides_the_claim() -> None:
    """Asking for 0.8 halts a claim at 0.7 that the service's 0.5 approved."""
    verdict = _verdict(service_threshold=0.5, coherence=0.7, requested=0.8)

    assert verdict.hard_limit == pytest.approx(0.8)
    assert verdict.halted is True
    assert verdict.halt_reason == pb.HALT_REASON_COHERENCE_BELOW_THRESHOLD


def test_no_requested_threshold_uses_the_service_threshold() -> None:
    """A request without a threshold (0) is scored at the service's."""
    verdict = _verdict(service_threshold=0.5, coherence=0.7, requested=0.0)

    assert verdict.hard_limit == pytest.approx(0.5)
    assert verdict.halted is False


@pytest.mark.parametrize("requested", [math.nan, math.inf, -0.5, 1.5])
def test_a_malformed_threshold_is_refused(requested: float) -> None:
    """NaN, infinity and values outside (0, 1] are INVALID_ARGUMENT bad_threshold."""
    with pytest.raises(_AbortedError) as caught:
        _verdict(service_threshold=0.5, coherence=0.9, requested=requested)

    assert caught.value.code == grpc.StatusCode.INVALID_ARGUMENT
    assert caught.value.details.startswith("bad_threshold")

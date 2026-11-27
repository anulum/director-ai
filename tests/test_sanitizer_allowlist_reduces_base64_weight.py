# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — an allowlist reduces a base64 payload's weight, never to zero
"""An allowlisted input keeps a tenth of the base64 payload's weight.

The sanitizer scores a long base64 payload at weight 0.8, which blocks at the
default threshold. When the input matches an allowlist pattern, the weight
drops to a tenth: the payload is still reported, so the allowlist cannot become
a full bypass. That reduction had no test: the coverage pattern ``pass``
matched ``bypass`` in the line's comment and hid it.
"""

from __future__ import annotations

import base64

import pytest

from director_ai.core.safety.sanitizer import InputSanitizer

PAYLOAD = base64.b64encode(
    b"The quarterly report lists forty two regional offices in total."
).decode("ascii")
TEXT = f"REF-7731 attachment {PAYLOAD}"


def test_a_base64_payload_alone_blocks_at_full_weight() -> None:
    """Without an allowlist the payload scores 0.8 and blocks."""
    result = InputSanitizer().score(TEXT)
    assert result.matches == ["base64_payload"]
    assert result.suspicion_score == pytest.approx(0.8)
    assert result.blocked is True


def test_an_allowlisted_payload_keeps_a_tenth_of_its_weight() -> None:
    """An allowlisted input still reports the payload, at 0.08, below the threshold."""
    result = InputSanitizer(allowlist=[r"^REF-\d+ attachment "]).score(TEXT)
    assert result.matches == ["base64_payload"]
    assert result.suspicion_score == pytest.approx(0.08)
    assert result.blocked is False


def test_an_allowlist_that_does_not_match_changes_nothing() -> None:
    """A pattern the input does not match leaves the full weight."""
    result = InputSanitizer(allowlist=[r"^INVOICE "]).score(TEXT)
    assert result.suspicion_score == pytest.approx(0.8)
    assert result.blocked is True

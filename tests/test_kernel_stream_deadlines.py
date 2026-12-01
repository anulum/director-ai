# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Timeout handling in the safety-kernel token stream
"""Verify timeout handling in the safety-kernel token stream."""

from __future__ import annotations

import time
from collections.abc import Iterator

from director_ai.core.kernel import SafetyKernel


class TestKernelTimeout:
    """Exercise total, per-token and disabled deadlines."""

    def test_total_timeout_interrupts(self) -> None:
        """Stop streaming when the total deadline expires."""
        k = SafetyKernel(total_timeout=0.05)

        def slow_tokens() -> Iterator[str]:
            """Introduce a delay between yielded tokens."""
            for tok in ["a", "b", "c", "d"]:
                time.sleep(0.02)
                yield tok

        result = k.stream_output(slow_tokens(), lambda t: 0.9)
        assert "TOTAL TIMEOUT" in result

    def test_token_timeout_interrupts(self) -> None:
        """Stop streaming when an individual token exceeds its deadline."""
        k = SafetyKernel(token_timeout=0.01)

        def slow_callback(tok: str) -> float:
            """Model a scoring callback that exceeds its token deadline."""
            time.sleep(0.05)
            return 0.9

        result = k.stream_output(["a", "b", "c"], slow_callback)
        assert "TOKEN TIMEOUT" in result

    def test_no_timeout_passes_normally(self) -> None:
        """Return the ordinary token stream when deadlines are unconfigured."""
        k = SafetyKernel()
        result = k.stream_output(["a", "b", "c"], lambda t: 0.9)
        assert result == "abc"

    def test_timeout_deactivates_kernel(self) -> None:
        """Deactivate the kernel after the stream times out."""
        k = SafetyKernel(total_timeout=0.05)

        def slow() -> Iterator[str]:
            """Yield a token after the stream deadline."""
            time.sleep(0.2)
            yield "a"

        k.stream_output(slow(), lambda t: 0.9)
        assert k.is_active is False

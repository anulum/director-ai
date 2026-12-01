# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Reporting when non-finite coherence values are clamped
"""Verify reporting when non-finite coherence values are clamped."""

from __future__ import annotations

import logging

import pytest


class TestNonfiniteCoherenceLogging:
    """_clamp should log warnings when NaN/Inf is detected."""

    def test_nan_clamp_logs_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        """Log and clamp a NaN coherence score."""
        from director_ai.core.types import _clamp

        with caplog.at_level(logging.WARNING, logger="DirectorAI.Types"):
            result = _clamp(float("nan"))
        assert result == 0.0
        assert any("NaN" in r.message for r in caplog.records)

    def test_inf_clamp_logs_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        """Log and clamp a positive infinite coherence score."""
        from director_ai.core.types import _clamp

        with caplog.at_level(logging.WARNING, logger="DirectorAI.Types"):
            result = _clamp(float("inf"))
        assert result == 1.0
        assert any("Inf" in r.message for r in caplog.records)

    def test_normal_clamp_no_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        """Leave an ordinary score unchanged without logging."""
        from director_ai.core.types import _clamp

        with caplog.at_level(logging.WARNING, logger="DirectorAI.Types"):
            result = _clamp(0.75)
        assert result == 0.75
        assert len(caplog.records) == 0

    def test_neg_inf_clamp(self, caplog: pytest.LogCaptureFixture) -> None:
        """Clamp negative infinity at the lower bound."""
        from director_ai.core.types import _clamp

        with caplog.at_level(logging.WARNING, logger="DirectorAI.Types"):
            result = _clamp(float("-inf"))
        assert result == 0.0

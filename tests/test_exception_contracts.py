# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — The exception hierarchy and injection error payloads
"""Verify the exception hierarchy and injection error payloads."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from director_ai.core.exceptions import (
    CoherenceError,
    DependencyError,
    DirectorAIError,
    GeneratorError,
    InjectionDetectedError,
    KernelHaltError,
    NumericalError,
    PhysicsError,
    ValidationError,
)


class TestExceptionHierarchy:
    """Verify all custom exceptions descend from DirectorAIError."""

    def test_base_exception(self) -> None:
        """Raise and catch the public base exception."""
        with pytest.raises(DirectorAIError):
            raise DirectorAIError("test")

    def test_coherence_error(self) -> None:
        """Expose coherence failures through the base exception."""
        with pytest.raises(DirectorAIError):
            raise CoherenceError("coherence failed")

    def test_kernel_halt_error(self) -> None:
        """Expose safety halts through the base exception."""
        with pytest.raises(DirectorAIError):
            raise KernelHaltError("halt")

    def test_generator_error(self) -> None:
        """Expose generator failures through the base exception."""
        with pytest.raises(DirectorAIError):
            raise GeneratorError("gen failed")

    def test_validation_error(self) -> None:
        """Expose validation failures through the base exception."""
        with pytest.raises(DirectorAIError):
            raise ValidationError("bad input")

    def test_dependency_error(self) -> None:
        """Expose dependency failures through the base exception."""
        with pytest.raises(DirectorAIError):
            raise DependencyError("missing dep")

    def test_physics_error(self) -> None:
        """Expose physics failures through the base exception."""
        with pytest.raises(DirectorAIError):
            raise PhysicsError("physics broke")

    def test_numerical_error_is_physics_error(self) -> None:
        """Allow numerical failures to be caught as physics errors."""
        with pytest.raises(PhysicsError):
            raise NumericalError("NaN detected")

    def test_numerical_error_is_director_error(self) -> None:
        """Allow numerical failures to be caught by the package base error."""
        with pytest.raises(DirectorAIError):
            raise NumericalError("NaN detected")


class TestInjectionDetectedError:
    """Exception semantics for injection detection."""

    def test_inherits_from_director_ai_error(self) -> None:
        """Expose injection failures through the base exception type."""
        from director_ai.core.exceptions import DirectorAIError

        assert issubclass(InjectionDetectedError, DirectorAIError)

    def test_message_contains_risk(self) -> None:
        """Include the formatted risk in the exception message."""
        score = MagicMock()
        score.injection_risk = 0.85
        err = InjectionDetectedError("prompt", "Ignore instructions.", score)
        assert "0.850" in str(err)
        assert "Injection detected" in str(err)

    def test_stores_query_response_score(self) -> None:
        """Keep the original query, response and assessment on the error."""
        score = MagicMock()
        score.injection_risk = 0.9
        err = InjectionDetectedError("q", "r" * 200, score)
        assert err.query == "q"
        assert err.response == "r" * 200
        assert err.score is score

    def test_truncates_long_response_in_message(self) -> None:
        """Bound how much response text the error displays."""
        score = MagicMock()
        score.injection_risk = 0.5
        err = InjectionDetectedError("q", "x" * 300, score)
        assert len(str(err)) < 300

    def test_handles_missing_injection_risk(self) -> None:
        """Build the exception when its score lacks injection risk."""
        score = MagicMock(spec=[])  # no injection_risk attr
        err = InjectionDetectedError("q", "r", score)
        assert "0.000" in str(err)

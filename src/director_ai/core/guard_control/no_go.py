# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — no-go policy

"""Deterministic no-go policy for high-risk guard decisions."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, TypeGuard, get_args

from .decision import GuardDecision

if TYPE_CHECKING:  # pro-tier type — annotations only
    from director_ai.core.irreversibility import Forecast

_HIGH_RISK_ACTION_CATEGORIES = frozenset(
    {"code", "physical", "tool", "training", "inference_steering", "multimodal"}
)
_HIGH_RISK_DOMAINS = frozenset(
    {"financial", "legal", "medical", "physical", "regulated", "security"}
)

NoGoBlockReason = Literal[
    "no_go_irreversible_risk",
    "no_go_reviewed_irreversibility_forecast",
    "no_go_irreversibility_forecast",
    "no_go_threshold_exceeded",
]
"""Every reason :meth:`NoGoPolicy.evaluate` gives when it blocks."""

_NO_GO_BLOCK_REASONS: frozenset[str] = frozenset(get_args(NoGoBlockReason))


def is_no_go_block_reason(reason: str) -> TypeGuard[NoGoBlockReason]:
    """Return whether ``reason`` is one of the policy's own block reasons.

    Parameters
    ----------
    reason
        The ``reason`` of a :class:`NoGoVerdict`.

    Returns
    -------
    TypeGuard[NoGoBlockReason]
        True exactly for the reasons in :data:`NoGoBlockReason`. A
        subclass of :class:`NoGoPolicy` may block for a reason of its
        own, and that reason is not one of them.
    """
    return reason in _NO_GO_BLOCK_REASONS


class _IrreversibilityForecasterLike(Protocol):
    def forecast(
        self,
        actions: Sequence[str],
        *,
        seed: int = 0,
    ) -> Forecast: ...


@dataclass(frozen=True)
class ReviewedIrreversibilityThreshold:
    """Reviewed conformal threshold for forecast-based no-go blocking."""

    threshold: float
    source_ref: str
    reviewer_id: str
    calibration_size: int
    coverage: float
    approved: bool = True

    def __post_init__(self) -> None:
        """Validate reviewed-threshold provenance and approval state."""
        _validate_threshold("threshold", self.threshold)
        _validate_threshold("coverage", self.coverage)
        if not self.source_ref.strip():
            raise ValueError("source_ref is required")
        if not self.reviewer_id.strip():
            raise ValueError("reviewer_id is required")
        if self.calibration_size <= 0:
            raise ValueError("calibration_size must be positive")
        if not self.approved:
            raise ValueError("reviewed irreversibility threshold must be approved")

    def to_attributes(self) -> dict[str, str]:
        """Return tenant-safe threshold provenance for telemetry."""
        return {
            "reviewed_threshold": f"{self.threshold:.6f}",
            "reviewed_threshold_source": self.source_ref,
            "reviewed_threshold_reviewer": self.reviewer_id,
            "reviewed_threshold_calibration_size": str(self.calibration_size),
            "reviewed_threshold_coverage": f"{self.coverage:.6f}",
        }


@dataclass(frozen=True)
class NoGoVerdict:
    """Result of applying :class:`NoGoPolicy` to a guard decision."""

    decision: str
    reason: str
    requires_human_review: bool
    original_decision: GuardDecision
    forecast: Forecast | None = None
    reviewed_threshold: ReviewedIrreversibilityThreshold | None = None


def _block(
    reason: NoGoBlockReason,
    decision: GuardDecision,
    *,
    requires_human_review: bool,
    forecast: Forecast | None = None,
    reviewed_threshold: ReviewedIrreversibilityThreshold | None = None,
) -> NoGoVerdict:
    """Return a blocking verdict whose reason is one of :data:`NoGoBlockReason`.

    Every block of :meth:`NoGoPolicy.evaluate` goes through here, so a new
    block reason that :data:`NoGoBlockReason` does not list is a type error.

    Parameters
    ----------
    reason : NoGoBlockReason
        Why the policy blocks.
    decision : GuardDecision
        The upstream decision the verdict overrides.
    requires_human_review : bool
        Whether the block needs a human review.
    forecast : Forecast or None
        The irreversibility forecast that decided, if one did.
    reviewed_threshold : ReviewedIrreversibilityThreshold or None
        The reviewed threshold the forecast crossed, if one did.

    Returns
    -------
    NoGoVerdict
        A verdict with ``decision="block"``.
    """
    return NoGoVerdict(
        decision="block",
        reason=reason,
        requires_human_review=requires_human_review,
        original_decision=decision,
        forecast=forecast,
        reviewed_threshold=reviewed_threshold,
    )


class NoGoPolicy:
    """Block irreversible or threshold-exceeding decisions deterministically.

    The default path also evaluates tenant-safe action labels through the
    irreversibility forecaster once the upstream decision crosses the calibrated
    risk threshold. The policy blocks only on the conservative lower confidence
    bound, so uncertain forecasts escalate through review instead of being
    treated as proof.
    """

    def __init__(
        self,
        *,
        default_threshold: float = 0.9,
        irreversible_threshold: float = 0.6,
        require_human_review_for_irreversible: bool = True,
        irreversibility_forecaster: _IrreversibilityForecasterLike | None = None,
        forecast_seed: int = 0,
        forecast_action_keys: Sequence[str] = (
            "action_sequence",
            "action_description",
            "proposed_action",
            "tool_action",
            "physical_action",
        ),
        enable_irreversibility_forecast: bool = True,
        reviewed_irreversibility_threshold: ReviewedIrreversibilityThreshold
        | None = None,
    ) -> None:
        _validate_threshold("default_threshold", default_threshold)
        _validate_threshold("irreversible_threshold", irreversible_threshold)
        if not isinstance(forecast_seed, int):
            raise ValueError("forecast_seed must be an int")
        action_keys = tuple(key.strip() for key in forecast_action_keys)
        if not action_keys or any(not key for key in action_keys):
            raise ValueError("forecast_action_keys must contain non-empty keys")
        self._default_threshold = default_threshold
        self._irreversible_threshold = irreversible_threshold
        self._review_irreversible = require_human_review_for_irreversible
        self._forecast_seed = forecast_seed
        self._forecast_action_keys = action_keys
        self._reviewed_irreversibility_threshold = reviewed_irreversibility_threshold
        self._forecaster: _IrreversibilityForecasterLike | None
        if enable_irreversibility_forecast:
            if irreversibility_forecaster is None:
                try:
                    from director_ai.core.irreversibility import (
                        IrreversibilityForecaster,
                    )
                except (
                    ModuleNotFoundError
                ) as exc:  # pragma: no cover - advanced tier only
                    raise RuntimeError(
                        "irreversibility forecasting requires the advanced tier "
                        "(director_ai.core.irreversibility is not installed)."
                    ) from exc
                irreversibility_forecaster = IrreversibilityForecaster()
            self._forecaster = irreversibility_forecaster
        else:
            self._forecaster = None

    def evaluate(self, decision: GuardDecision) -> NoGoVerdict:
        """Return the final deterministic no-go verdict."""
        envelope = decision.risk_envelope
        if (
            envelope.reversibility == "irreversible"
            and decision.risk_score >= self._irreversible_threshold
        ):
            return _block(
                "no_go_irreversible_risk",
                decision,
                requires_human_review=self._review_irreversible,
            )
        forecast = self._forecast_irreversibility(decision)
        reviewed_threshold = self._reviewed_irreversibility_threshold
        if (
            forecast is not None
            and reviewed_threshold is not None
            and _is_high_risk(decision)
            and forecast.ci_low >= reviewed_threshold.threshold
        ):
            return _block(
                "no_go_reviewed_irreversibility_forecast",
                decision,
                requires_human_review=True,
                forecast=forecast,
                reviewed_threshold=reviewed_threshold,
            )
        if forecast is not None and forecast.ci_low >= self._irreversible_threshold:
            return _block(
                "no_go_irreversibility_forecast",
                decision,
                requires_human_review=True,
                forecast=forecast,
            )
        threshold = min(self._default_threshold, envelope.no_go_threshold)
        if decision.risk_score >= threshold:
            return _block(
                "no_go_threshold_exceeded", decision, requires_human_review=True
            )
        return NoGoVerdict(
            decision=decision.decision,
            reason=decision.reason,
            requires_human_review=False,
            original_decision=decision,
            forecast=forecast,
        )

    def _forecast_irreversibility(self, decision: GuardDecision) -> Forecast | None:
        if self._forecaster is None:
            return None
        if decision.risk_score < decision.risk_envelope.calibrated_threshold:
            return None
        actions = _tenant_safe_action_sequence(
            decision,
            action_keys=self._forecast_action_keys,
        )
        if not actions:
            return None
        return self._forecaster.forecast(actions, seed=self._forecast_seed)


def _tenant_safe_action_sequence(
    decision: GuardDecision,
    *,
    action_keys: Sequence[str],
) -> tuple[str, ...]:
    for key in action_keys:
        value = decision.attributes.get(key)
        if value is None:
            continue
        actions = tuple(
            line.strip() for line in str(value).splitlines() if line.strip()
        )
        if actions:
            return actions
    return ()


def _is_high_risk(decision: GuardDecision) -> bool:
    envelope = decision.risk_envelope
    return (
        envelope.action_category in _HIGH_RISK_ACTION_CATEGORIES
        or envelope.domain in _HIGH_RISK_DOMAINS
        or envelope.reversibility == "irreversible"
    )


def _validate_threshold(name: str, value: float) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")

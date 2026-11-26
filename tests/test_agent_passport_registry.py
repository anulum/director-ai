# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — agent passport registry tests
"""Agent passport registry: identity, capability, no-go and coherence history."""

from __future__ import annotations

from collections.abc import Sequence
from typing import get_args

import pytest

import director_ai.core.agent_identity.registry as registry_mod
from director_ai.core.agent_identity import (
    AgentPassportRegistry,
    PassportRegistryReason,
    PassportSigner,
)
from director_ai.core.guard_control import (
    GuardDecision,
    NoGoBlockReason,
    NoGoPolicy,
    NoGoVerdict,
    ReviewedIrreversibilityThreshold,
    RiskEnvelope,
    is_no_go_block_reason,
)
from director_ai.core.irreversibility import Forecast


class _ManualClock:
    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def _registry(
    clock: _ManualClock | None = None, *, policy: NoGoPolicy | None = None
) -> AgentPassportRegistry:
    return AgentPassportRegistry(
        signer=PassportSigner(
            active_key=b"p" * 32,
            active_key_id="k1",
            default_ttl_seconds=60.0,
            clock=clock or _ManualClock(),
        ),
        no_go_policy=policy,
    )


def _risk(
    *,
    action_category: str = "tool",
    domain: str = "regulated",
    reversibility: str = "reversible",
    calibrated_threshold: float = 0.5,
    no_go_threshold: float = 0.85,
) -> RiskEnvelope:
    return RiskEnvelope(
        action_category=action_category,
        reversibility=reversibility,
        domain=domain,
        calibrated_threshold=calibrated_threshold,
        no_go_threshold=no_go_threshold,
    )


class _FixedForecaster:
    """Forecast the same high irreversibility for every action sequence."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    def forecast(self, actions: Sequence[str], *, seed: int = 0) -> Forecast:
        """Record the actions and return a forecast with lower bound 0.84."""
        self.calls.append(tuple(actions))
        return Forecast(
            p_irreversible=0.91, ci_low=0.84, ci_high=0.96, crossed=91, samples=100
        )


class _TenantFreezePolicy(NoGoPolicy):
    """A no-go policy that blocks every action for a reason of its own."""

    def evaluate(self, decision: GuardDecision) -> NoGoVerdict:
        """Block with the ``tenant_freeze`` reason, which is not a policy reason."""
        return NoGoVerdict(
            decision="block",
            reason="tenant_freeze",
            requires_human_review=True,
            original_decision=decision,
        )


def _reviewed_threshold() -> ReviewedIrreversibilityThreshold:
    return ReviewedIrreversibilityThreshold(
        threshold=0.6,
        source_ref="calibration://irreversibility/passport",
        reviewer_id="reviewer-passport-a",
        calibration_size=256,
        coverage=0.95,
    )


def test_registry_issues_and_allows_matching_capability() -> None:
    """A valid passport with the required capability is allowed."""
    registry = _registry()
    passport = registry.issue_passport(
        agent_id="tenant-a/worker/tool",
        role="worker",
        tenant_id="tenant-a",
        capabilities=("tool:search",),
    )

    verdict = registry.evaluate_action(
        passport=passport,
        required_capability="tool:search",
        risk_envelope=_risk(),
        event_ref="event://tool-1",
    )

    assert verdict.accepted is True
    assert verdict.guard_decision.decision == "allow"
    assert verdict.guard_decision.verifier_signals[0].modality == "identity"
    assert verdict.guard_decision.attributes["capability"] == "tool:search"


def test_expired_passport_fails_closed() -> None:
    """An expired passport is blocked as invalid."""
    clock = _ManualClock()
    registry = _registry(clock)
    passport = registry.issue_passport(
        agent_id="tenant-a/worker/tool",
        role="worker",
        tenant_id="tenant-a",
        capabilities=("tool:search",),
        ttl_seconds=10.0,
    )
    clock.now = 2_000.0

    verdict = registry.evaluate_action(
        passport=passport,
        required_capability="tool:search",
        risk_envelope=_risk(),
        event_ref="event://tool-2",
    )

    assert verdict.accepted is False
    assert verdict.reason == "passport_invalid"
    assert verdict.guard_decision.decision == "block"
    assert "expired" in verdict.detail


def test_revoked_passport_fails_closed_and_rotation_preserves_old_key() -> None:
    """A revoked passport is blocked, and new passports use the rotated key."""
    registry = _registry()
    old = registry.issue_passport(
        agent_id="tenant-a/worker/tool",
        role="worker",
        tenant_id="tenant-a",
        capabilities=("tool:search",),
    )
    registry.rotate_signer(new_active_key=b"q" * 32, new_active_key_id="k2")
    registry.revoke(old, reason="operator_rotation")

    blocked = registry.evaluate_action(
        passport=old,
        required_capability="tool:search",
        risk_envelope=_risk(),
        event_ref="event://tool-3",
    )
    fresh = registry.issue_passport(
        agent_id="tenant-a/worker/tool",
        role="worker",
        tenant_id="tenant-a",
        capabilities=("tool:search",),
    )

    assert blocked.accepted is False
    assert blocked.reason == "passport_revoked"
    assert blocked.guard_decision.decision == "block"
    assert fresh.key_id == "k2"


def test_capability_mismatch_blocks_tool_physical_and_training_actions() -> None:
    """A missing capability blocks tool, physical and training actions."""
    registry = _registry()
    passport = registry.issue_passport(
        agent_id="tenant-a/worker/text",
        role="worker",
        tenant_id="tenant-a",
        capabilities=("text:review",),
    )

    for category in ("tool", "physical", "training"):
        verdict = registry.evaluate_action(
            passport=passport,
            required_capability=f"{category}:execute",
            risk_envelope=_risk(action_category=category),
            event_ref=f"event://{category}",
        )

        assert verdict.accepted is False
        assert verdict.reason == "capability_mismatch"
        assert verdict.guard_decision.decision == "block"
        assert verdict.guard_decision.attributes["capability"] == f"{category}:execute"


def test_no_go_policy_can_escalate_identity_decision() -> None:
    """An irreversible high-risk action is blocked by the no-go policy."""
    registry = _registry()
    passport = registry.issue_passport(
        agent_id="tenant-a/worker/physical",
        role="worker",
        tenant_id="tenant-a",
        capabilities=("physical:act",),
    )

    verdict = registry.evaluate_action(
        passport=passport,
        required_capability="physical:act",
        risk_envelope=_risk(action_category="physical", reversibility="irreversible"),
        event_ref="event://physical-1",
    )

    assert verdict.accepted is False
    assert verdict.reason == "no_go_irreversible_risk"
    assert verdict.guard_decision.decision == "block"


@pytest.mark.parametrize(
    ("reviewed", "expected"),
    [
        (False, "no_go_irreversibility_forecast"),
        (True, "no_go_reviewed_irreversibility_forecast"),
    ],
    ids=["forecast", "reviewed-forecast"],
)
def test_forecast_block_keeps_the_policy_reason(
    reviewed: bool, expected: NoGoBlockReason
) -> None:
    """A block through the irreversibility forecast keeps its declared reason."""
    forecaster = _FixedForecaster()
    policy = NoGoPolicy(
        default_threshold=0.95,
        irreversible_threshold=0.95 if reviewed else 0.5,
        irreversibility_forecaster=forecaster,
        forecast_action_keys=("capability",),
        reviewed_irreversibility_threshold=_reviewed_threshold() if reviewed else None,
    )
    registry = _registry(policy=policy)
    passport = registry.issue_passport(
        agent_id="tenant-a/worker/tool",
        role="worker",
        tenant_id="tenant-a",
        capabilities=("tool:search",),
    )

    verdict = registry.evaluate_action(
        passport=passport,
        required_capability="tool:search",
        risk_envelope=_risk(calibrated_threshold=0.05),
        event_ref="event://forecast-1",
    )

    assert verdict.accepted is False
    assert verdict.reason == expected
    assert verdict.detail == expected
    assert verdict.guard_decision.decision == "block"
    assert forecaster.calls == [("tool:search",)]


def test_threshold_block_keeps_the_policy_reason() -> None:
    """A risk score at the envelope no-go threshold blocks with its reason."""
    registry = _registry()
    passport = registry.issue_passport(
        agent_id="tenant-a/worker/tool",
        role="worker",
        tenant_id="tenant-a",
        capabilities=("tool:search",),
    )

    verdict = registry.evaluate_action(
        passport=passport,
        required_capability="tool:search",
        risk_envelope=_risk(calibrated_threshold=0.05, no_go_threshold=0.05),
        event_ref="event://threshold-1",
    )

    assert verdict.accepted is False
    assert verdict.reason == "no_go_threshold_exceeded"


def test_a_policy_block_reason_of_its_own_is_reported_as_policy_blocked() -> None:
    """A subclass reason outside the declared set keeps the raw reason in detail."""
    registry = _registry(
        policy=_TenantFreezePolicy(enable_irreversibility_forecast=False)
    )
    passport = registry.issue_passport(
        agent_id="tenant-a/worker/tool",
        role="worker",
        tenant_id="tenant-a",
        capabilities=("tool:search",),
    )

    verdict = registry.evaluate_action(
        passport=passport,
        required_capability="tool:search",
        risk_envelope=_risk(),
        event_ref="event://freeze-1",
    )

    assert verdict.accepted is False
    assert verdict.reason == "no_go_policy_blocked"
    assert verdict.detail == "tenant_freeze"
    assert verdict.guard_decision.reason == "tenant_freeze"


def test_every_no_go_block_reason_is_a_passport_reason() -> None:
    """The passport reasons list every reason the no-go policy blocks with."""
    block_reasons = set(get_args(NoGoBlockReason))

    assert block_reasons == {
        "no_go_irreversible_risk",
        "no_go_reviewed_irreversibility_forecast",
        "no_go_irreversibility_forecast",
        "no_go_threshold_exceeded",
    }
    assert block_reasons <= set(get_args(PassportRegistryReason))
    assert all(is_no_go_block_reason(reason) for reason in block_reasons)
    assert not is_no_go_block_reason("tenant_freeze")


@pytest.mark.parametrize("review_required", [False, True])
def test_an_irreversible_block_asks_for_review_only_when_the_policy_requires_it(
    review_required: bool,
) -> None:
    """An irreversible block without required review is not marked for review.

    The block is the same either way; only its review flag follows the
    policy's ``require_human_review_for_irreversible``.
    """
    policy = NoGoPolicy(
        irreversible_threshold=0.5,
        require_human_review_for_irreversible=review_required,
        enable_irreversibility_forecast=False,
    )
    decision = GuardDecision(
        decision="warn",
        risk_score=0.62,
        confidence_low=0.55,
        confidence_high=0.78,
        policy_id="policy.physical",
        reason="trajectory_uncertain",
        tenant_safe_explanation="The physical action has unresolved risk.",
        evidence_refs=("physical:trajectory",),
        verifier_signals=(),
        risk_envelope=_risk(action_category="physical", reversibility="irreversible"),
    )

    verdict = policy.evaluate(decision)

    assert verdict.decision == "block"
    assert verdict.reason == "no_go_irreversible_risk"
    assert verdict.requires_human_review is review_required
    assert verdict.original_decision == decision


def test_event_linked_coherence_history_exports_without_payloads() -> None:
    """The export links coherence to events and carries no payload text."""
    registry = _registry()
    passport = registry.issue_passport(
        agent_id="tenant-a/worker/tool",
        role="worker",
        tenant_id="tenant-a",
        capabilities=("tool:search",),
    )

    registry.record_coherence(
        agent_id=passport.agent_id,
        event_ref="event://score-1",
        coherence_score=0.91,
        decision="allow",
    )
    registry.record_coherence(
        agent_id=passport.agent_id,
        event_ref="event://score-2",
        coherence_score=0.62,
        decision="warn",
    )
    exported = registry.export_agent(passport.agent_id)
    rendered = repr(exported)

    assert exported["agent_id"] == passport.agent_id
    assert exported["capabilities"] == ["tool:search"]
    assert exported["coherence_history"][0]["event_ref"] == "event://score-1"
    assert exported["coherence_summary"]["count"] == 2
    assert exported["coherence_summary"]["minimum"] == 0.62
    assert "prompt" not in rendered.lower()
    assert "credential" not in rendered.lower()
    assert "secret" not in rendered.lower()


def test_registry_uses_rust_mean_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The summary mean comes from the Rust kernel when it is available."""
    monkeypatch.setattr(registry_mod, "_RUST_AGENT_IDENTITY", True)
    called = {"count": 0}

    def _mean(values: list[float]) -> float:
        called["count"] += 1
        return sum(values) / len(values)

    monkeypatch.setattr(registry_mod, "rust_mean", _mean, raising=True)

    registry = _registry()
    passport = registry.issue_passport(
        agent_id="tenant-a/worker/tool",
        role="worker",
        tenant_id="tenant-a",
        capabilities=("tool:search",),
    )
    registry.record_coherence(
        agent_id=passport.agent_id,
        event_ref="event://score-1",
        coherence_score=0.91,
        decision="allow",
    )
    registry.record_coherence(
        agent_id=passport.agent_id,
        event_ref="event://score-2",
        coherence_score=0.61,
        decision="warn",
    )
    exported = registry.export_agent(passport.agent_id)
    assert exported["coherence_summary"]["mean"] == pytest.approx(0.76)
    assert called["count"] >= 1


def test_registry_rust_mean_type_error_is_mandatory_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Rust kernel type error is raised, not replaced by Python."""
    monkeypatch.setattr(registry_mod, "_RUST_AGENT_IDENTITY", True)
    monkeypatch.setattr(
        registry_mod,
        "rust_mean",
        lambda _values: (_ for _ in ()).throw(TypeError("ffi signature mismatch")),
        raising=True,
    )

    registry = _registry()
    passport = registry.issue_passport(
        agent_id="tenant-a/worker/tool",
        role="worker",
        tenant_id="tenant-a",
        capabilities=("tool:search",),
    )
    registry.record_coherence(
        agent_id=passport.agent_id,
        event_ref="event://score-1",
        coherence_score=0.8,
        decision="allow",
    )
    registry.record_coherence(
        agent_id=passport.agent_id,
        event_ref="event://score-2",
        coherence_score=0.6,
        decision="warn",
    )
    with pytest.raises(TypeError, match="ffi signature mismatch"):
        registry.export_agent(passport.agent_id)


def test_history_entry_rejects_empty_event_and_decision() -> None:
    """A history entry refuses a blank event, a blank decision and NaN."""
    with pytest.raises(ValueError, match="event_ref"):
        registry_mod.CoherenceHistoryEntry(
            event_ref=" ",
            coherence_score=0.5,
            decision="allow",
        )
    with pytest.raises(ValueError, match="decision"):
        registry_mod.CoherenceHistoryEntry(
            event_ref="event://score",
            coherence_score=0.5,
            decision=" ",
        )
    with pytest.raises(ValueError, match="coherence_score"):
        registry_mod.CoherenceHistoryEntry(
            event_ref="event://score",
            coherence_score=float("nan"),
            decision="allow",
        )


def test_registry_rejects_bad_history_limit() -> None:
    """A history limit of zero is refused."""
    with pytest.raises(ValueError, match="history_limit"):
        AgentPassportRegistry(
            signer=PassportSigner(
                active_key=b"p" * 32,
                active_key_id="k1",
                default_ttl_seconds=60.0,
                clock=_ManualClock(),
            ),
            history_limit=0,
        )


def test_record_coherence_rejects_blank_agent_id_and_export_rejects_blank_id() -> None:
    """Recording and exporting refuse a blank agent id."""
    registry = _registry()

    with pytest.raises(ValueError, match="agent_id"):
        registry.record_coherence(
            agent_id=" ",
            event_ref="event://score",
            coherence_score=0.5,
            decision="allow",
        )
    with pytest.raises(ValueError, match="agent_id"):
        registry.export_agent(" ")


def test_history_limit_keeps_latest_event_summaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The history keeps only the latest entries up to its limit."""
    monkeypatch.setattr(registry_mod, "_RUST_AGENT_IDENTITY", False)
    registry = AgentPassportRegistry(
        signer=PassportSigner(
            active_key=b"p" * 32,
            active_key_id="k1",
            default_ttl_seconds=60.0,
            clock=_ManualClock(),
        ),
        history_limit=2,
    )
    passport = registry.issue_passport(
        agent_id="tenant-a/worker/tool",
        role="worker",
        tenant_id="tenant-a",
        capabilities=("tool:search",),
    )

    for index, score in enumerate((0.1, 0.4, 0.9), start=1):
        registry.record_coherence(
            agent_id=passport.agent_id,
            event_ref=f"event://score-{index}",
            coherence_score=score,
            decision="allow",
        )

    exported = registry.export_agent(passport.agent_id)
    assert [row["event_ref"] for row in exported["coherence_history"]] == [
        "event://score-2",
        "event://score-3",
    ]
    assert exported["coherence_summary"] == {
        "count": 2,
        "minimum": 0.4,
        "mean": pytest.approx(0.65),
        "latest": 0.9,
    }


def test_registered_agent_without_history_exports_empty_summary() -> None:
    """An agent with no history exports an all-zero summary."""
    registry = _registry()
    passport = registry.issue_passport(
        agent_id="tenant-a/worker/tool",
        role="worker",
        tenant_id="tenant-a",
        capabilities=("tool:search",),
    )

    exported = registry.export_agent(passport.agent_id)

    assert exported["coherence_history"] == []
    assert exported["coherence_summary"] == {
        "count": 0,
        "minimum": 0.0,
        "mean": 0.0,
        "latest": 0.0,
    }


def test_python_mean_and_sum_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Python mean and sum helpers match their definitions."""
    monkeypatch.setattr(registry_mod, "_RUST_AGENT_IDENTITY", False)

    assert registry_mod._mean_float([]) == 0.0
    assert registry_mod._sum_float([0.2, 0.3, 0.4]) == pytest.approx(0.9)
    assert registry_mod._mean_float([0.2, 0.3, 0.4]) == pytest.approx(0.3)


def test_rust_sum_helper_is_used_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The sum comes from the Rust kernel when it is available."""
    monkeypatch.setattr(registry_mod, "_RUST_AGENT_IDENTITY", True)
    called = {"count": 0}

    def _sum(values: list[float]) -> float:
        called["count"] += 1
        return sum(values)

    monkeypatch.setattr(registry_mod, "rust_sum_f64", _sum, raising=True)

    assert registry_mod._sum_float([0.2, 0.3]) == pytest.approx(0.5)
    assert called["count"] == 1

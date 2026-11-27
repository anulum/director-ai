# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — the passport registry refuses incomplete requests
"""The passport registry refuses a revocation or an action request it cannot act on.

A revocation needs a reason and the exact signature it revokes. An action
evaluation needs a capability and an event reference. An export needs a
registered agent. None of these refusals had a test: the coverage pattern
``pass`` matched ``passport`` in each enclosing signature or call and hid them.
"""

from __future__ import annotations

import dataclasses

import pytest

from director_ai.core.agent_identity import (
    AgentPassport,
    AgentPassportRegistry,
    PassportSigner,
)
from director_ai.core.guard_control import RiskEnvelope


def _registry() -> AgentPassportRegistry:
    """Return a registry with a fixed signing key and a fixed clock.

    Returns
    -------
    AgentPassportRegistry
        A registry whose passports live 60 seconds.
    """
    return AgentPassportRegistry(
        signer=PassportSigner(
            active_key=b"p" * 32,
            active_key_id="k1",
            default_ttl_seconds=60.0,
            clock=lambda: 1_000.0,
        ),
    )


def _risk() -> RiskEnvelope:
    """Return a reversible tool action's risk envelope.

    Returns
    -------
    RiskEnvelope
        The envelope every evaluation here uses.
    """
    return RiskEnvelope(
        action_category="tool",
        reversibility="reversible",
        domain="regulated",
        calibrated_threshold=0.5,
        no_go_threshold=0.85,
    )


def _issued(registry: AgentPassportRegistry) -> AgentPassport:
    """Issue one passport with the ``tool:search`` capability.

    Parameters
    ----------
    registry : AgentPassportRegistry
        The registry that signs and registers it.

    Returns
    -------
    AgentPassport
        The registered passport.
    """
    return registry.issue_passport(
        agent_id="tenant-a/worker/tool",
        role="worker",
        tenant_id="tenant-a",
        capabilities=("tool:search",),
    )


def _accepted(registry: AgentPassportRegistry, passport: AgentPassport) -> bool:
    """Return whether the registry still allows the passport's capability.

    Parameters
    ----------
    registry : AgentPassportRegistry
        The registry asked.
    passport : AgentPassport
        The passport presented.

    Returns
    -------
    bool
        Whether the evaluation accepted the action.
    """
    verdict = registry.evaluate_action(
        passport=passport,
        required_capability="tool:search",
        risk_envelope=_risk(),
        event_ref="event://tool-1",
    )
    return verdict.accepted


@pytest.mark.parametrize("reason", ["", "   "])
def test_a_revocation_without_a_reason_is_refused_and_changes_nothing(
    reason: str,
) -> None:
    """A blank reason is refused, and the passport stays valid."""
    registry = _registry()
    passport = _issued(registry)
    with pytest.raises(ValueError, match="reason must be non-empty"):
        registry.revoke(passport, reason=reason)
    assert _accepted(registry, passport) is True


def test_a_revocation_needs_the_signature_it_revokes() -> None:
    """A passport without a signature cannot be revoked, and the signed one stays valid."""
    registry = _registry()
    passport = _issued(registry)
    unsigned = dataclasses.replace(passport, signature="")
    with pytest.raises(ValueError, match="signature is required for revocation"):
        registry.revoke(unsigned, reason="operator_rotation")
    assert _accepted(registry, passport) is True


@pytest.mark.parametrize(
    ("capability", "event_ref", "message"),
    [
        ("", "event://tool-1", "required_capability must be non-empty"),
        ("  ", "event://tool-1", "required_capability must be non-empty"),
        ("tool:search", "", "event_ref must be non-empty"),
        ("tool:search", "\t", "event_ref must be non-empty"),
    ],
)
def test_an_action_needs_a_capability_and_an_event(
    capability: str, event_ref: str, message: str
) -> None:
    """An evaluation without a capability or an event reference is refused."""
    registry = _registry()
    passport = _issued(registry)
    with pytest.raises(ValueError, match=message):
        registry.evaluate_action(
            passport=passport,
            required_capability=capability,
            risk_envelope=_risk(),
            event_ref=event_ref,
        )


def test_exporting_an_unregistered_agent_is_refused() -> None:
    """Only a registered agent can be exported."""
    registry = _registry()
    _issued(registry)
    with pytest.raises(KeyError, match="is not registered"):
        registry.export_agent("tenant-a/worker/unknown")

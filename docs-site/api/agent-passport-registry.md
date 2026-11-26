# Agent Passport Registry

The agent passport registry makes signed agent identity, capability claims, and
coherence history auditable through the shared guard-control contracts.

## Decision Semantics

`AgentPassportRegistry` wraps the existing HMAC passport signer and verifier.
It fails closed when a passport cannot be verified:

- expired passports return a `block` guard decision
- unknown and retired key ids return a `block` guard decision
- a passport issued more than `clock_skew_seconds` (default 60 s) in the future
  returns a `block` guard decision
- a passport whose lifetime, `expires_at - issued_at`, exceeds the signer's
  `max_lifetime_seconds` returns a `block` guard decision, even with a valid
  signature
- a passport that never expires returns a `block` guard decision unless the
  signer was built with `allow_non_expiring=True`
- revoked passport signatures return a `block` guard decision
- missing capabilities return a `block` guard decision for tool, physical, and
  training actions
- no-go policy escalation is applied after passport and capability checks

`PassportActionVerdict.reason` names the check that decided:
`passport_allowed`, `passport_invalid`, `passport_revoked`,
`capability_mismatch`, or the no-go policy's own block reason
(`no_go_irreversible_risk`, `no_go_reviewed_irreversibility_forecast`,
`no_go_irreversibility_forecast` or `no_go_threshold_exceeded`). A
`NoGoPolicy` subclass that blocks for a reason of its own gives
`no_go_policy_blocked`, and its raw reason stays in `detail`.

```python
from director_ai.core.agent_identity import AgentPassportRegistry, PassportSigner
from director_ai.core.guard_control import RiskEnvelope

signer = PassportSigner(
    active_key=b"x" * 32,
    active_key_id="k1",
)
registry = AgentPassportRegistry(signer=signer)
passport = registry.issue_passport(
    agent_id="tenant-a/worker/tool",
    role="worker",
    tenant_id="tenant-a",
    capabilities=("tool:search",),
)

verdict = registry.evaluate_action(
    passport=passport,
    required_capability="tool:search",
    risk_envelope=RiskEnvelope(
        action_category="tool",
        reversibility="reversible",
        domain="regulated",
        calibrated_threshold=0.5,
        no_go_threshold=0.85,
    ),
    event_ref="event://tool-call-1",
)
```

The returned `PassportActionVerdict.guard_decision` can be serialised directly
to a `SafetyEvent` with the same tenant-safe path used by other guard-control
modules.

## Rotation And Revocation

`rotate_signer()` delegates to the existing `PassportSigner.rotate()` path. Old
passports keep verifying under the rotated-out inactive key until they expire,
are revoked, or the key is retired. `retire_signer_key()` delegates to
`PassportSigner.retire()`. Every passport under a retired key is refused from
then on, and the key id cannot become active again. Retire an old key once its
passports have expired, and at once if it may have leaked. The active key cannot
be retired.

```python
registry.rotate_signer(new_active_key=b"y" * 32, new_active_key_id="k2")
registry.revoke(passport, reason="operator_rotation")
registry.retire_signer_key("k1")
```

## Lifetimes And Trust

The signer uses HMAC-SHA-256, so every verifier holds the key and could also
mint a passport. These passports suit one trust domain, where the issuers and
the verifiers are the same operator. Because any key holder can sign any
lifetime, the verifier applies its own limits to every passport, whoever signed
it:

- `max_lifetime_seconds` caps `expires_at - issued_at`. It defaults to
  `default_ttl_seconds`, which is 24 hours. `issue()` refuses a longer
  `ttl_seconds`, and `verify()` refuses a longer lifetime.
- `clock_skew_seconds` bounds how far `issued_at` may lie ahead of the
  verifier's clock.
- A passport that never expires (`ttl_seconds=0`, `expires_at == 0.0`) needs
  `allow_non_expiring=True` on the signer, both to issue and to verify. Pass the
  deployment's `production_mode` to the signer. Production refuses
  `allow_non_expiring`.
- Timestamps must be finite. A `NaN` expiry would otherwise never compare as
  expired.

An empty `tenant_id` is the default namespace, as everywhere else in
Director-AI. It never grants authority over other tenants.

Revocation is exact-signature based. This lets operators revoke one issued
passport without invalidating every passport for the same agent id.

## Coherence History

`record_coherence()` links coherence outcomes to event references, not raw
prompts or completions. `export_agent()` returns a privacy-preserving summary:

- agent id, role, tenant id, capabilities, key id, issue time, expiry time
- revoked flag
- event-linked coherence scores and decisions
- aggregate count, minimum, mean, and latest coherence

It does not export signatures, signing keys, credentials, raw prompts, raw
completions, tool payloads, or retrieved evidence text.

## Full API

::: director_ai.core.agent_identity.registry.AgentPassportRegistry

::: director_ai.core.agent_identity.registry.PassportActionVerdict

::: director_ai.core.agent_identity.registry.CoherenceHistoryEntry

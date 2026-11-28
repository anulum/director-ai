<!--
SPDX-License-Identifier: Apache-2.0
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
Director-AI — Halt Recovery Patterns
-->

# Halt Recovery Patterns

Structured recovery is for parser-facing streams where a halt must not leave
downstream systems trying to parse unsafe partial text. Plain text streams keep
the normal hard-interrupt behaviour unless the caller passes
`StructuredRecoveryConfig`.

## Parser-safe recovery

Use `last_valid` when the downstream system expects JSON, tool-call envelopes,
or reasoning-chain envelopes. Run the blocks in page order. The scorer and
stream use a local receipt policy and fixed prefix scores.

```python
from director_ai.core import (
    CoherenceScorer,
    GroundTruthStore,
    StreamingKernel,
    StructuredRecoveryConfig,
)

store = GroundTruthStore()
store.add("return policy", "Returns require a receipt.")
scorer = CoherenceScorer(use_nli=False, ground_truth_store=store)
kernel = StreamingKernel(hard_limit=0.5)
checkpoint = '{"status":"pending"}'
json_session = kernel.stream_tokens(
    [checkpoint, '{"status":'],
    coherence_callback=lambda prefix: 0.9 if prefix == checkpoint else 0.2,
    scorer=scorer,
    prompt="What does the return policy require?",
    structured_recovery=StructuredRecoveryConfig(
        kind="json",
        policy="last_valid",
        json_schema={"type": "object"},
    ),
)

assert json_session.halted
recovery = json_session.structured_recovery
assert recovery is not None and recovery.valid
assert recovery.last_valid_output == checkpoint
print(recovery.last_valid_output)
```

The recovery layer never completes braces, invents tool arguments, or generates
replacement reasoning. It only returns a checkpoint that was valid before the
halt.

## Recovery policies

| Policy | Use when | Returned payload |
| --- | --- | --- |
| `last_valid` | A parser can safely continue from the last validated checkpoint. | `last_valid_output` plus `halted_at` |
| `redacted` | Regulated review queues must not expose partial text. | Halt metadata without payload text |
| `raw_partial` | An operator explicitly needs the exact halted text for forensics. | `raw_partial`, marked invalid |

Choose `last_valid` for normal JSON, tool-call, and reasoning-chain recovery.
Choose `redacted` when policy requires review before exposing generated text.
Use `raw_partial` only in controlled diagnostics, because downstream parsers
must treat it as invalid.

## KB refresh

Use this when halt evidence points to stale or missing facts:

- inspect `session.halt_evidence_structured` and the latest safety event
- refresh, retract, or replace the source facts
- rerun the halted prompt in dry-run mode
- lower thresholds only after the source state is verified

## Threshold rollback

Use this when a recent tuning profile increases false halts:

- restore the previous profile overlay
- keep `StructuredRecoveryConfig(policy="last_valid")` while validating the
  rollback
- compare halt rate and false-positive feedback before promoting the profile

## Human review routing

Use `redacted` for review queues where partial text must not be shown until an
operator approves evidence release. The reviewer receives halt metadata, the
token offset, and the safety event ID instead of the raw partial payload.

```python
manifest = {
    "find_receipt": {
        "parameters": {"reference": {"type": "string"}},
        "returns": "receipt metadata",
    }
}
review_kernel = StreamingKernel(hard_limit=0.5)
redacted = review_kernel.stream_tokens(
    ['{"function_name":"find_receipt","arguments":'],
    coherence_callback=lambda _: 0.2,
    structured_recovery=StructuredRecoveryConfig(
        kind="tool_call",
        policy="redacted",
        tool_manifest=manifest,
    ),
)

assert redacted.halted
assert redacted.structured_recovery is not None
assert redacted.structured_recovery.raw_partial == ""
assert redacted.structured_recovery.last_valid_output == ""
print(redacted.safety_events[-1].event_id)
```

## Approval-gated correction

Use `CorrectionLoop` when a halted response needs a corrected candidate.
The example supplies a recorded verifier outcome and a sample approval ID. The loop consumes verifier signals, emits an unreleased
`CorrectionProposal`, and releases candidate text only after both conditions
hold:

- cross-verifier consensus returns `allow`
- an operator supplies a non-empty approval ID

```python
from director_ai.core import CorrectionLoop
from director_ai.core.guard_control import RiskEnvelope, VerifierSignal
from director_ai.core.scoring.consensus import CrossVerifierConsensus

loop = CorrectionLoop(
    consensus=CrossVerifierConsensus(),
    risk_envelope=RiskEnvelope(
        action_category="text",
        reversibility="reversible",
        domain="regulated",
        calibrated_threshold=0.65,
        no_go_threshold=0.9,
    ),
    policy_id="policy.correction.regulated",
)

signal = VerifierSignal(
    verifier="example-policy-review",
    modality="text",
    score=0.08,
    verdict="supported",
    confidence_low=0.03,
    confidence_high=0.14,
    evidence_refs=("kb://return-policy",),
)
proposal = loop.propose(
    candidate_text="Returns require a receipt.",
    signals=[signal],
    evidence_refs=("kb://return-policy",),
    structured_recovery=recovery,
)

assert "candidate_text" not in proposal.to_dict()
approved = loop.approve(proposal, approval_id="sample-review")
assert loop.release(approved) == "Returns require a receipt."
```

For halted streams with structured evidence, keep the candidate builder behind
`propose_from_halt()` so it receives only evidence text, source refs, trace refs,
and the halt reason. The builder returns a `GroundedCorrectionDraft`; the loop
then runs the same consensus and approval checks before any text can be
released.

```python
from director_ai.core import GroundedCorrectionDraft
from director_ai.core.runtime.correction import HaltCorrectionContext


def build_candidate(context: HaltCorrectionContext) -> GroundedCorrectionDraft:
    """Use retrieved receipt policy text as the example correction."""
    return GroundedCorrectionDraft(
        candidate_text=context.evidence_texts[0],
        verifier_signals=(signal,),
        evidence_refs=context.source_refs,
    )


halt_evidence = json_session.halt_evidence_structured
assert halt_evidence is not None
proposal = loop.propose_from_halt(
    halt_evidence=halt_evidence,
    continuation_builder=build_candidate,
    structured_recovery=recovery,
)
assert "candidate_text" not in proposal.to_dict()
approved = loop.approve(proposal, approval_id="sample-grounded-review")
assert "receipt" in loop.release(approved)
```

The default audit payload is tenant-safe: `proposal.to_dict()` excludes the
generated candidate text and excludes raw structured-recovery payloads. Physical
or irreversible actions are rejected at proposal time and must remain in
human-review or no-go handling.

## Temporary policy fallback

Use temporary fallback only with an expiry:

- switch high-risk structured endpoints to `redacted`
- route requests to human review or asynchronous completion
- keep the hard halt active
- remove the fallback once KB or threshold repair is validated

Fallback changes must be operationally visible: record the affected endpoint,
tenant scope, expiry time, and rollback owner in the deployment change log.

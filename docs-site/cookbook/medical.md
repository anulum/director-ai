<!--
SPDX-License-Identifier: Apache-2.0
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
Director-AI — Medical cookbook
-->

# Medical Domain Cookbook

## Complete Working Example

Run the Python blocks in order. This example uses a fictional clinic's
administrative instructions and a local scorer. For clinical content, use a
model-backed scorer calibrated on reviewed evidence and involve clinicians.

```python
from director_ai.core import CoherenceScorer, GroundTruthStore, VectorGroundTruthStore

store = GroundTruthStore()
instructions = "For an appointment, check in at reception with your appointment code."
store.add("appointment check-in", instructions)
scorer = CoherenceScorer(threshold=0.4, use_nli=False, ground_truth_store=store)

query = "How do I check in for my appointment?"
approved, score = scorer.review(query, instructions)
assert approved
print(f"Supported: approved={approved}, score={score.score:.2f}")

approved, score = scorer.review(query, "The cafeteria serves lunch on weekdays.")
assert not approved
print(f"Off-topic: approved={approved}, score={score.score:.2f}")
```

## Configuration

```python
scorer = CoherenceScorer(
    threshold=0.30,
    soft_limit=0.35,
    use_nli=True,
    nli_model="yaxili96/FactCG-DeBERTa-v3-Large",
    ground_truth_store=store,
)
```

Select and calibrate thresholds on evidence from the intended workload before
using this configuration to review responses.

## Knowledge Base Setup

```python
vector_store = VectorGroundTruthStore()
vector_store.ingest([instructions, "The scheduling office takes calls on weekdays."])
assert "appointment code" in (vector_store.retrieve_context(query, top_k=1) or "")
```

## Safety Pattern

```python
from director_ai import CoherenceAgent

agent = CoherenceAgent(
    use_nli=True,
    fallback="retrieval",
    disclaimer_prefix="[Unverified information] ",
)
```

Configure a generation provider and populate the agent's knowledge base for the
deployment. A retrieval fallback returns available source material after a
rejection. Route clinical decisions through the clinical review workflow.

## Risk Reduction (Illustrative Estimates)

!!! warning "These are illustrative industry estimates, not measured results from Director-AI deployments."

| Metric | Without guardrail (industry baseline) | With Director-AI (threshold=0.30) |
|--------|--------------------|---------------------------------|
| Hallucinated dosage/contraindication rate | 8–15% (model-dependent, per published LLM medical benchmarks) | < 1% estimated with verified KB (not yet validated on clinical data) |
| Clinician review time per AI response | 45 sec (read + verify manually) | 10 sec (review evidence chunk) — estimated |
| Unsupported text emitted before a halt | Measure on representative streams | Measure the prefix delivered before each halt |

**Cost model (illustrative, not measured):** At 500 medical queries/day, reducing manual review from 45s to 10s would save ~4.8 clinician-hours/day (~$175K/year at $150/hr). These figures are planning estimates based on industry rates, not measured deployment data. Validate on your own workload before budgeting.

## Key Considerations

- **Fallback**: use reviewed sources or route the request to clinical review
- **Log all rejections** with full evidence for clinical review
- **Tune threshold on your data** — CoherenceScorer scores cluster 0.25–0.35; start at 0.30 and adjust based on your domain's FPR
- **Regular KB updates** — medical guidelines change frequently

<!--
SPDX-License-Identifier: Apache-2.0
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
Director-AI — Legal cookbook
-->

# Legal Domain Cookbook

## Complete Working Example

Run the Python blocks in order. The initial local review demonstrates how to
check a draft against the supplied source text. Validate the production scorer
and the authority of the sources on your own workload.

```python
from director_ai.core import CoherenceScorer, GroundTruthStore

store = GroundTruthStore()  # empty — populate with your KB
store.add(
    "statute of limitations",
    "The statute of limitations for personal injury in California is 2 years.",
)
store.add(
    "contract elements",
    "A contract requires offer, acceptance, consideration, and mutual assent.",
)

scorer = CoherenceScorer(threshold=0.30, use_nli=False, ground_truth_store=store)

# Correct → approved
approved, score = scorer.review(
    "California injury statute of limitations?",
    "The statute of limitations for personal injury in California is 2 years.",
)
assert approved
print(f"Correct: approved={approved}, score={score.score:.2f}")

# Wrong → rejected
approved, score = scorer.review(
    "California injury statute of limitations?",
    "There is no statute of limitations for personal injury in California.",
)
assert not approved
print(f"Wrong:   approved={approved}, score={score.score:.2f}")
```

## Configuration

```python
from director_ai import CoherenceScorer, VectorGroundTruthStore

store = VectorGroundTruthStore()
store.ingest(
    [
        "The statute of limitations for personal injury in California is 2 years.",
        "Attorney-client privilege protects communications made for legal advice.",
        "A contract requires offer, acceptance, consideration, and mutual assent.",
    ]
)

scorer = CoherenceScorer(
    threshold=0.30,  # CoherenceScorer scores cluster 0.25–0.55; tune on your data
    soft_limit=0.35,
    use_nli=True,
    ground_truth_store=store,
)
```

## Cost Savings (Illustrative Estimates)

!!! warning "These are illustrative planning estimates based on industry rates, not measured Director-AI deployment data. The legal domain has not yet been validated on CUAD or other legal NLI benchmarks (OOM on 6GB VRAM during evaluation). Validate on your own corpus."

| Metric | Without guardrail (industry baseline) | With Director-AI (threshold=0.30) |
|--------|--------------------|---------------------------------|
| Hallucinated citation rate | 12–19% (model-dependent, per published LLM legal benchmarks) | < 1% estimated with contract KB |
| Lawyer review hours per 100 AI drafts | 50 hrs | 12 hrs (review flagged only) — estimated |
| Annual review cost (1,000 queries/day) | ~$5.5M | ~$1.3M — estimated |

**Cost model (illustrative):** At $300/hr associate rate and 1,000 AI-assisted queries/day, reducing review burden by 76% would save ~$4.2M/year. These are planning estimates. Measure on your own workload.

## Key Considerations

- **Tune thresholds on your data**: CoherenceScorer outputs 0.25–0.55; start at 0.30 and adjust
- **Flag borderline scores**: soft_limit=0.35 flags near-threshold responses for human review
- **Retrieval fallback**: always cite sources rather than hallucinate
- **Audit trail**: enable `AuditLogger` for compliance

```python
from director_ai.core.safety.audit import AuditLogger

audit = AuditLogger(path="legal-reviews.jsonl")
audit.log_review(
    "Review this draft for source attribution",
    "The draft needs a source citation.",
    approved=False,
    score=0.2,
)
```

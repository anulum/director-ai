<!--
SPDX-License-Identifier: Apache-2.0
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
Director-AI — Case studies
-->

# Case Studies

!!! info "These case studies describe deployment patterns with estimated results. Detection rates and cost figures are illustrative projections, not measured production data, unless explicitly stated otherwise."

Run each Python block on its own. The examples use local data and scoring to
show the integration points.

## Legal RAG Assistant

The example retrieves a fictional contract clause from the default vector
store. For a deployment, choose an embedding backend and calibrate the model on
reviewed contract evidence.

```python
from director_ai import CoherenceScorer, VectorGroundTruthStore

clause = "Clause 12 sets the total liability cap at the fees paid in the last year."
store = VectorGroundTruthStore()
store.ingest([clause])
query = "What is the liability cap?"
assert clause in (store.retrieve_context(query, top_k=1) or "")
scorer = CoherenceScorer(ground_truth_store=store, use_nli=False)
approved, score = scorer.review(query, clause)
print(f"Approved: {approved}; coherence: {score.score:.2f}")
```

**Illustrative planning figures** (14 days, 1,247 queries/day):

| Metric | Before Director-AI | After |
|--------|-------------------|-------|
| Hallucinated citations | 19% | 0.7% |
| False-halt rate | — | 0.9% |
| Median latency overhead | — | +11 ms |
| User satisfaction | 3.2/5 | 4.6/5 |

Measure citation errors and false halts on labelled contract examples before
choosing a threshold.

**Estimated annual value (illustrative):** Halving lawyer review time on AI-drafted responses at $300/hr, 1,247 queries/day, 2 min saved per flagged query → ~$230K/year in reduced review costs. This is a planning estimate based on assumed workflow savings, not measured deployment data.

## Finance Research Agent

**Setup**: 8-step research pipeline via CrewAI.

```python
from director_ai import CoherenceScorer, GroundTruthStore

filing = "The fictional issuer made its quarterly filing on 15 December."
store = GroundTruthStore()
store.add("quarterly filing", filing)
scorer = CoherenceScorer(threshold=0.30, ground_truth_store=store, use_nli=False)
approved, score = scorer.review(
    "When did the issuer make its quarterly filing?", filing
)
assert approved
print(f"Coherence: {score.score:.2f}")
```

The example reviews a claim against a supplied filing excerpt. For
agent tool wiring and provider setup, see the [CrewAI integration](../integrations/crewai.md).

**Estimated annual value (illustrative):** Preventing one wrong SEC figure per quarter from reaching analysts. A single misquoted revenue number caught before distribution avoids potential regulatory scrutiny and reputational damage — conservatively $50K–$500K in risk avoidance per incident. This is a risk-based estimate, not measured deployment data.

## Creative Writing Co-Pilot

**Setup**: Long-form fiction with user-provided world bible as KB.

```python
from director_ai import CoherenceScorer, GroundTruthStore

store = GroundTruthStore()
store.add("protagonist", "Kael is a frost mage from the Northern Reach.")
store.add("magic system", "Only three schools of magic exist: frost, flame, void.")
scorer = CoherenceScorer(
    ground_truth_store=store, threshold=0.4, soft_limit=0.5, use_nli=False
)
draft = "Kael is a frost mage from the Northern Reach."
approved, score = scorer.review("Where is Kael from?", draft)
print(f"Approved: {approved}; warning: {score.warning}")
```

**Illustrative planning figures**:

| Metric | Director-AI | Llama Guard 3 |
|--------|------------|---------------|
| False-halt rate (creative text) | 2.1% | 14% |
| Factual consistency with world bible | 94% | N/A (no KB) |
| Latency overhead | +15 ms | +300 ms |

Between the hard threshold and `soft_limit`, approved results carry a
warning. Use reviewed drafts to choose the thresholds for each editorial stage.

**Estimated annual value (illustrative):** Reducing continuity-error editing passes from 3 to 1 per chapter. For a 20-chapter novel, saves ~40 hours of editorial time at $75/hr → ~$3K per book project. This is a planning estimate based on assumed workflow improvements.

## Deployment patterns

### Warnings during development

```python
import logging

from director_ai import CoherenceScorer, GroundTruthStore

store = GroundTruthStore()
store.add("return policy", "Returns require a receipt.")
scorer = CoherenceScorer(
    threshold=0.3, soft_limit=0.5, ground_truth_store=store, use_nli=False
)
approved, score = scorer.review(
    "What is the return policy?", "Returns require a receipt."
)
if score.warning:
    logging.warning("Low coherence: %s", score.score)
```

### Strict mode (production)

```python
from director_ai import CoherenceScorer

scorer = CoherenceScorer(
    threshold=0.6,
    strict_mode=True,
    use_nli=True,
    require_model_backed_nli=True,
)
```

### Agent with fallback

```python
from director_ai import CoherenceAgent

agent = CoherenceAgent(use_nli=False, fallback="retrieval")
agent.store.add("refund policy", "Refunds require a receipt.")
result = agent.process("What is the refund policy?")
if result.fallback_used:
    print("Returned retrieved source text.")
elif result.halted:
    print("No approved answer or matching source.")
```

This local example uses the default demonstration generator. For a service,
configure its provider explicitly and populate the store with reviewed sources.

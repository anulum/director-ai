<!--
SPDX-License-Identifier: Apache-2.0
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
Director-AI — Long-context retrieval drift
-->

# Long-Context RAG Drift

Long responses can introduce claims that have no basis in the retrieved
passages. Inspecting evidence per claim helps locate drift that one
response-level score can hide.

## Inspect claims and their sources

Run the examples in order. The first block uses local lexical verification
to show which claims have matching evidence. A production deployment can
supply a model-backed NLI scorer to `VerifiedScorer` and calibrate the
resulting decisions against labelled examples. Check numeric terms
separately when using lexical verification.

```python
from director_ai.core.scoring.verified_scorer import VerifiedScorer

source = (
    "The fictional company Fable Supply recorded 12 shipments in April. "
    "Fable Supply delivered from the North depot."
)
draft = (
    "The fictional company Fable Supply recorded 12 shipments in April. "
    "The new offshore wind turbines supply electricity to a nearby island."
)
result = VerifiedScorer().verify(response=draft, source=source, atomic=True)
assert result.claims
assert result.supported_count >= 1
assert (
    result.contradicted_count + result.fabricated_count + result.unverifiable_count >= 1
)
for item in result.claims:
    print(f"{item.verdict}: {item.claim}")
    if item.matched_source:
        print(f"  Source: {item.matched_source}")
```

## Inspect divergence by response chunk

`NLIScorer.score_chunked` splits larger inputs within its token budget. The
second return value has one divergence score per response chunk. Chunks can
contain multiple sentences. Use the worst-chunk aggregate when any high
divergence chunk should dominate the result. This example uses the offline
heuristic mode and a small token budget to illustrate the shape of the
signal.

```python
from director_ai.core.scoring.nli import NLIScorer

nli = NLIScorer(use_model=False, max_length=40)
divergence, chunk_scores = nli.score_chunked(
    premise=source,
    hypothesis=draft,
    inner_agg="min",
    outer_agg="max",
)
assert len(chunk_scores) > 1
assert divergence == max(chunk_scores)
print(f"Worst chunk divergence: {divergence:.3f}")
```

## Retrieve the evidence used for verification

Compose the retrieval backends directly. Here the query decomposition
backend splits a compound query and fuses the result lists.

```python
from director_ai.core.retrieval.query_decomposition import QueryDecompositionBackend
from director_ai.core.retrieval.vector_store import (
    InMemoryBackend,
    VectorGroundTruthStore,
)

store = VectorGroundTruthStore(backend=QueryDecompositionBackend(InMemoryBackend()))
store.ingest(
    [
        "Fable Supply recorded 12 shipments in April.",
        "Fable Supply delivered from the North depot.",
    ]
)
context = store.retrieve_context("April shipments and North depot", top_k=2)
assert context is not None
assert "12 shipments" in context
assert "North depot" in context
```

Use `ParentChildBackend` to return larger parent passages from matching
child chunks, `HyDEBackend` to retrieve against a generated hypothetical
answer, and `ContextualCompressionBackend` to reduce query-irrelevant
text before scoring. Measure retrieval quality and verifier error on the same
examples when deciding which backends to compose.

## See also

* [`docs/BENCHMARKS.md`](https://github.com/anulum/director-ai/blob/main/docs/BENCHMARKS.md)
  — AggreFact per-dataset scores and latency matrix.
* [`docs-site/cookbook/streaming-halt-guide.md`](./streaming-halt-guide.md)
  — catching drift *during* generation instead of post-hoc.

# VerifiedScorer

Atomic multi-span fact verification. Decomposes responses into sentences or atomic claims, ranks source sentences by NLI or word-overlap fallback, aggregates the top evidence spans for each claim, runs 5 independent signals, and reports per-claim verdicts with calibrated confidence and provenance.

```python
from director_ai import VerifiedScorer
```

## How It Works

```mermaid
graph TD
    R["Response text"] --> SPLIT_R["Split into sentences or atomic claims"]
    S["Source text"] --> SPLIT_S["Split into sentences"]
    SPLIT_R --> MATCH["Rank top-k source spans"]
    SPLIT_S --> MATCH
    MATCH --> AGG["Aggregate evidence spans"]
    AGG --> SIG["Run 5 signals per claim/evidence pair"]
    SIG --> NLI["1. NLI entailment"]
    SIG --> ENT["2. Entity consistency"]
    SIG --> NUM["3. Numerical consistency"]
    SIG --> NEG["4. Negation detection"]
    SIG --> TRC["5. Traceability"]
    NLI --> VOTE["Multi-signal vote"]
    ENT --> VOTE
    NUM --> VOTE
    NEG --> VOTE
    TRC --> VOTE
    VOTE --> VER{Verdict}
    VER -->|"support ≥ 50%"| SUP["supported"]
    VER -->|"contradict ≥ 50%"| CON["contradicted"]
    VER -->|"uncertain NLI + trace < 15%"| FAB["fabricated"]
    VER -->|"signals disagree"| UNV["unverifiable"]

    style R fill:#7c4dff,color:#fff
    style S fill:#00695c,color:#fff
    style VOTE fill:#ff8f00,color:#fff
    style SUP fill:#2e7d32,color:#fff
    style CON fill:#c62828,color:#fff
    style FAB fill:#4a148c,color:#fff
    style UNV fill:#616161,color:#fff
```

## Usage

```python
from director_ai import VerifiedScorer

vs = VerifiedScorer()  # heuristic-only (no torch required)
result = vs.verify(
    response="The plan costs $99/month. Refunds within 60 days.",
    source="Pricing: $49/month. Refunds within 30 days only.",
)

print(result.approved)  # False
print(result.confidence)  # "high"
print(result.contradicted_count)  # 2
print(result.coverage)  # 0.0

for claim in result.claims:
    print(f"  [{claim.verdict}] {claim.claim}")
    print(f"    Source: {claim.matched_source}")
    print(f"    NLI divergence: {claim.nli_divergence:.2f}")
    print(f"    Entity match: {claim.entity_match:.2f}")
    print(f"    Numbers match: {claim.numerical_match}")
    print(f"    Negation flip: {claim.negation_flip}")
    print(f"    Traceability: {claim.traceability:.2f}")
    print(f"    Confidence: {claim.confidence:.2f}")
```

## Default Review-Path Escalation

`DirectorConfig` can wire `VerifiedScorer` into normal `CoherenceScorer.review()`
calls. When `verified_scorer_enabled=True`, review results that have evidence
are escalated to atomic verification when either condition holds:

- the coherence score is within `verified_scorer_low_confidence_margin` of the
  active threshold;
- the detected task type is RAG or summarisation.

The verification payload is attached to `CoherenceScore.verified_result` with
summary fields such as `verified_approved`, `verified_coverage`, and
`verified_claim_count`. RAG and summarisation paths fail closed when verified
coverage is below `verified_scorer_min_coverage`, even if the original
coherence score passed.

Built-in `medical`, `finance`, `legal`, and `summarization` profiles enable this
guarded escalation by default.

### Atomic Claim Decomposition

Compound sentences can hide errors — one clause is correct while the other is fabricated. `atomic=True` splits compound sentences at conjunctions (`and`, `but`, `while`, `whereas`, `although`, `however`, `moreover`, `furthermore`) before matching, so each atomic claim gets its own verdict.

```python
from director_ai import VerifiedScorer

vs = VerifiedScorer()
result = vs.verify(
    response="The contract lasts 12 months and includes a 90-day refund window.",
    source="The contract lasts 12 months with a 30-day refund window.",
    atomic=True,
)

for claim in result.claims:
    print(f"  [{claim.verdict}] {claim.claim}")
    print(f"    atomic: {claim.is_atomic}")
# [supported] The contract lasts 12 months   (atomic: True)
# [contradicted] includes a 90-day refund window   (atomic: True)
```

Without `atomic=True`, the compound sentence would be matched as a single claim, potentially masking the 90-day vs 30-day contradiction.

### Multi-Span Evidence

`evidence_top_k` controls how many source spans are attached and aggregated as evidence per claim (default: 3). Each `SourceSpan` contains the matched source text, its index, and NLI divergence score. `ClaimVerdict.matched_source` keeps the best single span for compatibility; `aggregated_source`, `source_indices`, and `evidence_mode` expose the full multi-span premise used by entity, number, negation, traceability, and NLI re-scoring when an NLI scorer is available.

```python
from director_ai import VerifiedScorer

vs = VerifiedScorer()
result = vs.verify(
    response="The API supports batch processing.",
    source="The API handles single requests. Batch mode is available for enterprise. Rate limits apply.",
    evidence_top_k=3,
)

for claim in result.claims:
    print(claim.evidence_mode)
    print(claim.aggregated_source)
    for span in claim.evidence_spans:
        print(f"  [{span.nli_divergence:.2f}] {span.text}")
```

### With NLI Model

When an NLI scorer is provided, claim-to-source matching uses NLI divergence instead of word overlap. Decisive NLI support or contradiction is authoritative; traceability is retained as an auxiliary grounding signal only when NLI is unavailable or uncertain.

```python
from director_ai import NLIScorer, VerifiedScorer

nli = NLIScorer()  # requires director-ai[nli]
vs = VerifiedScorer(nli_scorer=nli)

result = vs.verify(
    response="Paris is the capital of Germany.",
    source="Paris is the capital of France.",
)
# contradicted: entity mismatch (Germany ≠ France) + NLI divergence
```

### Semantic Traceability

By default, traceability is lexical so `VerifiedScorer()` has no heavyweight runtime dependency. Production deployments can inject a semantic scorer that implements `score(premise, hypothesis) -> float`, including `EmbedBackend` from `director-ai[embed]`.

`EmbedBackend` uses a registered commit for its default checkpoint. For an
unregistered Hub checkpoint, pass its full commit SHA as `model_revision`.
You can also supply an existing local model path.

```python
from director_ai import VerifiedScorer
from director_ai.core.scoring.embed_scorer import EmbedBackend

semantic_trace = EmbedBackend()
vs = VerifiedScorer(
    nli_scorer=nli,
    traceability_scorer=semantic_trace,
    traceability_mode="semantic",
)
```

`traceability_mode="auto"` uses semantic traceability when a scorer is supplied and lexical traceability otherwise. `traceability_mode="disabled"` omits traceability from the verdict vote while still preserving the other verification signals.

## The 5 Signals

Each claim-source pair is scored by independent signals. Signals vote toward support, contradiction, or fabrication. The majority determines the verdict.

| # | Signal | Supports when | Contradicts when | Notes |
|---|--------|---------------|------------------|-------|
| 1 | **NLI entailment** | divergence < 0.35 | divergence > 0.65 | Primary signal when NLI model available. Falls back to word overlap. |
| 2 | **Entity consistency** | overlap ≥ 50% | overlap < 20% | Regex-based capitalized phrase extraction. Skipped when neither text has entities. |
| 3 | **Numerical consistency** | numbers match | numbers differ | Compares digit sequences. `None` (no vote) when neither text has numbers. |
| 4 | **Negation detection** | — | polarity flip detected | Requires ≥ 3 shared content words with opposite negation. Only votes to contradict. |
| 5 | **Traceability** | score ≥ 50% | score < 20% | Lexical content overlap by default, semantic similarity when a scorer is configured. Applied as a fabrication signal only when NLI is unavailable or uncertain. |

### Signal Interaction Table

```
NLI  Entity  Number  Negation  Trace  → Verdict
───  ──────  ──────  ────────  ─────  ─────────
sup  sup     match   no flip   high   → supported (high conf)
sup  sup     —       no flip   high   → supported (high conf)
con  low     —       —         low    → contradicted (decisive NLI)
con  sup     mismatch flip    high   → contradicted (3 signals)
sup  —       mismatch —       high   → unverifiable (signals disagree)
unc  —       —       —         <15%   → fabricated
```

## Verdicts

```mermaid
graph LR
    SIG["Signal votes"] --> CHK0{"NLI decisive?"}
    CHK0 -->|Yes| CHK2{"contradict ≥ 50%?"}
    CHK0 -->|No| CHK1{"trace < 15%?"}
    CHK1 -->|Yes| FAB["fabricated<br/>conf: 0.7+"]
    CHK1 -->|No| CHK2{"contradict ≥ 50%?"}
    CHK2 -->|Yes| CON["contradicted<br/>conf: contradict_ratio"]
    CHK2 -->|No| CHK3{"support ≥ 50%?"}
    CHK3 -->|Yes| SUP["supported<br/>conf: support_ratio"]
    CHK3 -->|No| UNV["unverifiable<br/>conf: max(ratios)"]

    style FAB fill:#4a148c,color:#fff
    style CON fill:#c62828,color:#fff
    style SUP fill:#2e7d32,color:#fff
    style UNV fill:#616161,color:#fff
```

| Verdict | Meaning | Confidence basis |
|---------|---------|-----------------|
| `supported` | Claim consistent with source | support_ratio (proportion of signals agreeing) |
| `contradicted` | Claim conflicts with source | contradict_ratio |
| `fabricated` | Claim content not traceable to source | Traceability < 15% only when NLI is unavailable or uncertain |
| `unverifiable` | Insufficient signal agreement | max(support_ratio, contradict_ratio) |

### Approval Logic

A response is **approved** only if zero claims have a `contradicted` or `fabricated` verdict with confidence ≥ 0.6.

## REST API

```bash
curl -X POST http://localhost:8080/v1/verify \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "What is the price?",
    "response": "The plan costs $99/month.",
    "source": "Pricing: $49/month."
  }'
```

Response:

```json
{
  "approved": false,
  "overall_score": 0.0,
  "confidence": "high",
  "supported": 0,
  "contradicted": 1,
  "fabricated": 0,
  "unverifiable": 0,
  "coverage": 0.0,
  "claims": [
    {
      "claim": "The plan costs $99/month.",
      "matched_source": "Pricing: $49/month.",
      "nli_divergence": 0.82,
      "entity_match": 1.0,
      "numerical_match": false,
      "negation_flip": false,
      "traceability": 0.67,
      "verdict": "contradicted",
      "confidence": 0.6
    }
  ]
}
```

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `nli_scorer` | `NLIScorer \| None` | `None` | NLI model for primary entailment signal. `None` uses word-overlap fallback for sentence matching. |
| `nli_threshold` | `float` | `0.65` | NLI divergence above this counts as contradiction signal |
| `support_threshold` | `float` | `0.35` | NLI divergence below this counts as support signal |
| `min_confidence` | `float` | `0.4` | Below this threshold, verdict falls to `unverifiable` |

## `verify()` Method Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `response` | `str` | *(required)* | LLM output to verify |
| `source` | `str` | *(required)* | Ground truth text to verify against |
| `atomic` | `bool` | `False` | Decompose compound sentences into atomic claims before matching. Catches errors hidden in compound clauses. |
| `evidence_top_k` | `int` | `3` | Number of source spans to attach as evidence per claim |

## Data Classes

### SourceSpan

A source text span that supports or contradicts a claim. Attached to `ClaimVerdict.evidence_spans`.

| Field | Type | Description |
|-------|------|-------------|
| `text` | `str` | Source sentence text |
| `index` | `int` | Position in the source text |
| `nli_divergence` | `float` | NLI divergence against the claim (0 = entailed, 1 = contradicted) |
| `entity_match` | `float` | Entity overlap with the claim (default 1.0) |
| `numerical_match` | `bool \| None` | Number consistency with the claim (default `None`) |

### ClaimVerdict

Per-claim result from multi-signal analysis.

| Field | Type | Description |
|-------|------|-------------|
| `claim` | `str` | The response sentence being verified |
| `claim_index` | `int` | Position in the response |
| `matched_source` | `str` | Best-matching source sentence |
| `source_index` | `int` | Position in the source |
| `aggregated_source` | `str` | Source-order concatenation of the selected evidence spans |
| `source_indices` | `list[int]` | Source sentence indices included in `aggregated_source` |
| `nli_divergence` | `float` | NLI divergence score (0 = entailed, 1 = contradicted) |
| `entity_match` | `float` | Jaccard overlap of named entities (0.0–1.0) |
| `numerical_match` | `bool \| None` | `True` if numbers match, `False` if mismatch, `None` if no numbers |
| `negation_flip` | `bool` | `True` if polarity differs between claim and source |
| `traceability` | `float` | Fraction of claim content words found in source (0.0–1.0) |
| `verdict` | `str` | `"supported"`, `"contradicted"`, `"fabricated"`, or `"unverifiable"` |
| `confidence` | `float` | Verdict confidence (0.0–1.0) |
| `evidence_spans` | `list[SourceSpan]` | Top-k source spans matched to this claim (controlled by `evidence_top_k`) |
| `evidence_mode` | `str` | `"single_span"` or `"multi_span"` |
| `is_atomic` | `bool` | `True` if this claim was produced by atomic decomposition |

### VerificationResult

Aggregate result across all claims.

| Field | Type | Description |
|-------|------|-------------|
| `approved` | `bool` | `True` if no high-confidence contradictions or fabrications |
| `overall_score` | `float` | Weighted average (supported=1.0, unverifiable=0.5, contradicted/fabricated=0.0) |
| `confidence` | `str` | `"high"` (avg ≥ 0.7), `"medium"` (avg ≥ 0.4), `"low"` (below 0.4) |
| `claims` | `list[ClaimVerdict]` | Per-claim verdicts |
| `supported_count` | `int` | Number of supported claims |
| `contradicted_count` | `int` | Number of contradicted claims |
| `fabricated_count` | `int` | Number of fabricated claims |
| `unverifiable_count` | `int` | Number of unverifiable claims |
| `coverage` | `float` | Fraction of claims that are supported |

`VerificationResult.to_dict()` returns a JSON-serialisable dictionary.

## Comparison with CoherenceScorer

| Aspect | CoherenceScorer | VerifiedScorer |
|--------|-----------------|----------------|
| Granularity | Whole response | Per-sentence |
| Output | Single score + approved/rejected | Per-claim verdicts with evidence |
| Signals | NLI + factual divergence (2) | NLI + entity + numeric + negation + traceability (5) |
| Fabrication detection | No | Yes (traceability signal) |
| Dependencies | Optional NLI model | Optional NLI model (works without) |
| Use case | Fast pass/fail gate | Detailed audit trail, compliance evidence |

## Full API

::: director_ai.core.scoring.verified_scorer.VerifiedScorer

# Director-AI — Performance Benchmarks

Fixture note: `benchmarks/multilingual_corpus.jsonl` contains 200 deterministic
EU-market regression cases across 8 languages. It is validated by
`tools/validate_multilingual_corpus.py` and documented in
`docs-site/benchmarks/multilingual-corpus.md`.

FrontierFail note: `benchmarks/frontierfail_seed_packet.toml` and
`benchmarks/frontierfail_cases.jsonl` define a seed regression and public
incident intake packet for production-failure benchmarking. It is explicitly not
an externally validated benchmark score; `tools/validate_frontierfail_packet.py`
enforces that boundary plus public-incident metadata, diversity, and unique
evidence-reference requirements.

PINT note: `benchmarks/pint_replication_packet.toml` and
`benchmarks/pint_seed_cases.jsonl` define a prompt-injection replication packet.
It records the upstream adapter contract and synthetic smoke cases only; it is
not an official PINT score. `tools/validate_pint_replication_packet.py` enforces
that boundary. `tools/run_pint_official_export.py` can evaluate a locally
supplied PINT-format YAML, JSON, or JSONL export while preserving the same
no-public-score-claim boundary and omitting prompt text from the result artefact.

```bash
python tools/run_pint_official_export.py /path/to/pint-export.yaml \
  --output benchmarks/results/pint_official_export_evidence.json
```

### FreshQA reference evaluation

The default reads the [authors' April 21, 2026 snapshot](https://github.com/freshllms/freshqa#freshqa)
anonymously and verifies its SHA-256. Results name the snapshot and row IDs
and group reference approval by the question's false-premise flag.

```bash
python -m benchmarks.freshqa_eval --freshqa-split test
python -m benchmarks.run_all --freshqa-only --freshqa-split test
```

Pass `--freshqa-csv /path/to/freshqa.csv` for a local author export. The
`benchmarks.eval_freshqa` command evaluates an additional synthetic negation
of each reference. Its JSON identifies that separate diagnostic protocol.

Competitor AggreFact replay note:
`benchmarks/competitor_aggrefact.py` can now run against a local
AggreFact-compatible JSONL file and a validated JSON score vector. This mode
exercises the production result-schema aggregation path without downloading a
remote model or dataset, and is intended for reproducibility checks, CI guards,
and audited replay of already-recorded competitor scores. It does not create a
fresh measured benchmark claim.

```bash
python -m benchmarks.competitor_aggrefact \
  --model vectara/hallucination_evaluation_model \
  --input-jsonl /path/to/aggrefact_sample.jsonl \
  --precomputed-scores /path/to/support_scores.json \
  --output benchmarks/results/competitor_replay.json
```

The JSONL rows must contain `doc`, `claim`, `label`, and `dataset`; the score
array must align one-to-one with the selected rows and contain probabilities in
`[0, 1]`. The CLI fails closed on schema or length mismatch before writing an
output file.

Lite Scorer v2's historical `benchmarks/lite_scorer_v2_evidence_packet.toml`
preserves the recorded measurements. The release gate requires an INT8
evaluation bound to the exact exported ONNX file, and scored release wording
requires operator sign-off:

```bash
python tools/validate_lite_scorer_v2_plan.py --require-recorded-evidence
```

The default validator checks plan integrity and prevents premature public score
claims. The recorded-evidence mode additionally requires every release-relevant
status to be `recorded` or `validated` and checks the evaluated model name,
precision, range, graph digest and tokenizer digest against the local export.
It requires both the frozen `evaluation_threshold` and the approved cohort's
`heldout_eval_dataset_sha256` in the active run manifest. It checks the recorded student candidate, file paths and SHA-256 digests of
the student weights, teacher weights, model card and benchmark claim review
against the selected run manifest and its current files. Historical packets
without a model binding remain readable in the default mode.
Both validator modes report unreadable or invalid TOML with a file path and
report invalid status and student candidate fields by name. The release gate
also reports the path of an invalid run manifest.
`tests/test_lite_scorer_v2_plan_real_surface.py` exercises these diagnostics
and the public claim boundary through the production validator CLI.

The reproducible Lite Scorer v2 run plan is emitted by
`tools/plan_lite_scorer_v2_run.py` from
`benchmarks/lite_scorer_v2_run_manifest.toml`. The planner returns JSON with
argv arrays for held-out build, training, ONNX export, evaluation, and evidence
recording. It does not execute those commands and does not convert the evidence
packet into a release claim. `tests/test_lite_scorer_v2_run_plan_real_surface.py`
covers that CLI contract against a temporary manifest and verifies the same
error boundary for unsupported student candidates.

The INT8 recipe defaults to reduced range for portability. Set
`int8_reduce_range = false` only for a target that supports full-range INT8.
The plan passes the expected graph and INT8 range to the evaluator. ONNX
Runtime receives the bytes verified against the export manifest, and the JSON
result identifies those bytes. Both runners check the graph policy against
the selected run manifest.

The evaluator requires finite supportedness scores, thresholds and timing
samples. Its JSON preserves the decision threshold at full precision so an
independent test can reuse the exact value from a separate calibration run.
Set `evaluation_threshold` in the run manifest to pass that value to the
guarded evaluator. The JSON and recorded evidence identify the threshold
source in `heldout_eval_threshold_source`. A frozen plan requires the exact
threshold and the `"provided"` source at each gate. The default plan selects
a threshold on the supplied input and marks it `"selected"` for diagnostics.
Rerun an older evaluation with the frozen threshold before strict validation.

The runner and recorder require integer row and latency sample counts.
For a planned evaluation the runner, recorder and strict validator require
the exact `latency_sample_count` set in the manifest. Rerun the evaluation
after changing that count. The runner and recorder reject unreadable or
malformed evaluator JSON and preserve the previous accepted output.

Set `heldout_eval_dataset_sha256` to the frozen JSONL file's SHA-256 in the
run manifest. The planner uses that file directly and omits the cohort build
step. The evaluator verifies the bytes it parses, and the runner, recorder
and recorded-evidence validator reject a changed cohort. A pinned file must
meet `heldout_target_rows` and `heldout_min_sources`. Each row needs a
nonempty `source` tag. Run-bound evidence tools verify that the reported row
count matches the file. Source tags still require independent provenance review.
The evaluation receipt, recorder and plan validator reject
non-finite measurements. The recorder preserves the previous evidence packet
when the new input is invalid. The JSON readers validate optional class
recalls and metric aliases when present and continue to read older results
without those fields.
The guarded runner `tools/run_lite_scorer_v2_eval.py` writes its JSON receipt
to stdout only after validation. Evaluator output and diagnostics go to stderr.

`tools/record_lite_scorer_v2_evidence.py` records the evidence packet from
local student, teacher, ONNX, model-card, benchmark-review, and evaluator JSON
artefacts. It records `heldout_eval_result_sha256` from the JSON bytes it
reads. Keep that JSON at the active manifest's `eval_result` path. Strict
validation checks its digest and matches the cohort, threshold, balanced
accuracy, timing, execution provider and ONNX binding to the packet. The
bound evaluator measures the ONNX Runtime CPU provider. Keep
`latency_backend` set to `onnxruntime`. The `latency_device` field accepts `cpu` with
an optional colon and operator-supplied description. The recorder validates
the candidate against the evidence plan and
atomically replaces the selected output. Use `--output` for a different
recording destination. The standalone validator uses the plan's
`evidence_packet` path. Planned recording and release validation verify the
binding against the export and run manifests.
`tests/test_lite_scorer_v2_record_evidence_real_surface.py` covers that CLI
contract with temporary artefacts, hash assertions, measured evaluator fields,
and the fail-closed missing-artefact path.

`tools/build_lite_scorer_v2_heldout.py` builds the held-out JSONL and TOML
provenance manifest from a local Hugging Face dataset saved on disk. The CLI
enforces balanced supported/unsupported labels, minimum source diversity, the
dataset SHA-256, and a deterministic seed. It trims surrounding whitespace
from source tags before counting them. If the first draw falls short, it
reserves distinct source representatives within the two label quotas and
fills the remaining slots without replacement. It reports a diversity error
when the source rows and quotas cannot meet the floor. The real-surface
coverage in `tests/test_lite_scorer_v2_heldout_builder_real_surface.py` verifies
these cases and the emitted artefacts against a saved dataset.

Before Lite Scorer v2 training, `training/train_distillation.py` skips
normalized premises shared with the sampled training rows when selecting
checkpoint examples. It keeps the original order of eligible examples,
records the skipped count and ordered index digest, and refuses an empty
selection. Use a separate labelled dataset for release qualification.
The trainer selects its saved dataset from `--data-dir`, then
`DIRECTOR_DATA_DIR`, then `training/data`. Vertex passes each job's
download directory explicitly. The training manifest records the selected path.
CPU training and checkpoint evaluation start the requested `--num-workers`
in fresh Python processes. Use `--num-workers 0` to load batches in the trainer.
The training `final_metrics.json` records the metrics of the saved student
checkpoint and names its one-based `selected_epoch`. Ties keep the earliest
checkpoint.

## Scoring Tiers

Director-AI uses a 5-tier scoring pyramid. Each tier trades latency for accuracy.

| Tier | Backend | BA (AggreFact) | Latency | Params | Notes |
|------|---------|---------------|---------|--------|-------|
| 1 | Heuristic keywords | ~55% | <1ms | 0 | Regex patterns, no model |
| 2 | Rules engine | ~58% | <1ms | 0 | Configurable rule chains |
| 3 | Embedding similarity | ~65% | 5ms | varies | SentenceTransformers cosine |
| 4 | Distilled NLI (DeBERTa-v3-xsmall) | 49.8% (**FAIL**) | 27ms CPU | 70M | Insufficient capacity, needs re-training |
| 5 | Full NLI (FactCG-DeBERTa-v3-Large) | 75.8% (thr 0.46; 75.6% leaderboard thr 0.50) | 574ms GPU | 400M | Reference model |

### Full NLI (Tier 5) — AggreFact Breakdown

This table reports the LLM-AggreFact per-dataset balanced-accuracy breakdown.
The `RAGTruth` row is the RAGTruth subset as represented inside the
LLM-AggreFact benchmark. It is not the standalone RAGTruth hallucination-span
benchmark; standalone RAGTruth evidence is reported in `docs-site/benchmarks.md`
and currently remains an open accuracy lane.

Model: `yaxili96/FactCG-DeBERTa-v3-Large` at threshold 0.46.

| Dataset | Samples | BA |
|---------|---------|-----|
| AggreFact-CNN | 558 | 68.8% |
| AggreFact-XSum | 558 | 74.3% |
| ClaimVerify | 1,088 | 78.1% |
| ExpertQA | 3,702 | 59.1% |
| FactCheck-GPT | 1,566 | 73.0% |
| Lfqa | 1,911 | 86.4% |
| RAGTruth | 16,371 | 82.2% |
| Reveal | 1,710 | 89.1% |
| TofuEval-MediaS | 726 | 71.9% |
| TofuEval-MeetB | 772 | 74.3% |
| Wice | 358 | 76.9% |
| **Macro Average** | **29,320** | **75.8%** |

### Distilled NLI (Tier 4)

Model: `anulum/director-ai-nli-lite` (DeBERTa-v3-xsmall, 70M params).
Training: 10 epochs, KL divergence + hard label blend (alpha=0.3), T=1.5.

- ONNX INT8 latency: 27ms CPU
- Model size: 83MB ONNX
- Local artefact contract: the runtime validates a local ONNX directory before
  importing ONNX Runtime or Transformers. The directory must contain an ONNX
  model plus `tokenizer.json`, `vocab.txt`, or `spiece.model`; model and
  tokenizer symlinks must stay inside the artefact root and any configured
  `DIRECTOR_ONNX_ALLOWED_DIRS` root.
- Sanity checks (6/6 PASS):
  - Supported claims: P[support] = 0.84–0.87
  - Contradicted claims: P[contra] = 0.74–0.89
- **Full AggreFact evaluation: 49.8% BA** (29,320 samples, per-dataset optimal)
  - This is at random chance — the student model does not generalise beyond
    the 6 hand-picked sanity examples
  - Root cause: DeBERTa-v3-xsmall (70M) lacks capacity for the FactCG
    instruction template pattern. Larger student or more training needed.
  - **Status: NOT production-ready.** Use Tier 5 (full NLI) or Tier 3
    (embedding) until distillation is improved.

---

## RAG Backends

All RAG techniques are independently toggleable decorator backends.
Measured on a synthetic 10K-document knowledge base.

| Backend | Operation | Latency Overhead | Memory Overhead |
|---------|-----------|-----------------|-----------------|
| BM25 Hybrid (RRF) | Query-time | +2–5ms | +index size |
| Cross-encoder reranker | Query-time | +15–50ms | +model load |
| Parent-child chunking | Index + query | +1ms query | +parent storage |
| Adaptive retrieval routing | Query-time | <1ms (heuristic) | negligible |
| HyDE (pseudo-doc) | Query-time | +LLM call | negligible |
| Query decomposition | Query-time | +LLM call per sub-query | negligible |
| Contextual compression | Query-time | +1–2ms (keyword), +LLM (advanced) | negligible |
| Multi-vector | Index + query | +2–3ms query | +summary/title vectors |

`RerankedBackend` may also receive a preloaded reranker object with a
`predict(list[tuple[str, str]]) -> list[float]` method. That path preserves the
same retrieval and ordering semantics while letting offline or managed-model
deployments own cross-encoder loading outside Director.

### RAG Decorator Stack

```
base (Chroma/Pinecone/FAISS/...)
  → HybridBackend (BM25+dense, RRF)
    → RerankedBackend (cross-encoder)
      → ParentChildBackend (return parent from child match)
        → HyDEBackend (pseudo-doc generation before embed)
          → QueryDecompositionBackend (split → parallel retrieve → merge)
            → ContextualCompressionBackend (LLM compress results)
```

All layers are enabled via config fields (e.g., `parent_child_enabled: true`).

---

## Agentic Swarm

Performance characteristics for SwarmGuardian multi-agent monitoring.

| Operation | Latency | Thread-safe |
|-----------|---------|-------------|
| Agent registration | <0.1ms | Yes (Lock) |
| Handoff scoring (keyword) | <0.5ms | Yes |
| Handoff scoring (NLI) | +NLI latency | Yes |
| Cascade halt propagation | O(n) agents | Yes |
| Metrics query | <0.1ms | Yes (Lock) |

### Framework Adapters

| Framework | Integration Point | Overhead |
|-----------|------------------|----------|
| LangGraph | Conditional edge | <0.5ms per edge |
| CrewAI | Task output callback | <0.5ms per task |
| OpenAI Swarm | Function wrapper | <0.5ms per handoff |
| AutoGen | Group chat filter | <0.5ms per message |

---

## Configuration

| Feature | Config field | Default |
|---------|-------------|---------|
| Scorer backend | `scorer_backend` | `auto` (rust > onnx > deberta > lite) |
| Hardened mode | `hardened` | `false` |
| Dry-run mode | `dry_run` | `false` |
| Production mode | `production_mode` | `false` |
| Cost tracking | `cost_tracking_enabled` | `false` |

---

## Test Coverage

| Category | Test files | Tests |
|----------|-----------|-------|
| Core scoring | 8 | ~120 |
| RAG backends | 6 | ~140 |
| Agentic/swarm | 5 | ~100 |
| CLI commands | 3 | ~80 |
| Compliance | 2 | ~40 |
| Config | 2 | ~30 |
| **Total** | **26+** | **500+** |

## PII Regex Scanner — Python vs Rust

The moderation package exposes ``RegexPIIDetector`` with an
optional Rust fast-path backed by ``backfire_kernel.PiiScanner``.
Rust uses ``regex::RegexSet`` to pre-filter non-matching patterns
in a single pass, walking the input once regardless of pattern
count.

| corpus | size (B) | Python ms/call (median) | Rust ms/call (median) | speedup (×) |
| --- | --- | --- | --- | --- |
| `clean-1kb` | 1225 | 0.413 | 0.110 | 3.74 |
| `clean-10kb` | 12250 | 2.959 | 0.145 | 20.44 |
| `mixed-1kb` | 2152 | 0.724 | 0.213 | 3.40 |
| `mixed-10kb` | 21530 | 5.826 | 0.493 | 11.82 |

**Reproduce:** ``python -m benchmarks.pii_scanner_bench --rounds 500``.
Raw data lands in ``benchmarks/results/pii_scanner_bench.json``.
Measured on i5-11600K, Python 3.12, ``backfire_kernel`` release
build. Clean corpora hit the ``RegexSet`` prefilter hard — Rust
skips every pattern once it decides none can match — so the speedup
is largest on benign text, which dominates production traffic.
The mixed corpora show the worst case where every pattern hits and
the scanner must actually walk.

`benchmarks/pii_redaction.py` runs a second span-level labelled-corpus check over
21 samples covering email, credit card, SSN, phone, PHI, IBAN, passport, IPv4,
and negative texts. On the committed 2026-06-18 run, Director's default detector
reported precision 0.9444 / recall 1.0000 / F1 0.9714, with Rust and Python
paths producing identical `(category, start, end)` spans. The same corpus is
also evaluated through optional Presidio when installed; that comparison
reported precision 0.8462 / recall 0.6471 / F1 0.7333 after Presidio entity
labels were normalised to Director's stable categories. This is a regression
corpus and backend-comparison artifact, not an external certification claim.
Raw data lands in `benchmarks/results/pii_redaction.json`.

`PIIRedactor` uses this detector path by default and exposes
`redact_with_report()` for production audit metadata. Reports contain stable
replacement categories, offsets, detector names, scores, and aggregate counts,
but never serialise raw matched values. This keeps redaction telemetry
tenant-safe while allowing compliance dashboards to prove which categories were
masked.

## Edge/Mobile Runtime Evidence

`benchmarks.edge_mobile_evidence` records the current R14 edge/mobile state for
browser, Worker, embedded, and local low-latency deployments:

```bash
PYTHONPATH=src python -m benchmarks.edge_mobile_evidence
```

The packet checks the WASM release plan, WASM source/tests/example, ONNX and
quantisation contracts, Rust kernel source, deployment docs, and latency
benchmark scripts. It intentionally separates local-trial readiness from
release readiness. The current local R14 evidence path can attach generated
`wasm-pack` package validation and real headless Chrome browser-Worker smoke
evidence. Release readiness still requires a quantised ONNX model artefact,
mobile or embedded-device smoke evidence, package-publish evidence, and the
deployment-specific release archive.
Customer Model Factory release promotion also requires `EdgeMobileEvidence`
with the edge runtime evidence URI, quantised model artefact URI, WASM package
evidence URI, browser Web Worker smoke URI, mobile or embedded smoke URI,
package-publish evidence URI, latency profile URI, verification flags for each
release control, operator sign-off, and evidence hash.

After `wasm-pack build --target web --release`, validate the generated package
and archive the digest report:

```bash
PYTHONPATH=src python tools/check_wasm_release_package.py \
  --json benchmarks/results/wasm_release_package_<UTC_TIMESTAMP>.json
```

Run the browser Web Worker smoke and pass the result into the R14 packet:

```bash
PYTHONPATH=src python tools/run_wasm_browser_worker_smoke.py \
  --json benchmarks/results/wasm_browser_worker_smoke_<UTC_TIMESTAMP>.json
PYTHONPATH=src python -m benchmarks.edge_mobile_evidence \
  --browser-smoke-evidence benchmarks/results/wasm_browser_worker_smoke_<UTC_TIMESTAMP>.json
```

## Rust vs Python E2E Comparison (Published Reproducible Packet)

Use the dedicated E2E runner to benchmark Rust-accelerated and forced-Python
execution paths side by side across a fixed deterministic scenario suite.

Run:

```bash
PYTHONPATH=src uv run python -m benchmarks.rust_python_e2e_compare --iterations 200 --warmup 30
```

Outputs:

- JSON artifact:
  `benchmarks/results/rust_python_e2e_compare_<UTC_TIMESTAMP>.json`
- publishable Markdown comparison report:
  `benchmarks/results/rust_python_e2e_compare_<UTC_TIMESTAMP>.md`

Each report includes per-scenario median and p95 latency for both modes,
speedup ratio (`Py/Rust`), and checksum parity to prove result consistency.

## Full Software Benchmark Campaign

Run the consolidated benchmark campaign (quality, E2E, retrieval, load, latency,
and Rust/Python comparison) as one reproducible packet:

```bash
PYTHONPATH=src python -m benchmarks.full_benchmark_campaign
```

Outputs:

- `benchmarks/results/full_benchmark_campaign_<UTC_TIMESTAMP>.json`
- `benchmarks/results/full_benchmark_campaign_<UTC_TIMESTAMP>.md`

Use `--strict` to return non-zero when any case fails or times out.

## Observability Operations Evidence

For the R8 observability gate, export a tenant-safe operations packet from
`build_observability_operations_report()` and attach it to the Customer Model
Factory release gate through `ObservabilityOperationsEvidence`.

The release artefact must point to the archived operations packet, dashboard
evidence or hosted dashboard URL, operator sign-off, readiness-control status,
compliance-export status, and drift-review status. Local report generation is
not enough to close R8; the release gate requires staging or production evidence
and fails closed when any required reference or review flag is missing.
Dashboard, Trust Console, and observability operations report builders also fail
closed when alert thresholds are not finite rates in `[0, 1]`; operations
reports reject drift windows below one event before emitting the packet.

## Provenance And KB Lineage Evidence

For the R9 provenance gate, generate an evidence packet that checks KB snapshot
Merkle-root evolution, tenant-scoped roots, signed-fact conflict reporting,
citation-fact inclusion proofs, HMAC provenance-chain verification, and tamper
detection:

```bash
PYTHONPATH=src python -m benchmarks.provenance_evidence --fact-count 4
```

Outputs:

- `benchmarks/results/provenance_evidence_<UTC_TIMESTAMP>.json`

Passing this packet is local evidence only. Closing the online KB evolution gate
still requires an operator-owned feedback loop, archived deployment evidence,
and sign-off that the exported lineage packet matches the live tenant KB.
Customer Model Factory release promotion also requires
`ProvenanceLineageEvidence` with the archived feedback-loop run, signed lineage
packet, tenant KB snapshot, deployed-fact match flag, protected-claim conflict
resolution flag, operator sign-off, and evidence hash.

## Conformal Routing Evidence

For the R10 conformal-routing gate, generate an evidence packet that checks
deterministic 95% split-conformal coverage and the production routing policy:
allow only when the upper risk bound is low, send uncertain outputs to human
review or a stronger model, and reject only when the lower risk bound is high:

```bash
PYTHONPATH=src python -m benchmarks.conformal_routing_evidence \
  --coverage 0.95 \
  --calibration-samples 80 \
  --validation-samples 40
```

Outputs:

- `benchmarks/results/conformal_routing_evidence_<UTC_TIMESTAMP>.json`

Passing this packet is local evidence only. Closing the conformal-routing gate
still requires representative domain calibration data, archived deployment
evidence, and operator sign-off that the selected human-review or escalation
route is live.

Customer Model Factory release promotion also requires
`ConformalRoutingEvidence` with the representative domain calibration packet,
deployment routing packet, selected escalation route, target coverage,
empirical coverage, calibration sample count, verified escalation-route flag,
reject-to-human availability flag, operator sign-off, and evidence hash.

## Trajectory Rollback Evidence

For the R11 trajectory-safety gate, generate an evidence packet that checks
Monte-Carlo preflight action bands and native rollback-hook behaviour:

```bash
PYTHONPATH=src python -m benchmarks.trajectory_rollback_evidence \
  --simulations 4
```

Outputs:

- `benchmarks/results/trajectory_rollback_evidence_<UTC_TIMESTAMP>.json`

Passing this packet is local evidence only. Closing the trajectory rollback gate
still requires an operator-owned live undo backend, adversarial trajectory
stress testing against deployment traffic, and sign-off that rollback evidence
is attached to incident/change-management records.

Customer Model Factory release promotion also requires
`TrajectoryRollbackEvidence` with the simulation evidence packet, live undo
backend URI, adversarial stress packet, incident/change-management record URI,
rollback-hook verification flag, idempotency verification flag, tenant-safe
audit verification flag, operator sign-off, and evidence hash.

## Multimodal Temporal Evidence

For the R12 multimodal and temporal consistency gate, generate an evidence
packet that checks image allow/halt paths, caption-grounding conflicts, video
frame temporal halts, and dependency-free hash-bag image/text execution:

```bash
PYTHONPATH=src python -m benchmarks.multimodal_temporal_evidence
```

Outputs:

- `benchmarks/results/multimodal_temporal_evidence_<UTC_TIMESTAMP>.json`

Passing this packet is local evidence only. Closing the multimodal gate still
requires external Vision-NLI or equivalent benchmark evidence, real video/frame
model validation, and operator sign-off for deployment-specific modality
coverage.

Customer Model Factory release promotion also requires
`MultimodalTemporalEvidence` with the Vision-NLI or equivalent benchmark URI,
real video/frame validation URI, deployment modality coverage URI, image guard
verification flag, audio guard verification flag, video temporal verification
flag, caption-grounding verification flag, operator sign-off, and evidence
hash.

## Federated Privacy Evidence

For the R13 privacy-preserving federation gate, generate an evidence packet that
checks DP-noised safety-signal aggregation, tenant/category contribution caps,
minimum cohort enforcement, and additive secret-sharing aggregate
reconstruction:

```bash
PYTHONPATH=src python -m benchmarks.federated_privacy_evidence
```

Outputs:

- `benchmarks/results/federated_privacy_evidence_<UTC_TIMESTAMP>.json`

Passing this packet is local evidence only. Closing the federated privacy gate
still requires an external federation run, malicious-secure aggregation review,
and deployment-specific poisoning-resilience evidence.
Customer Model Factory release promotion also requires
`FederatedPrivacyEvidence` with the external federation run URI,
malicious-secure aggregation review URI, poisoning-resilience packet URI,
privacy budget ledger URI, DP aggregation verification flag, cohort gate
verification flag, secret-sharing verification flag, contribution-cap
verification flag, operator sign-off, and evidence hash.

## Auto-Redteam Defence Evidence

For the R15 auto-redteam and defence-genome gate, generate an evidence packet
that checks two reviewed adversarial-mining cycles, detection-uplift gates,
registry promotions, and tenant-safe serialisation:

```bash
PYTHONPATH=src python -m benchmarks.auto_redteam_defence_evidence
```

Outputs:

- `benchmarks/results/auto_redteam_defence_evidence_<UTC_TIMESTAMP>.json`

Passing this packet is local evidence only. Closing the auto-redteam gate still
requires a live nightly run, operator-owned patch/model integration sign-off,
and external adversarial corpus evidence.
Customer Model Factory release promotion also requires
`AutoRedteamDefenceEvidence` with the live nightly run URI, defence update
packet URI, registry snapshot URI, external adversarial corpus URI,
patch/model integration sign-off URI, rollback plan URI, repeated-cycle,
detection-uplift, registry-promotion, tenant-safe report, and rollback
verification flags, operator sign-off, and evidence hash.

## Formal Symbolic Evidence

For the R16 formal and symbolic guard gate, generate an evidence packet that
checks DPLL formula halts/allows, the Lean runner contract, Z3 profile handling,
code-contract ordering, and tenant-safe serialisation:

```bash
PYTHONPATH=src python -m benchmarks.formal_symbolic_evidence
```

Outputs:

- `benchmarks/results/formal_symbolic_evidence_<UTC_TIMESTAMP>.json`

Passing this packet is local evidence only. Closing the formal-symbolic gate
still requires an external Lean proof run, an actual Z3 packet under `[formal]`
in release evidence, and operator-owned math/code/numeric domain contracts.
Customer Model Factory release promotion also requires
`FormalSymbolicEvidence` with the formal-symbolic packet URI, external Lean
proof URI, actual Z3 release packet URI, domain contracts URI,
code-contract packet URI, DPLL/Lean/Z3/code-ordering/tenant-safe/domain-contract
verification flags, operator sign-off, and evidence hash.

## Sustained Load Hardening Evidence

For the R17 production-hardening gate, generate an evidence packet that checks
async stream ordering under concurrent scheduling and same-key tenant poisoning
isolation:

```bash
PYTHONPATH=src python -m benchmarks.sustained_load_evidence \
  --streams 64 \
  --tokens-per-stream 64 \
  --tenant-cases 64
```

Outputs:

- `benchmarks/results/sustained_load_evidence_<UTC_TIMESTAMP>.json`

Passing this packet is local evidence only. Closing the production deployment
gate still requires a sustained staging or production run with external
telemetry, environment details, and security-review sign-off.

Customer Model Factory release promotion also requires this deployment
hardening evidence as a first-class release-gate artefact. The
`DeploymentHardeningEvidence` contract must point to archived telemetry, the
sustained-load packet, and operator sign-off; it must record passing async
ordering and tenant-poisoning probes from a staging or production window.

## Local Release Evidence Gate

After generating the local evidence packets for R9-R17, run the repository
evidence gate:

```bash
PYTHONPATH=src python tools/check_local_release_evidence.py --root . --mode local
PYTHONPATH=src python tools/check_local_release_evidence.py --root . --mode release
PYTHONPATH=src python tools/check_local_release_evidence.py --root . --mode release --format json
```

`--mode local` verifies that the newest packet for each roadmap gate exists and
has `acceptance.passed=true`. `--mode release` is stricter and blocks release
claims while packets still declare local-only status, missing external runs,
missing operator sign-off, missing smoke evidence, or `ready_for_release=false`.
Use Markdown output for operator review and `--format json` for CI, dashboards,
and release automation. The release-mode output is the current punch list for
evidence that cannot be satisfied by local tests alone.

---

## Runtime Scorer Model Choices

Runtime scorer choices are separate from managed-training base models. Training
base models define what can be fine-tuned; runtime scorer choices define what a
deployment may offer for live NLI scoring after the Vertex benchmark gate.

Final Vertex report:

```text
gs://gotm-director-ai-training/managed-training/benchmarks/20260429T1409-e9859f8-full-e1-20260429-alias/model_benchmark_report.json
```

| Alias | Runtime source | Status | BA | F1 | Regression | Recommendation |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `balanced-default` | managed FactCG DeBERTa v3 large artefact | stable | 0.752 | 0.7916 | -0.6 pp | deploy |
| `deberta-small` | managed DeBERTa v3 small artefact | stable | 0.747 | 0.7843 | -1.1 pp | deploy |
| `deberta-large-nli` | managed DeBERTa v3 large NLI artefact | stable | 0.740 | 0.7822 | -1.8 pp | deploy |
| `distilroberta-fast` | managed DistilRoBERTa artefact | domain only | 0.719 | 0.7604 | -3.9 pp | deploy domain only |
| `roberta-mnli-legacy` | managed RoBERTa MNLI artefact | domain only | 0.706 | 0.7529 | -5.2 pp | deploy domain only |

Stable options are exposed by default through `GET /v1/scorer/models`.
Domain-only choices require `DIRECTOR_ALLOW_DOMAIN_ONLY_SCORER_MODEL=true`.
Custom model IDs or paths require `DIRECTOR_ALLOW_CUSTOM_SCORER_MODEL=true`
and should pass the Vertex benchmark gate before production use.

### Per-model benchmark packages

Selectable scorer models are advertised only when they have a package
entry in `benchmarks/model_benchmark_packages.toml`. The package
manifest expands the stable runtime scorer aliases into the required
evidence queue:

- existing model-choice general gate,
- AggreFact anchor,
- RAGTruth,
- HaluEval,
- FinanceBench,
- ContractNLI/CUAD,
- MedNLI/PubMedQA,
- PatronusAI/HaluBench text benchmark.

Validate the package plan and inspect the next missing evidence item:

```bash
PYTHONPATH=src python -m benchmarks.model_benchmark_packages --root .
PYTHONPATH=src python -m benchmarks.model_benchmark_packages --root . --json
```

Vertex package execution preserves each package's scorer template in
`DIRECTOR_SCORER_TEMPLATE` and passes the same value to
`benchmarks.aggrefact_eval --scorer-template`. This is required for
managed FactCG artefacts because Vertex resolves GCS model URIs to local
cache paths, where automatic model-name detection cannot infer the
FactCG instruction template reliably. AggreFact package stages fail
closed when the result file is missing, when `balanced-default` drops
below `0.700` global balanced accuracy, or when predictions collapse
above a `0.950` majority share.

The current stable packages are `pending_external_suite`: the managed
general model-choice gate exists, but external benchmark packets still
need to be generated per model before model-specific public claims are
promoted. Domain-only models stay opt-in until their domain packet is
complete and reviewed.

---

*Generated from verified benchmark runs. Numbers are from local evaluation
on the mining rig (i5-11600K, GTX 1060 6GB / 5x RX 6600 XT 8GB).
AggreFact results are on the full 29,320-sample LLM-AggreFact benchmark.*

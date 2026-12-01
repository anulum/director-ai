# Architecture

Last updated: 2026-07-14

Director-AI is a dual-entropy hallucination guardrail: NLI contradiction
detection + RAG fact-checking with claim-level streaming halt.

Python is the primary runtime. Rust handles hot-path compute through
`backfire-kernel` (PyO3). A Go gateway fronts the deployment when
operators want a high-concurrency HTTP entry point, and calls back
into the Python scorer over gRPC. A Julia analytics module runs
offline on exported score logs. A Lean 4 proof artefact pins the
halt-monitor safety contract.

The Go, Julia, and Lean components are additive. The `backfire-kernel`
Rust accelerators are an **optional extra** (`pip install
"director-ai[rust]"`; abi3 wheels ship for Linux x86_64/aarch64, macOS
x86_64/arm64, and Windows amd64). What happens without the extra is a
per-kernel-class contract per
[ADR-0001](docs/adr/0001-rust-accelerator-hybrid-fallback.md):

| Kernel class | Without the `rust` extra |
|---|---|
| Integer/text kernels (sentence split, chunking, aggregation, task detection, counters) | Bit-exact pure-Python fallback — same results, slower |
| Heuristic float divergences (`_heuristic_factual`/`_heuristic_logical`) | Pure-Python fallback (heuristic tier only; install `[nli]` for production scoring) |
| Cryptographic / geometric / model kernels (zk-attestation bulletproofs, `RustBackend`, `RustCoherenceScorer`) | Deliberately Rust-mandatory: an honest `RuntimeError` naming the missing extra — never a silent degrade |

A plain `pip install director-ai` therefore runs the full default
guardrail path in pure Python; the `rust` extra is a performance
upgrade, and only the explicitly Rust-native surfaces above require it.

## Shipped Today - 2026-04-29

- The public runtime boundary now separates the default Python guardrail path
  from opt-in runtimes and advanced integration surfaces.
- `CoherenceAgent` hook wiring now covers containment guards, containment
  anchors, physical-grounding hooks, and passport verifiers as optional
  constructor inputs.
- Rust acceleration for safety primitives runs through the
  `backfire-kernel` path; the pure-Python fallback is being rolled out
  per ADR-0001 (bit-exact integer kernels only — see above).
- Roadmap status now separates completed simplification work from planned
  physical, attestation, and Rust-extraction hardening.

## Directory Map

```
director-ai/
├── src/director_ai/
│   ├── core/
│   │   ├── scoring/
│   │   │   ├── scorer.py          CoherenceScorer — dual-entropy scoring
│   │   │   ├── _llm_judge.py      LLMJudge — LLM-as-judge escalation
│   │   │   ├── _task_scoring.py   Task-type detection + dialogue/summarisation
│   │   │   ├── nli.py             NLIScorer — DeBERTa/FactCG backends
│   │   │   ├── _nli_export.py     ONNX/TensorRT export + dynamic batcher
│   │   │   ├── verified_scorer.py VerifiedScorer — sentence-level multi-signal
│   │   │   ├── meta_classifier.py DatasetTypeClassifier — adaptive thresholds
│   │   │   ├── meta_confidence.py Meta-confidence signal computation
│   │   │   ├── lite_scorer.py     LiteScorer — zero-dep heuristic
│   │   │   ├── sharded_nli.py     ShardedNLIScorer — multi-GPU
│   │   │   ├── backends.py        DeBERTa, ONNX, MiniCheck, Lite, Rust
│   │   │   ├── consensus.py       Cross-model factual agreement
│   │   │   ├── temporal_freshness.py  Staleness risk scoring
│   │   │   └── _heuristics.py     Word-overlap fallback
│   │   ├── retrieval/
│   │   │   ├── knowledge.py       GroundTruthStore — in-memory facts
│   │   │   ├── vector_store.py    VectorGroundTruthStore + 11 backends
│   │   │   ├── doc_chunker.py     Document chunking
│   │   │   ├── doc_parser.py      PDF/DOCX parsing
│   │   │   ├── doc_registry.py    Document metadata registry
│   │   │   └── embedding_tuner.py Domain embedding fine-tuner
│   │   ├── runtime/
│   │   │   ├── kernel.py          HaltMonitor — output interlock
│   │   │   ├── streaming.py       StreamingKernel — claim-level halt
│   │   │   ├── async_streaming.py AsyncStreamingKernel
│   │   │   ├── batch.py           BatchProcessor — parallel evaluation
│   │   │   ├── review_queue.py    ReviewQueue — continuous batching
│   │   │   └── session.py         ConversationSession — multi-turn
│   │   ├── safety/
│   │   │   ├── sanitizer.py       InputSanitizer — prompt injection (Stage 1: regex)
│   │   │   ├── injection.py       InjectionDetector — intent-grounded detection (Stage 2: NLI)
│   │   │   ├── policy.py          Policy — rule engine
│   │   │   └── audit.py           AuditLogger — JSONL audit trail
│   │   ├── verification/           (v3.10.0 — stdlib only)
│   │   │   ├── json_verifier.py   JSON Schema + value grounding
│   │   │   ├── tool_call_verifier.py  Tool existence + fabrication
│   │   │   ├── code_verifier.py   Python AST + import + API check
│   │   │   └── types.py           Result dataclasses
│   │   ├── calibration/            (v3.10.0)
│   │   │   ├── feedback_store.py  SQLite human correction store
│   │   │   ├── online_calibrator.py  Threshold sweep + CIs
│   │   │   └── conformal.py       Conformal prediction intervals
│   │   ├── trajectory/             Monte-Carlo pre-execution simulator
│   │   ├── routing/                Predictive prompt-risk routing
│   │   ├── trace_safe/             Mid-trajectory safety oracle
│   │   ├── policy_compiler/        Compliance-doc → Policy pipeline
│   │   ├── causal_verifier/        Causal counterfactual verifier
│   │   ├── symbolic_chain/         Neural-symbolic reasoning chain
│   │   ├── ontology/               Ontological consistency oracle
│   │   ├── irreversibility/        Point-of-no-return forecaster
│   │   ├── multimodal_guard/       Vision-NLI hallucination guard
│   │   ├── self_evolving/          Online LoRA micro-fine-tune worker
│   │   ├── knowledge_graph/        Skill-graph with policy-aware walks
│   │   ├── agent_identity/         Signed passport + behavioural fingerprint
│   │   ├── meta_guard/             Self-referential scorer
│   │   ├── defense_genome/         Evolutionary adversarial registry
│   │   ├── swarm_equilibrium/      Nash / Stackelberg stability scorer
│   │   ├── emergence_oracle/       Interaction-graph swarm forecaster
│   │   ├── autopoietic/            Meta-layer module hot-swap
│   │   ├── multi_scale_alignment/  Agent → swarm → org value lattice
│   │   ├── provenance/             HMAC + Merkle citation integrity
│   │   ├── formal_verification/    DPLL built-in + Z3 / Lean adapters
│   │   ├── federated_privacy/      MPC / DP failure-pattern sharing
│   │   ├── continual_adversarial/  Auto-generated adversarial suites
│   │   ├── swarm_economics/        Inter-agent economic risk scorer
│   │   ├── sustainability/         Multi-day budget + carbon throttle
│   │   ├── cyber_physical/         Pre-action physical-grounding hook
│   │   ├── containment/            HMAC reality anchor + breakout guard
│   │   ├── zk_attestation/         Cross-org passports with Merkle proofs
│   │   ├── observability/          Per-token OTEL + Langfuse tracing
│   │
│   ├── compliance/                 (v3.10.0 — EU AI Act Article 15)
│   │   ├── audit_log.py           Scored interaction audit trail
│   │   ├── reporter.py            Article15Report + metrics + markdown
│   │   ├── drift_detector.py      Statistical drift (z-test, severity)
│   │   └── feedback_loop_detector.py  Art 15(4) feedback loop detection
│   │
│   ├── agentic/                    (v3.10.0 — agent loop safety)
│   │   └── loop_monitor.py        Circular call, goal drift, budget monitor
│   │
│   │   ├── testing/                (v3.10.0 — self-test)
│   │   │   └── adversarial_suite.py   25 hallucination + 27 injection adversarial patterns
│   │   ├── training/
│   │   │   ├── finetune.py        NLI fine-tuning
│   │   │   ├── finetune_benchmark.py  Pre/post benchmark
│   │   │   ├── finetune_validator.py  Data validation
│   │   │   └── tuner.py           Threshold grid search
│   │   ├── agent.py               CoherenceAgent — orchestrator
│   │   ├── actor.py               LLMGenerator, MockGenerator
│   │   ├── config.py              DirectorConfig — YAML/env/profile
│   │   ├── cache.py               ScoreCache — LRU
│   │   ├── types.py               CoherenceScore, ReviewResult, etc.
│   │   ├── tenant.py              TenantRouter — multi-tenant
│   │   └── otel.py                OpenTelemetry spans
│   │
│   ├── integrations/
│   │   ├── sdk_guard.py           guard() — 5 SDK shapes
│   │   ├── inference_server_hooks.py  vLLM/TGI/llama.cpp pre-sampling hook
│   │   ├── voice.py               VoiceGuard — sync token filter for TTS
│   │   ├── langchain.py           LangChain Runnable
│   │   ├── llamaindex.py          LlamaIndex NodePostprocessor
│   │   ├── langgraph.py           LangGraph node/edge
│   │   ├── haystack.py            Haystack 2.x component
│   │   ├── crewai.py              CrewAI tool
│   │   └── fastapi_guard.py       FastAPI middleware
│   │
│   ├── voice/                     (v3.12 — async voice AI pipeline)
│   │   ├── guard.py               AsyncVoiceGuard — async token scoring
│   │   ├── adapters.py            TTSAdapter ABC + ElevenLabs, OpenAI, Deepgram
│   │   └── pipeline.py            voice_pipeline() — guard + TTS → audio bytes
│   │
│   ├── cli.py                     CLI dispatcher (25 commands)
│   ├── _cli_bench.py              CLI: eval/bench/tune/finetune/export
│   ├── _cli_serve.py              CLI: serve/proxy/stress-test
│   ├── _cli_verify.py             CLI: doctor/license/compliance/verify
│   ├── _cli_ingest.py             CLI: document ingestion
│   ├── server.py                  FastAPI REST server
│   ├── _server_models.py          Pydantic request/response models
│   ├── _server_helpers.py         Evidence serialisation helpers
│   ├── grpc_server.py             legacy DirectorService gRPC (Python-only)
│   ├── grpc_scoring.py            director.v1 CoherenceScoring gRPC
│   ├── proto/                     generated director.v1 Python stubs
│   ├── knowledge_api.py           Document ingestion API router
│   └── proxy.py                   OpenAI-compatible guardrail proxy
│
├── backfire-kernel/               Rust scorer backend (PyO3/maturin)
│   └── crates/backfire-core/src/
│       ├── compute.rs             Facade re-exporting the compute/ submodules
│       ├── compute/               20 benchmarked Rust compute functions, one module
│       │                          per responsibility (sanitize, task_detect, numeric,
│       │                          temporal, chunking, reasoning, nli_math, heuristics,
│       │                          arith, fallacies, spans)
│       ├── signals.rs             VerifiedScorer signals (entity, negation, etc.)
│       └── kernel.rs              Safety kernel, streaming gate
│
├── tests/                         pytest suite, 97% coverage gate
├── benchmarks/                    28 evaluators
│   └── rust_compute_bench.py      Rust vs Python benchmark (20 compute fns)
├── notebooks/                     16 Jupyter notebooks
├── docs-site/                     MkDocs documentation
├── demo/                          HF Spaces Gradio demo
│
├── schemas/
│   ├── proto/director/v1/director.proto   wire schema (frozen v1)
│   └── generate.sh                regenerates Python + Go stubs
│
├── gateway/go/                    Go gateway — HTTP front door
│   ├── cmd/director-gateway/      binary entrypoint
│   ├── internal/config,auth,ratelimit,proxy,audit,server,scoring/
│   ├── proto/director/v1/         generated Go stubs
│   └── bench/                     k6 load scripts + A/B bench
│
├── tools/julia_tuner/             Julia offline analytics
│   └── src/DirectorThresholdTuner.jl   Bayesian + bootstrap threshold
│
└── formal/HaltMonitor/            Lean 4 safety proofs
    └── HaltMonitor/{Core,Properties,Monotonicity,CoherenceScore}.lean
```

## Language roles

| Language | Where | Purpose |
|----------|-------|---------|
| Python   | `src/director_ai/` | primary API, scoring, RAG, CLI, servers |
| Rust     | `backfire-kernel/` | hot-path compute via PyO3 |
| Go       | `gateway/go/` | concurrent HTTP front door with optional scoring sidecar |
| Julia    | `tools/julia_tuner/` | offline threshold tuning with uncertainty bands |
| Lean 4   | `formal/HaltMonitor/` | machine-checked rational models of streaming threshold decisions, threshold monotonicity and coherence score bounds |

## Public Runtime Boundary

The default supported path is the Python guardrail runtime: `guard()`,
`CoherenceScorer`, knowledge-base grounding, streaming halt, REST/gRPC service
surfaces, audit records, and tenant-safe evidence. Optional runtimes are
enabled deliberately through extras, environment variables, or separate build
commands. A module listed in the directory map is not automatically part of the
default halt path.

Use the deployment guides for operator decisions:

- [Production deployment](docs-site/deployment/production.md) for REST/proxy
  service setup, authentication, metrics, and runbooks.
- [Runtime boundaries](docs-site/guide/runtime-boundaries.md) for optional
  dependency and runtime isolation.
- [Inference-server hooks](docs-site/integrations/inference-server-hooks.md) for
  pre-sampling vLLM, TGI, and llama.cpp integration.
- [Voice AI](docs-site/guide/voice-ai.md) for guarded voice and TTS/STT flows.
- [Supply chain](docs-site/deployment/supply-chain.md) for dependency, model,
  SBOM, ML-BOM, and release-pinning controls.

## Ownership Boundary

Public APIs should keep ownership simple:

- runtime halt belongs to `runtime.kernel`, `runtime.streaming`, and
  `runtime.async_streaming`;
- scoring belongs to `core.scoring`;
- retrieved facts and vector stores belong to `core.retrieval`;
- tenant-safe halt and evaluation records belong to `core.types` and
  `core.observability`;
- signed fact and model provenance belongs to `core.provenance`;
- optional physical, passport, formal, voice, and inference-server integrations
  remain opt-in runtime surfaces.

Detailed ownership and consolidation notes stay in internal planning records;
the public architecture page keeps only the stable runtime boundary.

## Data Flow

```
LLM Provider ──► guard() / CoherenceAgent
                      │
                      ├──► CoherenceScorer
                      │       ├── H_logical + H_factual (parallel)
                      │       ├── NLIScorer (DeBERTa/FactCG/ONNX/Rust)
                      │       ├── GroundTruthStore / VectorGroundTruthStore
                      │       ├── review_batch() — coalesced NLI (2 GPU calls)
                      │       └── _heuristics (fallback)
                      │
                      ├──► ReviewQueue (continuous batching)
                      │       └── accumulate → flush → review_batch()
                      │
                      ├──► StreamingKernel (claim-level halt)
                      │
                      ├──► InputSanitizer (Stage 1: regex injection detection)
                      │
                      ├──► InjectionDetector (Stage 2: NLI intent-drift detection)
                      │
                      └──► AuditLogger (JSONL)
                              │
                              ▼
                       User response (approved / halted)
```

## Scoring Pipeline

1. `InputSanitizer` checks prompt for injection patterns (Stage 1)
2. `InjectionDetector` measures output divergence from intent via bidirectional NLI (Stage 2, optional)
3. `CoherenceScorer.review(prompt, response)`:
   - Chunk response if > 3 sentences
   - NLI entailment score per chunk (if `[nli]` installed)
   - RAG fact-check against `GroundTruthStore` (if facts loaded)
   - Weighted combination: `w_logic * nli + w_fact * rag`
   - LLM judge escalation (if enabled and score borderline)
3. `StreamingKernel` monitors per-token coherence during generation
4. Halt triggers: hard limit, gradient drop, sliding window average

## Backend Tiers

| Backend | Install | Accuracy (per-ds mean BA) | Latency |
|---------|---------|---------------------------|---------|
| Heuristic (lite) | core | ~65% | <0.5 ms |
| DeBERTa | `[nli]` | 75.6% leaderboard / 75.8% packet | see benchmark packets |
| FactCG (ONNX) | `[nli,onnx]` | 75.6% leaderboard / 75.8% packet (77.76% tuned replay) | see benchmark packets |
| Rust (backfire) | `[rust]` | ~65% | ~1 ms |
| Hybrid (NLI+Judge) | `[nli,openai]` | ~78% | 200-500 ms |

## Build Targets

| Target | Command |
|--------|---------|
| Python package | `pip install -e ".[dev]"` |
| Rust backend | `cd backfire-kernel && cargo build --release` |
| Rust package CI | `backfire-kernel/ci/advanced_runtime_ci.sh` |
| Go gateway | `cd gateway/go && go build ./cmd/director-gateway` |
| Julia tuner deps | `make julia-instantiate` |
| Lean proofs | `cd formal/HaltMonitor && lake build` |
| Tests (Python) | `pytest tests/ -v` |
| Tests (Rust) | `cd backfire-kernel && cargo test --workspace` |
| Tests (Go) | `cd gateway/go && go test ./...` |
| Tests (Julia) | `make test-julia` |
| Tests (Lean) | `make test-lean` |
| Tests (everything) | `make test-all` |
| Regenerate proto stubs | `make proto` |
| gRPC scoring server | `make grpc-scoring` |
| Docs | `mkdocs serve` |
| Benchmarks | `python -m benchmarks.run_all` |
| A/B gateway bench | `make ab-bench` |

## Complete CPU CI partitions

The CI coordinator calls the responsibility workflows declared by
`tools/ci_workflow_policy.toml`. Each Python version collects the complete
`tests/` inventory in eight workers. Each test belongs to exactly one worker.
The full HaluEval benchmark preserves the first 200 rows of QA, summarization
and dialogue and both original responses: 1,200 model-backed reviews per
Python version. Every worker evaluates a contiguous 25-row range per task.
The existing 25-row QA smoke test remains in the suite.

The aggregate requires matching source SHA and Python lane, the same complete
collection, disjoint selected cases, native outcomes for every selected case,
and all original model-review identities from `benchmarks/halueval_ci_inputs.tsv`.
Missing models or data, substituted inputs, duplicate reviews and skipped
required model cases fail the aggregate. All eight coverage databases are
combined before the unchanged 97% gate. Downstream SBOM, fuzz, regression
benchmarks and push-only Docker validation wait for the complete Python run.

`Test (Python 3.11)` and `Lint & Format` remain the branch-protection names
through one aggregate job definition. Both require every applicable category.
Only declared PR skips for push-only Docker and main-only notification are
permitted. The notification retains the original individual job conclusions.

Run `python -m tools.audit_ci_workflow_modularity` and
`actionlint .github/workflows/ci*.yml` after workflow changes; both are part of
normal local preflight and hosted type checking. Install actionlint 1.7.12
before local preflight. Update versioned job hashes with intentional changes;
the guard refuses undeclared executable-body drift.

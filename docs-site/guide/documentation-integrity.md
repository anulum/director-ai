# Documentation Integrity

This page records the repository-wide documentation contract used before public
claims, releases, and customer-facing changes.

## Sources Of Truth

- `pyproject.toml` owns the package version and optional dependency extras.
- `ROADMAP.md` owns public shipped/planned status.
- `docs/internal/AUDIT_INDEX.md` owns ignored internal audit reconciliation.
- `benchmarks/*_packet.toml` files own benchmark evidence readiness and claim
  boundaries.
- `mkdocs.yml` owns the published documentation navigation.

Do not mark roadmap or benchmark work complete from prose alone. A public claim
needs a code path, a validator or test, and a tracked evidence artefact.

## Required Local Checks

Run these before claiming documentation is current:

```bash
PYTHONPATH=src uv run --frozen python -m mkdocs build --strict
PYTHONPATH=src uv run --frozen python tools/validate_api_reference.py --root .
uv run --frozen ruff check README.md mkdocs.yml docs-site src/director_ai
git diff --check -- README.md mkdocs.yml docs-site src/director_ai
```

Build all language-native API references before changing a maintained Rust,
Go, TypeScript, Julia, Lean, or Protobuf public surface:

```bash
make docs-polyglot
```

The aggregate target runs the same generators used by the Pages workflow.
Focused targets are available as `docs-rust`, `docs-go`, `docs-typescript`,
`docs-julia`, `docs-lean`, and `docs-protobuf`.

The Julia CI jobs use `tools/install_julia.sh` to install a checksum-verified
runtime and match the loaded OpenSSL, LibCURL, PCRE2 and zlib versions to both
project locks.
The native declaration profile records the loaded library digests. See the
repository's contributor guide for the local Linux x86-64 setup.

| Surface | Source | Required generator | Failure policy |
| --- | --- | --- | --- |
| Rust | `backfire-kernel` workspace | `cargo doc` plus workspace doctests | rustdoc warnings or doctest failures fail |
| Go | `gateway/go` module | `go list` + `go doc -all` | command or empty-package failure fails |
| TypeScript | `packages/vercel-ai/src/index.ts` | TypeDoc | generator and validation warnings fail |
| Julia | `tools/julia_tuner` package | Documenter.jl | missing exported docs and warnings fail |
| Lean | `formal/HaltMonitor` library | doc-gen4 with equation synthesis disabled | Lake or documentation build failure fails |
| Protobuf | canonical `.proto` contracts | protoc-gen-doc | compiler or plugin failure fails |

Generated HTML remains under ignored build directories and CI artefacts. The
Pages build assembles those artefacts under `reference/<language>/` after the
strict MkDocs build. `studio-web` is intentionally excluded while it remains a
pre-ratification consumer of unavailable shared SCPN-STUDIO packages.

For API pages that use mkdocstrings, run a focused import smoke when a module
or public symbol changes:

```bash
PYTHONPATH=src uv run --frozen python - <<'PY'
import importlib

for name in (
    "director_ai",
    "director_ai.core.ingestion",
    "director_ai.enterprise",
    "director_ai.voice.demo",
):
    importlib.import_module(name)
print("doc_api_imports_ok")
PY
```

## Public API Documentation Rules

- Use API overview pages for primary supported surfaces, not every internal
  helper.
- Keep generated protobuf files and compatibility wrappers out of manual
  docstring cleanup unless their generation pipeline changes.
- Public dataclasses, enums, and wrappers exposed through mkdocstrings must
  explain what is safe to serialise and what stays out of tenant-safe metadata.
- Deployment and benchmark pages must say when an artefact is a fixture,
  replication packet, or unofficial smoke result.
- The CI docstring ratchet currently blocks pydocstyle `D` regressions for the
  strict-typed modules resolved through `tools/ci_workflow_policy.toml`: `core/__init__.py`,
  `core/_device.py`, `core/_heuristics.py`, `core/attribution`, `core/backends.py`,
  `core/calibration`, `core/canary`, `core/config.py`,
  `core/scoring/scorer.py`, `core/containment`, `core/consensus`, `core/edge`,
  `core/doc_chunker.py`, `core/doc_parser.py`, `core/doc_registry.py`,
  `core/eval_trace`, `core/evaluation`, `core/exceptions.py`,
  `core/evidence_packet`, `core/forecasting`, `core/ingestion`,
  `core/execution_rings`, `core/guard_control`, `core/irreversibility`,
  `core/knowledge.py`, `core/license.py`, `core/mandatory.py`, `core/memory`,
  `core/meta_guard`, `core/ml_bom`, `core/output_integrity`,
  `core/output_trust`, `core/policy.py`, `core/risk_threshold`,
  `core/safety_event.py`, `core/safety_protocol.py`, `core/secrets.py`,
  `core/self_healing`, `core/stats.py`,
  `core/sustainability`, `core/swarm_coherence`, `core/swarm_equilibrium`,
  `core/symbolic_chain`, `core/temporal_consistency`, `core/tenant.py`,
  `core/text_overlap.py`,
  `core/threat_intel`, `core/trace_safe`, `core/types.py`, `core/vector_store.py`,
  and `core/verification`.

## Vercel Middleware Checks

The root CI lint job qualifies `packages/vercel-ai` with Node.js 26.13.1:
strict TypeScript and JavaScript test/tool checking, public middleware HTTP and
streaming contracts, 100% selected SDK line/branch/function coverage, warning-fatal
TypeDoc and the complete npm dependency audit. Run the same commands from the
SDK contributor instructions in `packages/vercel-ai/README.md`.

Protocol fixtures exercise actual loopback HTTP and readable streams; they do
not establish model inference accuracy or a deployed service's qualification.
The SDK documentation collector supplies source-bound diagnostics, while the
repository-wide historical-baseline ratchet remains a separate enforcement
boundary.

### Generated SDK package and documentation

The CI lint job also runs the SDK's original `npm pack` prepack/build hooks and
`python -m tools.verify_typescript_generated`. Follow the source-checkout command
in `packages/vercel-ai/README.md`; both `--package` and `--artefacts` are required.
The latter contains `dist` and the separate `build/api-docs` tree. API HTML is not
part of the npm payload.

The verifier regenerates both complete output trees with the locked native
compiler/TypeDoc recipe and compares every file and mode. Archive inspection
requires the complete source/compiler-derived payload, including package metadata,
README and both licence files; duplicate, additional, missing or nonregular
members, damaged gzip/tar framing and concurrent input changes fail. Receipts bind
the original compressed archive, source/configuration bytes, Git context, package
version, executable and installed dependency graph under a shared deadline.

Keep the same source checkout, Git revision and safe origin for a comparison.
TypeDoc can include checkout-relative source paths; no HTML or source-link
normalization is permitted. Missing origin warnings stay fatal. Changed compiler
map/inline-source flags or documentation options require new recipe qualification.
A passing comparison proves reproducibility and supplied package agreement,
without attesting an independent publisher or extending Studio/gateway coverage.
The lower-level package-member comparison API alone is not generator provenance.

## Native TypeScript Documentation Snapshots

With Node.js 26.13.1 installed, install the committed compiler dependencies from
`packages/vercel-ai` using `npm ci --ignore-scripts --no-audit --no-fund`. From the
selected Git source repository, capture the native declaration and masking report:

```python
from pathlib import Path

from tools.quality_ratchet_typescript import capture_typescript_documentation

snapshot = capture_typescript_documentation(Path.cwd(), "node")
print(len(snapshot.sources), len(snapshot.findings))
```

The inventory includes maintained JavaScript and TypeScript source, declarations,
tests and tooling. It refuses symbolic source ownership, malformed native reports,
unsupported tool/configuration identities and source or engine changes during
analysis. Native Git, compiler calls and final custody checks share the caller's
whole deadline. Findings retain original source positions and byte hashes;
the profile identity includes the executing adapter, helper and locked recipe.

This parser profile checks syntax, declaration documentation and masking directives.
It does not resolve imports or establish strict semantic or generated-output
qualification. SDK build/type checks and warning-fatal TypeDoc remain separate
native gates. Gateway host typing and Studio's dependency, generated-manifest and
WASM integration need their own native qualification; a complete parser snapshot
does not certify those boundaries. Repository-wide baseline enforcement also
remains separate.

## Gateway Native JavaScript Checks

The required lint job separately qualifies `gateway/go/bench/passthrough.js`
against its genuine k6 host. Its locked compiler checks all libraries and exact
optional properties. Node tooling and tests have a separate host profile.
The real pinned k6 runtime supplies import/schedule checks and loopback HTTP
execution, including operation without an API key; native compiler controls
refuse a nonexistent module and response member. Explanatory JSDoc is measured
by the same native documentation collector as the SDK.

The preparation tool and both Node test files retain complete line, branch and
function coverage at 100%. This does not report V8 coverage for the benchmark
running in k6, nor certify Go gateway throughput or model accuracy. The full
new dependency lock has its own blocking audit in the same required job.
See `gateway/go/README.md` for the pinned runtime, install commands and the
byte-bound correction to the actual upstream k6 declaration.

## Native Go Documentation Collector

`tools.quality_ratchet_golang.capture_go_documentation` combines Go 1.27.1
declaration parsing with Revive 1.17.0 convention checks. It inventories
Git-visible Go sources under `gateway` and `tools`, including private
declarations and test files, and excludes only the two declared generated
protobuf outputs. Source paths must be regular files without symbolic parents.
Unrelated non-Go filenames do not change the source cohort.

The collector binds findings to original source SHA-256 values and physical
positions. Module configuration, native helper sources and tool versions bind
the profile identity. Failed builds, malformed native reports, contradictory
statuses and changes during analysis prevent a complete snapshot. Documentation
and line-masking directives remain visible as findings.

From the selected Git repository, with both pinned executables installed:

```python
from pathlib import Path

from tools.quality_ratchet_golang import capture_go_documentation

snapshot = capture_go_documentation(Path.cwd(), "go", "revive")
print(len(snapshot.sources), len(snapshot.findings))
```

The native command's own tests execute its compiled CLI, including malformed
inputs, duplicate inputs and an actual unwritable output descriptor. CI requires
that native job alongside the complete Python test partitions. These checks
qualify the collector; repository-wide historical-baseline enforcement remains
a separate boundary.

## Current Known Boundaries

- Lite Scorer v2 evidence remains a staged pipeline until a trained student
  artefact, held-out evaluation, ONNX export, latency measurement, model card,
  benchmark-claim review, and evidence packet are recorded.
- The independent external security report remains open until a returned
  `security-validation/` evidence directory passes the validator.
- Repo-wide public docstring debt remains open. The live 2026-06-18 measurement
  for `ruff check src/director_ai --select D --statistics` counted 1,175
  pydocstyle findings after generated-file excludes. The guard-control ratchet
  reduced the live count to 1,171 findings in the same command; the
  execution-ring, irreversibility, safety-event, safety-protocol, stats, and
  text-overlap ratchet reduced it to 1,156 findings; the swarm, symbolic,
  temporal-consistency, threat-intel, and trace-safe ratchet reduced it to 1,115
  findings; the consensus, meta-guard, risk-threshold, and sustainability
  ratchet reduced it to 1,052 findings; the attribution, calibration, canary,
  eval-trace, and evidence-packet ratchet reduced it to 1,046 findings; the
  evaluation, forecasting, ingestion, memory, and self-healing ratchet reduced
  it to 1,033 findings; the core utility-file ratchet reduced it to 1,028
  findings; the retrieval compatibility-shim ratchet reduced it to 1,023
  findings; the license and tenant ratchet reduced it to 1,019 findings; the
  backend, policy, and secrets ratchet reduced it to 1,011 findings; the core
  package export and verification-export ratchet reduced it to 1,010 findings;
  the full verification package ratchet reduced it to 994 findings; the safety
  package ratchet reduced it to 964 findings; the agent-identity package
  ratchet reduced it to 943 findings; the agent-preflight package ratchet
  reduced it to 941 findings; the answer-BOM package ratchet reduced it to 939
  findings; the autopoietic package ratchet reduced it to 909 findings; the
  causal-verifier package ratchet reduced it to 897 findings; the
  citation-grounding package ratchet reduced it to 889 findings. Keep
  generated protobuf files out of manual cleanup unless the
  generation pipeline changes. As of 2026-06-18, `core/__init__.py`,
  `core/_device.py`, `core/_heuristics.py`, `core/agent_identity`,
  `core/agent_preflight`, `core/answer_bom`, `core/attribution`,
  `core/autopoietic`, `core/backends.py`,
  `core/calibration`, `core/canary`, `core/causal_verifier`,
  `core/citation_grounding`, `core/containment`, `core/consensus`, `core/doc_chunker.py`,
  `core/doc_parser.py`, `core/doc_registry.py`, `core/edge`,
  `core/eval_trace`, `core/evaluation`, `core/exceptions.py`,
  `core/evidence_packet`, `core/forecasting`, `core/ingestion`,
  `core/execution_rings`, `core/guard_control`, `core/irreversibility`,
  `core/knowledge.py`, `core/license.py`, `core/mandatory.py`, `core/memory`,
  `core/meta_guard`, `core/ml_bom`, `core/output_integrity`, `core/output_trust`,
  `core/policy.py`, `core/risk_threshold`, `core/safety`,
  `core/safety_event.py`,
  `core/safety_protocol.py`, `core/secrets.py`, `core/self_healing`,
  `core/stats.py`, `core/sustainability`,
  `core/swarm_coherence`, `core/swarm_equilibrium`, `core/symbolic_chain`,
  `core/temporal_consistency`, `core/tenant.py`, `core/text_overlap.py`,
  `core/threat_intel`, `core/trace_safe`, `core/types.py`,
  `core/vector_store.py`, and `core/verification` have been added to the same
  blocking docstring ratchet as `core/config.py` and `core/scoring/scorer.py`.
- Repo-wide strict mypy remains open. The live 2026-06-18 measurement for
  `mypy --strict src/director_ai` found 621 errors in 93 files. The configured
  CI mypy command remains clean across 512 source files, so strict mode is being
  raised package by package until the global command can replace the moderate
  profile.
- The full-suite coverage gate is currently green. The live 2026-06-18 run of
  `pytest tests/ -q --tb=short --cov=director_ai --cov-report=term-missing --cov-report=xml --cov-fail-under=97`
  passed with 10,697 tests, 29 skips, and 97.50% total coverage. Remaining
  coverage debt to 100% is 753 missed statements and 563 partial branches.
- Long-range strategic context is tracked internally; `ROADMAP.md` is the
  public execution roadmap.

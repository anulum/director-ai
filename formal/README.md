# Director-AI Formal Models

Lean 4 checks the threshold and score properties of two small rational
models. The proof manifest maps their theorems to the Python and Rust
surfaces exercised by runtime contract fixtures.

## Layout

```
formal/
├── HaltMonitor/                      # Lake project
│   ├── lakefile.toml
│   ├── lean-toolchain                # pins Lean 4.34.1
│   ├── HaltMonitor.lean              # imports all model and proof modules
│   ├── proof_manifest.toml           # theorem and runtime contract map
│   └── HaltMonitor/
│       ├── Core.lean                 # streaming threshold model
│       ├── Properties.lean           # emitted and halted results
│       ├── Monotonicity.lean         # effects of changing the threshold
│       └── CoherenceScore.lean       # weighted score and clamp bounds
└── README.md                         # this file
```

## Streaming threshold decisions

The model follows the threshold comparison in
[`HaltMonitor.stream_output`](../src/director_ai/core/runtime/kernel.py).
It takes a threshold and a stream of tokens with supplied rational scores.
A score equal to the threshold passes. The first score below the threshold
halts the model and the result carries the preceding token prefix.

### What is proved

`run_emitted_preserves_input` and `run_emitted_implies_all_pass` show
that a fully emitted result preserves every input token in order and every
input score meets the threshold. `run_any_fail_implies_not_emitted` and
`run_any_fail_implies_halted` establish a halted result if any score fails.

`passes_antitone` says that an item passing a higher threshold passes any
lower one. `run_all_pass_emitted` establishes that a fully passing stream
emits in full. `run_threshold_monotone` then shows that lowering the
threshold preserves a fully emitted result for the same scored input.

## Coherence score bounds

The separate scorer model mirrors the weighted computation in
[`combine_weighted_coherence`](../src/director_ai/core/scoring/heuristic_coherence.py).
It assumes both input divergences lie in `[0,1]` and the two nonnegative
weights sum to one. `CoherenceScore.score_mem_unit` proves that the
resulting score lies in `[0,1]`. `clampUnit_mem_unit` bounds the result of
clamping any rational input, and `clampUnit_id_of_mem` proves that clamping
preserves a value already in range.

Both models use exact rationals. Floating-point precision, scorer
behaviour, timeouts, handling of callbacks and thread coordination belong
to runtime verification. See the [proof manifest](HaltMonitor/proof_manifest.toml)
for the theorem-to-contract map.

## Building and checking

```bash
cd formal/HaltMonitor
lake build       # compiles and checks every proof
```

Lean 4.34.1 is required. Local developers can install it with `elan`;
CI downloads the official release archive and verifies its pinned size and
SHA-256 before extracting or executing it. Both proof and documentation
jobs use `tools/install_lean.sh`. No GitHub or Mathlib cache is restored.
The proof package needs no network access after toolchain installation. Typical check time is under ten seconds on the mining
rig. A failure means a proof broke, not a flaky run — the
theorems are machine-checked with no nondeterminism.

## Native Lean quality checks

The Lean quality profile reads source declarations and diagnostics with the
pinned compiler. Use the real Lean binary from the HaltMonitor toolchain and
the repository's development environment.

```bash
DIRECTOR_QUALITY_LEAN="$(cd formal/HaltMonitor && elan which lean)" \
  python -m pytest formal/HaltMonitor/tests
```

The tests compile the original imports in an isolated environment. The proof
build still runs separately with `lake build` from `formal/HaltMonitor`.

## Adding another model

1. Create `formal/<Component>/` with its own `lakefile.toml` and
   `lean-toolchain`.
2. Build a minimal `Core` that captures the safety-relevant
   behaviour only. Resist the urge to recreate the full Python
   class — proofs get harder and the model drifts from the thing
   you actually care about.
3. State the safety claim as a theorem in `Properties`, prove it,
   and cite the Python function it models.
4. Reference the new project from this README.

The bar for adding a model is "there is a claim we want to hold
across refactors that cannot be expressed as a unit test". Type
signatures, guard conditions, and fallback logic tend to qualify;
performance or integration behaviour does not.

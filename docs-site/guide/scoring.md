# Scoring

## How Coherence Scoring Works

```mermaid
graph LR
    subgraph "Input"
        P["Prompt"]
        R["Response"]
    end
    subgraph "Logical Signal (W=0.6)"
        NLI["NLI Model<br/>DeBERTa / ONNX"]
        HL["H_logical<br/>(contradiction prob)"]
    end
    subgraph "Factual Signal (W=0.4)"
        KB["KB Retrieval<br/>Vector / Keyword"]
        HF["H_factual<br/>(fact deviation)"]
    end
    subgraph "Decision"
        SCORE["coherence =<br/>1 - (0.6·H_L + 0.4·H_F)"]
        GATE{≥ threshold?}
    end

    P --> NLI
    R --> NLI
    NLI --> HL --> SCORE
    P --> KB
    KB --> |"facts"| NLI2["NLI(facts, response)"]
    R --> NLI2
    NLI2 --> HF --> SCORE
    SCORE --> GATE
    GATE -->|Yes| OK["Approved"]
    GATE -->|No| FAIL["Rejected + Evidence"]

    style OK fill:#2e7d32,color:#fff
    style FAIL fill:#c62828,color:#fff
    style SCORE fill:#ff8f00,color:#fff
```

Director-AI computes a composite coherence score from two independent signals:

```
coherence = 1.0 - (W_LOGIC × H_logical + W_FACT × H_factual)
```

| Signal | Weight | Source | Measures |
|--------|--------|--------|----------|
| **H_logical** | 0.6 | NLI model (DeBERTa) | Contradiction probability between prompt and response |
| **H_factual** | 0.4 | RAG retrieval | Deviation from ground-truth knowledge base |

The score is in [0.0, 1.0]. Higher = more coherent.

### Heuristic Orchestration

When NLI is unavailable or disabled, `CoherenceScorer` still uses the same
logical/factual score shape. The no-model path now separates route selection
from component scoring:

- dialogue: route-specific factual divergence when a loaded NLI scorer is
  available for dialogue calibration.
- summarisation: factual-only summarisation divergence when prompt-as-premise
  or summarisation auto-routing is active with NLI.
- factual-only: skips logical divergence when `w_logic` is effectively zero.
- parallel components: computes logical and factual heuristic divergences
  concurrently for the default no-model path.

The weighted combiner applies the no-KB calibration only when the factual score
is neutral, no retrieval evidence is present, and the score did not come from
the dialogue route. Local non-isolated regression evidence for this
orchestration path is recorded by
`python -m benchmarks.heuristic_coherence_pipeline`; the output lives at
`benchmarks/results/heuristic_coherence_pipeline.json` and does not make a
latency claim.

## Thresholds

| Parameter | Default | Purpose |
|-----------|---------|---------|
| `threshold` | 0.5 | Below this = rejected |
| `soft_limit` | `threshold + 0.1` | Between threshold and soft_limit = warning zone |

```python
scorer = CoherenceScorer(threshold=0.5, soft_limit=0.65)
approved, score = scorer.review(query, response)

if not approved:
    print("Rejected — below threshold")
elif score.warning:
    print("Warning — low confidence, consider verification")
else:
    print("Approved")
```

## NLI Backends

### Heuristic (default, no GPU)

Word-overlap scoring. Fast (<1ms) but limited to vocabulary-level detection.

```python
scorer = CoherenceScorer(use_nli=False)
```

### FactCG-DeBERTa-v3-Large (recommended)

75.6% per-dataset mean BA on AggreFact. Uses instruction template + SummaC source chunking.

```python
scorer = CoherenceScorer(use_nli=True)
```

| Backend | Latency | Accuracy |
|---------|---------|----------|
| ONNX GPU batch | 14.6 ms/pair | 75.6% BA |
| PyTorch GPU batch | 19 ms/pair | 75.6% BA |
| PyTorch GPU sequential | 197 ms/pair | 75.6% BA |
| ONNX CPU batch | 383 ms/pair | 75.6% BA |

### Embedding scorer (no GPU needed)

~65% balanced accuracy at 3ms/pair on CPU. Good for screening before NLI.

```python
scorer = CoherenceScorer(scorer_backend="embed")
# requires: pip install director-ai[embed]
```

### Rules engine (zero ML, <1ms)

8 configurable rules (entity grounding, numeric consistency, negation flip, etc.). Guardrails AI-style explicit control. Ships in the base package.

```python
scorer = CoherenceScorer(scorer_backend="rules")
# no extra install needed
```

### MiniCheck (lighter alternative)

72.6% balanced accuracy. Lower VRAM (~400MB vs ~1.5GB).

```python
scorer = CoherenceScorer(
    use_nli=True,
    nli_model="lytang/MiniCheck-DeBERTa-L",
)
```

### LiteScorer (CPU-only heuristic baseline)

Word overlap + length ratio + negation heuristics. <0.5 ms/pair, no dependencies.

```python
scorer = CoherenceScorer(scorer_backend="lite")
```

### Distilled NLI Lite

The `nli-lite` backend is the Lite Scorer v2 distillation track. It is available
as an experimental backend for local student artefacts and readiness testing,
but public accuracy or latency claims require a held-out evaluation packet,
ONNX export evidence, quantized latency evidence, a model card, a benchmark
claim review, and the validator gate in `tools/validate_lite_scorer_v2_plan.py`.
The historical packet `benchmarks/lite_scorer_v2_evidence_packet.toml`
preserves the recorded measurements. The release check requires an INT8
evaluation tied to the exact graph that ONNX Runtime loaded.

Use the validator in two modes:

```bash
python tools/validate_lite_scorer_v2_plan.py
python tools/validate_lite_scorer_v2_plan.py --require-recorded-evidence
```

The first command checks the packet schema and the public claim surfaces.
Both commands report unreadable or invalid TOML with its file path and name
any invalid status or student candidate field in the diagnostic. The release
check also names an invalid run manifest.
The second command runs the R2 release-evidence gate. It requires recorded or
validated student, teacher, ONNX, held-out evaluation, quantized latency,
model-card, and benchmark-review statuses. The run manifest must set
`evaluation_threshold` to the exact value from separate calibration and
`heldout_eval_dataset_sha256` to the approved test cohort's digest.
The gate checks the recorded graph and tokenizer against the selected export. It also matches the student candidate
and checks the paths and SHA-256 digests of the student weights, teacher
weights, model card, and benchmark claim review against the active run
manifest and its current files. Pass `--run-manifest`
to validate evidence from a custom recipe. The default validator mode accepts
historical packets without a model binding.

After training a student artefact, measure it with
`tools/eval_lite_scorer_v2.py`, then record the evidence packet with
`tools/record_lite_scorer_v2_evidence.py`. The evaluator calculates held-out
balanced accuracy, threshold, and latency percentiles. The recorder hashes the
student, teacher, ONNX, model-card, and benchmark-claim review artefacts, can
consume the evaluator JSON output via `--eval-result`, and validates the
candidate against the plan before replacing the packet atomically.
Use `--output` to choose the recording destination. The standalone validator
reads the plan's `evidence_packet` path. The recorder stores the evaluator
JSON digest as `heldout_eval_result_sha256`. Keep the original JSON at the
run manifest's `eval_result` path. Strict validation checks its SHA-256,
cohort, threshold, balanced accuracy, timing values and ONNX binding against the
packet. The manifest-bound evaluator uses ONNX Runtime on CPU. Its JSON and
evidence packet record the loaded `latency_execution_provider`. Use
`latency_backend = "onnxruntime"` and a `latency_device` of `cpu` or
`cpu:<description>` for this workflow. A description is operator-supplied.
Older packets remain readable in schema mode. Repeat evaluation and recording
for release evidence that lacks the execution provider.
Pass `--onnx-artifact` to measure a named, manifest-bound export. The evaluator
records the model loaded by ONNX Runtime, and `--int8-range` checks that model
against the selected INT8 range. Planned recording uses `--run-manifest` to
match the binding against both manifests. The evaluator searches the supplied
dataset for a threshold when `--threshold` is omitted. Its JSON preserves the
exact decision threshold. For independent release evaluation, obtain the
threshold on separate calibration data and pass the reported value to
`--threshold` without rounding.
Set `evaluation_threshold` in the run manifest to use that same value through
the guarded workflow. The evaluator writes
`heldout_eval_threshold_source = "provided"` for an explicit threshold and
`"selected"` for a threshold fitted on the evaluation input. The recorder
preserves this field. The runner, recorder and strict validator require both
an exact threshold match and `"provided"` when the plan freezes a threshold.
Rerun older evaluations with the frozen threshold to qualify their results.
Without a frozen threshold, the guarded evaluator selects one for diagnostics.

The runner and recorder require integer row and latency sample counts.
For a planned evaluation the runner, recorder and strict validator require
the exact `latency_sample_count` set in the manifest. Rerun the evaluation
after changing that count. The runner and recorder reject unreadable or
malformed evaluator JSON and preserve the previous accepted output.

Pin the approved JSONL bytes with `heldout_eval_dataset_sha256` in the same
manifest. This uses the supplied corpus directly. The evaluator checks the
digest before it parses the rows, and the guarded runner and evidence tools
check the report and local cohort against the plan. The pinned corpus must
meet the configured row and distinct-source minima, with a nonempty
`source` tag on each row. The evidence tools also match the reported row
count to the verified file. Source tags require independent provenance review.
The evaluator requires finite scores, thresholds and timing samples. The run
receipt, evidence recorder and plan validator also reject non-finite metric
values before accepting measurements. The JSON readers validate optional
class recalls and metric aliases when present. Older results can omit them.
The guarded CLI `tools/run_lite_scorer_v2_eval.py` writes one JSON receipt
to stdout on success and forwards evaluator output and diagnostics to stderr.
It prepares the evaluator JSON in a private directory beside the report and
replaces the report atomically after verifying the metrics, frozen inputs
and the graph and tokenizer identities. A failed evaluation leaves the
previous report available. A tokenizer change requires a new evaluation
before the recorded evidence can qualify the export.

The reproducible command plan is defined in
`benchmarks/lite_scorer_v2_run_manifest.toml` and emitted by
`tools/plan_lite_scorer_v2_run.py`. The planner prints held-out dataset build,
train, ONNX export, held-out evaluation, and evidence-recording argv arrays
only; it does not mark the evidence packet as recorded or make any public score
claim. Its INT8 export defaults to reduced range. Set `int8_reduce_range = false`
for a target that supports full-range INT8. The export and evaluation runners
verify the graph against the selected range. `tools/build_lite_scorer_v2_heldout.py`
builds the held-out JSONL from
the local evaluation split with deterministic sampling, balanced supported and
unsupported labels, source counts, and a SHA-256 provenance manifest.
The builder expects a Hugging Face dataset saved on disk. It counts distinct
source tags after trimming surrounding whitespace. If the first draw falls
short, it reserves source representatives within the two label quotas before
filling the remaining slots without replacement. A diversity error means no
balanced cohort can meet the configured floor. Its real-surface tests verify
the emitted JSONL and TOML manifest from a saved Arrow dataset.
`training/train_distillation.py` forwards each tokenizer's segment IDs to its
own model whenever the tokenizer supplies them. Student checkpoint evaluation
uses the same model inputs as student training. This matches how the PyTorch
scorer and ONNX export handle segment IDs. Existing checkpoints retain the
training inputs used when they were created.

The distillation script records the deterministic training seed,
selected row counts, model parameter counts, device, and claim boundary in
`training_run_manifest.json` inside the student output directory. Its
`checkpoint_selection` entry records the number of skipped training-premise
matches encountered and the SHA-256 of the ordered selected indices. The
trainer compares Unicode-normalized, case-folded, whitespace-collapsed
premises across source tags in the sampled training rows. It scans the saved
evaluation split in order up to `--eval-limit` eligible examples and refuses
an empty selection before loading either model.

The manifest records `training_rows_sha256` for the sampled training rows and
`checkpoint_selection.ordered_rows_sha256` for the checkpoint-selection rows.
Each digest covers the ordered sequence of compact ASCII JSON arrays with one
terminating newline per row. Each array contains the original premise,
hypothesis, class label and source in that order. Duplicates and Unicode
spellings are preserved. A completed run's checkpoint receipt binds the
manifest and these digests. Independently labelled release evaluation still
requires a separately frozen corpus.

`--data-dir` selects the dataset for one trainer invocation and takes precedence
over `DIRECTOR_DATA_DIR`. The default is `training/data`. Vertex passes its
downloaded dataset directory for each job. The run manifest records it as
`data_dir`.

On a resolved CPU device, training and checkpoint evaluation use the
`spawn` start method for the requested `--num-workers`. Worker startup has
a cost, especially for short runs. Set `--num-workers 0` to load batches
in the training process.

Vertex creates a private temporary workspace for each job by default and
records its path in `vertex_run_result.json`. An explicit `--work-dir` uses
the directory you supply. Use a separate operator-controlled directory for
each job when overriding the default.

`final_metrics.json` reports the checkpoint saved for export and includes
its one-based `selected_epoch`. Selection uses the highest checkpoint
balanced accuracy and keeps the earliest epoch on a tie, including zero.

The trainer's
`--device auto` mode probes CUDA before loading training data or models and
falls back to CPU when the local PyTorch build cannot execute on the visible
GPU. The run manifest points at the local
`training/output/minilm-safetensors` student base so training does not depend on
remote model lookup during evidence production.

Use `tools/status_lite_scorer_v2_training.py` to inspect a queued or completed
training run before exporting ONNX. The command reads the run manifest and
the durable `lite_scorer_v2_train_*` run directory, then returns JSON with
`state`, `exit_code`, `process_running`, artefact sizes, and `export_ready`.
For a DIRECTOR-AI checkout anywhere under the collection's `03_CODE`, the
launcher and status commands use
`<collection>/.coordination/runs/DIRECTOR-AI/lite_scorer_v2_train_*`.
Standalone operator roots use
`<root>/.coordination/runs/DIRECTOR-AI/lite_scorer_v2_train_*`. The launcher
checks old checkout-local records for active jobs. Use `--run-dir` to
inspect a specific older record. After a successful training run, the trainer
writes `checkpoint_receipt.json` inside that launcher run directory. It binds
the complete student directory by SHA-256, including weights, model
configuration, tokenizer assets, training manifest and final metrics.
`export_ready` requires an `EXIT 0` marker and a receipt whose hashes match
those files. The guarded exporter verifies the same receipt again after export.
Its CLI writes the successful JSON receipt to stdout and sends export progress
to stderr.
Historical records without a receipt still report their process and exit
state. Their `checkpoint_error` explains why guarded export is unavailable.

## Customizing Weights

Adjust the balance between logical and factual signals:

```python
# Fact-heavy (for KB-grounded use cases)
scorer = CoherenceScorer(w_logic=0.3, w_fact=0.7)

# Logic-heavy (for free-form reasoning)
scorer = CoherenceScorer(w_logic=0.8, w_fact=0.2)

# Summarization (factual only, no logic duplication)
scorer = CoherenceScorer(w_logic=0.0, w_fact=1.0)
```

Constraint: `w_logic + w_fact` must equal 1.0.

## Score Caching

Enable caching to avoid redundant NLI inference (60-80% cost reduction in streaming):

```python
scorer = CoherenceScorer(
    cache_size=2048,
    cache_ttl=300.0,
)

# Monitor cache
print(f"Hit rate: {scorer.cache.hit_rate:.1%}")
print(f"Size: {scorer.cache.size}")
```

## Batch Scoring

Score multiple pairs in one request. Eligible model-backed pairs share NLI
passes. Claim verification, reasoning, and output detection run the review
for each pair.

```python
items = [
    ("What is 2+2?", "The answer is 4."),
    ("Capital of France?", "Paris is in Germany."),
]
results = scorer.review_batch(items)
```

## Chunked NLI

For long documents, sentence-level scoring catches localized hallucinations:

```python
from director_ai.core.scoring.nli import NLIScorer

nli = NLIScorer()
divergence = nli.score_chunked(
    premise="Paris is the capital of France. The Eiffel Tower is in Paris.",
    hypothesis="Berlin is the capital of France. The Eiffel Tower is in Berlin.",
)
```

Max-aggregation: the worst per-sentence contradiction drives the final score.

## Next Steps

- [Threshold Tuning](threshold-tuning.md) — domain-specific calibration
- [Streaming Halt](streaming.md) — claim-level oversight
- [KB Ingestion](kb-ingestion.md) — populate the factual signal

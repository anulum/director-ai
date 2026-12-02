<!--
SPDX-License-Identifier: Apache-2.0
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
Director-AI — ONNX export guide
-->

# ONNX Export & Custom Models

## Export FactCG to ONNX

Director-AI ships with `export_onnx()` in `director_ai.core.scoring.nli`:

```python
from director_ai.core.scoring.nli import export_onnx

export_onnx(
    model_name="yaxili96/FactCG-DeBERTa-v3-Large",
    output_dir="models/factcg_onnx",
)
```

This uses `torch.onnx.export` to convert the PyTorch model + tokenizer to ONNX
format while staying on the same audited `transformers>=5.0.0,<6` model
loader line as runtime NLI. The export-only graph/runtime wheels are pinned in
`requirements/docker-gpu-export.txt`.

For deployable directory layout and wheel target coverage, see
[ONNX Artefacts](../deployment/onnx-artefacts.md).

## Quantised exports and the export manifest

`quantize="fp16"` writes `model_fp16.onnx` and `quantize="int8"` writes
`model_quantized.onnx` next to the FP32 `model.onnx`. INT8 needs an explicit
range policy for the CPU that will serve the model:

```python
export_onnx(
    model_name="yaxili96/FactCG-DeBERTa-v3-Large",
    output_dir="models/factcg_onnx",
    quantize="int8",
    int8_reduce_range=True,  # x86 without VNNI; False with AVX512-VNNI, AVX-VNNI, AMX or ARM
)
```

On the CLI, `--quantize int8` needs `--int8-reduce-range` or
`--int8-full-range`.

Every export writes `director_onnx_manifest.json`. It names the served file,
its SHA-256 digest, the precision and the INT8 range policy. The ONNX backend
serves exactly that file and refuses a file that is missing or whose digest no
longer matches. It also refuses invalid manifest field types and repeated JSON
members. The bytes it verifies are the bytes ONNX Runtime loads, so the
file cannot change between the check and the load. A manifest-bound model is
therefore read into memory once before the session is created. While the
session is built, peak memory can reach about twice the model's size, more
than a load from the path needs, so size small hosts for that peak.

The default loader refuses a directory without a manifest. Re-export the
model to bind the served file. For a trusted legacy export during migration,
set `DIRECTOR_ONNX_REQUIRE_MANIFEST=0` to select the older layout rule and
log one warning per directory. A legacy directory containing FP16 alongside
another model still requires a manifest to identify the intended precision.

At load, a full-range INT8 model (`int8_reduce_range=False`) is checked
against the serving CPU. On x86 without the `avx512_vnni`, `avx_vnni` or
`amx_int8` flags, full-range 8-bit dot products can saturate and score wrongly.
The default loader refuses on those hosts or when the CPU flags cannot be
read. The legacy setting emits a warning. ARM CPUs are exempt from this
range check.

## Use the ONNX model

The Lite Scorer v2 launcher allows one training run at a time per run-state
directory. Checkouts under the same collection share that directory. The
background run holds a filesystem lock until it exits, so a second launch
refuses even while the first launch is still preparing its run metadata.
Checkpoint evaluation rejects non-finite logits before calculating metrics.
A run that encounters them exits with an error before issuing its
completion receipt.
Training stages the complete checkpoint beside its destination and installs
it only after the final epoch succeeds. Retraining retains the previous
checkpoint in the reported backup directory and leaves it usable if the new
run fails. Use a dedicated output directory and keep the launcher's receipt
outside it.

The run manifest, local trainer and Vertex runner require a finite positive
temperature and learning rate, and a mixing weight `alpha` in `(0, 1]`.
The planner checks the values at the precision used by the trainer. Invalid
values are refused before planning the run or loading training inputs.
Vertex holds an exclusive lock on its local workspace until upload finishes.
An explicit `--work-dir` can contain operator files, but its `data`,
`teacher`, `student-base`, and `student-output` paths must be unused.
For guarded export of a Vertex run, place its checkpoint in the manifest's
`train_output_dir` and move the uploaded `vertex_run_result.json` into a
separate directory. Pass that directory through `--run-dir` to the status
and export commands. The result binds each checkpoint file by SHA-256.
Use a fresh workspace for a retry so the previous run's files remain available.

Distillation aligns named teacher outputs to the dataset's entailment,
neutral and contradiction order. The conventional `LABEL_0`, `LABEL_1`,
and `LABEL_2` metadata retains that positional order. Other label maps
that cannot identify all three classes are rejected before training.

The training and checkpoint datasets use integer class IDs `0`, `1`, and
`2` in the same order. The held-out builder requires these IDs in its source
dataset before projecting them to supported or unsupported labels.
Arrow datasets with class names must declare `entailment`, `neutral`, and
`contradiction` in that order. Plain integers and Arrow's default numeric
class names use the same positional convention.

The guarded Lite Scorer v2 export command prepares a separate bundle in the
output directory's parent. It verifies the checkpoint and the export manifest
before installing that bundle. An export that fails either check leaves the
existing graph and tokenizer available. Replacing an existing bundle requires
Linux filesystem support for atomic directory exchange. The JSON receipt
reports the prior bundle's location as `previous_onnx_dir` when there was one
and lists the requested plan in `command`.

The guarded export and evaluator receipts include `tokenizer_sha256` in the
ONNX binding. It covers the names and contents of the local vocabulary,
tokenizer settings, versioned tokenizer files named by those settings, and
model configuration available to the inference tokenizer. The evaluator loads the same bytes it hashes. Recorded release
evidence requires this digest, so evaluate again before qualifying an export
whose previous report carries only the graph digest.

```python
from director_ai.core.scoring.nli import NLIScorer

scorer = NLIScorer(
    backend="onnx",
    onnx_path="models/factcg_onnx",
    device="cuda",  # or "cpu"
)
```

The ONNX backend selects execution providers automatically:

| Provider | Env / Condition | Runtime requirement |
|----------|----------------|---------|
| TensorrtExecutionProvider | `DIRECTOR_ENABLE_TRT=1` + libnvinfer | Matching TensorRT libraries |
| CUDAExecutionProvider | `onnxruntime-gpu` installed | Matching NVIDIA driver and CUDA libraries |
| CPUExecutionProvider | Fallback | CPU ONNX Runtime |

To pre-build the TensorRT engine cache for a local ONNX export, point the CLI at
the ONNX directory explicitly:

```bash
director-ai export --format tensorrt \
  --onnx-dir models/factcg_onnx \
  --output models/factcg_onnx/trt_cache
```

The export rejects non-positive `max_batch`, `max_seq_len`, and `warmup_pairs`
profile values before it touches ONNX Runtime, which keeps configuration errors
separate from optional GPU-provider availability.

## GPU Docker image (pre-exported)

The `Dockerfile.gpu` multi-stage build exports the model at build time:

```bash
docker build -f Dockerfile.gpu -t director-ai:gpu .
docker run --gpus all -p 8080:8080 director-ai:gpu
```

The ONNX model is baked into `/app/models/onnx/` — no HuggingFace
downloads at runtime.

## Custom models

Any HuggingFace `AutoModelForSequenceClassification` works:

```python
from director_ai.core.scoring.nli import export_onnx, NLIScorer

# Export your fine-tuned model
export_onnx(
    model_name="your-org/your-nli-model",
    output_dir="models/custom_onnx",
)

# Use it
scorer = NLIScorer(
    backend="onnx",
    onnx_path="models/custom_onnx",
)
```

The scorer auto-detects 2-class (FactCG-style) vs 3-class (standard NLI)
models and adjusts the entailment probability extraction.

## Graph optimization

Set `ORT_ENABLE_ALL=1` (default in Director-AI) for operator fusion,
constant folding, and layout optimization. This is already configured
in the `NLIScorer` ONNX path.

## Pinned dependencies

Install the selected runtime from the repository lock, then add the export
wheels resolved against the same runtime:

```bash
uv sync --locked --extra nli --extra onnx
uv pip install --no-deps --require-hashes -r requirements/docker-gpu-export.txt
```

`requirements/docker-gpu-export.in` declares the exporter packages;
`requirements/docker-gpu-export.txt` records their native resolver output and
hashes. It includes FlatBuffers, an ONNX Runtime dependency absent from the
base NLI runtime. Shared packages keep compatible versions, including
`protobuf<7`; no legacy `optimum` pin is needed by the direct PyTorch exporter.
Measure latency on the selected model, provider, batch size and hardware.

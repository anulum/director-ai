<!--
SPDX-License-Identifier: Apache-2.0
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
Director-AI — ONNX artefact deployment guide
-->

# ONNX Artefacts

Use ONNX when the deployment needs local NLI scoring without loading the
PyTorch backend at request time. The Python-only quickstart still remains the
default path; ONNX is an opt-in runtime path.

## Export Path

Install the runtime stack, add the hash-pinned export wheels from the repo, and
write the model into the quickstart path:

```bash
pip install "director-ai[nli,onnx]"
pip install --no-deps --require-hashes -r requirements/docker-gpu-export.txt
director-ai export --format onnx --output models/factcg-onnx
```

The GPU Docker build uses the same export wheel file during its model-builder
stage, then copies only the exported model into the runtime image.

The exporter uses the current `torch` and `transformers>=5.0.0,<6` stack
directly. Do not add legacy exporter packages that require `transformers<5`;
they would downgrade the audited model-loader dependency line.

The expected directory is:

```text
models/factcg-onnx/
  model.onnx
  config.json
  tokenizer.json
  tokenizer_config.json
  special_tokens_map.json
```

For CPU-only serving, install the ONNX Runtime extra:

```bash
pip install "director-ai[nli,onnx]"
```

For NVIDIA CUDA serving, install the GPU runtime extra:

```bash
pip install "director-ai[nli,tensorrt]"
```

TensorRT execution also requires matching NVIDIA TensorRT libraries on the
host or image. The package extra supplies `onnxruntime-gpu`; it does not vendor
driver or TensorRT system libraries.

## Quickstart Compose

`director-ai quickstart` creates `models/factcg-onnx/` and an opt-in Compose
profile. Export or copy the files into that directory, then run:

```bash
docker compose --profile onnx up director-proxy-onnx
```

The container mounts the model directory read-only and sets:

```bash
DIRECTOR_SCORER_BACKEND=onnx
DIRECTOR_ONNX_PATH=/models/factcg-onnx
DIRECTOR_ONNX_ALLOWED_DIRS=/models
```

## Path Containment

Production deployments should set `DIRECTOR_ONNX_ALLOWED_DIRS` to a
path-separated allowlist of directories that may contain ONNX artefacts. The
runtime resolves `DIRECTOR_ONNX_PATH` and the selected `.onnx` file before
initialising ONNX Runtime, rejects paths outside the allowlist, and rejects
symlinks that escape the model directory.

Examples:

```bash
# Linux/macOS
export DIRECTOR_ONNX_ALLOWED_DIRS=/models:/opt/director-ai/models

# Windows PowerShell
$env:DIRECTOR_ONNX_ALLOWED_DIRS = "C:\director\models;D:\approved-models"
```

If the variable is unset, local library use remains backward compatible, but
container and server deployments should always set it and mount the model root
read-only.

A containment refusal or an invalid export manifest raises `PermissionError`.
The default policy requires a manifest. A manifest with repeated JSON members,
an invalid field type, a missing bound file or a digest mismatch also raises.
Full-range INT8 models on x86 CPUs without confirmed AVX512-VNNI, AVX-VNNI or
AMX also raise. A missing runtime or nonexistent export directory still follows the
existing unavailable-backend handling.

Re-export models to generate `director_onnx_manifest.json`. To migrate a
trusted legacy bundle, including an archived distilled lite export without a
manifest, set `DIRECTOR_ONNX_REQUIRE_MANIFEST=0`. This restores the older
layout and CPU compatibility warnings during migration. Present manifests
still require the bound file and digest. Remove the legacy setting after
re-exporting.

## Wheel Target Matrix

`requirements/onnx_wheel_targets.toml` is the tracked source for these targets.
`requirements/docker-gpu-export.txt` pins the `onnx`, `onnxruntime`,
`onnxscript`, `onnx-ir`, `ml-dtypes`, `protobuf`, and `flatbuffers` build-time
wheels. They are resolved against the runtime requirements so the export stage
keeps compatible versions of shared packages.

| Target id | Platform | Extra | Runtime package | Execution provider | Status |
|-----------|----------|-------|-----------------|--------------------|--------|
| `linux-cpu-x86_64` | Linux x86_64 | `[onnx]` | `onnxruntime` | `CPUExecutionProvider` | covered |
| `linux-nvidia-cuda-x86_64` | Linux x86_64 with NVIDIA driver | `[tensorrt]` | `onnxruntime-gpu` | `CUDAExecutionProvider` | covered |
| `linux-nvidia-tensorrt-x86_64` | Linux x86_64 with NVIDIA TensorRT libraries | `[tensorrt]` | `onnxruntime-gpu` | `TensorrtExecutionProvider` | covered with system TensorRT libraries |
| `macos-cpu-arm64` | macOS arm64 | `[onnx]` | `onnxruntime` | `CPUExecutionProvider` | covered |
| `windows-cpu-amd64` | Windows amd64 | `[onnx]` | `onnxruntime` | `CPUExecutionProvider` | covered |

ROCm, DirectML, and other provider wheels are not exposed as project extras
until their install path is verified in CI. Use CPU ONNX on those hosts unless
a deployment owns the provider wheel and system library stack.

## Runtime Check

After installing the target extra, verify the provider list:

```bash
director-ai doctor
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

The expected provider should appear before the CPU fallback for GPU targets.
If it does not, keep the deployment on `[onnx]` until the driver and runtime
libraries match.

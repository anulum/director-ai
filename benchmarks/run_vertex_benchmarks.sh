#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Director-AI — End-to-end Vertex AI benchmark runner
#
# Two phases:
#   1. Build the benchmark container remotely with Cloud Build.
#   2. Submit a Vertex AI custom job that runs the orchestrator
#      inside the container, exports the RunReport + regression
#      diff to gs://${BUCKET}/${PREFIX}/.
#
# Usage:
#   benchmarks/run_vertex_benchmarks.sh
#   benchmarks/run_vertex_benchmarks.sh --accelerator NVIDIA_TESLA_T4
#   benchmarks/run_vertex_benchmarks.sh --only rust_parity_safety
#   benchmarks/run_vertex_benchmarks.sh --baseline gs://bucket/path/baseline.json
#   benchmarks/run_vertex_benchmarks.sh --skip-build
#
# Requires Git, tar, Python 3 and the Google Cloud CLI.
# Builds archive the checked-out commit. Reuse requires its successful build record.
#
# Environment defaults (override via env vars before invocation):
#   PROJECT               gotm-director-ai
#   REGION                europe-west4
#   BUCKET                gs://gotm-director-ai-training
#   REPO                  director-ai-training
#   IMAGE_NAME            director-ai-benchmarks
#   MACHINE_TYPE          n1-standard-8
#   ACCELERATOR           NVIDIA_TESLA_T4  (set to "" for CPU-only)
#   ACCELERATOR_COUNT     1
set -euo pipefail

PROJECT="${PROJECT:-gotm-director-ai}"
REGION="${REGION:-europe-west4}"
BUCKET="${BUCKET:-gs://gotm-director-ai-training}"
REPO="${REPO:-director-ai-training}"
IMAGE_NAME="${IMAGE_NAME:-director-ai-benchmarks}"
MACHINE_TYPE="${MACHINE_TYPE:-n1-standard-8}"
ACCELERATOR="${ACCELERATOR-NVIDIA_TESLA_T4}"
ACCELERATOR_COUNT="${ACCELERATOR_COUNT:-1}"

ONLY=""
BASELINE=""
SKIP_BUILD=0
STRICT=0
DISPLAY_SUFFIX=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --only)
            ONLY="$2"; shift 2 ;;
        --baseline)
            BASELINE="$2"; shift 2 ;;
        --skip-build)
            SKIP_BUILD=1; shift ;;
        --strict)
            STRICT=1; shift ;;
        --accelerator)
            ACCELERATOR="$2"; shift 2 ;;
        --accelerator-count)
            ACCELERATOR_COUNT="$2"; shift 2 ;;
        --machine-type)
            MACHINE_TYPE="$2"; shift 2 ;;
        --suffix)
            DISPLAY_SUFFIX="-$2"; shift 2 ;;
        -h|--help)
            sed -n '2,/^set -euo pipefail/{ /^set -euo pipefail/d; p; }' "$0"; exit 0 ;;
        *)
            echo "Unknown arg: $1" >&2
            exit 2 ;;
    esac
done

for required in git gcloud python3 tar; do
    if ! command -v "${required}" >/dev/null; then
        echo "Required command unavailable: ${required}" >&2
        exit 1
    fi
done

if ! SOURCE_ROOT="$(git -C "$(dirname -- "${BASH_SOURCE[0]}")" rev-parse --show-toplevel 2>/dev/null)" \
    || ! FULL_COMMIT_SHA="$(git -C "${SOURCE_ROOT}" rev-parse --verify 'HEAD^{commit}' 2>/dev/null)"; then
    echo "A committed Git checkout is required for benchmark provenance." >&2
    exit 1
fi
COMMIT_SHA="$(git -C "${SOURCE_ROOT}" rev-parse --short "${FULL_COMMIT_SHA}")"
GIT_BRANCH="$(git -C "${SOURCE_ROOT}" symbolic-ref --quiet --short HEAD || echo detached)"
TIMESTAMP="$(date +%Y%m%dT%H%M)"
RUN_ID="${TIMESTAMP}-${COMMIT_SHA}${DISPLAY_SUFFIX}"
RUN_PREFIX="benchmarks/${RUN_ID}"
IMAGE_REPOSITORY="${REGION}-docker.pkg.dev/${PROJECT}/${REPO}/${IMAGE_NAME}"
IMAGE_TAG_URI="${IMAGE_REPOSITORY}:${FULL_COMMIT_SHA}"
JOB_DIR="$(mktemp -d)"
trap 'rm -rf -- "${JOB_DIR}"' EXIT

echo "=== configuration ==="
echo "  project           = ${PROJECT}"
echo "  region            = ${REGION}"
echo "  bucket            = ${BUCKET}"
echo "  image tag         = ${IMAGE_TAG_URI}"
echo "  git_commit        = ${FULL_COMMIT_SHA}"
echo "  git_branch        = ${GIT_BRANCH}"
echo "  run_prefix        = gs://${BUCKET#gs://}/${RUN_PREFIX}"
echo "  machine_type      = ${MACHINE_TYPE}"
echo "  accelerator       = ${ACCELERATOR} x${ACCELERATOR_COUNT}"
echo "  only              = ${ONLY:-<default suite>}"
echo "  baseline          = ${BASELINE:-<none>}"
echo "  strict            = ${STRICT}"

gcloud config set project "${PROJECT}" >/dev/null

if [[ "${SKIP_BUILD}" -eq 0 ]]; then
    echo ""
    echo "=== phase 1: Cloud Build (remote image build) ==="
    # No --region — use the default (global) Cloud Build pool so
    # the build is not bottlenecked by the regional quota that
    # is typically smaller than the global one.
    # Archive the exact commit so local changes and untracked files cannot
    # enter the sources labeled with this revision.
    mkdir "${JOB_DIR}/source"
    # Retain the Git modes even if the launcher's umask is restrictive. The
    # non-root image user must be able to read the copied source.
    git -C "${SOURCE_ROOT}" -c tar.umask=0022 archive "${FULL_COMMIT_SHA}" \
        | tar -xpf - -C "${JOB_DIR}/source"
    gcloud builds submit \
        --project="${PROJECT}" \
        --config="${JOB_DIR}/source/benchmarks/cloudbuild.yaml" \
        --substitutions=_IMAGE_TAG="${FULL_COMMIT_SHA}",_DIRECTOR_SOURCE_COMMIT="${FULL_COMMIT_SHA}",_REGION="${REGION}",_REPO="${REPO}",_IMAGE_NAME="${IMAGE_NAME}" \
        --suppress-logs --format=json "${JOB_DIR}/source" > "${JOB_DIR}/builds.json"
else
    echo ""
    echo "=== phase 1: SKIPPED (--skip-build) — looking up the build for ${IMAGE_TAG_URI} ==="
    gcloud builds list --project="${PROJECT}" --format=json \
        --filter="status=SUCCESS AND results.images.name='${IMAGE_TAG_URI}'" \
        > "${JOB_DIR}/builds.json"
fi

# Only reuse an image tied to this revision by a successful Cloud Build
# result. The registry tag can be moved independently of that result.
IMAGE_DIGEST="$(python3 - "${JOB_DIR}/builds.json" "${FULL_COMMIT_SHA}" "${IMAGE_TAG_URI}" <<'PY'
import json
import re
import sys

path, revision, image_tag = sys.argv[1:]
with open(path, encoding="utf-8") as stream:
    builds = json.load(stream)
if isinstance(builds, dict):
    builds = [builds]

for build in builds:
    if (
        build.get("status") != "SUCCESS"
        or build.get("substitutions", {}).get("_DIRECTOR_SOURCE_COMMIT") != revision
    ):
        continue
    for image in build.get("results", {}).get("images", []):
        if image.get("name") == image_tag and re.fullmatch(r"sha256:[0-9a-f]{64}", image.get("digest", "")):
            print(image["digest"])
            raise SystemExit(0)
raise SystemExit(f"No successful Cloud Build result binds revision {revision} to {image_tag}.")
PY
)"
IMAGE_URI="${IMAGE_REPOSITORY}@${IMAGE_DIGEST}"

echo ""
echo "=== phase 2: Vertex AI custom job submission ==="

# The gcloud worker-pool flag does not accept environment variables.
# CustomJobSpec uses an explicit list of name/value pairs.
export MACHINE_TYPE ACCELERATOR ACCELERATOR_COUNT IMAGE_URI
export BUCKET RUN_PREFIX ONLY BASELINE STRICT FULL_COMMIT_SHA GIT_BRANCH
python3 - > "${JOB_DIR}/job.json" <<'PY'
import json
import os
import sys

machine = {"machineType": os.environ["MACHINE_TYPE"]}
accelerator = os.environ["ACCELERATOR"]
if accelerator:
    machine["acceleratorType"] = accelerator
    machine["acceleratorCount"] = int(os.environ["ACCELERATOR_COUNT"])

env = {
    "DIRECTOR_BENCH_BUCKET": os.environ["BUCKET"],
    "DIRECTOR_BENCH_PREFIX": os.environ["RUN_PREFIX"],
    "DIRECTOR_GIT_COMMIT": os.environ["FULL_COMMIT_SHA"],
    "DIRECTOR_GIT_BRANCH": os.environ["GIT_BRANCH"],
    "DIRECTOR_RUN_ENV": "vertex",
    "DIRECTOR_REQUIRE_CUDA": "1" if accelerator else "0",
}
if os.environ["ONLY"]:
    env["DIRECTOR_BENCH_ONLY"] = os.environ["ONLY"]
if os.environ["BASELINE"]:
    env["DIRECTOR_BENCH_BASELINE"] = os.environ["BASELINE"]
if os.environ["STRICT"] == "1":
    env["DIRECTOR_BENCH_STRICT"] = "1"

job = {
    "workerPoolSpecs": [{
        "machineSpec": machine,
        "replicaCount": 1,
        "containerSpec": {
            "imageUri": os.environ["IMAGE_URI"],
            "env": [{"name": name, "value": value} for name, value in env.items()],
        },
    }],
}
json.dump(job, sys.stdout)
PY

JOB_NAME="bench-${RUN_ID}"
echo "  display-name      = ${JOB_NAME}"
echo "  image             = ${IMAGE_URI}"
echo "  result            = gs://${BUCKET#gs://}/${RUN_PREFIX}/run_report.json"

gcloud ai custom-jobs create \
    --project="${PROJECT}" \
    --region="${REGION}" \
    --display-name="${JOB_NAME}" \
    --config="${JOB_DIR}/job.json"

echo ""
echo "=== done ==="
echo "Monitor with:"
echo "  gcloud ai custom-jobs list --region=${REGION} --project=${PROJECT} --limit=5"
echo ""
echo "After completion, fetch results:"
echo "  gcloud storage cp -r gs://${BUCKET#gs://}/${RUN_PREFIX}/ ./benchmarks/results/${RUN_ID}/"

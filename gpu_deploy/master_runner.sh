#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────
# Director-Class AI — Accuracy Improvement GPU Master Runner
# © 1998–2026 Miroslav Šotek. All rights reserved.
# ─────────────────────────────────────────────────────────────────────
# Run with: screen -S train bash gpu_deploy/master_runner.sh
# DIRECTOR_PROJECT_ROOT and DIRECTOR_VENV may select another installation.
# The runner prints its run directory with a STATUS log and results summary.
# ─────────────────────────────────────────────────────────────────────
set -euo pipefail

PROJ_ROOT=${DIRECTOR_PROJECT_ROOT:-/root/director-ai}
VENV=${DIRECTOR_VENV:-/opt/director-venv}
cd "$PROJ_ROOT"
PROJ_ROOT=$(pwd -P)

if [ ! -x "$VENV/bin/python" ]; then
    printf 'Virtual environment python not found: %s/bin/python\n' "$VENV" >&2
    exit 1
fi
export VIRTUAL_ENV="$VENV"
export PATH="$VENV/bin:$PATH"
export PYTHONPATH="$PROJ_ROOT/src:$PROJ_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True

mkdir -p results/accuracy_runs
RUN_DIR=$(mktemp -d "$PROJ_ROOT/results/accuracy_runs/run.XXXXXXXX")
RESULTS="$RUN_DIR/results"
EVALUATIONS="$RESULTS/accuracy_evaluations"
RAW_EVALUATIONS="$EVALUATIONS/raw"
MODELS="$RUN_DIR/models"
FEATURES="$RUN_DIR/features"
LABELS="$RUN_DIR/labels"
LOGS="$RUN_DIR/logs"
CHECKPOINTS="$RUN_DIR/checkpoints"
STATUS="$RUN_DIR/STATUS"
SUMMARY="$RESULTS/RESULTS_SUMMARY.md"
mkdir -p "$RAW_EVALUATIONS" "$MODELS" "$FEATURES" "$LABELS" "$LOGS" "$CHECKPOINTS"
printf 'Run directory: %s\n' "$RUN_DIR"

pipeline_failed=0

ts() { date -u '+%Y-%m-%d %H:%M:%S UTC'; }

log_status() {
    printf '%s | %s\n' "$(ts)" "$1" | tee -a "$STATUS"
}

record_failure() {
    pipeline_failed=1
    log_status "FAIL  $1"
}

run_step() {
    local name="$1"
    shift
    local logfile="$LOGS/$name.log"
    local started elapsed rc
    started=$(date +%s)
    if ! log_status "START $name" ||
        ! printf '\n### %s\nStarted: %s\n' "$name" "$(ts)" >> "$SUMMARY"; then
        pipeline_failed=1
        return 1
    fi

    if "$@" > "$logfile" 2>&1; then
        rc=0
    else
        rc=$?
    fi
    elapsed=$(( ($(date +%s) - started) / 60 ))
    if [ "$rc" -eq 0 ]; then
        if ! log_status "DONE  $name (${elapsed}m)" ||
            ! printf 'Result: PASS (%sm)\n' "$elapsed" >> "$SUMMARY"; then
            pipeline_failed=1
            return 1
        fi
    else
        record_failure "$name (exit $rc, ${elapsed}m)"
        {
            printf 'Result: FAIL (exit %s, %sm)\nLast 20 lines:\n```\n' "$rc" "$elapsed"
            tail -20 "$logfile"
            printf '```\n'
        } >> "$SUMMARY"
    fi

    if ! tar -czf "$CHECKPOINTS/$name.tar.gz" -C "$RUN_DIR" results logs STATUS; then
        record_failure "checkpoint for $name"
        return 1
    fi
    return "$rc"
}

require_output() {
    if [ ! -f "$1" ] || [ ! -s "$1" ]; then
        record_failure "Missing or empty current output: ${1#"$RUN_DIR"/}"
        return 1
    fi
}

evaluate_aggrefact() {
    local name="$1"
    local model_tag=default
    local model_args=()
    if [ "$#" -gt 1 ]; then
        local model_path=${2#"$PROJ_ROOT"/}
        model_args=(--model "$model_path")
        model_tag=${model_path//\//_}
        model_tag=${model_tag//\\/_}
    fi

    local source="$RAW_EVALUATIONS/aggrefact_$model_tag.json"
    if run_step "evaluate_$name" env DIRECTOR_BENCHMARK_RESULTS_DIR="$RAW_EVALUATIONS" \
        python -m benchmarks.aggrefact_eval --sweep "${model_args[@]}" &&
        require_output "$source"; then
        if ! mv -- "$source" "$EVALUATIONS/$name.json"; then
            record_failure "retain the AggreFact result for $name"
            return 1
        fi
    else
        return 1
    fi
}

train_lora_variant() {
    local variant="$1" directory="$2"
    shift 2
    local adapter="$MODELS/lora-$directory"
    local merged="$MODELS/merged-$directory"
    run_step "train_lora_$variant" python tools/run_lora_training.py \
        --output-dir "$adapter" "$@" &&
        require_output "$adapter/adapter_config.json" &&
        run_step "merge_lora_$variant" python gpu_deploy/merge_lora.py \
            --adapter "$adapter" --output "$merged" &&
        require_output "$merged/config.json" &&
        evaluate_aggrefact "lora_$variant" "$merged"
}

{
    printf '# Director-AI Accuracy Improvement Results\n'
    printf 'GPU: %s\n' "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo unknown)"
    printf 'Started: %s\n' "$(ts)"
} > "$SUMMARY"
log_status "PIPELINE START"

printf '\n## Baseline AggreFact Evaluation\n' >> "$SUMMARY"
evaluate_aggrefact baseline || pipeline_failed=1

printf '\n## Threshold Analysis\n' >> "$SUMMARY"
if run_step threshold_analysis env DIRECTOR_BENCHMARK_RESULTS_DIR="$RAW_EVALUATIONS" \
    python -m benchmarks.threshold_analysis --compare &&
    require_output "$RAW_EVALUATIONS/threshold_analysis.json"; then
    if ! python - "$RAW_EVALUATIONS/threshold_analysis.json" >> "$SUMMARY" <<'PY'; then
import json
import sys
from pathlib import Path

result = json.loads(Path(sys.argv[1]).read_text())
for mode in ("global", "per_dataset", "task_type"):
    print(f"  {mode}: {result[mode]['macro_avg_ba']}% BA")
PY
        record_failure "format current threshold analysis"
    fi
fi

printf '\n## Meta-Classifier Features\n' >> "$SUMMARY"
meta_features="$FEATURES/aggrefact_meta_features.json"
meta_features_ready=false
if run_step extract_meta_classifier_features python tools/train_meta_classifier.py \
    --generate-features --features "$meta_features" &&
    require_output "$meta_features"; then
    meta_features_ready=true
fi

printf '\n## LoRA Fine-Tuning\n' >> "$SUMMARY"
train_lora_variant halueval_rank8_lr_1e4 halueval-r8-lr1e4 \
    --dataset halueval --rank 8 --alpha 16 --lr 1e-4 --epochs 5 \
    --batch-size 16 --grad-accum 2 || pipeline_failed=1
train_lora_variant halueval_rank8_lr_5e5 halueval-r8-lr5e5 \
    --dataset halueval --rank 8 --alpha 16 --lr 5e-5 --epochs 5 \
    --batch-size 16 --grad-accum 2 || pipeline_failed=1
train_lora_variant halueval_sieved halueval-sieved \
    --dataset halueval --rank 8 --alpha 16 --lr 1e-4 --epochs 5 \
    --batch-size 16 --grad-accum 2 --sieving --sieve-rate 0.1 || pipeline_failed=1
train_lora_variant vitaminc_50k vitaminc-50k \
    --dataset vitaminc --max-samples 50000 --rank 8 --alpha 16 --lr 1e-4 \
    --epochs 3 --batch-size 16 --grad-accum 2 || pipeline_failed=1

printf '\n## Knowledge Distillation\n' >> "$SUMMARY"
teacher_labels="$LABELS/teacher_soft_labels.json"
student="$MODELS/distilled-student"
merged_student="$MODELS/merged-distilled-student"
if run_step generate_minicheck_teacher_labels python tools/run_distillation.py \
    --generate-labels --teacher bespoke-minicheck --dataset halueval \
    --max-samples 35000 --output "$teacher_labels" &&
    require_output "$teacher_labels" &&
    run_step train_distilled_student python tools/run_distillation.py \
        --train --labels "$teacher_labels" --output-dir "$student" \
        --temperature 2.0 --alpha 0.5 --lr 5e-5 --epochs 3 --batch-size 8 &&
    require_output "$student/distillation_metrics.json" &&
    require_output "$student/adapter_config.json" &&
    run_step merge_distilled_student python gpu_deploy/merge_lora.py \
        --adapter "$student" --output "$merged_student" &&
    require_output "$merged_student/config.json"; then
    evaluate_aggrefact distilled_student "$merged_student" || pipeline_failed=1
fi

printf '\n## Meta-Classifier Training\n' >> "$SUMMARY"
meta_model="$MODELS/meta_classifier.pkl"
meta_metrics="$MODELS/meta_classifier_metrics.json"
if [ "$meta_features_ready" = true ] &&
    run_step train_meta_classifier python tools/train_meta_classifier.py \
        --train --features "$meta_features" --output "$meta_model" \
        --metrics-output "$meta_metrics" &&
    require_output "$meta_model" &&
    require_output "$meta_metrics"; then
    if ! python - "$meta_metrics" "$meta_model" >> "$SUMMARY" <<'PY'; then
import hashlib
import json
import sys
from pathlib import Path

metrics, model = map(Path, sys.argv[1:])
result = json.loads(metrics.read_text())
with model.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
if digest != result["model_sha256"]:
    raise ValueError("Meta-classifier metrics do not match this run's model")
print(f"  Training BA: {result['train_ba']:.1%}")
print(f"  Model SHA-256: {digest}")
PY
        record_failure "verify current meta-classifier metrics"
    fi
fi

printf '\n## Comparison Table\n\n```\n' >> "$SUMMARY"
if ! python - "$EVALUATIONS" >> "$SUMMARY" <<'PY'; then
import json
import math
import sys
from pathlib import Path

directory = Path(sys.argv[1])
results = {}
experiments = (
    "baseline",
    "lora_halueval_rank8_lr_1e4",
    "lora_halueval_rank8_lr_5e5",
    "lora_halueval_sieved",
    "lora_vitaminc_50k",
    "distilled_student",
)
invalid = []
for name in experiments:
    try:
        row = json.loads((directory / f"{name}.json").read_text())
        value = row["avg_balanced_accuracy_pct"]
        if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 100:
            raise ValueError("expected a balanced-accuracy percentage in [0, 100]")
        results[name] = value
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        invalid.append(f"{name}: {exc}")

baseline = results.get("baseline")
print(f"  {'Experiment':<35} {'BA%':>11} {'vs Base':>8}")
for name in experiments:
    value = results.get(name)
    score = f"{value:.1f}%" if value is not None else "unavailable"
    delta = f"{value - baseline:+.1f}pp" if value is not None and baseline is not None else "n/a"
    print(f"  {name:<35} {score:>11} {delta:>8}")
if invalid:
    print("\n".join(invalid), file=sys.stderr)
    sys.exit(1)
PY
    record_failure "verify the complete AggreFact comparison"
fi
printf '```\n\n## Completion\nFinished: %s\n' "$(ts)" >> "$SUMMARY"

if [ "$pipeline_failed" -ne 0 ]; then
    printf 'Campaign failed. Partial diagnostics are in this run directory.\n' >> "$SUMMARY"
    log_status "PIPELINE FAILED"
    cat "$SUMMARY"
    exit 1
fi

printf 'All required training and evaluation steps passed.\n' >> "$SUMMARY"
log_status "Packaging current run"
package="$RUN_DIR/results_package.tar.gz"
if ! tar -czf "$package.tmp" -C "$RUN_DIR" --exclude='models/merged-*' \
    results logs features labels models STATUS || ! mv -- "$package.tmp" "$package"; then
    record_failure "publish the current results package"
    printf 'Packaging failed.\n' >> "$SUMMARY"
    exit 1
fi
log_status "PIPELINE FINISHED"
printf 'Results: %s\nPackage: %s\n' "$SUMMARY" "$package"
printf 'Download: bash gpu_deploy/download_results.sh <server-ip> --accuracy-run %q --project-root %q\n' \
    "${RUN_DIR##*/}" "$PROJ_ROOT"
cat "$SUMMARY"

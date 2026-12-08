#!/bin/bash
# ─────────────────────────────────────────────────────────────────────
# Director-Class AI — Download GPU Results
# © 1998–2026 Miroslav Šotek. All rights reserved.
# ─────────────────────────────────────────────────────────────────────
# Usage: bash gpu_deploy/download_results.sh <server-ip|user@host> [--accuracy-run run.ID] [--project-root DIR] [--full]
#
# Downloads results_package.tar.gz (adapters + results + logs).
# For merged models (large), use --full flag.
# ─────────────────────────────────────────────────────────────────────
set -euo pipefail

HOST="${1:?Usage: download_results.sh <server-ip|user@host> [--accuracy-run run.ID] [--project-root DIR] [--full]}"
shift
if [[ "$HOST" != *@* ]]; then
    HOST="root@$HOST"
fi
FULL=false
ACCURACY_RUN=
PROJECT_ROOT=/root/director-ai
while [ "$#" -gt 0 ]; do
    case "$1" in
        --full) FULL=true; shift ;;
        --project-root)
            PROJECT_ROOT="${2:?--project-root requires the absolute remote project directory}"
            if [[ "$PROJECT_ROOT" != /* || "$PROJECT_ROOT" == *$'\n'* || "$PROJECT_ROOT" == *$'\r'* ]]; then
                printf 'The remote project directory must be an absolute path.\n' >&2
                exit 2
            fi
            PROJECT_ROOT=${PROJECT_ROOT%/}
            shift 2
            ;;
        --accuracy-run)
            ACCURACY_RUN="${2:?--accuracy-run requires the run name printed by the runner}"
            if [[ ! "$ACCURACY_RUN" =~ ^run\.[[:alnum:]]{8}$ ]]; then
                printf 'Invalid accuracy run name: %s\n' "$ACCURACY_RUN" >&2
                exit 2
            fi
            shift 2
            ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519_upcloud}"
LOCAL_DIR=$(mktemp -d "gpu_results_$(date +%Y%m%d_%H%M%S).XXXXXXXX")

echo "Downloading from $HOST to $LOCAL_DIR/"

if [ -n "$ACCURACY_RUN" ]; then
    remote="${HOST}:$PROJECT_ROOT/results/accuracy_runs/$ACCURACY_RUN"
    if ! scp -i "$SSH_KEY" -- "$remote/results_package.tar.gz" "$LOCAL_DIR/"; then
        scp -i "$SSH_KEY" -- "$remote/STATUS" "$remote/results/RESULTS_SUMMARY.md" \
            "$LOCAL_DIR/" || printf 'Run diagnostics could not be downloaded.\n' >&2
        printf 'The selected run has no retrievable completed package.\n' >&2
        exit 1
    fi
    tar -xzf "$LOCAL_DIR/results_package.tar.gz" -C "$LOCAL_DIR"
    if [ "$FULL" = true ]; then
        scp -i "$SSH_KEY" -r -- "$remote/models/." "$LOCAL_DIR/models/"
    fi
    cat "$LOCAL_DIR/results/RESULTS_SUMMARY.md"
    exit 0
fi

# Always download the light package first
scp -i "$SSH_KEY" -o StrictHostKeyChecking=no \
    -- "${HOST}:$PROJECT_ROOT/results_package.tar.gz" \
    "$LOCAL_DIR/" 2>/dev/null && echo "  results_package.tar.gz downloaded" || echo "  results_package.tar.gz not found"

# Download STATUS and summary
scp -i "$SSH_KEY" -o StrictHostKeyChecking=no \
    -- "${HOST}:$PROJECT_ROOT/STATUS" \
    "$LOCAL_DIR/" 2>/dev/null || true

scp -i "$SSH_KEY" -o StrictHostKeyChecking=no \
    -- "${HOST}:$PROJECT_ROOT/results/RESULTS_SUMMARY.md" \
    "$LOCAL_DIR/" 2>/dev/null || true

# Full download: includes merged models (~1.5GB each)
if [ "$FULL" = true ]; then
    echo "Full download: including merged models..."
    scp -i "$SSH_KEY" -o StrictHostKeyChecking=no -r \
        -- "${HOST}:$PROJECT_ROOT/models/" \
        "$LOCAL_DIR/models/" 2>/dev/null || true
fi

echo ""
echo "=== Downloaded ==="
ls -lh "$LOCAL_DIR/"
echo ""

# Unpack and show summary
if [ -f "$LOCAL_DIR/results_package.tar.gz" ]; then
    cd "$LOCAL_DIR"
    tar xzf results_package.tar.gz
    echo "=== RESULTS SUMMARY ==="
    cat results/RESULTS_SUMMARY.md 2>/dev/null || echo "(no summary)"
fi

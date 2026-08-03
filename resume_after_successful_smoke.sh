#!/usr/bin/env bash

ROOT="/home/tahiti/SplaTAM"
PYTHON="$ROOT/.conda_splatguard/bin/python"
LOG_DIR="$ROOT/splatguard_artifacts/logs"
LOG="$LOG_DIR/full_pipeline_$(date +%Y%m%d_%H%M%S).log"

BASELINE_HOURS="${SG_BASELINE_HOURS:-18}"
FINAL_HOURS="${SG_FINAL_HOURS:-5}"
REQUIRED_FREE_MB="${SG_RUN_FREE_MB:-24000}"

mkdir -p "$LOG_DIR"
cd "$ROOT" || return 1

export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

export CUDA_HOME="/home/tahiti/cuda-12.1"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"

export CC="/usr/bin/gcc-12"
export CXX="/usr/bin/g++-12"
export CUDAHOSTCXX="/usr/bin/g++-12"
export TORCH_CUDA_ARCH_LIST="8.0"
export MAX_JOBS=8

run_logged() {
    echo
    echo "=== $* ===" | tee -a "$LOG"

    "$@" 2>&1 | tee -a "$LOG"
    local rc=${PIPESTATUS[0]}

    echo "[STATUS] $rc" | tee -a "$LOG"
    return "$rc"
}

wait_for_gpu() {
    local free_mb

    while true; do
        free_mb="$(
            nvidia-smi \
                --query-gpu=memory.free \
                --format=csv,noheader,nounits \
                -i 0 2>/dev/null |
            head -1 |
            tr -dc '0-9'
        )"

        if [ -n "$free_mb" ] && [ "$free_mb" -ge "$REQUIRED_FREE_MB" ]; then
            echo "GPU ready: ${free_mb} MiB free." | tee -a "$LOG"
            return 0
        fi

        echo "$(date '+%F %T') GPU wait: free=${free_mb:-unknown} MiB, need=${REQUIRED_FREE_MB} MiB." |
            tee -a "$LOG"

        sleep 60
    done
}

manifest_counts() {
    local manifest="$1"

    "$PYTHON" - "$manifest" <<'PY'
import csv
import sys
from pathlib import Path

manifest = Path(sys.argv[1])

if not manifest.exists():
    print("0,0,0,0")
    raise SystemExit

complete = 0
failed = 0
pending = 0
total = 0

with manifest.open(newline="", encoding="utf-8") as handle:
    for row in csv.DictReader(handle):
        total += 1
        output_dir = Path(row["output_dir"])

        if (output_dir / "DONE.json").exists():
            complete += 1
        elif (output_dir / "FAILED.json").exists():
            failed += 1
        else:
            pending += 1

print(f"{complete},{failed},{pending},{total}")
PY
}

main() {
    echo "=== SPLATGUARD FULL PIPELINE ===" | tee -a "$LOG"
    echo "Log: $LOG" | tee -a "$LOG"
    echo "GPU smoke already passed; it will not be repeated." | tee -a "$LOG"

    run_logged "$PYTHON" -m splatguard.cli doctor || return 10

    run_logged "$PYTHON" -m splatguard.cli build-baseline || return 11

    wait_for_gpu || return 12

    run_logged \
        "$PYTHON" -m splatguard.cli run-baseline \
        --max-hours "$BASELINE_HOURS" \
        --retry-failed

    local baseline_rc=$?
    local counts complete failed pending total

    counts="$(
        manifest_counts \
            "$ROOT/splatguard_artifacts/experiment_manifest.csv"
    )"

    IFS=',' read -r complete failed pending total <<< "$counts"

    echo | tee -a "$LOG"
    echo "BASELINE: complete=$complete failed=$failed pending=$pending total=$total" |
        tee -a "$LOG"

    if [ "$baseline_rc" -ne 0 ] ||
       [ "$total" -eq 0 ] ||
       [ "$complete" -ne "$total" ]; then
        echo "Baseline is incomplete. ML stages were not started." | tee -a "$LOG"
        return 13
    fi

    run_logged "$PYTHON" -m splatguard.cli label --horizon 10 || return 14
    run_logged "$PYTHON" -m splatguard.cli train --window 10 || return 15
    run_logged "$PYTHON" -m splatguard.cli ablate || return 16
    run_logged "$PYTHON" -m splatguard.cli optimize || return 17
    run_logged "$PYTHON" -m splatguard.cli build-final || return 18

    wait_for_gpu || return 19

    run_logged \
        "$PYTHON" -m splatguard.cli run-final \
        --max-hours "$FINAL_HOURS" \
        --retry-failed

    local final_rc=$?

    counts="$(
        manifest_counts \
            "$ROOT/splatguard_artifacts/final_experiment_manifest.csv"
    )"

    IFS=',' read -r complete failed pending total <<< "$counts"

    echo | tee -a "$LOG"
    echo "FINAL: complete=$complete failed=$failed pending=$pending total=$total" |
        tee -a "$LOG"

    if [ "$final_rc" -ne 0 ] ||
       [ "$total" -eq 0 ] ||
       [ "$complete" -ne "$total" ]; then
        echo "Final experiments are incomplete. Report was not generated." |
            tee -a "$LOG"
        return 20
    fi

    run_logged "$PYTHON" -m splatguard.cli report || return 21

    echo | tee -a "$LOG"
    echo "=== SPLATGUARD PIPELINE COMPLETED ===" | tee -a "$LOG"
    return 0
}

main
RC=$?

echo
echo "Pipeline status: $RC"
echo "Log: $LOG"
echo "Terminal remains open."

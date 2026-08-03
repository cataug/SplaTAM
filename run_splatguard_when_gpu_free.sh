#!/usr/bin/env bash

ROOT="/home/tahiti/SplaTAM"
PYTHON="$ROOT/.conda_splatguard/bin/python"
LOG_DIR="$ROOT/logs"
MASTER_LOG="$LOG_DIR/gpu_aware_splatguard.log"

# Для smoke нужно не менее 18 ГБ свободной памяти.
# Для полной серии — не менее 24 ГБ.
SMOKE_FREE_MB="${SG_SMOKE_FREE_MB:-18000}"
RUN_FREE_MB="${SG_RUN_FREE_MB:-24000}"
CHECK_SECONDS="${SG_GPU_CHECK_SECONDS:-60}"

mkdir -p "$LOG_DIR"
cd "$ROOT" || return 1

export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export CUDA_HOME="/home/tahiti/cuda-12.1"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="8.0"
export MAX_JOBS=8
export CC="/usr/bin/gcc-12"
export CXX="/usr/bin/g++-12"
export CUDAHOSTCXX="/usr/bin/g++-12"

free_gpu_mb() {
    nvidia-smi \
        --query-gpu=memory.free \
        --format=csv,noheader,nounits \
        -i 0 2>/dev/null |
        head -1 |
        tr -dc '0-9'
}

show_gpu_state() {
    local free_mb
    free_mb="$(free_gpu_mb)"

    echo
    echo "=== $(date '+%F %T') GPU STATE ==="
    echo "Free VRAM: ${free_mb:-unknown} MiB"
    nvidia-smi \
        --query-compute-apps=pid,used_memory,process_name \
        --format=csv,noheader \
        -i 0 2>/dev/null || true
}

wait_for_vram() {
    local required_mb="$1"
    local stage="$2"

    while true; do
        local free_mb
        free_mb="$(free_gpu_mb)"

        if [ -n "$free_mb" ] && [ "$free_mb" -ge "$required_mb" ]; then
            echo
            echo "[$(date '+%F %T')] $stage: ${free_mb} MiB free; starting."
            return 0
        fi

        echo "[$(date '+%F %T')] $stage waits: free=${free_mb:-unknown} MiB, required=${required_mb} MiB."
        sleep "$CHECK_SECONDS"
    done
}

{
    echo "=== SPLATGUARD GPU-AWARE LAUNCHER ==="
    echo "Started: $(date '+%F %T')"
    echo "Python: $PYTHON"
    echo "Smoke threshold: $SMOKE_FREE_MB MiB"
    echo "Full-run threshold: $RUN_FREE_MB MiB"

    echo
    echo "=== CPU-ONLY CHECKS NOW ==="

    "$PYTHON" -m compileall -q \
        splatguard \
        scripts/patch_splatam.py \
        scripts/splatguard_slam.py

    COMPILE_STATUS=$?
    echo "Compile status: $COMPILE_STATUS"

    if [ "$COMPILE_STATUS" -ne 0 ]; then
        echo "Compilation failed; GPU stages were not started."
        return 1
    fi

    "$PYTHON" scripts/smoke_splatguard.py
    SYNTHETIC_STATUS=$?
    echo "Synthetic smoke status: $SYNTHETIC_STATUS"

    if [ "$SYNTHETIC_STATUS" -ne 0 ]; then
        echo "Synthetic smoke failed; GPU stages were not started."
        return 1
    fi

    "$PYTHON" -m splatguard.cli doctor
    DOCTOR_STATUS=$?
    echo "Doctor status: $DOCTOR_STATUS"

    if [ "$DOCTOR_STATUS" -ne 0 ]; then
        echo "Doctor failed; GPU stages were not started."
        return 1
    fi

    show_gpu_state

    echo
    echo "=== WAITING FOR GPU SMOKE CAPACITY ==="
    wait_for_vram "$SMOKE_FREE_MB" "GPU smoke"

    "$PYTHON" -m splatguard.cli smoke-gpu
    SMOKE_STATUS=$?

    echo
    echo "GPU smoke status: $SMOKE_STATUS"

    if [ "$SMOKE_STATUS" -ne 0 ]; then
        echo "GPU smoke failed; full experiment was not started."
        return 1
    fi

    echo
    echo "=== WAITING FOR FULL-RUN CAPACITY ==="
    wait_for_vram "$RUN_FREE_MB" "Full experiment"

    show_gpu_state

    echo
    echo "=== STARTING ONE-DAY PIPELINE ==="

    # Launcher уже должен содержать абсолютный Python из .conda_splatguard.
    bash "$ROOT/run_one_day_splatguard.sh"
    RUN_STATUS=$?

    echo
    echo "One-day pipeline status: $RUN_STATUS"
    echo "Finished: $(date '+%F %T')"

    return "$RUN_STATUS"
} 2>&1 | tee -a "$MASTER_LOG"

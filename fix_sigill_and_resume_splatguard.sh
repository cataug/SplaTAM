#!/usr/bin/env bash

ROOT="/home/tahiti/SplaTAM"
PYTHON="$ROOT/.conda_splatguard/bin/python"
LOG_DIR="$ROOT/splatguard_artifacts/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$LOG_DIR/fix_sigill_${STAMP}.log"
SMOKE_CONFIG="$ROOT/splatguard_artifacts/generated_configs/smoke/smoke__replica__room0__smoke__motion_blur_s1__seed42__none.py"

mkdir -p "$LOG_DIR"

run_logged() {
    echo | tee -a "$LOG"
    echo "=== $* ===" | tee -a "$LOG"
    "$@" 2>&1 | tee -a "$LOG"
    local rc=${PIPESTATUS[0]}
    echo "[STATUS] $rc" | tee -a "$LOG"
    return "$rc"
}

main() {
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

    # Avoid accidental GUI and import-time telemetry side effects.
    export MPLBACKEND="Agg"
    export WANDB_MODE="disabled"
    export WANDB_SILENT="true"

    # Keep CPU libraries conservative on the virtualized host.
    export OMP_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1

    echo "=== SPLATGUARD SIGILL FIX + RESUME ===" | tee -a "$LOG"
    echo "Log: $LOG" | tee -a "$LOG"
    echo "Python: $PYTHON" | tee -a "$LOG"

    if [ ! -x "$PYTHON" ]; then
        echo "ERROR: environment Python missing: $PYTHON" | tee -a "$LOG"
        return 2
    fi

    if [ ! -f scripts/splatam.py ] || [ ! -f scripts/patch_splatam.py ]; then
        echo "ERROR: SplaTAM source or patcher is missing." | tee -a "$LOG"
        return 3
    fi

    echo | tee -a "$LOG"
    echo "=== BACKUPS ===" | tee -a "$LOG"

    [ -f "scripts/splatam.py.pre_sigill" ] || cp -a scripts/splatam.py scripts/splatam.py.pre_sigill
    [ -f "datasets/gradslam_datasets/__init__.py.pre_sigill" ] || \
        cp -a datasets/gradslam_datasets/__init__.py datasets/gradslam_datasets/__init__.py.pre_sigill
    [ -f "utils/eval_helpers.py.pre_sigill" ] || cp -a utils/eval_helpers.py utils/eval_helpers.py.pre_sigill

    echo "Backups preserved with .pre_sigill suffix." | tee -a "$LOG"

    echo | tee -a "$LOG"
    echo "=== PATCH HEAVY IMPORTS ===" | tee -a "$LOG"

    "$PYTHON" - <<'PY' 2>&1 | tee -a "$LOG"
from pathlib import Path
import re

root = Path('/home/tahiti/SplaTAM')
source = root / 'scripts' / 'splatam.py'
init_file = root / 'datasets' / 'gradslam_datasets' / '__init__.py'
eval_file = root / 'utils' / 'eval_helpers.py'

# The official package __init__ imports every optional dataset backend.
# SplatGuard uses only Replica and TUM, so keep package initialization empty
# and import the required submodules directly from splatam.py.
init_text = '''"""Minimal GradSLAM dataset package initialization for SplatGuard.

Only Replica and TUM are imported explicitly by scripts/splatam.py.  Optional
online/robotics dataset backends are intentionally not loaded at process start.
"""\n'''
init_file.write_text(init_text, encoding='utf-8')

text = source.read_text(encoding='utf-8')
pattern = re.compile(
    r"from datasets\.gradslam_datasets import \(.*?\)\n",
    flags=re.DOTALL,
)
replacement = (
    "from datasets.gradslam_datasets.dataconfig import load_dataset_config\n"
    "from datasets.gradslam_datasets.replica import ReplicaDataset, ReplicaV2Dataset\n"
    "from datasets.gradslam_datasets.tum import TUMDataset\n"
)
text2, count = pattern.subn(replacement, text, count=1)
if count == 0:
    # Already patched or formatted differently: remove the known multiline block
    # by locating its start and closing parenthesis.
    lines = text.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines)
                  if line.startswith('from datasets.gradslam_datasets import')), None)
    if start is not None:
        end = start
        while end < len(lines) and ')' not in lines[end]:
            end += 1
        if end < len(lines):
            lines[start:end + 1] = [replacement]
            text2 = ''.join(lines)
            count = 1
if count == 0 and 'from datasets.gradslam_datasets.replica import' not in text:
    raise RuntimeError('Could not patch the broad dataset import in scripts/splatam.py')
source.write_text(text2 if count else text, encoding='utf-8')

# Avoid loading torchmetrics/LPIPS and allocating AlexNet on CUDA merely by
# importing eval_helpers.  It is created lazily only if final LPIPS evaluation
# is actually reached.
eval_text = eval_file.read_text(encoding='utf-8')
eval_text = re.sub(
    r'^from torchmetrics\.image\.lpip import LearnedPerceptualImagePatchSimilarity\s*$',
    '',
    eval_text,
    flags=re.MULTILINE,
)
eval_text = re.sub(
    r'^loss_fn_alex\s*=\s*LearnedPerceptualImagePatchSimilarity\([^\n]*\)\.cuda\(\)\s*$',
    '''loss_fn_alex = None

def _get_loss_fn_alex():
    global loss_fn_alex
    if loss_fn_alex is None:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        loss_fn_alex = LearnedPerceptualImagePatchSimilarity(
            net_type="alex", normalize=True
        ).cuda()
    return loss_fn_alex''',
    eval_text,
    flags=re.MULTILINE,
)
# Replace call sites, but not the helper definition.
eval_text = re.sub(r'(?<!def )\bloss_fn_alex\s*\(', '_get_loss_fn_alex()(', eval_text)
eval_file.write_text(eval_text, encoding='utf-8')

print('[OK] Optional dataset backends are no longer imported at startup.')
print('[OK] LPIPS initialization is lazy.')
PY
    PATCH_RC=${PIPESTATUS[0]}
    if [ "$PATCH_RC" -ne 0 ]; then
        echo "ERROR: import patch failed." | tee -a "$LOG"
        return 4
    fi

    echo | tee -a "$LOG"
    echo "=== IMPORT PROBE ===" | tee -a "$LOG"

    "$PYTHON" - <<'PY' 2>&1 | tee -a "$LOG"
import os
import subprocess
import sys

checks = [
    ('cv2', 'import cv2'),
    ('matplotlib', 'import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot'),
    ('numpy', 'import numpy'),
    ('torch', 'import torch; assert torch.cuda.is_available()'),
    ('tqdm', 'import tqdm'),
    ('wandb', 'import wandb'),
    ('Replica dataset', 'from datasets.gradslam_datasets.replica import ReplicaDataset'),
    ('TUM dataset', 'from datasets.gradslam_datasets.tum import TUMDataset'),
    ('common_utils', 'import utils.common_utils'),
    ('eval_helpers', 'import utils.eval_helpers'),
    ('keyframe_selection', 'import utils.keyframe_selection'),
    ('recon_helpers', 'import utils.recon_helpers'),
    ('slam_helpers', 'import utils.slam_helpers'),
    ('slam_external', 'import utils.slam_external'),
    ('rasterizer', 'import diff_gaussian_rasterization'),
    ('splatguard runtime', 'import splatguard.runtime'),
]

env = os.environ.copy()
failed = []
for name, code in checks:
    proc = subprocess.run(
        [sys.executable, '-c', code],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    status = 'PASS' if proc.returncode == 0 else f'FAIL({proc.returncode})'
    print(f'{status:12s} {name}')
    if proc.stdout.strip():
        print(proc.stdout.rstrip())
    if proc.returncode != 0:
        failed.append((name, proc.returncode))

if failed:
    print('FAILED_IMPORTS=', failed)
    raise SystemExit(20)
print('[OK] Every startup import passes in an isolated process.')
PY
    PROBE_RC=${PIPESTATUS[0]}
    if [ "$PROBE_RC" -ne 0 ]; then
        echo "ERROR: an import still crashes. Full pipeline was not started." | tee -a "$LOG"
        return 5
    fi

    echo | tee -a "$LOG"
    echo "=== RECREATE INSTRUMENTED RUNNER ===" | tee -a "$LOG"

    rm -f scripts/splatguard_slam.py
    if ! run_logged "$PYTHON" scripts/patch_splatam.py; then
        return 6
    fi

    if ! run_logged "$PYTHON" -m py_compile \
        scripts/splatam.py scripts/splatguard_slam.py utils/eval_helpers.py; then
        return 7
    fi

    if ! run_logged "$PYTHON" -m splatguard.cli doctor; then
        return 8
    fi

    if [ ! -f "$SMOKE_CONFIG" ]; then
        if ! run_logged "$PYTHON" -m splatguard.cli build-baseline; then
            return 9
        fi
        if ! run_logged "$PYTHON" -m splatguard.cli smoke-gpu; then
            return 10
        fi
    else
        echo | tee -a "$LOG"
        echo "=== DIRECT 40-FRAME GPU SMOKE ===" | tee -a "$LOG"
        "$PYTHON" -u scripts/splatguard_slam.py "$SMOKE_CONFIG" \
            2>&1 | tee -a "$LOG_DIR/gpu_smoke_after_sigill_fix.log"
        SMOKE_RC=${PIPESTATUS[0]}
        echo "[STATUS] $SMOKE_RC" | tee -a "$LOG"
        if [ "$SMOKE_RC" -ne 0 ]; then
            echo "ERROR: GPU smoke still failed. See $LOG_DIR/gpu_smoke_after_sigill_fix.log" | tee -a "$LOG"
            return 11
        fi
    fi

    echo | tee -a "$LOG"
    echo "=== GPU SMOKE PASSED; RESUMING FAILED RUNS ===" | tee -a "$LOG"

    if [ ! -x "$ROOT/recover_splatguard.sh" ]; then
        echo "ERROR: recover_splatguard.sh is missing." | tee -a "$LOG"
        return 12
    fi

    # Recovery regenerates the runner from the now-fixed source, retries failed
    # manifests, trains models, runs NSGA-II and final policies.
    bash "$ROOT/recover_splatguard.sh"
    RECOVERY_RC=$?
    echo "Recovery status: $RECOVERY_RC" | tee -a "$LOG"
    return "$RECOVERY_RC"
}

main
RC=$?

echo
echo "SplatGuard SIGILL-fix status: $RC"
echo "Terminal remains open."

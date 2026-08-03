#!/usr/bin/env bash

ROOT="/home/tahiti/SplaTAM"
PYTHON="$ROOT/.conda_splatguard/bin/python"
LOG_DIR="$ROOT/splatguard_artifacts/logs"
MASTER_LOG="$LOG_DIR/recovery_$(date +%Y%m%d_%H%M%S).log"
SMOKE_FREE_MB="${SG_SMOKE_FREE_MB:-18000}"
RUN_FREE_MB="${SG_RUN_FREE_MB:-24000}"
CHECK_SECONDS="${SG_GPU_CHECK_SECONDS:-60}"
BASELINE_HOURS="${SG_BASELINE_HOURS:-18}"
FINAL_HOURS="${SG_FINAL_HOURS:-5}"

mkdir -p "$LOG_DIR"

run_logged() {
    echo
    echo "=== $* ===" | tee -a "$MASTER_LOG"
    "$@" 2>&1 | tee -a "$MASTER_LOG"
    local rc=${PIPESTATUS[0]}
    echo "[STATUS] $rc" | tee -a "$MASTER_LOG"
    return "$rc"
}

free_gpu_mb() {
    nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null \
        | head -1 | tr -dc '0-9'
}

wait_for_vram() {
    local need="$1"
    local label="$2"
    while true; do
        local free
        free="$(free_gpu_mb)"
        if [ -n "$free" ] && [ "$free" -ge "$need" ]; then
            echo "[$(date '+%F %T')] $label: ${free} MiB free, starting." | tee -a "$MASTER_LOG"
            return 0
        fi
        echo "[$(date '+%F %T')] $label waits: free=${free:-unknown} MiB, need=${need} MiB." | tee -a "$MASTER_LOG"
        sleep "$CHECK_SECONDS"
    done
}

manifest_counts() {
    local manifest="$1"
    "$PYTHON" - "$manifest" <<'PY'
import csv
import sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    print('0,0,0,0')
    raise SystemExit
complete = failed = pending = total = 0
with p.open(newline='', encoding='utf-8') as f:
    for row in csv.DictReader(f):
        total += 1
        out = Path(row['output_dir'])
        if (out / 'DONE.json').exists(): complete += 1
        elif (out / 'FAILED.json').exists(): failed += 1
        else: pending += 1
print(f'{complete},{failed},{pending},{total}')
PY
}

write_robust_patcher() {
cat > "$ROOT/scripts/patch_splatam.py" <<'PY'
from __future__ import annotations

import py_compile
import re
from pathlib import Path

ROOT = Path('/home/tahiti/SplaTAM')
SOURCE = ROOT / 'scripts' / 'splatam.py'
TARGET = ROOT / 'scripts' / 'splatguard_slam.py'
PATCH_VERSION = 'splatguard-robust-2026-08-03-v3'


def fail(message: str) -> None:
    raise RuntimeError(message)


def unique_index(lines: list[str], predicate, label: str) -> int:
    hits = [i for i, line in enumerate(lines) if predicate(line)]
    if len(hits) != 1:
        fail(f"{label}: expected exactly one match, found {len(hits)} at {hits[:10]}")
    return hits[0]


def insert_after(lines: list[str], index: int, block: str) -> None:
    block_lines = block.splitlines(keepends=True)
    if block and not block.endswith('\n'):
        block_lines[-1] += '\n'
    lines[index + 1:index + 1] = block_lines


def insert_before(lines: list[str], index: int, block: str) -> None:
    block_lines = block.splitlines(keepends=True)
    if block and not block.endswith('\n'):
        block_lines[-1] += '\n'
    lines[index:index] = block_lines


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    source = SOURCE.read_text(encoding='utf-8')
    lines = source.splitlines(keepends=True)

    if not any('from splatguard.runtime import' in line for line in lines):
        idx = unique_index(lines, lambda line: 'from diff_gaussian_rasterization import GaussianRasterizer as Renderer' in line, 'renderer import')
        insert_after(lines, idx,
            'from splatguard.corruptions import wrap_dataset\n'
            'from splatguard.runtime import SplatGuardController, capture_tracking_diagnostics\n')

    if not any('capture_tracking_diagnostics(' in line for line in lines):
        idx = unique_index(lines,
            lambda line: re.match(r"^\s{4}weighted_losses\[['\"]loss['\"]\]\s*=\s*loss\s*$", line.rstrip('\n')) is not None,
            'weighted loss assignment')
        insert_after(lines, idx,
            "    if tracking:\n"
            "        capture_tracking_diagnostics(\n"
            "            params=params, curr_data=curr_data, variables=variables,\n"
            "            iter_time_idx=iter_time_idx, im=im, depth=depth,\n"
            "            silhouette=silhouette, uncertainty=uncertainty, mask=mask,\n"
            "            radius=radius, weighted_losses=weighted_losses,\n"
            "            tracking_iteration=tracking_iteration,\n"
            "        )\n")

    if not any('sg_controller = SplatGuardController' in line for line in lines):
        idx = unique_index(lines,
            lambda line: re.match(r'^\s{4}os\.makedirs\(eval_dir,\s*exist_ok=True\)\s*$', line.rstrip('\n')) is not None,
            'eval directory creation')
        insert_after(lines, idx, '    sg_controller = SplatGuardController(config.get("splatguard", {}), output_dir)\n')

    if not any('dataset = wrap_dataset(dataset, config, role="main")' in line for line in lines):
        idx = unique_index(lines,
            lambda line: re.match(r'^\s{4}num_frames\s*=\s*dataset_config\[[\'\"]num_frames[\'\"]\]\s*$', line.rstrip('\n')) is not None,
            'num_frames assignment')
        insert_before(lines, idx, '    dataset = wrap_dataset(dataset, config, role="main")\n')

    if not any('densify_dataset = wrap_dataset' in line for line in lines):
        consume = [i for i, line in enumerate(lines) if 'densify_dataset=densify_dataset' in line.replace(' ', '')]
        if len(consume) != 1:
            consume = [i for i, line in enumerate(lines) if 'Initialize Parameters' in line and 'Densification Camera' in line]
        if len(consume) != 1:
            fail(f'densify dataset consumer: expected one match, found {len(consume)}')
        idx = consume[0]
        while idx > 0 and not re.match(r'^\s{8}params,\s*variables,', lines[idx]):
            idx -= 1
        if idx <= 0:
            fail('Could not locate densify initialize_first_timestep assignment.')
        insert_before(lines, idx, '        densify_dataset = wrap_dataset(densify_dataset, config, role="densify")\n')

    if not any('tracking_dataset = wrap_dataset' in line for line in lines):
        idx = unique_index(lines, lambda line: 'tracking_dataset[0]' in line and 'tracking_color' in line, 'tracking dataset first access')
        insert_before(lines, idx, '        tracking_dataset = wrap_dataset(tracking_dataset, config, role="tracking")\n')

    if not any('sg_frame_start_time = time.time()' in line for line in lines):
        idx = unique_index(lines,
            lambda line: re.match(r'^\s{4}for\s+time_idx\s+in\s+tqdm\(range\(checkpoint_time_idx,\s*num_frames\)\):\s*$', line.rstrip('\n')) is not None,
            'main frame loop')
        insert_after(lines, idx, '        sg_frame_start_time = time.time()\n')

    if not any("sg_prior_rot = params['cam_unnorm_rots']" in line for line in lines):
        idx = unique_index(lines,
            lambda line: re.match(r'^\s{8}tracking_start_time\s*=\s*time\.time\(\)\s*$', line.rstrip('\n')) is not None,
            'tracking frame timer')
        insert_before(lines, idx,
            "        sg_prior_rot = params['cam_unnorm_rots'][..., time_idx].detach().clone()\n"
            "        sg_prior_tran = params['cam_trans'][..., time_idx].detach().clone()\n")

    if not any('sg_decision = sg_controller.decide' in line for line in lines):
        idx = unique_index(lines,
            lambda line: re.match(r'^\s{8}tracking_end_time\s*=\s*time\.time\(\)\s*$', line.rstrip('\n')) is not None,
            'tracking end timer')
        intervention = """        sg_decision = sg_controller.decide(time_idx, params, gt_w2c, variables)
        if (time_idx > 0 and not config['tracking']['use_gt_poses'] and
                sg_decision.action == 'refine' and sg_decision.extra_iters > 0):
            optimizer = initialize_optimizer(params, config['tracking']['lrs'], tracking=True)
            sg_extra_bar = tqdm(range(sg_decision.extra_iters), desc=f"SplatGuard Refine: {time_idx}")
            for sg_extra_iter in range(sg_decision.extra_iters):
                loss, variables, losses = get_loss(
                    params, tracking_curr_data, variables, iter_time_idx,
                    config['tracking']['loss_weights'], config['tracking']['use_sil_for_loss'],
                    config['tracking']['sil_thres'], config['tracking']['use_l1'],
                    config['tracking']['ignore_outlier_depth_loss'], tracking=True,
                    plot_dir=eval_dir, visualize_tracking_loss=False,
                    tracking_iteration=config['tracking']['num_iters'] + sg_extra_iter,
                )
                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    if loss < current_min_loss:
                        current_min_loss = loss
                        candidate_cam_unnorm_rot = params['cam_unnorm_rots'][..., time_idx].detach().clone()
                        candidate_cam_tran = params['cam_trans'][..., time_idx].detach().clone()
                sg_extra_bar.update(1)
            sg_extra_bar.close()
            with torch.no_grad():
                params['cam_unnorm_rots'][..., time_idx] = candidate_cam_unnorm_rot
                params['cam_trans'][..., time_idx] = candidate_cam_tran
        if time_idx > 0 and sg_decision.action == 'freeze' and sg_decision.rollback_pose:
            with torch.no_grad():
                params['cam_unnorm_rots'][..., time_idx] = sg_prior_rot
                params['cam_trans'][..., time_idx] = sg_prior_tran
"""
        insert_before(lines, idx, intervention)

    if not any('sg_controller.allow_mapping(time_idx, sg_decision)' in line for line in lines):
        idx = unique_index(lines,
            lambda line: re.match(r'^\s{8}if\s+time_idx\s*==\s*0\s+or\s+\(time_idx\+1\)\s*%\s*config\[[\'\"]map_every[\'\"]\]\s*==\s*0:\s*$', line.rstrip('\n')) is not None,
            'mapping gate')
        indent = re.match(r'^(\s*)', lines[idx]).group(1)
        condition = lines[idx].strip()[3:-1]
        lines[idx] = f"{indent}if ({condition}) and sg_controller.allow_mapping(time_idx, sg_decision):\n"

    if not any('sg_controller.allow_keyframe(time_idx, sg_decision)' in line for line in lines):
        starts = [i for i, line in enumerate(lines) if re.match(r'^\s{8}if\s+', line) and ('config[\'keyframe_every\']' in line or 'config["keyframe_every"]' in line)]
        if len(starts) != 1:
            fail(f'keyframe gate start: expected one match, found {len(starts)}')
        start = starts[0]
        end = start
        while end < len(lines) and not lines[end].rstrip().endswith(':'):
            end += 1
        if end >= len(lines):
            fail('keyframe gate end not found')
        lines[start] = lines[start].replace('if ', 'if sg_controller.allow_keyframe(time_idx, sg_decision) and (', 1)
        stripped = lines[end].rstrip('\n')
        colon_pos = stripped.rfind(':')
        lines[end] = stripped[:colon_pos] + '):\n'

    if not any('sg_controller.log_frame(' in line for line in lines):
        idx = unique_index(lines, lambda line: line.strip() == '# Increment WandB Time Step', 'WandB increment comment')
        insert_before(lines, idx,
            "        sg_controller.log_frame(\n"
            "            time_idx, params, gt_w2c, variables, sg_decision,\n"
            "            frame_runtime_s=time.time() - sg_frame_start_time,\n"
            "        )\n\n")

    if not any('sg_controller.close()' in line for line in lines):
        idx = unique_index(lines, lambda line: line.strip() == '# Compute Average Runtimes', 'average runtime section')
        insert_before(lines, idx, '    sg_controller.close()\n')

    if not any('sg_eval_error' in line for line in lines):
        starts = [i for i, line in enumerate(lines) if line.strip() == '# Evaluate Final Parameters']
        ends = [i for i, line in enumerate(lines) if line.strip() == '# Add Camera Parameters to Save them']
        if len(starts) != 1 or len(ends) != 1 or ends[0] <= starts[0]:
            fail(f'final evaluation block: starts={starts}, ends={ends}')
        start, end = starts[0], ends[0]
        original = lines[start + 1:end]
        wrapped = ['    try:\n']
        for line in original:
            wrapped.append('    ' + line if line.strip() else line)
        wrapped.extend([
            '    except Exception as sg_eval_error:\n',
            "        print(f'SplatGuard: final evaluation failed; diagnostics retained: {sg_eval_error}')\n",
            "        with open(os.path.join(output_dir, 'eval_failure.txt'), 'w') as sg_eval_file:\n",
            '            sg_eval_file.write(repr(sg_eval_error))\n',
        ])
        lines[start + 1:end] = wrapped

    if not any('sg_controller.mark_complete()' in line for line in lines):
        idx = unique_index(lines,
            lambda line: re.match(r'^\s{4}save_params\(params,\s*output_dir\)\s*$', line.rstrip('\n')) is not None,
            'final save_params')
        insert_after(lines, idx, '    sg_controller.mark_complete()\n')

    patched = f"# PATCHED_BY = {PATCH_VERSION!r}\n" + ''.join(lines)
    TARGET.write_text(patched, encoding='utf-8')
    py_compile.compile(str(TARGET), doraise=True)

    required = [
        'SplatGuardController', 'capture_tracking_diagnostics', 'wrap_dataset',
        'sg_controller.decide', 'sg_controller.allow_mapping',
        'sg_controller.allow_keyframe', 'sg_controller.log_frame',
        'sg_controller.mark_complete',
    ]
    missing = [token for token in required if token not in patched]
    if missing:
        TARGET.unlink(missing_ok=True)
        fail(f'Generated runner incomplete: {missing}')

    print(f'[OK] Created {TARGET}')
    print(f'[OK] Source untouched: {SOURCE}')
    print(f'[OK] Patch version: {PATCH_VERSION}')


if __name__ == '__main__':
    main()
PY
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

    echo "=== SPLATGUARD RECOVERY ===" | tee -a "$MASTER_LOG"
    echo "Log: $MASTER_LOG" | tee -a "$MASTER_LOG"

    write_robust_patcher
    rm -f "$ROOT/scripts/splatguard_slam.py"

    if ! run_logged "$PYTHON" "$ROOT/scripts/patch_splatam.py"; then
        echo "PATCH FAILED. See $MASTER_LOG" | tee -a "$MASTER_LOG"
        return 10
    fi

    if ! run_logged "$PYTHON" -m py_compile "$ROOT/scripts/splatguard_slam.py"; then
        return 11
    fi

    if ! run_logged "$PYTHON" -m splatguard.cli doctor; then
        return 12
    fi

    if ! run_logged "$PYTHON" "$ROOT/scripts/smoke_splatguard.py"; then
        return 13
    fi

    wait_for_vram "$SMOKE_FREE_MB" "GPU smoke"
    if ! run_logged "$PYTHON" -m splatguard.cli smoke-gpu; then
        return 14
    fi

    if ! run_logged "$PYTHON" -m splatguard.cli build-baseline; then
        return 15
    fi

    wait_for_vram "$RUN_FREE_MB" "Baseline"
    run_logged "$PYTHON" -m splatguard.cli run-baseline --max-hours "$BASELINE_HOURS" --retry-failed

    local counts
    counts="$(manifest_counts "$ROOT/splatguard_artifacts/experiment_manifest.csv")"
    local complete failed pending total
    IFS=',' read -r complete failed pending total <<< "$counts"
    echo "Baseline: complete=$complete failed=$failed pending=$pending total=$total" | tee -a "$MASTER_LOG"

    if [ "$complete" -ne "$total" ]; then
        echo "Baseline not complete. Re-run this same script; completed runs will be skipped." | tee -a "$MASTER_LOG"
        return 0
    fi

    run_logged "$PYTHON" -m splatguard.cli label --horizon 10 || return 16
    run_logged "$PYTHON" -m splatguard.cli train --window 10 || return 17
    run_logged "$PYTHON" -m splatguard.cli ablate || return 18
    run_logged "$PYTHON" -m splatguard.cli optimize || return 19
    run_logged "$PYTHON" -m splatguard.cli build-final || return 20

    wait_for_vram "$RUN_FREE_MB" "Final policies"
    run_logged "$PYTHON" -m splatguard.cli run-final --max-hours "$FINAL_HOURS" --retry-failed

    counts="$(manifest_counts "$ROOT/splatguard_artifacts/final_experiment_manifest.csv")"
    IFS=',' read -r complete failed pending total <<< "$counts"
    echo "Final: complete=$complete failed=$failed pending=$pending total=$total" | tee -a "$MASTER_LOG"

    if [ "$complete" -ne "$total" ]; then
        echo "Final runs not complete. Re-run this same script." | tee -a "$MASTER_LOG"
        return 0
    fi

    run_logged "$PYTHON" -m splatguard.cli report || return 21
    run_logged "$PYTHON" -m splatguard.cli status
    run_logged "$PYTHON" -m splatguard.cli status --final
    echo "=== COMPLETE ===" | tee -a "$MASTER_LOG"
    return 0
}

main
RC=$?
echo
echo "Recovery status: $RC"
echo "Terminal remains open."

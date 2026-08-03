from __future__ import annotations

import copy
import csv
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .constants import (
    ALL_CORRUPTIONS,
    CONFIG_ROOT,
    DERIVED_ROOT,
    FEATURES,
    FEATURE_GROUPS,
    LOG_ROOT,
    MODEL_ROOT,
    OUTPUT_ROOT,
    POLICY_ROOT,
    PROJECT_ROOT,
    REPLICA_BASE_CONFIG,
    REPORT_ROOT,
    SG_ROOT,
    TRAIN_CORRUPTIONS,
    UNSEEN_CORRUPTION,
    RunSpec,
    ensure_directories,
)
from .ml import (
    classification_metrics,
    predict_tcn,
    train_tabular_baselines,
    train_tcn,
)
from .policy import optimize_policy
from .trajectory import summarize_run


MANIFEST_PATH = SG_ROOT / 'experiment_manifest.csv'
FINAL_MANIFEST_PATH = SG_ROOT / 'final_experiment_manifest.csv'


def _run_specs_baseline() -> list[RunSpec]:
    specs: list[RunSpec] = []
    for sequence in ['room0', 'office0']:
        specs.append(RunSpec('baseline', 'Replica', sequence, 'train', 'clean', 0, stride=2))
        for corruption in TRAIN_CORRUPTIONS:
            for severity in [1, 2]:
                specs.append(RunSpec('baseline', 'Replica', sequence, 'train', corruption, severity, stride=2))
    sequence = 'room1'
    specs.append(RunSpec('baseline', 'Replica', sequence, 'validation', 'clean', 0, stride=2))
    for corruption in TRAIN_CORRUPTIONS:
        for severity in [1, 2]:
            specs.append(RunSpec('baseline', 'Replica', sequence, 'validation', corruption, severity, stride=2))
    sequence = 'office1'
    specs.append(RunSpec('baseline', 'Replica', sequence, 'test', 'clean', 0, stride=1))
    for corruption in ALL_CORRUPTIONS:
        for severity in [1, 2, 3]:
            specs.append(RunSpec('baseline', 'Replica', sequence, 'test', corruption, severity, stride=1))
    sequence = 'office2'
    specs.append(RunSpec('baseline', 'Replica', sequence, 'extra', 'clean', 0, stride=1))
    for corruption in ALL_CORRUPTIONS:
        specs.append(RunSpec('baseline', 'Replica', sequence, 'extra', corruption, 3, stride=1))
    for sequence in [
        'rgbd_dataset_freiburg2_360_kidnap',
        'rgbd_dataset_freiburg2_desk_with_person',
    ]:
        specs.append(RunSpec('baseline', 'TUM_RGBD', sequence, 'real_test', 'clean', 0, stride=1))
    assert len(specs) == 41, len(specs)
    return specs


def _run_specs_final() -> list[RunSpec]:
    specs: list[RunSpec] = []
    conditions = [('clean', 0)] + [(name, 3) for name in ALL_CORRUPTIONS]
    for policy in ['fixed', 'nsga2']:
        for corruption, severity in conditions:
            specs.append(RunSpec('final', 'Replica', 'office1', 'test', corruption, severity, stride=1, policy=policy))
        for sequence in [
            'rgbd_dataset_freiburg2_360_kidnap',
            'rgbd_dataset_freiburg2_desk_with_person',
        ]:
            specs.append(RunSpec('final', 'TUM_RGBD', sequence, 'real_test', 'clean', 0, stride=1, policy=policy))
    assert len(specs) == 14, len(specs)
    return specs


def _tum_yaml(sequence: str) -> str:
    if 'freiburg2' in sequence:
        return 'configs/data/TUM/freiburg2_xyz.yaml'
    if 'freiburg1_room' in sequence:
        return 'configs/data/TUM/freiburg1_room.yaml'
    return 'configs/data/TUM/freiburg1_desk.yaml'


def _config_text(spec: RunSpec, output_dir: Path) -> str:
    if spec.dataset == 'Replica':
        base_config = REPLICA_BASE_CONFIG
        basedir = str(PROJECT_ROOT / 'data' / 'Replica')
        gradslam_cfg = 'configs/data/replica.yaml'
        sequence = spec.sequence
        desired_h, desired_w = 680, 1200
        tracking_h, tracking_w = 680, 1200
        densify_h, densify_w = 340, 600
        tracking_iters = 10
        mapping_iters = 10
        mapping_window = 24
        scene_ratio = 3
        eval_every = 100
    else:
        base_config = 'configs/tum/splatam.py'
        basedir = str(PROJECT_ROOT / 'data' / 'TUM_RGBD')
        gradslam_cfg = _tum_yaml(spec.sequence)
        sequence = spec.sequence
        desired_h, desired_w = 480, 640
        tracking_h, tracking_w = 480, 640
        densify_h, densify_w = 240, 320
        tracking_iters = 30
        mapping_iters = 10
        mapping_window = 20
        scene_ratio = 2
        eval_every = 100

    policy_mode = spec.stage == 'final'
    policy_path = ''
    if spec.policy == 'fixed':
        policy_path = str(POLICY_ROOT / 'fixed_threshold.json')
    elif spec.policy == 'nsga2':
        policy_path = str(POLICY_ROOT / 'nsga2_knee.json')

    sg_dict = {
        'enabled': True,
        'mode': 'policy' if policy_mode else 'collect',
        'dataset': spec.dataset,
        'sequence': spec.sequence,
        'split': spec.split,
        'corruption': spec.corruption,
        'severity': spec.severity,
        'corruption_seed': spec.seed,
        'run_id': spec.run_id,
        'policy_name': spec.policy,
        'model_dir': str(MODEL_ROOT / 'tcn') if policy_mode else '',
        'policy_path': policy_path,
        'device': 'cuda:0',
        'window': 10,
    }

    return f'''from importlib.machinery import SourceFileLoader
import copy

_base = SourceFileLoader('sg_base_{spec.run_id.replace('-', '_')}', r'{PROJECT_ROOT / base_config}').load_module()
config = copy.deepcopy(_base.config)
config['workdir'] = r'{output_dir.parent}'
config['run_name'] = r'{output_dir.name}'
config['seed'] = {spec.seed}
config['primary_device'] = 'cuda:0'
config['use_wandb'] = False
config['report_iter_progress'] = False
config['report_global_progress_every'] = 100000
config['eval_every'] = {eval_every}
config['map_every'] = 2
config['keyframe_every'] = 10
config['mapping_window_size'] = {mapping_window}
config['save_checkpoints'] = False
config['load_checkpoint'] = False
config['scene_radius_depth_ratio'] = {scene_ratio}
config['tracking']['num_iters'] = {tracking_iters}
config['tracking']['use_depth_loss_thres'] = False
config['tracking']['visualize_tracking_loss'] = False
config['mapping']['num_iters'] = {mapping_iters}
config['mapping']['pruning_dict']['stop_after'] = max(1, {mapping_iters})
config['mapping']['pruning_dict']['prune_every'] = max(1, {mapping_iters})
config['data']['basedir'] = r'{basedir}'
config['data']['gradslam_data_cfg'] = r'{PROJECT_ROOT / gradslam_cfg}'
config['data']['sequence'] = r'{sequence}'
config['data']['desired_image_height'] = {desired_h}
config['data']['desired_image_width'] = {desired_w}
config['data']['tracking_image_height'] = {tracking_h}
config['data']['tracking_image_width'] = {tracking_w}
config['data']['densification_image_height'] = {densify_h}
config['data']['densification_image_width'] = {densify_w}
config['data']['start'] = 0
config['data']['end'] = -1
config['data']['stride'] = {spec.stride}
config['data']['num_frames'] = -1
config['splatguard'] = {sg_dict!r}
'''


def build_manifest(final: bool = False) -> Path:
    ensure_directories()
    specs = _run_specs_final() if final else _run_specs_baseline()
    stage_folder = 'final' if final else 'baseline'
    rows = []
    for spec in specs:
        output_dir = OUTPUT_ROOT / stage_folder / spec.run_id
        config_path = CONFIG_ROOT / stage_folder / f'{spec.run_id}.py'
        config_path.parent.mkdir(parents=True, exist_ok=True)
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(_config_text(spec, output_dir), encoding='utf-8')
        rows.append({
            'run_id': spec.run_id,
            'stage': spec.stage,
            'dataset': spec.dataset,
            'sequence': spec.sequence,
            'split': spec.split,
            'corruption': spec.corruption,
            'severity': spec.severity,
            'seed': spec.seed,
            'stride': spec.stride,
            'policy': spec.policy,
            'config_path': str(config_path),
            'output_dir': str(output_dir),
        })
    path = FINAL_MANIFEST_PATH if final else MANIFEST_PATH
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f'[OK] Wrote {len(rows)} runs to {path}')
    return path



def run_gpu_smoke() -> bool:
    """Run a short 40-frame end-to-end check of the patched CUDA runner."""
    ensure_directories()
    spec = RunSpec(
        stage='smoke', dataset='Replica', sequence='room0', split='smoke',
        corruption='motion_blur', severity=1, seed=42, stride=1, policy='none',
    )
    output_dir = OUTPUT_ROOT / 'smoke' / spec.run_id
    config_path = CONFIG_ROOT / 'smoke' / f'{spec.run_id}.py'
    config_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    config_text = _config_text(spec, output_dir) + """
config['data']['end'] = 40
config['data']['num_frames'] = -1
config['map_every'] = 5
config['keyframe_every'] = 10
config['tracking']['num_iters'] = 4
config['mapping']['num_iters'] = 2
config['mapping']['pruning_dict']['stop_after'] = 2
config['mapping']['pruning_dict']['prune_every'] = 2
config['report_global_progress_every'] = 100000
"""
    config_path.write_text(config_text, encoding='utf-8')
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = LOG_ROOT / 'gpu_smoke.log'
    code = _stream_process(
        [sys.executable, 'scripts/splatguard_slam.py', str(config_path)],
        PROJECT_ROOT,
        log_path,
    )
    diagnostics_path = output_dir / 'frame_diagnostics.csv'
    if code != 0 or not diagnostics_path.exists():
        print(f'[FAIL] GPU smoke failed. Inspect {log_path}')
        return False
    diagnostics = pd.read_csv(diagnostics_path)
    required = {'risk', 'action', 'rgb_mean', 'depth_mean', 'trans_error_m'}
    missing = required - set(diagnostics.columns)
    ok = len(diagnostics) >= 30 and not missing
    print(
        f'[{"OK" if ok else "FAIL"}] GPU smoke rows={len(diagnostics)} '
        f'missing_columns={sorted(missing)} output={output_dir}'
    )
    return ok

def doctor() -> bool:
    ensure_directories()
    checks: list[tuple[str, bool, str]] = []
    checks.append(('project root', PROJECT_ROOT.exists(), str(PROJECT_ROOT)))
    checks.append(('SplaTAM source', (PROJECT_ROOT / 'scripts' / 'splatam.py').exists(), 'scripts/splatam.py'))
    checks.append(('patched runner', (PROJECT_ROOT / 'scripts' / 'splatguard_slam.py').exists(), 'scripts/splatguard_slam.py'))
    checks.append(('Replica', (PROJECT_ROOT / 'data' / 'Replica' / 'room0').exists(), 'data/Replica/room0'))
    checks.append(('TUM kidnap', (PROJECT_ROOT / 'data' / 'TUM_RGBD' / 'rgbd_dataset_freiburg2_360_kidnap').exists(), 'TUM kidnap'))
    checks.append(('TUM person', (PROJECT_ROOT / 'data' / 'TUM_RGBD' / 'rgbd_dataset_freiburg2_desk_with_person').exists(), 'TUM person'))
    for module in ['torch', 'numpy', 'pandas', 'sklearn', 'joblib']:
        checks.append((f'import {module}', importlib.util.find_spec(module) is not None, module))
    checks.append(('CUDA available', False, ''))
    try:
        import torch
        checks[-1] = ('CUDA available', bool(torch.cuda.is_available()), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not available')
        try:
            import diff_gaussian_rasterization  # noqa: F401
            checks.append(('Gaussian rasterizer', True, 'imported'))
        except Exception as exc:
            checks.append(('Gaussian rasterizer', False, repr(exc)))
    except Exception as exc:
        checks[-1] = ('CUDA available', False, repr(exc))
    print('=== SPLATGUARD DOCTOR ===')
    for name, ok, detail in checks:
        print(f'{"PASS" if ok else "FAIL":4s}  {name:24s} {detail}')
    return all(ok for _, ok, _ in checks)


def _stream_process(command: list[str], cwd: Path, log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f'\n[RUN] {" ".join(command)}')
    with log_path.open('a', encoding='utf-8') as log_handle:
        log_handle.write(f'\n\n=== START {time.ctime()} ===\n')
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end='')
            log_handle.write(line)
            log_handle.flush()
        code = process.wait()
        log_handle.write(f'=== END code={code} {time.ctime()} ===\n')
    return int(code)


def run_manifest(manifest_path: str | Path, max_hours: float = 0.0, retry_failed: bool = False) -> dict:
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    frame = pd.read_csv(manifest_path)
    started = time.time()
    completed = 0
    failed = 0
    skipped = 0
    for _, row in frame.iterrows():
        if max_hours > 0 and (time.time() - started) / 3600.0 >= max_hours:
            print(f'[STOP] Time budget of {max_hours:.2f} h reached.')
            break
        output_dir = Path(row['output_dir'])
        done_path = output_dir / 'DONE.json'
        failed_path = output_dir / 'FAILED.json'
        if done_path.exists():
            print(f'[SKIP complete] {row["run_id"]}')
            skipped += 1
            continue
        if failed_path.exists() and not retry_failed:
            print(f'[SKIP failed] {row["run_id"]}; pass --retry-failed to retry')
            skipped += 1
            continue
        output_dir.mkdir(parents=True, exist_ok=True)
        if failed_path.exists():
            failed_path.unlink()
        command = [sys.executable, 'scripts/splatguard_slam.py', str(row['config_path'])]
        log_path = LOG_ROOT / f'{row["run_id"]}.log'
        code = _stream_process(command, PROJECT_ROOT, log_path)
        if code == 0 and done_path.exists():
            completed += 1
            try:
                summarize_run(output_dir)
            except Exception as exc:
                print(f'[WARN] summary failed for {row["run_id"]}: {exc}')
        else:
            failed += 1
            payload = {'run_id': row['run_id'], 'return_code': code, 'log': str(log_path), 'time': time.time()}
            failed_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
            print(f'[FAILED] {row["run_id"]} code={code}')
    result = {
        'manifest': str(manifest_path),
        'completed_now': completed,
        'failed_now': failed,
        'skipped': skipped,
        'elapsed_hours': (time.time() - started) / 3600.0,
    }
    print(json.dumps(result, indent=2))
    return result


def manifest_status(manifest_path: str | Path) -> pd.DataFrame:
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        print(f'[STATUS] Manifest does not exist yet: {manifest_path}')
        return pd.DataFrame(columns=['run_id', 'stage', 'status'])
    frame = pd.read_csv(manifest_path)
    statuses = []
    for _, row in frame.iterrows():
        output_dir = Path(row['output_dir'])
        status = 'complete' if (output_dir / 'DONE.json').exists() else 'failed' if (output_dir / 'FAILED.json').exists() else 'pending'
        statuses.append(status)
    frame['status'] = statuses
    print(frame['status'].value_counts(dropna=False).to_string())
    return frame


def _future_max(values: pd.Series, horizon: int) -> pd.Series:
    array = pd.to_numeric(values, errors='coerce').fillna(np.inf).to_numpy(dtype=float)
    result = np.empty_like(array)
    for index in range(len(array)):
        result[index] = np.max(array[index:min(len(array), index + horizon + 1)])
    return pd.Series(result, index=values.index)


def collect_and_label(horizon: int = 10) -> pd.DataFrame:
    ensure_directories()
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError('Build the baseline manifest first.')
    manifest = pd.read_csv(MANIFEST_PATH)
    frames = []
    summaries = []
    missing = []
    for _, row in manifest.iterrows():
        run_dir = Path(row['output_dir'])
        csv_path = run_dir / 'frame_diagnostics.csv'
        if not csv_path.exists():
            missing.append(row['run_id'])
            continue
        frame = pd.read_csv(csv_path)
        frame['manifest_stage'] = row['stage']
        frame['stride'] = int(row['stride'])
        frames.append(frame)
        summaries.append(summarize_run(run_dir))
    if missing:
        print(f'[WARN] Missing diagnostics for {len(missing)} runs.')
    if not frames:
        raise RuntimeError('No completed baseline runs were found.')
    all_frames = pd.concat(frames, ignore_index=True)

    clean_thresholds = {}
    clean_rows = all_frames[all_frames['corruption'] == 'clean']
    for sequence, group in clean_rows.groupby('sequence'):
        trans = pd.to_numeric(group['trans_error_m'], errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
        rot = pd.to_numeric(group['rot_error_deg'], errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
        trans_threshold = max(0.05, 2.0 * float(trans.quantile(0.95))) if len(trans) else 0.10
        rot_threshold = max(5.0, 2.0 * float(rot.quantile(0.95))) if len(rot) else 8.0
        clean_thresholds[sequence] = (trans_threshold, rot_threshold)

    labeled_groups = []
    for run_id, group in all_frames.groupby('run_id', sort=False):
        group = group.sort_values('frame_id').copy()
        sequence = str(group['sequence'].iloc[0])
        trans_threshold, rot_threshold = clean_thresholds.get(sequence, (0.10, 8.0))
        group['future_max_trans_error_m'] = _future_max(group['trans_error_m'], horizon)
        group['future_max_rot_error_deg'] = _future_max(group['rot_error_deg'], horizon)
        invalid = pd.to_numeric(group['pose_valid'], errors='coerce').fillna(0).astype(int) == 0
        group['failure_label'] = (
            invalid
            | (group['future_max_trans_error_m'] > trans_threshold)
            | (group['future_max_rot_error_deg'] > rot_threshold)
        ).astype(int)
        group['catastrophic_label'] = (
            invalid
            | (group['future_max_trans_error_m'] > max(0.20, 2.0 * trans_threshold))
            | (group['future_max_rot_error_deg'] > max(12.0, 2.0 * rot_threshold))
        ).astype(int)
        group['trans_failure_threshold_m'] = trans_threshold
        group['rot_failure_threshold_deg'] = rot_threshold
        labeled_groups.append(group)
    labeled = pd.concat(labeled_groups, ignore_index=True)
    labeled.to_csv(DERIVED_ROOT / 'all_frames_labeled.csv', index=False)
    pd.DataFrame(summaries).to_csv(DERIVED_ROOT / 'baseline_run_summaries.csv', index=False)
    label_summary = labeled.groupby(['split', 'corruption', 'severity'], dropna=False).agg(
        frames=('frame_id', 'size'),
        failures=('failure_label', 'sum'),
        catastrophic=('catastrophic_label', 'sum'),
    ).reset_index()
    label_summary['failure_rate'] = label_summary['failures'] / label_summary['frames'].clip(lower=1)
    label_summary.to_csv(DERIVED_ROOT / 'label_summary.csv', index=False)
    (DERIVED_ROOT / 'label_metadata.json').write_text(json.dumps({
        'horizon': horizon,
        'clean_thresholds': {key: {'translation_m': value[0], 'rotation_deg': value[1]} for key, value in clean_thresholds.items()},
        'rows': len(labeled),
        'runs': int(labeled['run_id'].nunique()),
    }, indent=2), encoding='utf-8')
    print(f'[OK] Labeled {len(labeled)} frames from {labeled["run_id"].nunique()} runs.')
    return labeled


def train_models(window: int = 10) -> pd.DataFrame:
    path = DERIVED_ROOT / 'all_frames_labeled.csv'
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    train_tabular_baselines(frame, MODEL_ROOT / 'tabular', FEATURES)
    result = train_tcn(frame, MODEL_ROOT / 'tcn', FEATURES, window=window, seed=42)
    probabilities = predict_tcn(frame, MODEL_ROOT / 'tcn')
    frame['risk_tcn'] = probabilities.reindex(frame.index).fillna(0.0)
    frame.to_csv(DERIVED_ROOT / 'all_frames_scored.csv', index=False)
    rows = []
    for keys, group in frame.groupby(['split', 'corruption', 'severity'], dropna=False):
        metrics = classification_metrics(
            group['failure_label'].astype(int).to_numpy(),
            group['risk_tcn'].to_numpy(dtype=float),
            threshold=result.threshold,
        )
        rows.append({'split': keys[0], 'corruption': keys[1], 'severity': keys[2], **metrics})
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(REPORT_ROOT / 'risk_metrics_by_condition.csv', index=False)
    print(f'[OK] TCN validation metrics: {json.dumps(result.metrics, indent=2)}')
    return frame


def optimize_policies() -> None:
    path = DERIVED_ROOT / 'all_frames_scored.csv'
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    validation = frame[frame['split'] == 'validation'].copy()
    pareto, knee, fixed = optimize_policy(validation, POLICY_ROOT)
    print(f'[OK] Pareto policies: {len(pareto)}')
    print('[KNEE]', json.dumps(knee, indent=2))
    print('[FIXED]', json.dumps(fixed, indent=2))


def run_fast_ablations() -> pd.DataFrame:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler

    path = DERIVED_ROOT / 'all_frames_labeled.csv'
    frame = pd.read_csv(path)
    rows = []
    variants = {'full': FEATURES}
    for group_name, group_features in FEATURE_GROUPS.items():
        variants[f'without_{group_name}'] = [feature for feature in FEATURES if feature not in group_features]
    for variant, features in variants.items():
        train = frame[frame['split'] == 'train']
        val = frame[frame['split'] == 'validation']
        test = frame[frame['split'].isin(['test', 'extra'])]
        scaler = StandardScaler().fit(train[features].fillna(0.0))
        model = LogisticRegression(max_iter=1000, class_weight='balanced')
        model.fit(scaler.transform(train[features].fillna(0.0)), train['failure_label'])
        raw_val = model.predict_proba(scaler.transform(val[features].fillna(0.0)))[:, 1]
        iso = IsotonicRegression(out_of_bounds='clip').fit(raw_val, val['failure_label'])
        for split_name, subset in [('validation', val), ('test', test)]:
            prob = model.predict_proba(scaler.transform(subset[features].fillna(0.0)))[:, 1]
            prob = iso.predict(prob)
            y = subset['failure_label'].astype(int).to_numpy()
            rows.append({
                'variant': variant,
                'split': split_name,
                'auprc': average_precision_score(y, prob) if y.sum() else math.nan,
                'auroc': roc_auc_score(y, prob) if len(np.unique(y)) > 1 else math.nan,
            })
    result = pd.DataFrame(rows)
    result.to_csv(REPORT_ROOT / 'feature_ablation.csv', index=False)
    return result


def build_reports() -> None:
    import matplotlib.pyplot as plt

    ensure_directories()
    manifest_frames = []
    summaries = []
    for manifest_path in [MANIFEST_PATH, FINAL_MANIFEST_PATH]:
        if not manifest_path.exists():
            continue
        manifest = pd.read_csv(manifest_path)
        for _, row in manifest.iterrows():
            run_dir = Path(row['output_dir'])
            csv_path = run_dir / 'frame_diagnostics.csv'
            if not csv_path.exists():
                continue
            frame = pd.read_csv(csv_path)
            manifest_frames.append(frame)
            summaries.append(summarize_run(run_dir))
    if not summaries:
        raise RuntimeError('No completed runs to report.')
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(REPORT_ROOT / 'all_run_summaries.csv', index=False)

    baseline = summary_df[summary_df['policy_name'].isin(['none', ''])].copy()
    final = summary_df[summary_df['policy_name'].isin(['fixed', 'nsga2'])].copy()
    keys = ['dataset', 'sequence', 'corruption', 'severity']
    baseline_small = baseline[keys + ['ate_rmse_m', 'rpe_trans_rmse_m', 'rpe_rot_rmse_deg', 'mean_frame_runtime_s']].rename(columns={
        'ate_rmse_m': 'baseline_ate_rmse_m',
        'rpe_trans_rmse_m': 'baseline_rpe_trans_rmse_m',
        'rpe_rot_rmse_deg': 'baseline_rpe_rot_rmse_deg',
        'mean_frame_runtime_s': 'baseline_frame_runtime_s',
    })
    comparison = final.merge(baseline_small, on=keys, how='left')
    comparison['ate_reduction_percent'] = 100.0 * (comparison['baseline_ate_rmse_m'] - comparison['ate_rmse_m']) / comparison['baseline_ate_rmse_m'].replace(0, np.nan)
    comparison['runtime_overhead_percent'] = 100.0 * (comparison['mean_frame_runtime_s'] - comparison['baseline_frame_runtime_s']) / comparison['baseline_frame_runtime_s'].replace(0, np.nan)
    comparison.to_csv(REPORT_ROOT / 'online_policy_comparison.csv', index=False)

    pareto_path = POLICY_ROOT / 'pareto_front.csv'
    if pareto_path.exists():
        pareto = pd.read_csv(pareto_path)
        fig = plt.figure(figsize=(7, 5))
        ax = fig.add_subplot(111)
        ax.scatter(pareto['intervention_rate'], pareto['false_safe_rate'], s=30 + 10 * pareto['compute_cost'].clip(lower=0))
        ax.set_xlabel('Intervention rate')
        ax.set_ylabel('False-safe rate')
        ax.set_title('NSGA-II intervention-policy Pareto set')
        fig.tight_layout()
        fig.savefig(REPORT_ROOT / 'pareto_front.pdf', bbox_inches='tight')
        fig.savefig(REPORT_ROOT / 'pareto_front.png', dpi=180, bbox_inches='tight')
        plt.close(fig)

    scored_path = DERIVED_ROOT / 'all_frames_scored.csv'
    if scored_path.exists():
        scored = pd.read_csv(scored_path)
        example = scored[(scored['sequence'] == 'office1') & (scored['corruption'] == 'motion_blur') & (scored['severity'] == 3)]
        if not example.empty:
            example = example.sort_values('frame_id')
            fig = plt.figure(figsize=(10, 4))
            ax = fig.add_subplot(111)
            ax.plot(example['frame_id'], example['risk_tcn'], label='Calibrated risk')
            ax.plot(example['frame_id'], example['trans_error_m'], label='Translation error (m)')
            ax.set_xlabel('Frame')
            ax.set_ylabel('Value')
            ax.set_title('Failure-risk timeline')
            ax.legend()
            fig.tight_layout()
            fig.savefig(REPORT_ROOT / 'failure_timeline.pdf', bbox_inches='tight')
            fig.savefig(REPORT_ROOT / 'failure_timeline.png', dpi=180, bbox_inches='tight')
            plt.close(fig)

    status_rows = []
    for path in [MANIFEST_PATH, FINAL_MANIFEST_PATH]:
        if path.exists():
            status = manifest_status(path)
            status_rows.append(status[['run_id', 'stage', 'status']])
    if status_rows:
        pd.concat(status_rows, ignore_index=True).to_csv(REPORT_ROOT / 'run_status.csv', index=False)
    print(f'[OK] Reports written to {REPORT_ROOT}')

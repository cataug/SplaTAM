from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


def _matrix_columns(prefix: str) -> list[str]:
    return [f'{prefix}_{i:02d}' for i in range(16)]


def extract_matrices(frame_df: pd.DataFrame, prefix: str) -> np.ndarray:
    cols = _matrix_columns(prefix)
    values = frame_df[cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float64)
    return values.reshape(-1, 4, 4)


def invert_poses(poses: np.ndarray) -> np.ndarray:
    return np.linalg.inv(poses)


def rigid_align(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = source_centered.T @ target_centered / max(1, len(source))
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T
    translation = target_mean - rotation @ source_mean
    return rotation, translation


def rotation_angle_deg(matrix: np.ndarray) -> float:
    value = np.clip((np.trace(matrix) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(value)))


def summarize_trajectory(frame_df: pd.DataFrame) -> dict[str, float | int]:
    if frame_df.empty:
        return {
            'frames': 0,
            'valid_frames': 0,
            'ate_rmse_m': math.nan,
            'ate_median_m': math.nan,
            'rpe_trans_rmse_m': math.nan,
            'rpe_rot_rmse_deg': math.nan,
        }
    valid_mask = pd.to_numeric(frame_df['pose_valid'], errors='coerce').fillna(0).astype(bool).to_numpy()
    est_w2c = extract_matrices(frame_df, 'est_w2c')
    gt_w2c = extract_matrices(frame_df, 'gt_w2c')
    finite_mask = np.isfinite(est_w2c).all(axis=(1, 2)) & np.isfinite(gt_w2c).all(axis=(1, 2))
    valid_mask &= finite_mask
    if valid_mask.sum() < 2:
        return {
            'frames': int(len(frame_df)),
            'valid_frames': int(valid_mask.sum()),
            'ate_rmse_m': math.nan,
            'ate_median_m': math.nan,
            'rpe_trans_rmse_m': math.nan,
            'rpe_rot_rmse_deg': math.nan,
        }

    est_c2w = invert_poses(est_w2c[valid_mask])
    gt_c2w = invert_poses(gt_w2c[valid_mask])
    est_xyz = est_c2w[:, :3, 3]
    gt_xyz = gt_c2w[:, :3, 3]
    align_r, align_t = rigid_align(est_xyz, gt_xyz)
    aligned_xyz = (align_r @ est_xyz.T).T + align_t
    ate = np.linalg.norm(aligned_xyz - gt_xyz, axis=1)

    rpe_trans = []
    rpe_rot = []
    for i in range(len(est_c2w) - 1):
        est_rel = np.linalg.inv(est_c2w[i]) @ est_c2w[i + 1]
        gt_rel = np.linalg.inv(gt_c2w[i]) @ gt_c2w[i + 1]
        error = np.linalg.inv(gt_rel) @ est_rel
        rpe_trans.append(np.linalg.norm(error[:3, 3]))
        rpe_rot.append(rotation_angle_deg(error[:3, :3]))

    actions = frame_df.get('action', pd.Series(['accept'] * len(frame_df))).astype(str)
    return {
        'frames': int(len(frame_df)),
        'valid_frames': int(valid_mask.sum()),
        'ate_rmse_m': float(np.sqrt(np.mean(np.square(ate)))),
        'ate_median_m': float(np.median(ate)),
        'ate_p95_m': float(np.quantile(ate, 0.95)),
        'rpe_trans_rmse_m': float(np.sqrt(np.mean(np.square(rpe_trans)))) if rpe_trans else math.nan,
        'rpe_rot_rmse_deg': float(np.sqrt(np.mean(np.square(rpe_rot)))) if rpe_rot else math.nan,
        'mean_direct_trans_error_m': float(pd.to_numeric(frame_df['trans_error_m'], errors='coerce').mean()),
        'mean_direct_rot_error_deg': float(pd.to_numeric(frame_df['rot_error_deg'], errors='coerce').mean()),
        'intervention_rate': float((actions != 'accept').mean()),
        'refine_rate': float((actions == 'refine').mean()),
        'freeze_rate': float((actions == 'freeze').mean()),
        'mean_frame_runtime_s': float(pd.to_numeric(frame_df['frame_runtime_s'], errors='coerce').mean()),
    }


def summarize_run(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    csv_path = run_dir / 'frame_diagnostics.csv'
    if not csv_path.exists():
        return {'run_dir': str(run_dir), 'status': 'missing_diagnostics'}
    frame_df = pd.read_csv(csv_path)
    result = summarize_trajectory(frame_df)
    result.update({
        'run_dir': str(run_dir),
        'run_id': frame_df['run_id'].iloc[0] if not frame_df.empty else run_dir.name,
        'dataset': frame_df['dataset'].iloc[0] if not frame_df.empty else '',
        'sequence': frame_df['sequence'].iloc[0] if not frame_df.empty else '',
        'split': frame_df['split'].iloc[0] if not frame_df.empty else '',
        'corruption': frame_df['corruption'].iloc[0] if not frame_df.empty else '',
        'severity': int(frame_df['severity'].iloc[0]) if not frame_df.empty else -1,
        'policy_name': frame_df['policy_name'].iloc[0] if not frame_df.empty else '',
        'status': 'complete',
    })
    (run_dir / 'trajectory_summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result

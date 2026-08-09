from __future__ import annotations

import csv
import json
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import torch
import torch.nn.functional as F

from .constants import FEATURES


def _scalar(value: Any, default: float = 0.0) -> float:
    try:
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return default
            value = value.detach().float().mean().item()
        value = float(value)
        if not math.isfinite(value):
            return default
        return value
    except Exception:
        return default


def _sample_stats(values: torch.Tensor, max_samples: int = 8192) -> dict[str, float]:
    values = values.detach().reshape(-1)
    values = values[torch.isfinite(values)]
    if values.numel() == 0:
        return {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'q90': 0.0, 'q95': 0.0}
    if values.numel() > max_samples:
        step = max(1, values.numel() // max_samples)
        values = values[::step][:max_samples]
    values = values.float()
    quantiles = torch.quantile(values, torch.tensor([0.5, 0.9, 0.95], device=values.device))
    return {
        'mean': _scalar(values.mean()),
        'std': _scalar(values.std(unbiased=False)),
        'median': _scalar(quantiles[0]),
        'q90': _scalar(quantiles[1]),
        'q95': _scalar(quantiles[2]),
    }


def capture_tracking_diagnostics(
    params: dict,
    curr_data: dict,
    variables: dict,
    iter_time_idx: int,
    im: torch.Tensor,
    depth: torch.Tensor,
    silhouette: torch.Tensor,
    uncertainty: torch.Tensor,
    mask: torch.Tensor,
    radius: torch.Tensor,
    weighted_losses: dict,
    tracking_iteration: Optional[int],
) -> None:
    """Capture cheap subsampled diagnostics inside SplaTAM's tracking loss.

    This function is intentionally side-effect-only. It stores a small Python
    dictionary in ``variables`` and does not modify the optimization graph.
    """
    with torch.no_grad():
        rgb_error = torch.abs(curr_data['im'] - im).mean(dim=0)
        valid_depth = (curr_data['depth'] > 0) & torch.isfinite(curr_data['depth'])
        depth_error = torch.abs(curr_data['depth'] - depth)
        valid_for_depth = valid_depth & torch.isfinite(depth_error)

        rgb_stats = _sample_stats(rgb_error)
        depth_stats = _sample_stats(depth_error[valid_for_depth])
        uncertainty_values = uncertainty[valid_for_depth] if valid_for_depth.any() else uncertainty.reshape(-1)[:0]
        visible = (radius > 0)
        num_gaussians = max(1, int(params['means3D'].shape[0]))

        diag = {
            'tracking_iteration': int(tracking_iteration or 0),
            'rgb_mean': rgb_stats['mean'],
            'rgb_std': rgb_stats['std'],
            'rgb_median': rgb_stats['median'],
            'rgb_q90': rgb_stats['q90'],
            'rgb_q95': rgb_stats['q95'],
            'depth_mean': depth_stats['mean'],
            'depth_std': depth_stats['std'],
            'depth_median': depth_stats['median'],
            'depth_q90': depth_stats['q90'],
            'depth_q95': depth_stats['q95'],
            'valid_depth_ratio': _scalar(valid_depth.float().mean()),
            'silhouette_coverage': _scalar((silhouette > 0.5).float().mean()),
            'visible_gaussians_ratio': float(visible.sum().item()) / float(num_gaussians),
            'uncertainty_mean': _scalar(uncertainty_values.mean() if uncertainty_values.numel() else 0.0),
            'opacity_mean': _scalar(torch.sigmoid(params['logit_opacities']).mean()),
            'num_gaussians': num_gaussians,
            'tracking_im_loss': _scalar(weighted_losses.get('im', 0.0)),
            'tracking_depth_loss': _scalar(weighted_losses.get('depth', 0.0)),
            'tracking_total_loss': _scalar(weighted_losses.get('loss', 0.0)),
        }
        history = variables.setdefault('_sg_diag_history', {})
        frame_history = history.setdefault(int(iter_time_idx), [])
        frame_history.append(diag)
        if len(frame_history) > 512:
            del frame_history[:-512]


def _quat_wxyz_to_matrix(q: torch.Tensor) -> torch.Tensor:
    q = F.normalize(q.reshape(-1)[:4], dim=0)
    w, x, y, z = q
    return torch.stack([
        torch.stack([1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)]),
        torch.stack([2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)]),
        torch.stack([2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)]),
    ])


def _estimated_w2c(params: dict, frame_idx: int) -> torch.Tensor:
    q = params['cam_unnorm_rots'][..., frame_idx].detach()
    t = params['cam_trans'][..., frame_idx].detach().reshape(-1)[:3]
    matrix = torch.eye(4, device=t.device, dtype=t.dtype)
    matrix[:3, :3] = _quat_wxyz_to_matrix(q)
    matrix[:3, 3] = t
    return matrix


def _rotation_angle_deg(r: torch.Tensor) -> float:
    trace = torch.trace(r)
    cos_angle = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0)
    return float(torch.rad2deg(torch.acos(cos_angle)).item())


def _pose_errors(est_w2c: torch.Tensor, gt_w2c: torch.Tensor) -> tuple[float, float, bool]:
    valid = bool(torch.isfinite(est_w2c).all() and torch.isfinite(gt_w2c).all())
    if not valid:
        return float('nan'), float('nan'), False
    est_c2w = torch.linalg.inv(est_w2c)
    gt_c2w = torch.linalg.inv(gt_w2c)
    trans_error = torch.linalg.norm(est_c2w[:3, 3] - gt_c2w[:3, 3]).item()
    rel_rot = est_c2w[:3, :3] @ gt_c2w[:3, :3].T
    rot_error = _rotation_angle_deg(rel_rot)
    return float(trans_error), float(rot_error), True


def _safe_log1p(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return float(math.log1p(max(0.0, value)))


@dataclass
class PolicyDecision:
    action: str = 'accept'
    risk: float = 0.0
    extra_iters: int = 0
    freeze_len: int = 0
    rollback_pose: bool = False
    triggered: bool = False


class RiskPredictor:
    def __init__(self, model_dir: str | Path, device: str = 'cuda:0') -> None:
        from .ml import TinyTCN

        self.model_dir = Path(model_dir)
        metadata = json.loads((self.model_dir / 'metadata.json').read_text(encoding='utf-8'))
        self.feature_names = list(metadata['feature_names'])
        self.window = int(metadata['window'])
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = TinyTCN(
            n_features=len(self.feature_names),
            channels=int(metadata.get('channels', 64)),
            levels=int(metadata.get('levels', 3)),
            dropout=float(metadata.get('dropout', 0.10)),
        ).to(self.device)
        state = torch.load(self.model_dir / 'model.pt', map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()
        scaler = np.load(self.model_dir / 'scaler.npz')
        self.mean = scaler['mean'].astype(np.float32)
        self.scale = scaler['scale'].astype(np.float32)
        self.scale[self.scale == 0] = 1.0
        calibration_path = self.model_dir / 'isotonic.joblib'
        self.calibrator = joblib.load(calibration_path) if calibration_path.exists() else None

    def predict(self, window_rows: list[dict[str, float]]) -> float:
        rows = window_rows[-self.window:]
        if not rows:
            return 0.0
        while len(rows) < self.window:
            rows = [rows[0]] + rows
        x = np.asarray(
            [[float(row.get(name, 0.0)) for name in self.feature_names] for row in rows],
            dtype=np.float32,
        )
        x = (x - self.mean) / self.scale
        tensor = torch.from_numpy(x).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probability = torch.sigmoid(self.model(tensor)).item()
        if self.calibrator is not None:
            probability = float(self.calibrator.predict([probability])[0])
        return float(min(1.0, max(0.0, probability)))


class SplatGuardController:
    def __init__(self, sg_config: dict, output_dir: str | Path) -> None:
        self.config = dict(sg_config or {})
        self.enabled = bool(self.config.get('enabled', False))
        self.mode = str(self.config.get('mode', 'collect'))
        if self.enabled and (
            self.mode in {'asoc', 'active', 'guard', 'online_policy'}
            or str(self.config.get('policy', '')).lower() == 'asoc'
        ):
            self.mode = 'policy'
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dataset = str(self.config.get('dataset', 'unknown'))
        self.sequence = str(self.config.get('sequence', 'unknown'))
        self.split = str(self.config.get('split', 'unknown'))
        self.corruption = str(self.config.get('corruption', 'clean'))
        self.severity = int(self.config.get('severity', 0))
        self.run_id = str(self.config.get('run_id', self.output_dir.name))
        self.policy_name = str(self.config.get('policy_name', 'none'))
        self.freeze_until = -1
        self.previous_est_w2c: Optional[torch.Tensor] = None
        self.previous_translation_step = 0.0
        self.previous_rotation_step = 0.0
        self.feature_history: deque[dict[str, float]] = deque(maxlen=int(self.config.get('window', 10)))
        self.pending: dict[int, dict[str, Any]] = {}
        self.started_at = time.time()

        self.predictor: Optional[RiskPredictor] = None
        self.policy = {
            'tau_refine': 1.1,
            'tau_freeze': 1.2,
            'freeze_len': 0,
            'n_extra': 0,
            'rollback_pose': False,
        }
        # Inline ASOC policy parameters from config always count. This makes
        # generated experiment configs self-contained and prevents accidental
        # fallback to the default no-action thresholds.
        inline_policy = {}
        for key in ('tau_refine', 'tau_freeze', 'freeze_len', 'n_extra', 'rollback_pose'):
            if key in self.config:
                inline_policy[key] = self.config[key]
        self.policy.update(inline_policy)

        if self.enabled and self.mode == 'policy':
            model_dir = self.config.get('model_dir')
            policy_path = self.config.get('policy_path')

            if model_dir:
                self.predictor = RiskPredictor(model_dir, device=str(self.config.get('device', 'cuda:0')))
                self.feature_history = deque(maxlen=self.predictor.window)
            else:
                print('[SplatGuard][WARN] policy mode has no model_dir; risk remains zero unless supplied elsewhere.')

            if policy_path and Path(policy_path).exists():
                loaded_policy = json.loads(Path(policy_path).read_text(encoding='utf-8'))
                self.policy.update(loaded_policy)
            elif not inline_policy:
                raise ValueError('Policy mode requires policy_path or inline tau_refine/tau_freeze/freeze_len/n_extra.')

        self.csv_path = self.output_dir / 'frame_diagnostics.csv'
        self.csv_handle = self.csv_path.open('w', newline='', encoding='utf-8')
        self.fieldnames = [
            'run_id', 'dataset', 'sequence', 'split', 'corruption', 'severity',
            'policy_name', 'frame_id', 'risk', 'action', 'extra_iters',
            'freeze_len', 'rollback_pose', 'pose_valid', 'trans_error_m',
            'rot_error_deg', 'frame_runtime_s', 'num_gaussians',
        ] + FEATURES + [
            *[f'est_w2c_{i:02d}' for i in range(16)],
            *[f'gt_w2c_{i:02d}' for i in range(16)],
        ]
        self.writer = csv.DictWriter(self.csv_handle, fieldnames=self.fieldnames)
        self.writer.writeheader()
        self.csv_handle.flush()

    def _aggregate_diag(self, variables: dict, frame_idx: int) -> dict[str, float]:
        history_root = variables.get('_sg_diag_history', {})
        history = history_root.pop(int(frame_idx), []) if isinstance(history_root, dict) else []
        if not history:
            return {name: 0.0 for name in FEATURES if name not in {
                'translation_step', 'rotation_step_deg',
                'translation_acceleration', 'rotation_acceleration_deg',
            }}
        last = history[-1]
        losses = np.asarray([float(item.get('tracking_total_loss', 0.0)) for item in history], dtype=np.float64)
        first_loss = float(losses[0]) if losses.size else 0.0
        last_loss = float(losses[-1]) if losses.size else 0.0
        result = {
            'rgb_mean': float(last.get('rgb_mean', 0.0)),
            'rgb_std': float(last.get('rgb_std', 0.0)),
            'rgb_median': float(last.get('rgb_median', 0.0)),
            'rgb_q90': float(last.get('rgb_q90', 0.0)),
            'rgb_q95': float(last.get('rgb_q95', 0.0)),
            'depth_mean': float(last.get('depth_mean', 0.0)),
            'depth_std': float(last.get('depth_std', 0.0)),
            'depth_median': float(last.get('depth_median', 0.0)),
            'depth_q90': float(last.get('depth_q90', 0.0)),
            'depth_q95': float(last.get('depth_q95', 0.0)),
            'valid_depth_ratio': float(last.get('valid_depth_ratio', 0.0)),
            'silhouette_coverage': float(last.get('silhouette_coverage', 0.0)),
            'visible_gaussians_ratio': float(last.get('visible_gaussians_ratio', 0.0)),
            'uncertainty_mean': float(last.get('uncertainty_mean', 0.0)),
            'opacity_mean': float(last.get('opacity_mean', 0.0)),
            'num_gaussians_log': _safe_log1p(float(last.get('num_gaussians', 0.0))),
            'tracking_im_loss_log': _safe_log1p(float(last.get('tracking_im_loss', 0.0))),
            'tracking_depth_loss_log': _safe_log1p(float(last.get('tracking_depth_loss', 0.0))),
            'tracking_total_loss_log': _safe_log1p(last_loss),
            'loss_first_log': _safe_log1p(first_loss),
            'loss_last_log': _safe_log1p(last_loss),
            'loss_min_log': _safe_log1p(float(losses.min()) if losses.size else 0.0),
            'loss_std_log': _safe_log1p(float(losses.std()) if losses.size else 0.0),
            'loss_delta_log': math.copysign(_safe_log1p(abs(last_loss - first_loss)), last_loss - first_loss),
            'tracking_iterations_log': _safe_log1p(float(len(history))),
        }
        return result

    def _motion_features(self, est_w2c: torch.Tensor, update_state: bool = True) -> dict[str, float]:
        translation_step = 0.0
        rotation_step = 0.0
        if self.previous_est_w2c is not None and torch.isfinite(est_w2c).all():
            est_c2w = torch.linalg.inv(est_w2c)
            prev_c2w = torch.linalg.inv(self.previous_est_w2c)
            translation_step = float(torch.linalg.norm(est_c2w[:3, 3] - prev_c2w[:3, 3]).item())
            rotation_step = _rotation_angle_deg(est_c2w[:3, :3] @ prev_c2w[:3, :3].T)
        result = {
            'translation_step': translation_step,
            'rotation_step_deg': rotation_step,
            'translation_acceleration': abs(translation_step - self.previous_translation_step),
            'rotation_acceleration_deg': abs(rotation_step - self.previous_rotation_step),
        }
        if update_state:
            self.previous_est_w2c = est_w2c.detach().clone()
            self.previous_translation_step = translation_step
            self.previous_rotation_step = rotation_step
        return result

    def decide(self, frame_idx: int, params: dict, gt_w2c: torch.Tensor, variables: dict) -> PolicyDecision:
        est_w2c = _estimated_w2c(params, frame_idx)
        features = self._aggregate_diag(variables, frame_idx)
        features.update(self._motion_features(est_w2c, update_state=True))
        for name in FEATURES:
            features.setdefault(name, 0.0)
        self.feature_history.append(features)

        risk = 0.0
        if self.predictor is not None:
            risk = self.predictor.predict(list(self.feature_history))

        decision = PolicyDecision(action='accept', risk=risk)
        if self.enabled and self.mode == 'policy':
            tau_refine = float(self.policy.get('tau_refine', self.policy.get('threshold', 0.5)))
            tau_freeze = float(self.policy.get('tau_freeze', self.policy.get('threshold', 0.5)))
            freeze_len = int(round(float(self.policy.get('freeze_len', 1))))
            n_extra = int(round(float(self.policy.get('n_extra', 0))))
            rollback_pose = bool(self.policy.get('rollback_pose', True))
            if frame_idx <= self.freeze_until:
                decision = PolicyDecision(
                    action='freeze', risk=risk, freeze_len=max(0, self.freeze_until - frame_idx + 1),
                    rollback_pose=False, triggered=False,
                )
            elif risk >= tau_freeze:
                self.freeze_until = frame_idx + max(1, freeze_len) - 1
                decision = PolicyDecision(
                    action='freeze', risk=risk, freeze_len=max(1, freeze_len),
                    rollback_pose=rollback_pose, triggered=True,
                )
            elif risk >= tau_refine and n_extra > 0:
                decision = PolicyDecision(
                    action='refine', risk=risk, extra_iters=n_extra,
                    rollback_pose=False, triggered=True,
                )

        trans_error, rot_error, pose_valid = _pose_errors(est_w2c, gt_w2c)
        row: dict[str, Any] = {
            'run_id': self.run_id,
            'dataset': self.dataset,
            'sequence': self.sequence,
            'split': self.split,
            'corruption': self.corruption,
            'severity': self.severity,
            'policy_name': self.policy_name,
            'frame_id': int(frame_idx),
            'risk': float(risk),
            'action': decision.action,
            'extra_iters': int(decision.extra_iters),
            'freeze_len': int(decision.freeze_len),
            'rollback_pose': int(decision.rollback_pose),
            'pose_valid': int(pose_valid),
            'trans_error_m': trans_error,
            'rot_error_deg': rot_error,
            'frame_runtime_s': 0.0,
            'num_gaussians': int(params['means3D'].shape[0]),
        }
        row.update(features)
        row.update({f'est_w2c_{i:02d}': float(v) for i, v in enumerate(est_w2c.detach().cpu().reshape(-1).tolist())})
        row.update({f'gt_w2c_{i:02d}': float(v) for i, v in enumerate(gt_w2c.detach().cpu().reshape(-1).tolist())})
        self.pending[int(frame_idx)] = row
        return decision

    def allow_mapping(self, frame_idx: int, decision: PolicyDecision) -> bool:
        return decision.action != 'freeze' and frame_idx > self.freeze_until

    def allow_keyframe(self, frame_idx: int, decision: PolicyDecision) -> bool:
        return self.allow_mapping(frame_idx, decision)

    def log_frame(
        self,
        frame_idx: int,
        params: dict,
        gt_w2c: torch.Tensor,
        variables: dict,
        decision: PolicyDecision,
        frame_runtime_s: float,
    ) -> None:
        row = self.pending.pop(int(frame_idx), None)
        if row is None:
            self.decide(frame_idx, params, gt_w2c, variables)
            row = self.pending.pop(int(frame_idx))

        # Extra refinement iterations may have generated newer diagnostics.
        newer = self._aggregate_diag(variables, frame_idx)
        for name, value in newer.items():
            if name in FEATURES:
                row[name] = value

        est_w2c = _estimated_w2c(params, frame_idx)
        trans_error, rot_error, pose_valid = _pose_errors(est_w2c, gt_w2c)
        row.update({
            'risk': float(decision.risk),
            'action': decision.action,
            'extra_iters': int(decision.extra_iters),
            'freeze_len': int(decision.freeze_len),
            'rollback_pose': int(decision.rollback_pose),
            'pose_valid': int(pose_valid),
            'trans_error_m': trans_error,
            'rot_error_deg': rot_error,
            'frame_runtime_s': float(frame_runtime_s),
            'num_gaussians': int(params['means3D'].shape[0]),
        })
        row.update({f'est_w2c_{i:02d}': float(v) for i, v in enumerate(est_w2c.detach().cpu().reshape(-1).tolist())})
        self.previous_est_w2c = est_w2c.detach().clone()
        self.writer.writerow({name: row.get(name, '') for name in self.fieldnames})
        self.csv_handle.flush()

    def close(self) -> None:
        if not self.csv_handle.closed:
            self.csv_handle.flush()
            self.csv_handle.close()

    def mark_complete(self) -> None:
        payload = {
            'run_id': self.run_id,
            'status': 'complete',
            'elapsed_seconds': time.time() - self.started_at,
            'diagnostics_csv': str(self.csv_path),
        }
        (self.output_dir / 'DONE.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')

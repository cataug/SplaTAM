from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path('/home/tahiti/SplaTAM')
SG_ROOT = PROJECT_ROOT / 'splatguard_artifacts'
CONFIG_ROOT = SG_ROOT / 'generated_configs'
OUTPUT_ROOT = SG_ROOT / 'runs'
DERIVED_ROOT = SG_ROOT / 'derived'
MODEL_ROOT = SG_ROOT / 'models'
POLICY_ROOT = SG_ROOT / 'policies'
REPORT_ROOT = SG_ROOT / 'reports'
LOG_ROOT = SG_ROOT / 'logs'

FEATURES = [
    'rgb_mean', 'rgb_std', 'rgb_median', 'rgb_q90', 'rgb_q95',
    'depth_mean', 'depth_std', 'depth_median', 'depth_q90', 'depth_q95',
    'valid_depth_ratio', 'silhouette_coverage', 'visible_gaussians_ratio',
    'uncertainty_mean', 'opacity_mean', 'num_gaussians_log',
    'tracking_im_loss_log', 'tracking_depth_loss_log', 'tracking_total_loss_log',
    'loss_first_log', 'loss_last_log', 'loss_min_log', 'loss_std_log',
    'loss_delta_log', 'tracking_iterations_log',
    'translation_step', 'rotation_step_deg',
    'translation_acceleration', 'rotation_acceleration_deg',
]

FEATURE_GROUPS = {
    'rgb': ['rgb_mean', 'rgb_std', 'rgb_median', 'rgb_q90', 'rgb_q95'],
    'depth': [
        'depth_mean', 'depth_std', 'depth_median', 'depth_q90', 'depth_q95',
        'valid_depth_ratio', 'uncertainty_mean',
    ],
    'map': [
        'silhouette_coverage', 'visible_gaussians_ratio', 'opacity_mean',
        'num_gaussians_log',
    ],
    'optimization': [
        'tracking_im_loss_log', 'tracking_depth_loss_log',
        'tracking_total_loss_log', 'loss_first_log', 'loss_last_log',
        'loss_min_log', 'loss_std_log', 'loss_delta_log',
        'tracking_iterations_log',
    ],
    'motion': [
        'translation_step', 'rotation_step_deg',
        'translation_acceleration', 'rotation_acceleration_deg',
    ],
}

TRAIN_CORRUPTIONS = ['motion_blur', 'depth_noise', 'rgb_depth_desync']
UNSEEN_CORRUPTION = 'missing_depth'
ALL_CORRUPTIONS = TRAIN_CORRUPTIONS + [UNSEEN_CORRUPTION]

REPLICA_BASE_CONFIG = 'configs/replica/splatam_s.py'
TUM_BASE_CONFIG = 'configs/tum/splatam.py'

@dataclass(frozen=True)
class RunSpec:
    stage: str
    dataset: str
    sequence: str
    split: str
    corruption: str
    severity: int
    seed: int = 42
    stride: int = 1
    policy: str = 'none'

    @property
    def condition(self) -> str:
        return f'{self.corruption}_s{self.severity}' if self.corruption != 'clean' else 'clean'

    @property
    def run_id(self) -> str:
        seq = self.sequence.replace('rgbd_dataset_', '')
        return '__'.join([
            self.stage, self.dataset.lower(), seq, self.split,
            self.condition, f'seed{self.seed}', self.policy,
        ])


def ensure_directories() -> None:
    for path in [
        SG_ROOT, CONFIG_ROOT, OUTPUT_ROOT, DERIVED_ROOT, MODEL_ROOT,
        POLICY_ROOT, REPORT_ROOT, LOG_ROOT,
    ]:
        path.mkdir(parents=True, exist_ok=True)

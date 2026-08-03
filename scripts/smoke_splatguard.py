from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from splatguard.constants import FEATURES
from splatguard.corruptions import CorruptionSpec, apply_corruption
from splatguard.ml import TinyTCN, classification_metrics
from splatguard.policy import simulate_policy


def main() -> None:
    color = torch.rand(48, 64, 3) * 255.0
    depth = torch.rand(48, 64, 1) * 4.0
    for name in ['clean', 'motion_blur', 'depth_noise', 'missing_depth']:
        c, d = apply_corruption(color, depth, CorruptionSpec(name, 2, 42), frame_idx=5)
        assert c.shape == color.shape and d.shape == depth.shape
        assert torch.isfinite(c).all() and torch.isfinite(d).all()

    model = TinyTCN(n_features=len(FEATURES))
    logits = model(torch.randn(8, 10, len(FEATURES)))
    assert logits.shape == (8,)

    rows = []
    for run in ['a', 'b']:
        for frame in range(50):
            rows.append({
                'run_id': run,
                'frame_id': frame,
                'risk_tcn': frame / 49,
                'failure_label': int(frame >= 40),
                'trans_error_m': 0.01 + 0.2 * int(frame >= 40),
            })
    table = pd.DataFrame(rows)
    simulated = simulate_policy(table, 0.5, 0.8, freeze_len=3, n_extra=5)
    assert 0 <= simulated.false_safe_rate <= 1
    assert 0 <= simulated.intervention_rate <= 1

    metrics = classification_metrics(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0.05, 0.25, 0.75, 0.95]),
        threshold=0.5,
    )
    assert metrics['f1'] == 1.0
    print('[OK] Synthetic SplatGuard smoke test passed.')


if __name__ == '__main__':
    main()

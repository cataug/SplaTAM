from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from .constants import FEATURES


class CausalConv1d(nn.Conv1d):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1):
        padding = (kernel_size - 1) * dilation
        super().__init__(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.trim = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = super().forward(x)
        if self.trim:
            y = y[..., :-self.trim]
        return y


class TemporalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dilation: int, dropout: float):
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, 3, dilation=dilation)
        self.conv2 = CausalConv1d(out_channels, out_channels, 3, dilation=dilation)
        self.norm1 = nn.GroupNorm(1, out_channels)
        self.norm2 = nn.GroupNorm(1, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        y = self.activation(self.norm1(self.conv1(x)))
        y = self.dropout(y)
        y = self.norm2(self.conv2(y))
        y = self.dropout(y)
        return self.activation(y + residual)


class TinyTCN(nn.Module):
    def __init__(self, n_features: int, channels: int = 64, levels: int = 3, dropout: float = 0.10):
        super().__init__()
        blocks = []
        in_channels = n_features
        for level in range(levels):
            blocks.append(TemporalBlock(in_channels, channels, dilation=2**level, dropout=dropout))
            in_channels = channels
        self.network = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input: [batch, time, feature]
        x = x.transpose(1, 2)
        return self.head(self.network(x)).squeeze(-1)


class WindowDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.from_numpy(x.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        return self.x[index], self.y[index]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _numeric_frame(df: pd.DataFrame, feature_names: list[str]) -> np.ndarray:
    return (
        df[feature_names]
        .apply(pd.to_numeric, errors='coerce')
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )


def make_windows(
    frame_df: pd.DataFrame,
    feature_names: list[str],
    window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[int] = []
    row_indices: list[int] = []
    for _, group in frame_df.groupby('run_id', sort=False):
        group = group.sort_values('frame_id')
        values = _numeric_frame(group, feature_names)
        labels = pd.to_numeric(group['failure_label'], errors='coerce').fillna(0).astype(int).to_numpy()
        indices = group.index.to_numpy()
        if len(group) == 0:
            continue
        for i in range(len(group)):
            start = max(0, i - window + 1)
            block = values[start:i + 1]
            if len(block) < window:
                pad = np.repeat(block[:1], window - len(block), axis=0)
                block = np.concatenate([pad, block], axis=0)
            xs.append(block)
            ys.append(int(labels[i]))
            row_indices.append(int(indices[i]))
    if not xs:
        return (
            np.empty((0, window, len(feature_names)), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )
    return np.stack(xs), np.asarray(ys, dtype=np.int64), np.asarray(row_indices, dtype=np.int64)


def fit_window_scaler(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = x_train.reshape(-1, x_train.shape[-1])
    mean = flat.mean(axis=0).astype(np.float32)
    scale = flat.std(axis=0).astype(np.float32)
    scale[scale < 1e-8] = 1.0
    return mean, scale


def standardize_windows(x: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return ((x - mean.reshape(1, 1, -1)) / scale.reshape(1, 1, -1)).astype(np.float32)


def _safe_auc(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return math.nan
    return float(roc_auc_score(y_true, probabilities))


def _safe_auprc(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    if y_true.sum() == 0:
        return math.nan
    return float(average_precision_score(y_true, probabilities))


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        mask = (probabilities >= lo) & (probabilities < hi if hi < 1.0 else probabilities <= hi)
        if not mask.any():
            continue
        confidence = probabilities[mask].mean()
        accuracy = y_true[mask].mean()
        ece += mask.sum() / n * abs(confidence - accuracy)
    return float(ece)


def classification_metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, predictions, average='binary', zero_division=0,
    )
    failures = y_true == 1
    false_safe = failures & (predictions == 0)
    normal = y_true == 0
    false_alarm = normal & (predictions == 1)
    return {
        'auroc': _safe_auc(y_true, probabilities),
        'auprc': _safe_auprc(y_true, probabilities),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, predictions)) if len(np.unique(y_true)) > 1 else math.nan,
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'brier': float(brier_score_loss(y_true, probabilities)),
        'ece': expected_calibration_error(y_true, probabilities),
        'false_safe_rate': float(false_safe.sum() / max(1, failures.sum())),
        'false_alarm_rate': float(false_alarm.sum() / max(1, normal.sum())),
        'positive_rate': float(y_true.mean()),
        'predicted_positive_rate': float(predictions.mean()),
        'threshold': float(threshold),
    }


def choose_threshold(y_true: np.ndarray, probabilities: np.ndarray, target_false_safe: float = 0.10) -> float:
    candidates = np.linspace(0.01, 0.99, 199)
    feasible = []
    for threshold in candidates:
        metrics = classification_metrics(y_true, probabilities, float(threshold))
        if metrics['false_safe_rate'] <= target_false_safe:
            feasible.append((metrics['false_alarm_rate'], -metrics['recall'], float(threshold)))
    if feasible:
        feasible.sort()
        return feasible[0][2]
    scores = []
    for threshold in candidates:
        metrics = classification_metrics(y_true, probabilities, float(threshold))
        scores.append((metrics['false_safe_rate'] + 0.25 * metrics['false_alarm_rate'], float(threshold)))
    return min(scores)[1]


@dataclass
class TCNTrainingResult:
    model_dir: Path
    validation_probabilities: np.ndarray
    validation_indices: np.ndarray
    threshold: float
    metrics: dict[str, float]


def train_tcn(
    frame_df: pd.DataFrame,
    model_dir: str | Path,
    feature_names: list[str] | None = None,
    window: int = 10,
    seed: int = 42,
    max_epochs: int = 30,
    batch_size: int = 256,
    channels: int = 64,
    levels: int = 3,
    dropout: float = 0.10,
) -> TCNTrainingResult:
    feature_names = list(feature_names or FEATURES)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    train_df = frame_df[frame_df['split'] == 'train'].copy()
    val_df = frame_df[frame_df['split'] == 'validation'].copy()
    if train_df.empty or val_df.empty:
        raise RuntimeError('Training and validation rows are required.')

    x_train, y_train, _ = make_windows(train_df, feature_names, window)
    x_val, y_val, val_indices = make_windows(val_df, feature_names, window)
    mean, scale = fit_window_scaler(x_train)
    x_train = standardize_windows(x_train, mean, scale)
    x_val = standardize_windows(x_val, mean, scale)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = TinyTCN(len(feature_names), channels=channels, levels=levels, dropout=dropout).to(device)
    positive = max(1, int(y_train.sum()))
    negative = max(1, int(len(y_train) - y_train.sum()))
    pos_weight = torch.tensor([negative / positive], device=device, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    train_loader = DataLoader(WindowDataset(x_train, y_train), batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(WindowDataset(x_val, y_val), batch_size=batch_size, shuffle=False, num_workers=0)

    best_state = None
    best_auprc = -math.inf
    patience = 6
    remaining_patience = patience
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_probs = []
        val_targets = []
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb.to(device))
                val_probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
                val_targets.extend(yb.numpy().tolist())
        val_probs_arr = np.asarray(val_probs, dtype=float)
        val_targets_arr = np.asarray(val_targets, dtype=int)
        val_auprc = _safe_auprc(val_targets_arr, val_probs_arr)
        score = -1.0 if math.isnan(val_auprc) else val_auprc
        history.append({
            'epoch': epoch,
            'train_loss': float(np.mean(train_losses)) if train_losses else math.nan,
            'val_auprc': val_auprc,
            'val_auroc': _safe_auc(val_targets_arr, val_probs_arr),
        })
        print(f'[TCN] epoch={epoch:02d} train_loss={history[-1]["train_loss"]:.5f} val_auprc={val_auprc:.5f}')
        if score > best_auprc + 1e-5:
            best_auprc = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            remaining_patience = patience
        else:
            remaining_patience -= 1
            if remaining_patience <= 0:
                break

    if best_state is None:
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.to(device).eval()

    with torch.no_grad():
        val_logits = model(torch.from_numpy(x_val).to(device))
        val_raw = torch.sigmoid(val_logits).cpu().numpy()

    isotonic = IsotonicRegression(out_of_bounds='clip')
    if len(np.unique(y_val)) >= 2 and len(np.unique(val_raw)) >= 2:
        isotonic.fit(val_raw, y_val)
        val_calibrated = isotonic.predict(val_raw)
        joblib.dump(isotonic, model_dir / 'isotonic.joblib')
    else:
        val_calibrated = val_raw

    threshold = choose_threshold(y_val, val_calibrated, target_false_safe=0.10)
    metrics = classification_metrics(y_val, val_calibrated, threshold)
    torch.save(best_state, model_dir / 'model.pt')
    np.savez(model_dir / 'scaler.npz', mean=mean, scale=scale)
    metadata = {
        'feature_names': feature_names,
        'window': int(window),
        'channels': int(channels),
        'levels': int(levels),
        'dropout': float(dropout),
        'seed': int(seed),
        'threshold': float(threshold),
        'validation_metrics': metrics,
    }
    (model_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    pd.DataFrame(history).to_csv(model_dir / 'training_history.csv', index=False)
    return TCNTrainingResult(model_dir, val_calibrated, val_indices, threshold, metrics)


def predict_tcn(frame_df: pd.DataFrame, model_dir: str | Path) -> pd.Series:
    model_dir = Path(model_dir)
    metadata = json.loads((model_dir / 'metadata.json').read_text(encoding='utf-8'))
    feature_names = list(metadata['feature_names'])
    window = int(metadata['window'])
    x, _, indices = make_windows(frame_df, feature_names, window)
    scaler = np.load(model_dir / 'scaler.npz')
    x = standardize_windows(x, scaler['mean'], scaler['scale'])
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = TinyTCN(
        len(feature_names),
        channels=int(metadata.get('channels', 64)),
        levels=int(metadata.get('levels', 3)),
        dropout=float(metadata.get('dropout', 0.10)),
    ).to(device)
    model.load_state_dict(torch.load(model_dir / 'model.pt', map_location=device))
    model.eval()
    probabilities = []
    loader = DataLoader(WindowDataset(x, np.zeros(len(x))), batch_size=512, shuffle=False)
    with torch.no_grad():
        for xb, _ in loader:
            probabilities.extend(torch.sigmoid(model(xb.to(device))).cpu().numpy().tolist())
    probabilities = np.asarray(probabilities, dtype=float)
    calibration_path = model_dir / 'isotonic.joblib'
    if calibration_path.exists():
        calibrator = joblib.load(calibration_path)
        probabilities = calibrator.predict(probabilities)
    return pd.Series(probabilities, index=indices, dtype=float)


def train_tabular_baselines(
    frame_df: pd.DataFrame,
    output_dir: str | Path,
    feature_names: list[str] | None = None,
) -> pd.DataFrame:
    feature_names = list(feature_names or FEATURES)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train = frame_df[frame_df['split'] == 'train']
    validation = frame_df[frame_df['split'] == 'validation']
    test = frame_df[frame_df['split'].isin(['test', 'extra'])]
    x_train = _numeric_frame(train, feature_names)
    y_train = train['failure_label'].astype(int).to_numpy()
    x_val = _numeric_frame(validation, feature_names)
    y_val = validation['failure_label'].astype(int).to_numpy()
    scaler = StandardScaler().fit(x_train)

    models = {
        'logistic': LogisticRegression(max_iter=1000, class_weight='balanced', n_jobs=1),
    }
    try:
        from xgboost import XGBClassifier
        models['xgboost'] = XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            objective='binary:logistic',
            eval_metric='logloss',
            n_jobs=4,
            random_state=42,
        )
    except Exception as exc:
        print(f'[WARN] XGBoost unavailable: {exc}')

    rows = []
    for name, model in models.items():
        x_train_model = scaler.transform(x_train) if name == 'logistic' else x_train
        x_val_model = scaler.transform(x_val) if name == 'logistic' else x_val
        model.fit(x_train_model, y_train)
        val_raw = model.predict_proba(x_val_model)[:, 1]
        calibrator = IsotonicRegression(out_of_bounds='clip')
        if len(np.unique(y_val)) >= 2 and len(np.unique(val_raw)) >= 2:
            calibrator.fit(val_raw, y_val)
            val_prob = calibrator.predict(val_raw)
        else:
            val_prob = val_raw
        threshold = choose_threshold(y_val, val_prob, target_false_safe=0.10)
        artifact = {'model': model, 'scaler': scaler if name == 'logistic' else None, 'calibrator': calibrator, 'threshold': threshold, 'features': feature_names}
        joblib.dump(artifact, output_dir / f'{name}.joblib')
        for split_name, split_df in [('validation', validation), ('test', test)]:
            x_split = _numeric_frame(split_df, feature_names)
            if name == 'logistic':
                x_split = scaler.transform(x_split)
            probability = model.predict_proba(x_split)[:, 1]
            if hasattr(calibrator, 'X_thresholds_'):
                probability = calibrator.predict(probability)
            metrics = classification_metrics(split_df['failure_label'].astype(int).to_numpy(), probability, threshold)
            rows.append({'model': name, 'split': split_name, **metrics})
    result = pd.DataFrame(rows)
    result.to_csv(output_dir / 'tabular_metrics.csv', index=False)
    return result

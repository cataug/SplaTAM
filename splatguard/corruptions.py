from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class CorruptionSpec:
    name: str = 'clean'
    severity: int = 0
    seed: int = 42


def _make_generator(device: torch.device, seed: int) -> torch.Generator:
    try:
        generator = torch.Generator(device=device)
    except TypeError:
        generator = torch.Generator()
    generator.manual_seed(int(seed) & 0x7FFFFFFF)
    return generator


def _motion_kernel(length: int, orientation: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    length = max(3, int(length) | 1)
    kernel = torch.zeros((length, length), device=device, dtype=dtype)
    mid = length // 2
    if orientation == 0:
        kernel[mid, :] = 1.0
    elif orientation == 1:
        kernel[:, mid] = 1.0
    elif orientation == 2:
        idx = torch.arange(length, device=device)
        kernel[idx, idx] = 1.0
    else:
        idx = torch.arange(length, device=device)
        kernel[idx, length - 1 - idx] = 1.0
    return kernel / kernel.sum().clamp_min(1.0)


def motion_blur(color: torch.Tensor, severity: int, frame_idx: int) -> torch.Tensor:
    lengths = {1: 5, 2: 9, 3: 15}
    length = lengths.get(int(severity), 5)
    orientation = (frame_idx // 7) % 4
    x = color.permute(2, 0, 1).unsqueeze(0)
    kernel = _motion_kernel(length, orientation, x.device, x.dtype)
    weight = kernel.expand(3, 1, length, length)
    pad = length // 2
    x = F.pad(x, (pad, pad, pad, pad), mode='reflect')
    y = F.conv2d(x, weight, groups=3)
    return y.squeeze(0).permute(1, 2, 0).clamp(0.0, 255.0)


def depth_noise(depth: torch.Tensor, severity: int, seed: int) -> torch.Tensor:
    relative_sigma = {1: 0.005, 2: 0.015, 3: 0.035}.get(int(severity), 0.005)
    absolute_sigma = {1: 0.002, 2: 0.006, 3: 0.015}.get(int(severity), 0.002)
    generator = _make_generator(depth.device, seed)
    noise = torch.randn(depth.shape, generator=generator, device=depth.device, dtype=depth.dtype)
    sigma = depth.abs() * relative_sigma + absolute_sigma
    valid = depth > 0
    out = torch.where(valid, depth + noise * sigma, depth)
    return torch.where(valid, out.clamp_min(1e-4), out)


def missing_depth(depth: torch.Tensor, severity: int, seed: int) -> torch.Tensor:
    dropout = {1: 0.08, 2: 0.20, 3: 0.38}.get(int(severity), 0.08)
    holes = {1: 2, 2: 5, 3: 9}.get(int(severity), 2)
    generator = _make_generator(depth.device, seed)
    keep = torch.rand(depth.shape, generator=generator, device=depth.device, dtype=depth.dtype) > dropout
    out = depth * keep
    h, w = int(depth.shape[0]), int(depth.shape[1])
    for _ in range(holes):
        min_h = max(4, h // 30)
        max_h = max(min_h + 1, h // 7)
        min_w = max(4, w // 30)
        max_w = max(min_w + 1, w // 7)
        hh = int(torch.randint(min_h, max_h, (1,), generator=generator, device=depth.device).item())
        ww = int(torch.randint(min_w, max_w, (1,), generator=generator, device=depth.device).item())
        y0 = int(torch.randint(0, max(1, h - hh + 1), (1,), generator=generator, device=depth.device).item())
        x0 = int(torch.randint(0, max(1, w - ww + 1), (1,), generator=generator, device=depth.device).item())
        out[y0:y0 + hh, x0:x0 + ww, :] = 0
    return out


def apply_corruption(
    color: torch.Tensor,
    depth: torch.Tensor,
    spec: CorruptionSpec,
    frame_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    name = spec.name.lower()
    severity = int(spec.severity)
    if name == 'clean' or severity <= 0:
        return color, depth
    frame_seed = int(spec.seed + frame_idx * 1009 + severity * 9176)
    if name == 'motion_blur':
        return motion_blur(color, severity, frame_idx), depth
    if name == 'depth_noise':
        return color, depth_noise(depth, severity, frame_seed)
    if name == 'missing_depth':
        return color, missing_depth(depth, severity, frame_seed)
    if name == 'rgb_depth_desync':
        return color, depth
    raise ValueError(f'Unsupported corruption: {spec.name}')


class CorruptedDataset:
    """Transparent wrapper around a SplaTAM dataset.

    Corruptions are applied after the native loader has resized the RGB-D data,
    so no additional data are written to disk. RGB-depth desynchronization is
    implemented by replacing the current depth with a shifted depth frame.
    """

    def __init__(self, base: Any, config: dict, role: str = 'main') -> None:
        self.base = base
        sg = config.get('splatguard', {})
        self.spec = CorruptionSpec(
            name=str(sg.get('corruption', 'clean')),
            severity=int(sg.get('severity', 0)),
            seed=int(sg.get('corruption_seed', config.get('seed', 42))),
        )
        self.role = role

    def __len__(self) -> int:
        return len(self.base)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)

    def __getitem__(self, index: int):
        item = self.base[index]
        if len(item) < 4:
            raise RuntimeError('Unexpected SplaTAM dataset item format.')
        color, depth, intrinsics, pose, *rest = item
        if self.spec.name == 'rgb_depth_desync' and self.spec.severity > 0:
            shifts = {1: 1, 2: 3, 3: 7}
            shift = shifts.get(self.spec.severity, 1)
            shifted_index = min(len(self.base) - 1, max(0, index + shift))
            shifted_item = self.base[shifted_index]
            shifted_depth = shifted_item[1]
            color_out, depth_out = color, shifted_depth
        else:
            color_out, depth_out = apply_corruption(color, depth, self.spec, index)
        return (color_out, depth_out, intrinsics, pose, *rest)


def wrap_dataset(dataset: Any, config: dict, role: str = 'main') -> Any:
    sg = config.get('splatguard', {})
    if not sg.get('enabled', False):
        return dataset
    return CorruptedDataset(dataset, config=config, role=role)

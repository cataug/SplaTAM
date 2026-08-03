"""Pure-PyTorch geometry helpers used by SplaTAM.

This module intentionally avoids optional geometry/binary packages.  SplaTAM's
Replica/TUM loaders and evaluation code require ``relative_transformation``;
the additional helpers retain the small GradSLAM-compatible API commonly used
by dataset utilities.
"""

from __future__ import annotations

from typing import Tuple

import torch


def _require_tensor(value: torch.Tensor, name: str) -> None:
    if not torch.is_tensor(value):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value)!r}")


def _require_matrix(value: torch.Tensor, name: str, rows: int, cols: int) -> None:
    _require_tensor(value, name)
    if value.ndim < 2 or value.shape[-2:] != (rows, cols):
        raise ValueError(
            f"{name} must end in shape ({rows}, {cols}), got {tuple(value.shape)}"
        )


def homogenize_points(points: torch.Tensor) -> torch.Tensor:
    """Append a homogeneous coordinate of one to points (..., N, D)."""
    _require_tensor(points, "points")
    if points.ndim < 2:
        raise ValueError(f"points must have at least 2 dimensions, got {points.ndim}")
    ones = torch.ones_like(points[..., :1])
    return torch.cat((points, ones), dim=-1)


def unhomogenize_points(points: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Convert homogeneous points (..., N, D+1) to Euclidean coordinates."""
    _require_tensor(points, "points")
    if points.ndim < 2 or points.shape[-1] < 2:
        raise ValueError(f"invalid homogeneous point shape: {tuple(points.shape)}")
    scale = points[..., -1:]
    safe = torch.where(scale.abs() > eps, scale, torch.ones_like(scale))
    return points[..., :-1] / safe


def compose_transformations(
    trans_01: torch.Tensor,
    trans_12: torch.Tensor,
) -> torch.Tensor:
    """Compose homogeneous transforms using batch-aware matrix multiplication."""
    _require_matrix(trans_01, "trans_01", 4, 4)
    _require_matrix(trans_12, "trans_12", 4, 4)
    return torch.matmul(trans_01, trans_12)


def inverse_transformation(transform: torch.Tensor) -> torch.Tensor:
    """Invert rigid SE(3) transforms without LAPACK or external geometry code."""
    _require_matrix(transform, "transform", 4, 4)

    rotation = transform[..., :3, :3]
    translation = transform[..., :3, 3:4]
    rotation_t = rotation.transpose(-1, -2)

    result = torch.zeros_like(transform)
    result[..., :3, :3] = rotation_t
    result[..., :3, 3:4] = -torch.matmul(rotation_t, translation)
    result[..., 3, 3] = 1
    return result


def relative_transformation(
    trans_01: torch.Tensor,
    trans_02: torch.Tensor,
    orthogonal_rotations: bool = False,
) -> torch.Tensor:
    """Return the transform from frame 1 to frame 2.

    Camera poses used by Replica and TUM are rigid SE(3) matrices, so the stable
    closed-form rigid inverse is valid for both values of ``orthogonal_rotations``.
    """
    del orthogonal_rotations
    return compose_transformations(inverse_transformation(trans_01), trans_02)


def transform_pts_3d(points_b: torch.Tensor, transform: torch.Tensor) -> torch.Tensor:
    """Apply a homogeneous 4x4 transform to 3-D points (..., N, 3)."""
    _require_tensor(points_b, "points_b")
    _require_matrix(transform, "transform", 4, 4)
    if points_b.shape[-1] != 3:
        raise ValueError(f"points_b must end in 3 coordinates, got {tuple(points_b.shape)}")

    points_h = homogenize_points(points_b)
    transformed_h = torch.matmul(transform.unsqueeze(-3), points_h.unsqueeze(-1)).squeeze(-1)
    return unhomogenize_points(transformed_h)


def transform_pts_nd_KF(points: torch.Tensor, transform: torch.Tensor) -> torch.Tensor:
    """Backward-compatible alias for batched 3-D point transformation."""
    return transform_pts_3d(points, transform)


def inverse_intrinsics(intrinsics: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Analytically invert pinhole intrinsics matrices (..., 3, 3)."""
    _require_matrix(intrinsics, "intrinsics", 3, 3)

    fx = intrinsics[..., 0, 0]
    fy = intrinsics[..., 1, 1]
    cx = intrinsics[..., 0, 2]
    cy = intrinsics[..., 1, 2]

    if torch.any(fx.abs() <= eps) or torch.any(fy.abs() <= eps):
        raise ValueError("intrinsics contain a near-zero focal length")

    result = torch.zeros_like(intrinsics)
    result[..., 0, 0] = 1.0 / fx
    result[..., 1, 1] = 1.0 / fy
    result[..., 0, 2] = -cx / fx
    result[..., 1, 2] = -cy / fy
    result[..., 2, 2] = 1.0
    return result


def normalize_pixel_coords(
    pixel_coords: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    """Map pixel coordinates to the [-1, 1] range used by grid sampling."""
    _require_tensor(pixel_coords, "pixel_coords")
    if pixel_coords.shape[-1] != 2:
        raise ValueError("pixel_coords must end in (x, y)")
    x = pixel_coords[..., 0]
    y = pixel_coords[..., 1]
    x = 2.0 * x / max(width - 1, 1) - 1.0
    y = 2.0 * y / max(height - 1, 1) - 1.0
    return torch.stack((x, y), dim=-1)


def unnormalize_pixel_coords(
    pixel_coords: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    """Map normalized [-1, 1] coordinates back to image pixels."""
    _require_tensor(pixel_coords, "pixel_coords")
    if pixel_coords.shape[-1] != 2:
        raise ValueError("pixel_coords must end in (x, y)")
    x = (pixel_coords[..., 0] + 1.0) * max(width - 1, 1) / 2.0
    y = (pixel_coords[..., 1] + 1.0) * max(height - 1, 1) / 2.0
    return torch.stack((x, y), dim=-1)


__all__ = [
    "homogenize_points",
    "unhomogenize_points",
    "compose_transformations",
    "inverse_transformation",
    "relative_transformation",
    "transform_pts_3d",
    "transform_pts_nd_KF",
    "inverse_intrinsics",
    "normalize_pixel_coords",
    "unnormalize_pixel_coords",
]

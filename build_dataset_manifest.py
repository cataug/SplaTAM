from __future__ import annotations

import bisect
import csv
import json
import math
import re
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

ROOT = Path("/home/tahiti/SplaTAM")
DATA_ROOT = ROOT / "data"
OUT_ROOT = ROOT / "manifests"

REPLICA_ROOT = DATA_ROOT / "Replica"
TUM_ROOT = DATA_ROOT / "TUM_RGBD"
PERTURB_ROOT = ROOT / "external" / "SLAM-under-Perturbation"

OUT_ROOT.mkdir(parents=True, exist_ok=True)

FRAME_COLUMNS = [
    "dataset",
    "sequence",
    "split",
    "selected",
    "frame_id",
    "timestamp",
    "rgb_path",
    "depth_path",
    "rgb_exists",
    "depth_exists",
    "pose_available",
    "pose_source",
    "pose_timestamp",
    "tx",
    "ty",
    "tz",
    "qx",
    "qy",
    "qz",
    "qw",
    "corruption",
    "severity",
    "source_sequence",
]

SEQUENCE_COLUMNS = [
    "dataset",
    "sequence",
    "split",
    "selected",
    "sequence_path",
    "rgb_count",
    "depth_count",
    "paired_count",
    "pose_count",
    "unmatched_rgb",
    "unmatched_depth",
    "ground_truth_file",
    "status",
    "notes",
]


def relpath(path: Optional[Path]) -> str:
    if path is None:
        return ""
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def numeric_id(path: Path) -> Optional[int]:
    matches = re.findall(r"\d+", path.stem)
    return int(matches[-1]) if matches else None


def read_nonempty_lines(path: Path) -> list[str]:
    if not path.exists():
        return []

    lines = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if line and not line.startswith("#"):
                lines.append(line)
    return lines


def rotation_matrix_to_quaternion(r: list[list[float]]) -> tuple[float, float, float, float]:
    trace = r[0][0] + r[1][1] + r[2][2]

    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r[2][1] - r[1][2]) / s
        qy = (r[0][2] - r[2][0]) / s
        qz = (r[1][0] - r[0][1]) / s
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = math.sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2.0
        qw = (r[2][1] - r[1][2]) / s
        qx = 0.25 * s
        qy = (r[0][1] + r[1][0]) / s
        qz = (r[0][2] + r[2][0]) / s
    elif r[1][1] > r[2][2]:
        s = math.sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2.0
        qw = (r[0][2] - r[2][0]) / s
        qx = (r[0][1] + r[1][0]) / s
        qy = 0.25 * s
        qz = (r[1][2] + r[2][1]) / s
    else:
        s = math.sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2.0
        qw = (r[1][0] - r[0][1]) / s
        qx = (r[0][2] + r[2][0]) / s
        qy = (r[1][2] + r[2][1]) / s
        qz = 0.25 * s

    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm == 0:
        return 0.0, 0.0, 0.0, 1.0

    return qx / norm, qy / norm, qz / norm, qw / norm


def parse_replica_poses(path: Path) -> list[dict]:
    poses = []

    for line in read_nonempty_lines(path):
        try:
            values = [float(value) for value in line.split()]
        except ValueError:
            continue

        if len(values) != 16:
            continue

        matrix = [values[i : i + 4] for i in range(0, 16, 4)]
        rotation = [row[:3] for row in matrix[:3]]
        qx, qy, qz, qw = rotation_matrix_to_quaternion(rotation)

        poses.append(
            {
                "tx": matrix[0][3],
                "ty": matrix[1][3],
                "tz": matrix[2][3],
                "qx": qx,
                "qy": qy,
                "qz": qz,
                "qw": qw,
            }
        )

    return poses


def replica_split(sequence: str) -> tuple[str, int]:
    mapping = {
        "room0": ("train", 1),
        "office0": ("train", 1),
        "room1": ("validation", 1),
        "office1": ("test", 1),
    }
    return mapping.get(sequence, ("extra", 0))


def build_replica_manifest() -> tuple[list[dict], list[dict]]:
    frame_rows = []
    sequence_rows = []

    if not REPLICA_ROOT.exists():
        return frame_rows, sequence_rows

    sequence_dirs = sorted(
        path
        for path in REPLICA_ROOT.iterdir()
        if path.is_dir() and (path / "results").is_dir()
    )

    for sequence_dir in sequence_dirs:
        sequence = sequence_dir.name
        results_dir = sequence_dir / "results"
        split, selected = replica_split(sequence)

        rgb_files = [
            path
            for path in results_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            and path.stem.lower().startswith("frame")
        ]

        depth_files = [
            path
            for path in results_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in {".png", ".exr", ".tiff", ".tif"}
            and path.stem.lower().startswith("depth")
        ]

        rgb_map = {
            frame_id: path
            for path in rgb_files
            if (frame_id := numeric_id(path)) is not None
        }
        depth_map = {
            frame_id: path
            for path in depth_files
            if (frame_id := numeric_id(path)) is not None
        }

        trajectory_file = sequence_dir / "traj.txt"
        poses = parse_replica_poses(trajectory_file)

        paired_ids = sorted(set(rgb_map) & set(depth_map))
        pose_count = 0

        for frame_id in paired_ids:
            pose = poses[frame_id] if frame_id < len(poses) else None
            pose_count += int(pose is not None)

            frame_rows.append(
                {
                    "dataset": "Replica",
                    "sequence": sequence,
                    "split": split,
                    "selected": selected,
                    "frame_id": frame_id,
                    "timestamp": "",
                    "rgb_path": relpath(rgb_map[frame_id]),
                    "depth_path": relpath(depth_map[frame_id]),
                    "rgb_exists": 1,
                    "depth_exists": 1,
                    "pose_available": int(pose is not None),
                    "pose_source": relpath(trajectory_file) if pose else "",
                    "pose_timestamp": "",
                    "tx": pose["tx"] if pose else "",
                    "ty": pose["ty"] if pose else "",
                    "tz": pose["tz"] if pose else "",
                    "qx": pose["qx"] if pose else "",
                    "qy": pose["qy"] if pose else "",
                    "qz": pose["qz"] if pose else "",
                    "qw": pose["qw"] if pose else "",
                    "corruption": "clean",
                    "severity": 0,
                    "source_sequence": sequence,
                }
            )

        status = "ok"
        notes = []

        if not rgb_map:
            status = "incomplete"
            notes.append("no RGB frames")
        if not depth_map:
            status = "incomplete"
            notes.append("no depth frames")
        if not trajectory_file.exists():
            status = "incomplete"
            notes.append("traj.txt missing")
        if len(paired_ids) != len(rgb_map) or len(paired_ids) != len(depth_map):
            notes.append("RGB/depth counts differ")
        if pose_count != len(paired_ids):
            notes.append("some paired frames lack poses")

        sequence_rows.append(
            {
                "dataset": "Replica",
                "sequence": sequence,
                "split": split,
                "selected": selected,
                "sequence_path": relpath(sequence_dir),
                "rgb_count": len(rgb_map),
                "depth_count": len(depth_map),
                "paired_count": len(paired_ids),
                "pose_count": pose_count,
                "unmatched_rgb": len(set(rgb_map) - set(depth_map)),
                "unmatched_depth": len(set(depth_map) - set(rgb_map)),
                "ground_truth_file": relpath(trajectory_file)
                if trajectory_file.exists()
                else "",
                "status": status,
                "notes": "; ".join(notes),
            }
        )

    return frame_rows, sequence_rows


def parse_tum_index(path: Path) -> list[tuple[float, Path]]:
    rows = []

    for line in read_nonempty_lines(path):
        parts = line.split()
        if len(parts) < 2:
            continue

        try:
            timestamp = float(parts[0])
        except ValueError:
            continue

        rows.append((timestamp, path.parent / parts[1]))

    return sorted(rows, key=lambda item: item[0])


def parse_tum_groundtruth(path: Path) -> list[tuple[float, dict]]:
    rows = []

    for line in read_nonempty_lines(path):
        parts = line.split()
        if len(parts) < 8:
            continue

        try:
            values = [float(value) for value in parts[:8]]
        except ValueError:
            continue

        timestamp, tx, ty, tz, qx, qy, qz, qw = values
        rows.append(
            (
                timestamp,
                {
                    "tx": tx,
                    "ty": ty,
                    "tz": tz,
                    "qx": qx,
                    "qy": qy,
                    "qz": qz,
                    "qw": qw,
                },
            )
        )

    return sorted(rows, key=lambda item: item[0])


def nearest_index(
    timestamps: list[float],
    target: float,
    max_difference: float,
    used: Optional[set[int]] = None,
) -> Optional[int]:
    if not timestamps:
        return None

    position = bisect.bisect_left(timestamps, target)
    candidates = []

    for index in (position - 1, position, position + 1):
        if 0 <= index < len(timestamps):
            if used is None or index not in used:
                candidates.append(index)

    if not candidates:
        return None

    best = min(candidates, key=lambda index: abs(timestamps[index] - target))

    if abs(timestamps[best] - target) > max_difference:
        return None

    return best


def tum_split(sequence: str) -> tuple[str, int]:
    mapping = {
        "rgbd_dataset_freiburg1_desk": ("train", 1),
        "rgbd_dataset_freiburg1_room": ("validation", 1),
        "rgbd_dataset_freiburg2_360_kidnap": ("test", 1),
        "rgbd_dataset_freiburg2_desk_with_person": ("test", 1),
    }
    return mapping.get(sequence, ("extra", 0))


def build_tum_manifest() -> tuple[list[dict], list[dict]]:
    frame_rows = []
    sequence_rows = []

    if not TUM_ROOT.exists():
        return frame_rows, sequence_rows

    sequence_dirs = sorted(
        path
        for path in TUM_ROOT.glob("rgbd_dataset_*")
        if path.is_dir()
    )

    for sequence_dir in sequence_dirs:
        sequence = sequence_dir.name
        split, selected = tum_split(sequence)

        rgb_index_file = sequence_dir / "rgb.txt"
        depth_index_file = sequence_dir / "depth.txt"
        groundtruth_file = sequence_dir / "groundtruth.txt"

        rgb_rows = parse_tum_index(rgb_index_file)
        depth_rows = parse_tum_index(depth_index_file)
        pose_rows = parse_tum_groundtruth(groundtruth_file)

        depth_timestamps = [timestamp for timestamp, _ in depth_rows]
        pose_timestamps = [timestamp for timestamp, _ in pose_rows]

        used_depth = set()
        paired_count = 0
        pose_count = 0

        for frame_id, (rgb_timestamp, rgb_path) in enumerate(rgb_rows):
            depth_index = nearest_index(
                depth_timestamps,
                rgb_timestamp,
                max_difference=0.05,
                used=used_depth,
            )

            if depth_index is None:
                continue

            used_depth.add(depth_index)
            depth_timestamp, depth_path = depth_rows[depth_index]

            pose_index = nearest_index(
                pose_timestamps,
                rgb_timestamp,
                max_difference=0.10,
            )

            pose = pose_rows[pose_index][1] if pose_index is not None else None
            pose_timestamp = (
                pose_rows[pose_index][0] if pose_index is not None else ""
            )

            paired_count += 1
            pose_count += int(pose is not None)

            frame_rows.append(
                {
                    "dataset": "TUM_RGBD",
                    "sequence": sequence,
                    "split": split,
                    "selected": selected,
                    "frame_id": frame_id,
                    "timestamp": f"{rgb_timestamp:.6f}",
                    "rgb_path": relpath(rgb_path),
                    "depth_path": relpath(depth_path),
                    "rgb_exists": int(rgb_path.exists()),
                    "depth_exists": int(depth_path.exists()),
                    "pose_available": int(pose is not None),
                    "pose_source": relpath(groundtruth_file) if pose else "",
                    "pose_timestamp": (
                        f"{pose_timestamp:.6f}" if pose_timestamp != "" else ""
                    ),
                    "tx": pose["tx"] if pose else "",
                    "ty": pose["ty"] if pose else "",
                    "tz": pose["tz"] if pose else "",
                    "qx": pose["qx"] if pose else "",
                    "qy": pose["qy"] if pose else "",
                    "qz": pose["qz"] if pose else "",
                    "qw": pose["qw"] if pose else "",
                    "corruption": "clean",
                    "severity": 0,
                    "source_sequence": sequence,
                }
            )

        status = "ok"
        notes = []

        if not rgb_index_file.exists():
            status = "incomplete"
            notes.append("rgb.txt missing")
        if not depth_index_file.exists():
            status = "incomplete"
            notes.append("depth.txt missing")
        if not groundtruth_file.exists():
            status = "incomplete"
            notes.append("groundtruth.txt missing")
        if paired_count < len(rgb_rows):
            notes.append(f"{len(rgb_rows) - paired_count} RGB frames unmatched")
        if pose_count < paired_count:
            notes.append(f"{paired_count - pose_count} paired frames lack poses")

        sequence_rows.append(
            {
                "dataset": "TUM_RGBD",
                "sequence": sequence,
                "split": split,
                "selected": selected,
                "sequence_path": relpath(sequence_dir),
                "rgb_count": len(rgb_rows),
                "depth_count": len(depth_rows),
                "paired_count": paired_count,
                "pose_count": pose_count,
                "unmatched_rgb": len(rgb_rows) - paired_count,
                "unmatched_depth": len(depth_rows) - len(used_depth),
                "ground_truth_file": relpath(groundtruth_file)
                if groundtruth_file.exists()
                else "",
                "status": status,
                "notes": "; ".join(notes),
            }
        )

    return frame_rows, sequence_rows


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def git_value(*args: str) -> str:
    if not (PERTURB_ROOT / ".git").exists():
        return ""

    try:
        return subprocess.check_output(
            ["git", "-C", str(PERTURB_ROOT), *args],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except subprocess.SubprocessError:
        return ""


replica_frames, replica_sequences = build_replica_manifest()
tum_frames, tum_sequences = build_tum_manifest()

frame_rows = replica_frames + tum_frames
sequence_rows = replica_sequences + tum_sequences

frame_rows.sort(
    key=lambda row: (
        row["dataset"],
        row["sequence"],
        int(row["frame_id"]),
    )
)
sequence_rows.sort(key=lambda row: (row["dataset"], row["sequence"]))

write_csv(
    OUT_ROOT / "frame_manifest.csv",
    frame_rows,
    FRAME_COLUMNS,
)
write_csv(
    OUT_ROOT / "sequence_manifest.csv",
    sequence_rows,
    SEQUENCE_COLUMNS,
)

summary = defaultdict(
    lambda: {
        "sequences": 0,
        "selected_sequences": 0,
        "rgb_frames": 0,
        "depth_frames": 0,
        "paired_frames": 0,
        "frames_with_pose": 0,
    }
)

for row in sequence_rows:
    key = (row["dataset"], row["split"])
    summary[key]["sequences"] += 1
    summary[key]["selected_sequences"] += int(row["selected"])
    summary[key]["rgb_frames"] += int(row["rgb_count"])
    summary[key]["depth_frames"] += int(row["depth_count"])
    summary[key]["paired_frames"] += int(row["paired_count"])
    summary[key]["frames_with_pose"] += int(row["pose_count"])

summary_rows = []
for (dataset, split), values in sorted(summary.items()):
    summary_rows.append(
        {
            "dataset": dataset,
            "split": split,
            **values,
        }
    )

write_csv(
    OUT_ROOT / "manifest_summary.csv",
    summary_rows,
    [
        "dataset",
        "split",
        "sequences",
        "selected_sequences",
        "rgb_frames",
        "depth_frames",
        "paired_frames",
        "frames_with_pose",
    ],
)

duplicate_keys = Counter(
    (
        row["dataset"],
        row["sequence"],
        str(row["frame_id"]),
    )
    for row in frame_rows
)

missing_rgb = sum(not (ROOT / row["rgb_path"]).exists() for row in frame_rows)
missing_depth = sum(not (ROOT / row["depth_path"]).exists() for row in frame_rows)
missing_pose = sum(int(row["pose_available"]) == 0 for row in frame_rows)
duplicate_count = sum(count - 1 for count in duplicate_keys.values() if count > 1)

validation_rows = [
    {
        "check": "at_least_one_sequence",
        "value": len(sequence_rows),
        "status": "PASS" if sequence_rows else "FAIL",
    },
    {
        "check": "at_least_one_frame_pair",
        "value": len(frame_rows),
        "status": "PASS" if frame_rows else "FAIL",
    },
    {
        "check": "missing_rgb_files",
        "value": missing_rgb,
        "status": "PASS" if missing_rgb == 0 else "FAIL",
    },
    {
        "check": "missing_depth_files",
        "value": missing_depth,
        "status": "PASS" if missing_depth == 0 else "FAIL",
    },
    {
        "check": "frames_without_pose",
        "value": missing_pose,
        "status": "PASS" if missing_pose == 0 else "WARN",
    },
    {
        "check": "duplicate_frame_keys",
        "value": duplicate_count,
        "status": "PASS" if duplicate_count == 0 else "FAIL",
    },
    {
        "check": "all_selected_sequences_available",
        "value": sum(
            int(row["selected"]) and row["status"] != "ok"
            for row in sequence_rows
        ),
        "status": (
            "PASS"
            if all(
                not int(row["selected"]) or row["status"] == "ok"
                for row in sequence_rows
            )
            else "FAIL"
        ),
    },
]

write_csv(
    OUT_ROOT / "validation_report.csv",
    validation_rows,
    ["check", "value", "status"],
)

metadata = {
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "project_root": str(ROOT),
    "data_root": str(DATA_ROOT),
    "frame_manifest_rows": len(frame_rows),
    "sequence_manifest_rows": len(sequence_rows),
    "datasets": sorted({row["dataset"] for row in sequence_rows}),
    "pairing": {
        "Replica": "matched by numeric frame index",
        "TUM_RGBD": {
            "rgb_depth_max_time_difference_seconds": 0.05,
            "pose_max_time_difference_seconds": 0.10,
        },
    },
    "recommended_split": {
        "train": [
            "Replica/room0",
            "Replica/office0",
            "TUM_RGBD/rgbd_dataset_freiburg1_desk",
        ],
        "validation": [
            "Replica/room1",
            "TUM_RGBD/rgbd_dataset_freiburg1_room",
        ],
        "test": [
            "Replica/office1",
            "TUM_RGBD/rgbd_dataset_freiburg2_360_kidnap",
            "TUM_RGBD/rgbd_dataset_freiburg2_desk_with_person",
        ],
    },
    "perturbation_repository": {
        "path": relpath(PERTURB_ROOT),
        "commit": git_value("rev-parse", "--short", "HEAD"),
        "commit_date": git_value("show", "-s", "--format=%cs", "HEAD"),
        "commit_title": git_value("show", "-s", "--format=%s", "HEAD"),
        "remote": git_value("remote", "get-url", "origin"),
    },
}

with (OUT_ROOT / "manifest_metadata.json").open(
    "w",
    encoding="utf-8",
) as handle:
    json.dump(metadata, handle, indent=2, ensure_ascii=False)

print("\n=== MANIFEST CREATED ===")
print(f"Sequences:       {len(sequence_rows)}")
print(f"RGB-depth pairs: {len(frame_rows)}")
print(f"Without pose:    {missing_pose}")
print(f"Missing RGB:     {missing_rgb}")
print(f"Missing depth:   {missing_depth}")
print(f"Duplicates:      {duplicate_count}")

print("\n=== SEQUENCES ===")
for row in sequence_rows:
    marker = "*" if int(row["selected"]) else "-"
    print(
        f"{marker} {row['dataset']:10s} "
        f"{row['sequence']:45s} "
        f"split={row['split']:10s} "
        f"pairs={int(row['paired_count']):5d} "
        f"poses={int(row['pose_count']):5d} "
        f"status={row['status']}"
    )

print("\n=== OUTPUTS ===")
for name in [
    "frame_manifest.csv",
    "sequence_manifest.csv",
    "manifest_summary.csv",
    "validation_report.csv",
    "manifest_metadata.json",
]:
    path = OUT_ROOT / name
    print(f"{path}  ({path.stat().st_size / 1024:.1f} KiB)")

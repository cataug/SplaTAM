from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path("/home/tahiti/SplaTAM")
ART = ROOT / "splatguard_artifacts"
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = ART / f"partial_statistics_{STAMP}"

MAX_COPY_SIZE = 50 * 1024 * 1024

OUT.mkdir(parents=True, exist_ok=False)
(OUT / "runs").mkdir()
(OUT / "manifests").mkdir()
(OUT / "merged_csv").mkdir()
(OUT / "logs").mkdir()
(OUT / "configs").mkdir()

warnings: list[str] = []
status_rows: list[dict[str, Any]] = []
json_rows: list[dict[str, Any]] = []
numeric_rows: list[dict[str, Any]] = []
csv_inventory: list[dict[str, Any]] = []
merged_groups: dict[str, list[pd.DataFrame]] = defaultdict(list)


def safe_name(value: Any) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "unknown"))
    return value.strip("._") or "unknown"


def resolve_path(value: Any) -> Path | None:
    if value is None or str(value).strip() == "":
        return None

    path = Path(os.path.expanduser(str(value)))
    if not path.is_absolute():
        path = ROOT / path

    return path


def flatten_json(value: Any, prefix: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {}

    if isinstance(value, dict):
        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)

            if isinstance(item, dict):
                result.update(flatten_json(item, name))
            elif isinstance(item, list):
                result[name] = json.dumps(
                    item,
                    ensure_ascii=False,
                    default=str,
                )
            else:
                result[name] = item
    else:
        result[prefix or "value"] = value

    return result


def read_csv_safe(path: Path) -> pd.DataFrame | None:
    attempts = [
        {"engine": "python", "on_bad_lines": "skip"},
        {"engine": "c", "on_bad_lines": "skip"},
    ]

    for kwargs in attempts:
        try:
            return pd.read_csv(path, **kwargs)
        except Exception:
            pass

    try:
        return pd.read_csv(
            path,
            engine="python",
            on_bad_lines="skip",
            quoting=csv.QUOTE_NONE,
        )
    except Exception as exc:
        warnings.append(
            f"CSV read failed: {path}: "
            f"{type(exc).__name__}: {exc}"
        )
        return None


def copy_file(source: Path, target: Path) -> bool:
    try:
        size = source.stat().st_size

        if size > MAX_COPY_SIZE:
            warnings.append(
                f"Skipped file larger than 50 MB: {source}"
            )
            return False

        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        return True

    except Exception as exc:
        warnings.append(
            f"Copy failed: {source}: "
            f"{type(exc).__name__}: {exc}"
        )
        return False


def process_snapshot() -> str:
    try:
        result = subprocess.run(
            ["ps", "-eo", "pid,etimes,args"],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout
    except Exception:
        return ""


process_text = process_snapshot()

(OUT / "process_snapshot.txt").write_text(
    process_text,
    encoding="utf-8",
)

try:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu="
            "timestamp,name,memory.total,memory.used,"
            "memory.free,utilization.gpu",
            "--format=csv",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    (OUT / "gpu_snapshot.csv").write_text(
        result.stdout,
        encoding="utf-8",
    )
except Exception as exc:
    warnings.append(f"nvidia-smi failed: {exc}")


manifest_paths = sorted(
    path
    for path in ART.rglob("*manifest*.csv")
    if "partial_statistics_" not in str(path)
)

seen_runs: set[tuple[str, str]] = set()


for manifest_path in manifest_paths:
    name_lower = manifest_path.name.lower()

    if "final" in name_lower:
        stage = "final"
    elif "experiment_manifest" in name_lower:
        stage = "baseline"
    else:
        stage = safe_name(manifest_path.stem)

    copy_file(
        manifest_path,
        OUT / "manifests" / manifest_path.name,
    )

    manifest = read_csv_safe(manifest_path)

    if manifest is None:
        continue

    for row_number, row_series in manifest.iterrows():
        row = {
            str(key): (
                None if pd.isna(value) else value
            )
            for key, value in row_series.to_dict().items()
        }

        run_id = (
            row.get("run_id")
            or row.get("run_name")
            or row.get("name")
            or f"{stage}_{row_number:04d}"
        )

        run_id = str(run_id)
        run_key = safe_name(run_id)

        output_dir = resolve_path(
            row.get("output_dir")
            or row.get("run_dir")
            or row.get("output_path")
        )

        config_path = resolve_path(
            row.get("config_path")
            or row.get("config")
            or row.get("config_file")
        )

        if output_dir is None and config_path is not None:
            try:
                text = config_path.read_text(
                    encoding="utf-8",
                    errors="replace",
                )

                workdir_match = re.search(
                    r"['\"]workdir['\"]\s*:\s*r?['\"]([^'\"]+)",
                    text,
                )
                run_match = re.search(
                    r"['\"]run_name['\"]\s*:\s*r?['\"]([^'\"]+)",
                    text,
                )

                if workdir_match and run_match:
                    output_dir = (
                        Path(workdir_match.group(1))
                        / run_match.group(1)
                    )
            except Exception:
                pass

        if output_dir is not None:
            run_id = str(
                row.get("run_id")
                or row.get("run_name")
                or output_dir.name
            )
            run_key = safe_name(run_id)

        key = (stage, run_id)

        if key in seen_runs:
            continue

        seen_runs.add(key)

        if config_path is not None and config_path.exists():
            copy_file(
                config_path,
                OUT / "configs" / stage / f"{run_key}.py",
            )

        record: dict[str, Any] = {
            "stage": stage,
            "run_id": run_id,
            "status": "pending",
            "output_dir": str(output_dir or ""),
            "config_path": str(config_path or ""),
            "manifest": str(manifest_path),
            "done": False,
            "failed": False,
            "csv_files": 0,
            "json_files": 0,
            "diagnostic_rows": 0,
            "max_csv_rows": 0,
            "last_frame": np.nan,
            "copied_files": 0,
            "last_update": "",
            "age_minutes": np.nan,
        }

        if output_dir is None or not output_dir.exists():
            status_rows.append({**row, **record})
            continue

        files = [
            path
            for path in output_dir.rglob("*")
            if path.is_file()
        ]

        mtimes: list[float] = []

        for path in files:
            try:
                mtimes.append(path.stat().st_mtime)
            except OSError:
                pass

        if mtimes:
            last_mtime = max(mtimes)
            record["last_update"] = datetime.fromtimestamp(
                last_mtime
            ).isoformat()
            record["age_minutes"] = round(
                (time.time() - last_mtime) / 60,
                2,
            )

        done_file = output_dir / "DONE.json"
        failed_file = output_dir / "FAILED.json"

        record["done"] = done_file.exists()
        record["failed"] = failed_file.exists()

        is_running = (
            run_id in process_text
            or (
                config_path is not None
                and str(config_path) in process_text
            )
        )

        for source in files:
            suffix = source.suffix.lower()
            relative = source.relative_to(output_dir)

            if suffix in {
                ".csv",
                ".json",
                ".jsonl",
                ".txt",
                ".log",
                ".yaml",
                ".yml",
            }:
                if copy_file(
                    source,
                    OUT / "runs" / stage / run_key / relative,
                ):
                    record["copied_files"] += 1

            if suffix == ".json":
                record["json_files"] += 1

                try:
                    content = json.loads(
                        source.read_text(encoding="utf-8")
                    )

                    json_rows.append(
                        {
                            "stage": stage,
                            "run_id": run_id,
                            "json_name": source.name,
                            "json_path": str(source),
                            **flatten_json(content),
                        }
                    )
                except Exception as exc:
                    warnings.append(
                        f"JSON read failed: {source}: {exc}"
                    )

            if suffix != ".csv":
                continue

            record["csv_files"] += 1

            frame = read_csv_safe(source)

            if frame is None:
                continue

            row_count = len(frame)

            record["max_csv_rows"] = max(
                int(record["max_csv_rows"]),
                row_count,
            )

            file_lower = source.name.lower()

            if any(
                token in file_lower
                for token in (
                    "diagnostic",
                    "frame",
                    "metric",
                    "trace",
                    "result",
                )
            ):
                record["diagnostic_rows"] = max(
                    int(record["diagnostic_rows"]),
                    row_count,
                )

            for frame_column in (
                "time_idx",
                "frame_idx",
                "frame",
                "frame_id",
                "timestep",
                "time_step",
                "step",
            ):
                if frame_column not in frame.columns:
                    continue

                values = pd.to_numeric(
                    frame[frame_column],
                    errors="coerce",
                )

                if values.notna().any():
                    value = float(values.max())

                    if pd.isna(record["last_frame"]):
                        record["last_frame"] = value
                    else:
                        record["last_frame"] = max(
                            float(record["last_frame"]),
                            value,
                        )

            enriched = frame.copy()

            enriched.insert(0, "__source", str(source))
            enriched.insert(0, "__run_id", run_id)
            enriched.insert(0, "__stage", stage)

            group_name = safe_name(source.stem)
            merged_groups[group_name].append(enriched)

            csv_inventory.append(
                {
                    "stage": stage,
                    "run_id": run_id,
                    "csv_name": source.name,
                    "csv_path": str(source),
                    "rows": row_count,
                    "columns": len(frame.columns),
                    "column_names": "|".join(
                        map(str, frame.columns)
                    ),
                }
            )

            numeric = frame.select_dtypes(include=[np.number])

            for column in numeric.columns:
                values = pd.to_numeric(
                    numeric[column],
                    errors="coerce",
                ).dropna()

                if values.empty:
                    continue

                numeric_rows.append(
                    {
                        "stage": stage,
                        "run_id": run_id,
                        "csv_name": source.name,
                        "column": str(column),
                        "count": int(values.count()),
                        "mean": float(values.mean()),
                        "std": (
                            float(values.std(ddof=1))
                            if len(values) > 1
                            else 0.0
                        ),
                        "min": float(values.min()),
                        "median": float(values.median()),
                        "max": float(values.max()),
                        "last": float(values.iloc[-1]),
                    }
                )

        if done_file.exists():
            record["status"] = "complete"
        elif failed_file.exists():
            record["status"] = "failed"
        elif is_running:
            record["status"] = "running"
        elif files:
            record["status"] = "partial"
        else:
            record["status"] = "empty"

        status_rows.append({**row, **record})


# Добавляем каталоги прогонов, отсутствующие в manifest.
runs_root = ART / "runs"

if runs_root.exists():
    marker_parents = set()

    for pattern in ("DONE.json", "FAILED.json"):
        marker_parents.update(
            path.parent
            for path in runs_root.rglob(pattern)
        )

    for directory in marker_parents:
        run_id = directory.name

        if any(row["run_id"] == run_id for row in status_rows):
            continue

        status_rows.append(
            {
                "stage": "unlisted",
                "run_id": run_id,
                "status": (
                    "complete"
                    if (directory / "DONE.json").exists()
                    else "failed"
                ),
                "output_dir": str(directory),
                "config_path": "",
                "manifest": "",
                "done": (directory / "DONE.json").exists(),
                "failed": (directory / "FAILED.json").exists(),
                "csv_files": len(list(directory.rglob("*.csv"))),
                "json_files": len(list(directory.rglob("*.json"))),
                "diagnostic_rows": 0,
                "max_csv_rows": 0,
                "last_frame": np.nan,
                "copied_files": 0,
                "last_update": "",
                "age_minutes": np.nan,
            }
        )


# Копируем текущие pipeline-логи.
log_dir = ART / "logs"

if log_dir.exists():
    for source in log_dir.glob("*.log"):
        copy_file(
            source,
            OUT / "logs" / source.name,
        )


status_df = pd.DataFrame(status_rows)

if not status_df.empty:
    preferred_columns = [
        "stage",
        "run_id",
        "status",
        "diagnostic_rows",
        "max_csv_rows",
        "last_frame",
        "done",
        "failed",
        "csv_files",
        "json_files",
        "last_update",
        "age_minutes",
        "output_dir",
        "config_path",
        "manifest",
    ]

    columns = [
        column
        for column in preferred_columns
        if column in status_df.columns
    ]

    columns += [
        column
        for column in status_df.columns
        if column not in columns
    ]

    status_df = status_df[columns]

    status_df.to_csv(
        OUT / "run_status.csv",
        index=False,
    )

    status_df[
        status_df["status"] == "complete"
    ].to_csv(
        OUT / "completed_runs.csv",
        index=False,
    )

    status_df[
        status_df["status"].isin(
            ["running", "partial"]
        )
    ].to_csv(
        OUT / "partial_and_running_runs.csv",
        index=False,
    )

    status_df[
        status_df["status"] == "failed"
    ].to_csv(
        OUT / "failed_runs.csv",
        index=False,
    )

    status_counts = (
        status_df
        .groupby(["stage", "status"], dropna=False)
        .size()
        .reset_index(name="runs")
    )

else:
    status_counts = pd.DataFrame(
        columns=["stage", "status", "runs"]
    )


status_counts.to_csv(
    OUT / "status_counts.csv",
    index=False,
)


if csv_inventory:
    pd.DataFrame(csv_inventory).to_csv(
        OUT / "csv_inventory.csv",
        index=False,
    )


if json_rows:
    pd.DataFrame(json_rows).to_csv(
        OUT / "json_metrics_all.csv",
        index=False,
    )


if numeric_rows:
    numeric_df = pd.DataFrame(numeric_rows)

    numeric_df.to_csv(
        OUT / "numeric_statistics_per_run.csv",
        index=False,
    )

    pooled = (
        numeric_df
        .groupby(
            ["stage", "csv_name", "column"],
            dropna=False,
        )
        .agg(
            runs=("run_id", "nunique"),
            total_values=("count", "sum"),
            mean_across_runs=("mean", "mean"),
            std_across_run_means=("mean", "std"),
            global_min=("min", "min"),
            mean_median=("median", "mean"),
            global_max=("max", "max"),
            mean_last=("last", "mean"),
        )
        .reset_index()
    )

    pooled.to_csv(
        OUT / "numeric_statistics_pooled.csv",
        index=False,
    )

    key_pattern = re.compile(
        r"ate|psnr|lpips|ssim|rmse|l1|"
        r"risk|failure|intervention|latency|cost",
        flags=re.IGNORECASE,
    )

    key_metrics = numeric_df[
        numeric_df["column"].str.contains(
            key_pattern,
            na=False,
        )
    ]

    if not key_metrics.empty:
        key_metrics.to_csv(
            OUT / "key_metrics_long.csv",
            index=False,
        )

        key_metrics_wide = key_metrics.pivot_table(
            index=["stage", "run_id"],
            columns=["csv_name", "column"],
            values="mean",
            aggfunc="first",
        )

        key_metrics_wide.columns = [
            f"{csv_name}__{column}"
            for csv_name, column
            in key_metrics_wide.columns
        ]

        key_metrics_wide.reset_index().to_csv(
            OUT / "key_metrics_per_run.csv",
            index=False,
        )


for group_name, frames in merged_groups.items():
    try:
        merged = pd.concat(
            frames,
            ignore_index=True,
            sort=False,
        )

        merged.to_csv(
            OUT
            / "merged_csv"
            / f"{group_name}__all.csv",
            index=False,
        )
    except Exception as exc:
        warnings.append(
            f"Merge failed for {group_name}: {exc}"
        )


overview = {
    "created_at": datetime.now().isoformat(),
    "snapshot_dir": str(OUT),
    "manifest_files": [
        str(path)
        for path in manifest_paths
    ],
    "runs_total": int(len(status_df)),
    "status_counts": status_counts.to_dict(
        orient="records"
    ),
    "csv_files": len(csv_inventory),
    "json_files": len(json_rows),
    "numeric_statistics": len(numeric_rows),
    "warnings": warnings,
}

(OUT / "overview.json").write_text(
    json.dumps(
        overview,
        ensure_ascii=False,
        indent=2,
        default=str,
    ),
    encoding="utf-8",
)


summary = [
    "SPLATGUARD PARTIAL STATISTICS",
    f"Created: {overview['created_at']}",
    f"Folder: {OUT}",
    "",
    "STATUS COUNTS",
]

if status_counts.empty:
    summary.append("No runs found.")
else:
    for _, row in status_counts.iterrows():
        summary.append(
            f"{row['stage']}: "
            f"{row['status']} = {int(row['runs'])}"
        )

summary.extend(
    [
        "",
        f"CSV files indexed: {len(csv_inventory)}",
        f"JSON files indexed: {len(json_rows)}",
        f"Numeric statistics: {len(numeric_rows)}",
        "",
        "MAIN OUTPUTS",
        "run_status.csv",
        "status_counts.csv",
        "completed_runs.csv",
        "partial_and_running_runs.csv",
        "failed_runs.csv",
        "key_metrics_per_run.csv",
        "key_metrics_long.csv",
        "numeric_statistics_per_run.csv",
        "numeric_statistics_pooled.csv",
        "json_metrics_all.csv",
        "merged_csv/",
        "runs/",
        "logs/",
    ]
)

if warnings:
    summary.extend(["", "WARNINGS"])
    summary.extend(warnings)

(OUT / "SUMMARY.txt").write_text(
    "\n".join(summary) + "\n",
    encoding="utf-8",
)


print()
print("=== PARTIAL STATISTICS READY ===")
print(f"Folder: {OUT}")
print()

if not status_counts.empty:
    print(status_counts.to_string(index=False))
else:
    print("No runs found.")

print()
print("Important files:")
for filename in (
    "run_status.csv",
    "status_counts.csv",
    "key_metrics_per_run.csv",
    "numeric_statistics_per_run.csv",
    "numeric_statistics_pooled.csv",
    "SUMMARY.txt",
):
    path = OUT / filename
    if path.exists():
        print(path)

print()
print(f"Warnings: {len(warnings)}")

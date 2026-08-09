from __future__ import annotations

import csv
import os
import re
import subprocess
from pathlib import Path

import pandas as pd


def running_configs() -> set[str]:
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,cmd"], text=True, stderr=subprocess.STDOUT)
    except Exception:
        return set()

    ans = set()
    for line in out.splitlines():
        if "scripts/splatguard_slam.py" not in line or "grep" in line:
            continue
        m = re.search(r"scripts/splatguard_slam\.py\s+(\S+\.py)", line)
        if m:
            ans.add(str(Path(m.group(1)).resolve()))
    return ans


def existing_ok(campaign: Path) -> set[str]:
    ans = set()
    for p in (campaign / "reports").glob("phase_*scheduler*_results.csv"):
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        if {"run_id", "status"}.issubset(df.columns):
            ans.update(df.loc[df["status"].astype(str).isin(["ok", "ok_by_output"]), "run_id"].astype(str).tolist())
    return ans


def output_complete(row: pd.Series, live_configs: set[str], campaign: Path) -> tuple[bool, str]:
    run_id = str(row["run_id"])
    cfg = str(Path(str(row["config_path"])).resolve())
    out_dir = Path(str(row["output_dir"]))

    if cfg in live_configs:
        return False, "still_running"

    if not out_dir.exists():
        return False, "no_output_dir"

    diag = out_dir / "frame_diagnostics.csv"
    if not diag.exists() or diag.stat().st_size < 200:
        return False, "no_frame_diagnostics"

    # Strong completion markers in campaign logs.
    log_hits = []
    for log_root in [campaign / "logs", Path("/home/tahiti/SplaTAM/splatguard_artifacts/logs")]:
        if not log_root.exists():
            continue
        for lp in log_root.rglob("*.log"):
            name = lp.name
            if run_id not in str(lp) and run_id.replace("__", "_") not in name:
                continue
            try:
                tail = lp.read_text(errors="replace")[-20000:]
            except Exception:
                continue
            if (
                "Saving parameters to:" in tail
                or "Final Average ATE RMSE" in tail
                or "[DONE]" in tail
                or "status=ok" in tail
            ):
                log_hits.append(str(lp))

    if log_hits:
        return True, "log_complete:" + log_hits[0]

    # Output artifact fallback.
    artifact_patterns = [
        "*.npz",
        "*.npy",
        "*.pth",
        "*.pt",
        "params*",
        "*params*",
    ]
    artifacts = []
    for pat in artifact_patterns:
        artifacts.extend(out_dir.glob(pat))
        artifacts.extend(out_dir.rglob(pat))

    if artifacts:
        return True, "artifact_complete:" + str(artifacts[0])

    return False, "diagnostics_only_no_completion_marker"


def append_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fields = [
        "run_id",
        "status",
        "returncode",
        "elapsed_sec",
        "gpu",
        "pid",
        "log_path",
        "output_dir",
        "config_path",
        "cmd",
        "note",
    ]
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    campaign = Path(os.environ["FULL_ACTIVE"])
    plan = pd.read_csv(campaign / "phase_b_active_plan.csv")

    live = running_configs()
    ok = existing_ok(campaign)

    rows = []
    counts = {}

    for _, row in plan.iterrows():
        run_id = str(row["run_id"])
        if run_id in ok:
            counts["already_ok"] = counts.get("already_ok", 0) + 1
            continue

        complete, note = output_complete(row, live, campaign)
        counts[note.split(":")[0]] = counts.get(note.split(":")[0], 0) + 1

        if complete:
            rows.append({
                "run_id": run_id,
                "status": "ok_by_output",
                "returncode": 0,
                "elapsed_sec": "",
                "gpu": "",
                "pid": "",
                "log_path": "",
                "output_dir": str(row["output_dir"]),
                "config_path": str(row["config_path"]),
                "cmd": "",
                "note": note,
            })

    out = campaign / "reports" / "phase_b_reconciled_results.csv"
    append_rows(out, rows)

    print("campaign:", campaign)
    print("live splatguard configs:", len(live))
    print("new ok_by_output:", len(rows))
    print("saved:", out)
    print()
    for k, v in sorted(counts.items()):
        print(f"{k}: {v}")

    print()
    print("live examples:")
    for x in list(sorted(live))[:20]:
        print(x)


if __name__ == "__main__":
    main()

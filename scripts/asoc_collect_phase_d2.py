from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path


def main() -> None:
    campaign = Path(os.environ["CLEAN"]).resolve()
    py = os.environ.get("PY", "/home/tahiti/SplaTAM/.conda_splatguard/bin/python")

    reports = campaign / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    orig_plan = campaign / "phase_d_validation_plan.csv"
    d2_plan = campaign / "phase_d2_validation_plan.csv"

    orig_summary = reports / "phase_d_validation_summaries.csv"
    d2_summary = reports / "phase_d2_validation_summaries.csv"

    if not d2_plan.exists():
        raise FileNotFoundError(d2_plan)
    if not orig_plan.exists():
        raise FileNotFoundError(orig_plan)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup_dir = reports / f"_phase_d2_collect_backup_{stamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)

    plan_backup = backup_dir / "phase_d_validation_plan.csv"
    summary_backup = backup_dir / "phase_d_validation_summaries.csv"

    shutil.copy2(orig_plan, plan_backup)
    had_summary = orig_summary.exists()
    if had_summary:
        shutil.copy2(orig_summary, summary_backup)

    try:
        print("temporarily using D2 plan as phase D plan")
        shutil.copy2(d2_plan, orig_plan)

        cmd = [
            py,
            "scripts/asoc_empirical_moo_campaign.py",
            "--campaign-dir",
            str(campaign),
            "collect",
            "--phase",
            "D",
        ]

        print("CMD:", " ".join(cmd))
        rc = subprocess.call(cmd, cwd="/home/tahiti/SplaTAM")
        print("collector rc:", rc)

        if rc != 0:
            raise RuntimeError(f"collector failed rc={rc}")

        if not orig_summary.exists():
            raise FileNotFoundError(orig_summary)

        shutil.copy2(orig_summary, d2_summary)
        print("saved D2 summary:", d2_summary)

    finally:
        print("restoring original Phase D plan/summary")
        shutil.copy2(plan_backup, orig_plan)
        if had_summary:
            shutil.copy2(summary_backup, orig_summary)

    print("done")


if __name__ == "__main__":
    main()

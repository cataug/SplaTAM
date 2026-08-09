from __future__ import annotations

import argparse
import csv
import os
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


def safe_slug(s: str, max_len: int = 180) -> str:
    out = []
    for ch in str(s):
        if ch.isalnum() or ch in "._-":
            out.append(ch)
        else:
            out.append("_")
    x = "".join(out).strip("_")
    return x[:max_len] if len(x) > max_len else x


def gpu_memory() -> dict[int, dict[str, int]]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,memory.free,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
    except Exception as e:
        print("[WARN] nvidia-smi failed:", repr(e), flush=True)
        return {}

    mem = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            idx = int(parts[0])
            free = int(float(parts[1]))
            used = int(float(parts[2]))
            total = int(float(parts[3]))
            mem[idx] = {"free": free, "used": used, "total": total}
        except Exception:
            continue
    return mem


def read_completed(campaign: Path, phase: str) -> set[str]:
    reports = campaign / "reports"
    paths = [
        reports / f"phase_{phase.lower()}_scheduler_results.csv",
        reports / f"phase_{phase.lower()}_dynamic_scheduler_results.csv",
    ]
    done: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        if {"run_id", "status"}.issubset(df.columns):
            ok = df.loc[df["status"].astype(str).eq("ok"), "run_id"].astype(str)
            done.update(ok.tolist())
    return done


def format_cmd(template: str, row: pd.Series, python_bin: str, gpu: int) -> list[str]:
    values: dict[str, Any] = {
        "python": python_bin,
        "config": str(row["config_path"]),
        "output_dir": str(row["output_dir"]),
        "run_id": str(row["run_id"]),
        "gpu": str(gpu),
    }
    for k, v in row.to_dict().items():
        values[str(k)] = str(v)

    cmd_str = template.format(**values)
    return shlex.split(cmd_str)


@dataclass
class RunningJob:
    run_id: str
    gpu: int
    process: subprocess.Popen
    log_handle: Any
    log_path: Path
    output_dir: Path
    cmd_str: str
    started: float


def append_result(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "run_id",
                "status",
                "returncode",
                "elapsed_sec",
                "log_path",
                "output_dir",
                "cmd",
                "gpu",
            ],
        )
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def start_job(
    row: pd.Series,
    gpu: int,
    python_bin: str,
    cmd_template: str,
    log_dir: Path,
) -> RunningJob:
    run_id = str(row["run_id"])
    output_dir = Path(str(row["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = format_cmd(cmd_template, row, python_bin, gpu)
    cmd_str = " ".join(shlex.quote(x) for x in cmd)

    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{safe_slug(run_id)}.log"
    lf = log_path.open("a", encoding="utf-8", buffering=1)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    lf.write("\n" + "=" * 100 + "\n")
    lf.write(f"RUN_ID={run_id}\n")
    lf.write(f"GPU={gpu}\n")
    lf.write(f"CMD={cmd_str}\n")
    lf.write(f"OUTPUT_DIR={output_dir}\n")
    lf.write("=" * 100 + "\n")

    print(f"[START][GPU {gpu}] {run_id}", flush=True)
    print(f"[CMD] {cmd_str}", flush=True)

    p = subprocess.Popen(
        cmd,
        cwd="/home/tahiti/SplaTAM",
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    return RunningJob(
        run_id=run_id,
        gpu=gpu,
        process=p,
        log_handle=lf,
        log_path=log_path,
        output_dir=output_dir,
        cmd_str=cmd_str,
        started=time.time(),
    )


def pump_output(job: RunningJob, max_lines: int = 200) -> None:
    if job.process.stdout is None:
        return

    # Non-blocking-ish line read is hard with text pipes; poll by readline only
    # when process has output available can still block. So we keep this simple:
    # rely on process stdout being line-buffered enough during active polling.
    lines = 0
    while lines < max_lines:
        if job.process.poll() is not None:
            # Drain remaining output.
            line = job.process.stdout.readline()
            if not line:
                break
        else:
            # Avoid blocking too long: use file descriptor peek via select.
            import select

            ready, _, _ = select.select([job.process.stdout], [], [], 0.0)
            if not ready:
                break
            line = job.process.stdout.readline()
            if not line:
                break

        job.log_handle.write(line)
        print(f"[GPU {job.gpu}][{job.run_id}] {line}", end="", flush=True)
        lines += 1


def finish_job(job: RunningJob, results_path: Path) -> None:
    pump_output(job, max_lines=100000)
    rc = job.process.returncode
    elapsed = time.time() - job.started

    status = "ok" if rc == 0 else "failed"
    print(f"[DONE][GPU {job.gpu}] {job.run_id} status={status} rc={rc} elapsed={elapsed:.1f}s", flush=True)

    job.log_handle.write(f"\n[DONE] status={status} rc={rc} elapsed_sec={elapsed:.3f}\n")
    job.log_handle.close()

    append_result(
        results_path,
        {
            "run_id": job.run_id,
            "status": status,
            "returncode": rc,
            "elapsed_sec": elapsed,
            "log_path": str(job.log_path),
            "output_dir": str(job.output_dir),
            "cmd": job.cmd_str,
            "gpu": job.gpu,
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Dynamic GPU-fill scheduler for ASOC empirical campaign")
    ap.add_argument("--campaign-dir", required=True)
    ap.add_argument("--phase", choices=["B", "D"], default="B")
    ap.add_argument("--python", default="/home/tahiti/SplaTAM/.conda_splatguard/bin/python")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--min-free-mib", type=int, default=12000)
    ap.add_argument("--max-active-per-gpu", type=int, default=3)
    ap.add_argument("--poll-sec", type=float, default=15.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--command-template",
        default="{python} scripts/splatguard_slam.py {config}",
    )
    args = ap.parse_args()

    campaign = Path(args.campaign_dir)
    phase_l = args.phase.lower()
    plan_path = campaign / f"phase_{phase_l}_active_plan.csv"
    if args.phase == "D":
        plan_path = campaign / "phase_d_validation_plan.csv"

    plan = pd.read_csv(plan_path)
    gpus = [int(x.strip()) for x in str(args.gpus).split(",") if x.strip()]

    if args.resume:
        done = read_completed(campaign, args.phase)
        plan = plan[~plan["run_id"].astype(str).isin(done)].copy()
        print(f"[RESUME] skipping completed ok runs: {len(done)}", flush=True)

    if args.limit and args.limit > 0:
        plan = plan.head(args.limit).copy()

    queue = list(plan.index)
    running: list[RunningJob] = []

    log_dir = campaign / "logs" / f"phase_{phase_l}_dynamic"
    results_path = campaign / "reports" / f"phase_{phase_l}_dynamic_scheduler_results.csv"

    print("=" * 100, flush=True)
    print("DYNAMIC GPU-FILL SCHEDULER", flush=True)
    print("=" * 100, flush=True)
    print("campaign:", campaign, flush=True)
    print("plan:", plan_path, flush=True)
    print("remaining rows:", len(queue), flush=True)
    print("gpus:", gpus, flush=True)
    print("min_free_mib:", args.min_free_mib, flush=True)
    print("max_active_per_gpu:", args.max_active_per_gpu, flush=True)
    print("results:", results_path, flush=True)

    last_status = 0.0

    while queue or running:
        # Pump logs and finalize completed.
        still_running = []
        for job in running:
            pump_output(job)
            rc = job.process.poll()
            if rc is None:
                still_running.append(job)
            else:
                finish_job(job, results_path)
        running = still_running

        mem = gpu_memory()

        # Try to launch more jobs.
        launched_any = False
        for gpu in gpus:
            if not queue:
                break

            active_on_gpu = sum(1 for j in running if j.gpu == gpu)
            if active_on_gpu >= args.max_active_per_gpu:
                continue

            free = mem.get(gpu, {}).get("free", 0)
            if free < args.min_free_mib:
                continue

            idx = queue.pop(0)
            row = plan.loc[idx]
            job = start_job(
                row=row,
                gpu=gpu,
                python_bin=args.python,
                cmd_template=args.command_template,
                log_dir=log_dir,
            )
            running.append(job)
            launched_any = True

            # Give CUDA allocator a moment before deciding to start another.
            time.sleep(8.0)
            mem = gpu_memory()

        now = time.time()
        if now - last_status > max(10.0, args.poll_sec):
            mem_txt = []
            mem = gpu_memory()
            for gpu in gpus:
                m = mem.get(gpu, {})
                if m:
                    mem_txt.append(f"GPU{gpu}: free={m['free']}MiB used={m['used']}MiB total={m['total']}MiB")
                else:
                    mem_txt.append(f"GPU{gpu}: unknown")
            print(
                f"[STATUS] queued={len(queue)} running={len(running)} "
                + " | ".join(mem_txt),
                flush=True,
            )
            last_status = now

        if not launched_any:
            time.sleep(args.poll_sec)

    print("=" * 100, flush=True)
    print("DYNAMIC SCHEDULER DONE", flush=True)
    print("=" * 100, flush=True)
    print("results:", results_path, flush=True)

    if results_path.exists():
        df = pd.read_csv(results_path)
        if "status" in df.columns:
            print(df["status"].value_counts(dropna=False).to_string(), flush=True)


if __name__ == "__main__":
    main()

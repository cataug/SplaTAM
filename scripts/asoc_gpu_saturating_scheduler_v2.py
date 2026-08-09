from __future__ import annotations

import argparse
import csv
import os
import re
import shlex
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path("/home/tahiti/SplaTAM")


def safe_slug(s: str, max_len: int = 220) -> str:
    return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s))[:max_len].strip("_")


def gpu_mem() -> dict[int, dict[str, int]]:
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

    ans = {}
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 4:
            try:
                ans[int(p[0])] = {
                    "free": int(float(p[1])),
                    "used": int(float(p[2])),
                    "total": int(float(p[3])),
                }
            except Exception:
                pass
    return ans


def running_splatguard_configs() -> set[str]:
    cmd = ["ps", "-eo", "pid,cmd"]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
    except Exception:
        return set()

    configs = set()
    for line in out.splitlines():
        if "scripts/splatguard_slam.py" not in line:
            continue
        if "grep" in line:
            continue
        m = re.search(r"scripts/splatguard_slam\.py\s+(\S+\.py)", line)
        if m:
            configs.add(str(Path(m.group(1)).resolve()))
    return configs


def running_splatguard_pids() -> list[tuple[int, str]]:
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,cmd"], text=True, stderr=subprocess.STDOUT)
    except Exception:
        return []

    rows = []
    for line in out.splitlines():
        if "scripts/splatguard_slam.py" not in line or "grep" in line:
            continue
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0].isdigit():
            rows.append((int(parts[0]), parts[1]))
    return rows


def read_ok_runs(campaign: Path, phase: str) -> set[str]:
    phase_l = phase.lower()
    paths = [
        campaign / "reports" / f"phase_{phase_l}_scheduler_results.csv",
        campaign / "reports" / f"phase_{phase_l}_dynamic_scheduler_results.csv",
        campaign / "reports" / f"phase_{phase_l}_saturating_scheduler_results.csv",
        campaign / "reports" / f"phase_{phase_l}_saturating_scheduler_v2_results.csv",
        campaign / "reports" / f"phase_{phase_l}_reconciled_results.csv",
    ]

    ok = set()
    for p in paths:
        if not p.exists():
            continue
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        if {"run_id", "status"}.issubset(df.columns):
            ok.update(df.loc[df["status"].astype(str).isin(["ok", "ok_by_output"]), "run_id"].astype(str).tolist())
    return ok


def append_result(path: Path, row: dict[str, Any]) -> None:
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
        w.writerow(row)


def command_from_template(template: str, row: pd.Series, python_bin: str, gpu: int) -> list[str]:
    vals = {
        "python": python_bin,
        "config": str(row["config_path"]),
        "output_dir": str(row["output_dir"]),
        "run_id": str(row["run_id"]),
        "gpu": str(gpu),
    }
    for k, v in row.to_dict().items():
        vals[str(k)] = str(v)
    return shlex.split(template.format(**vals))


@dataclass
class Job:
    run_id: str
    gpu: int
    proc: subprocess.Popen
    log_path: Path
    log_handle: Any
    output_dir: Path
    config_path: Path
    cmd_str: str
    started: float


def start_job(
    row: pd.Series,
    gpu: int,
    python_bin: str,
    template: str,
    log_dir: Path,
) -> Job:
    run_id = str(row["run_id"])
    output_dir = Path(str(row["output_dir"]))
    config_path = Path(str(row["config_path"])).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = command_from_template(template, row, python_bin, gpu)
    cmd_str = " ".join(shlex.quote(x) for x in cmd)

    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{safe_slug(run_id)}.log"
    lf = log_path.open("a", encoding="utf-8", buffering=1)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    lf.write("\n" + "=" * 120 + "\n")
    lf.write(f"RUN_ID={run_id}\n")
    lf.write(f"GPU={gpu}\n")
    lf.write(f"CONFIG={config_path}\n")
    lf.write(f"OUTPUT_DIR={output_dir}\n")
    lf.write(f"CMD={cmd_str}\n")
    lf.write("=" * 120 + "\n")

    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=lf,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )

    print(f"[START][GPU {gpu}][PID {proc.pid}] {run_id}", flush=True)

    return Job(
        run_id=run_id,
        gpu=gpu,
        proc=proc,
        log_path=log_path,
        log_handle=lf,
        output_dir=output_dir,
        config_path=config_path,
        cmd_str=cmd_str,
        started=time.time(),
    )



def log_has_oom(log_path: Path) -> bool:
    try:
        txt = log_path.read_text(errors="replace")
    except Exception:
        return False
    needles = [
        "CUDA out of memory",
        "OutOfMemoryError",
        "CUBLAS_STATUS_ALLOC_FAILED",
        "CUDNN_STATUS_ALLOC_FAILED",
        "CUDA error: out of memory",
        "DefaultCPUAllocator: can't allocate memory",
        "Killed",
    ]
    low = txt.lower()
    return any(n.lower() in low for n in needles)


def finish_job(job: Job, result_path: Path, status_override: str | None = None, note: str = "") -> None:
    rc = job.proc.poll()
    elapsed = time.time() - job.started
    status = status_override or ("ok" if rc == 0 else "failed")

    try:
        job.log_handle.write(f"\n[DONE] status={status} rc={rc} elapsed_sec={elapsed:.3f} note={note}\n")
        job.log_handle.close()
    except Exception:
        pass

    append_result(
        result_path,
        {
            "run_id": job.run_id,
            "status": status,
            "returncode": rc,
            "elapsed_sec": elapsed,
            "gpu": job.gpu,
            "pid": job.proc.pid,
            "log_path": str(job.log_path),
            "output_dir": str(job.output_dir),
            "config_path": str(job.config_path),
            "cmd": job.cmd_str,
            "note": note,
        },
    )

    print(
        f"[DONE][GPU {job.gpu}][PID {job.proc.pid}] {job.run_id} "
        f"status={status} rc={rc} elapsed={elapsed:.1f}s",
        flush=True,
    )


def terminate_job(job: Job, result_path: Path, note: str) -> None:
    print(f"[KILL][GPU {job.gpu}][PID {job.proc.pid}] {job.run_id} note={note}", flush=True)
    try:
        os.killpg(os.getpgid(job.proc.pid), signal.SIGTERM)
    except Exception:
        try:
            job.proc.terminate()
        except Exception:
            pass

    time.sleep(8)

    if job.proc.poll() is None:
        try:
            os.killpg(os.getpgid(job.proc.pid), signal.SIGKILL)
        except Exception:
            try:
                job.proc.kill()
            except Exception:
                pass

    finish_job(job, result_path, status_override="killed_requeue", note=note)


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggressive VRAM-watermark scheduler for ASOC/SplaTAM")
    ap.add_argument("--campaign-dir", required=True)
    ap.add_argument("--phase", choices=["B", "D"], default="B")
    ap.add_argument("--python", default="/home/tahiti/SplaTAM/.conda_splatguard/bin/python")
    ap.add_argument("--gpus", default="0")

    # Main behavior.
    ap.add_argument("--target-free-mib", type=int, default=4000)
    ap.add_argument("--critical-free-mib", type=int, default=1200)
    ap.add_argument("--max-jobs-per-gpu", type=int, default=128)
    ap.add_argument("--launch-delay-sec", type=float, default=2.0)
    ap.add_argument("--poll-sec", type=float, default=6.0)

    # Optional safety.
    ap.add_argument("--kill-newest-on-critical", action="store_true")
    ap.add_argument("--critical-check-after-launch-sec", type=float, default=10.0)
    ap.add_argument("--requeue-oom", action="store_true")
    ap.add_argument("--max-oom-retries", type=int, default=3)
    ap.add_argument("--oom-cooldown-sec", type=float, default=30.0)

    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--command-template", default="{python} scripts/splatguard_slam.py {config}")

    args = ap.parse_args()

    campaign = Path(args.campaign_dir)
    phase_l = args.phase.lower()

    plan_path = campaign / ("phase_b_active_plan.csv" if args.phase == "B" else "phase_d_validation_plan.csv")
    plan = pd.read_csv(plan_path)

    if args.resume:
        ok = read_ok_runs(campaign, args.phase)
        plan = plan[~plan["run_id"].astype(str).isin(ok)].copy()
        print(f"[RESUME] ok completed skipped: {len(ok)}", flush=True)

    # Skip anything currently already running from another scheduler.
    live_configs = running_splatguard_configs()
    if live_configs:
        before = len(plan)
        plan = plan[~plan["config_path"].astype(str).map(lambda x: str(Path(x).resolve()) in live_configs)].copy()
        print(f"[LIVE-SKIP] current external splatguard_slam.py configs skipped: {before - len(plan)}", flush=True)

    if args.limit > 0:
        plan = plan.head(args.limit).copy()

    gpus = [int(x.strip()) for x in str(args.gpus).split(",") if x.strip()]
    queue = list(plan.index)
    running: list[Job] = []
    oom_retries: dict[str, int] = {}

    result_path = campaign / "reports" / f"phase_{phase_l}_saturating_scheduler_v2_results.csv"
    log_dir = campaign / "logs" / f"phase_{phase_l}_saturating_v2"

    print("=" * 120, flush=True)
    print("ASOC GPU SATURATING SCHEDULER V2", flush=True)
    print("=" * 120, flush=True)
    print("campaign:", campaign, flush=True)
    print("plan:", plan_path, flush=True)
    print("queued:", len(queue), flush=True)
    print("gpus:", gpus, flush=True)
    print("target_free_mib:", args.target_free_mib, flush=True)
    print("critical_free_mib:", args.critical_free_mib, flush=True)
    print("max_jobs_per_gpu:", args.max_jobs_per_gpu, flush=True)
    print("kill_newest_on_critical:", args.kill_newest_on_critical, flush=True)
    print("requeue_oom:", args.requeue_oom, flush=True)
    print("max_oom_retries:", args.max_oom_retries, flush=True)
    print("oom_cooldown_sec:", args.oom_cooldown_sec, flush=True)
    print("results:", result_path, flush=True)

    last_status = 0.0

    while queue or running:
        # Finish completed, optionally requeue CUDA OOM / allocator failures.
        still = []
        for job in running:
            rc = job.proc.poll()
            if rc is None:
                still.append(job)
                continue

            oom = log_has_oom(job.log_path)
            if args.requeue_oom and rc != 0 and oom:
                n = oom_retries.get(job.run_id, 0)
                if n < args.max_oom_retries:
                    oom_retries[job.run_id] = n + 1
                    finish_job(
                        job,
                        result_path,
                        status_override="oom_requeue",
                        note=f"oom_retry_{n + 1}_of_{args.max_oom_retries}",
                    )
                    match = plan[plan["run_id"].astype(str).eq(job.run_id)]
                    if len(match):
                        queue.insert(0, match.index[0])
                    print(
                        f"[OOM-REQUEUE] {job.run_id} retry={n + 1}/{args.max_oom_retries}; "
                        f"cooldown={args.oom_cooldown_sec}s",
                        flush=True,
                    )
                    time.sleep(args.oom_cooldown_sec)
                else:
                    finish_job(
                        job,
                        result_path,
                        status_override="oom_failed",
                        note=f"max_oom_retries_exceeded_{args.max_oom_retries}",
                    )
            else:
                finish_job(job, result_path)
        running = still

        mem = gpu_mem()

        # Critical handling: pausing does not free VRAM, killing does.
        if args.kill_newest_on_critical:
            for gpu in gpus:
                free = mem.get(gpu, {}).get("free", 0)
                if free and free < args.critical_free_mib:
                    candidates = [j for j in running if j.gpu == gpu and time.time() - j.started > args.critical_check_after_launch_sec]
                    if candidates:
                        newest = sorted(candidates, key=lambda j: j.started, reverse=True)[0]
                        terminate_job(newest, result_path, note=f"critical_free_mib_{free}_below_{args.critical_free_mib}")
                        running = [j for j in running if j is not newest]
                        # Requeue killed job at the front.
                        match = plan[plan["run_id"].astype(str).eq(newest.run_id)]
                        if len(match):
                            queue.insert(0, match.index[0])
                        mem = gpu_mem()

        # Aggressively launch until VRAM watermark OR max jobs.
        launched = False
        while queue:
            mem = gpu_mem()

            best_gpu = None
            best_free = -1
            for gpu in gpus:
                active = sum(1 for j in running if j.gpu == gpu)
                if active >= args.max_jobs_per_gpu:
                    continue
                free = mem.get(gpu, {}).get("free", 0)
                if free > best_free:
                    best_free = free
                    best_gpu = gpu

            if best_gpu is None:
                break

            if best_free <= args.target_free_mib:
                break

            idx = queue.pop(0)
            row = plan.loc[idx]

            # Extra live check right before launching.
            current_live = running_splatguard_configs()
            if str(Path(str(row["config_path"])).resolve()) in current_live:
                print(f"[SKIP-LIVE] {row['run_id']}", flush=True)
                continue

            job = start_job(
                row=row,
                gpu=best_gpu,
                python_bin=args.python,
                template=args.command_template,
                log_dir=log_dir,
            )
            running.append(job)
            launched = True
            time.sleep(args.launch_delay_sec)

        now = time.time()
        if now - last_status >= args.poll_sec:
            mem = gpu_mem()
            chunks = []
            for gpu in gpus:
                active = sum(1 for j in running if j.gpu == gpu)
                m = mem.get(gpu, {})
                if m:
                    chunks.append(
                        f"GPU{gpu}: active={active} free={m['free']}MiB used={m['used']}MiB total={m['total']}MiB"
                    )
                else:
                    chunks.append(f"GPU{gpu}: active={active} mem=unknown")

            print(f"[STATUS] queued={len(queue)} running={len(running)} " + " | ".join(chunks), flush=True)

            pids = running_splatguard_pids()
            print(f"[PIDS] splatguard_slam.py alive={len(pids)}", flush=True)
            last_status = now

        if not launched:
            time.sleep(args.poll_sec)

    print("=" * 120, flush=True)
    print("SATURATING V2 DONE", flush=True)
    print("=" * 120, flush=True)
    print("results:", result_path, flush=True)

    if result_path.exists():
        df = pd.read_csv(result_path)
        print(df["status"].value_counts(dropna=False).to_string(), flush=True)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import os
import shlex
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path("/home/tahiti/SplaTAM")


def safe_slug(s: str, max_len: int = 180) -> str:
    out = []
    for ch in str(s):
        out.append(ch if (ch.isalnum() or ch in "._-") else "_")
    x = "".join(out).strip("_")
    return x[:max_len]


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

    ans: dict[int, dict[str, int]] = {}
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            i = int(parts[0])
            ans[i] = {
                "free": int(float(parts[1])),
                "used": int(float(parts[2])),
                "total": int(float(parts[3])),
            }
        except Exception:
            pass
    return ans


def read_ok_runs(campaign: Path, phase: str) -> set[str]:
    phase_l = phase.lower()
    candidates = [
        campaign / "reports" / f"phase_{phase_l}_scheduler_results.csv",
        campaign / "reports" / f"phase_{phase_l}_dynamic_scheduler_results.csv",
        campaign / "reports" / f"phase_{phase_l}_saturating_scheduler_results.csv",
    ]

    ok: set[str] = set()
    for p in candidates:
        if not p.exists():
            continue
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        if {"run_id", "status"}.issubset(df.columns):
            ok.update(df.loc[df["status"].astype(str).eq("ok"), "run_id"].astype(str).tolist())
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
        "cmd",
    ]
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            w.writeheader()
        w.writerow(row)


def cmd_from_template(template: str, row: pd.Series, python_bin: str, gpu: int) -> list[str]:
    vals: dict[str, str] = {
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
    cmd_str: str
    started: float
    paused: bool = False


def start_job(
    row: pd.Series,
    gpu: int,
    python_bin: str,
    template: str,
    log_dir: Path,
    echo_cmd: bool,
) -> Job:
    run_id = str(row["run_id"])
    output_dir = Path(str(row["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = cmd_from_template(template, row, python_bin, gpu)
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

    p = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=lf,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    if echo_cmd:
        print(f"[START][GPU {gpu}][PID {p.pid}] {run_id}", flush=True)
        print(f"[CMD] {cmd_str}", flush=True)
    else:
        print(f"[START][GPU {gpu}][PID {p.pid}] {run_id}", flush=True)

    return Job(
        run_id=run_id,
        gpu=gpu,
        proc=p,
        log_path=log_path,
        log_handle=lf,
        output_dir=output_dir,
        cmd_str=cmd_str,
        started=time.time(),
    )


def finish_job(job: Job, result_path: Path) -> None:
    rc = job.proc.returncode
    elapsed = time.time() - job.started
    status = "ok" if rc == 0 else "failed"

    try:
        job.log_handle.write(f"\n[DONE] status={status} rc={rc} elapsed_sec={elapsed:.3f}\n")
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
            "cmd": job.cmd_str,
        },
    )

    print(
        f"[DONE][GPU {job.gpu}][PID {job.proc.pid}] {job.run_id} "
        f"status={status} rc={rc} elapsed={elapsed:.1f}s",
        flush=True,
    )


def pause_job(job: Job) -> None:
    if job.paused:
        return
    try:
        os.kill(job.proc.pid, signal.SIGSTOP)
        job.paused = True
        print(f"[PAUSE][GPU {job.gpu}][PID {job.proc.pid}] {job.run_id}", flush=True)
    except Exception as e:
        print(f"[WARN] pause failed for {job.run_id}: {e}", flush=True)


def resume_job(job: Job) -> None:
    if not job.paused:
        return
    try:
        os.kill(job.proc.pid, signal.SIGCONT)
        job.paused = False
        print(f"[RESUME][GPU {job.gpu}][PID {job.proc.pid}] {job.run_id}", flush=True)
    except Exception as e:
        print(f"[WARN] resume failed for {job.run_id}: {e}", flush=True)


def kill_job(job: Job, result_path: Path, reason: str) -> None:
    print(f"[KILL][GPU {job.gpu}][PID {job.proc.pid}] {job.run_id} reason={reason}", flush=True)
    try:
        job.proc.terminate()
        time.sleep(10)
        if job.proc.poll() is None:
            job.proc.kill()
    except Exception as e:
        print(f"[WARN] kill failed for {job.run_id}: {e}", flush=True)

    try:
        job.log_handle.write(f"\n[KILLED] reason={reason}\n")
        job.log_handle.close()
    except Exception:
        pass

    append_result(
        result_path,
        {
            "run_id": job.run_id,
            "status": "killed",
            "returncode": job.proc.poll(),
            "elapsed_sec": time.time() - job.started,
            "gpu": job.gpu,
            "pid": job.proc.pid,
            "log_path": str(job.log_path),
            "output_dir": str(job.output_dir),
            "cmd": job.cmd_str,
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-dir", required=True)
    ap.add_argument("--phase", choices=["B", "D"], default="B")
    ap.add_argument("--python", default="/home/tahiti/SplaTAM/.conda_splatguard/bin/python")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--target-free-mib", type=int, default=5000)
    ap.add_argument("--critical-free-mib", type=int, default=2000)
    ap.add_argument("--resume-free-mib", type=int, default=7000)
    ap.add_argument("--max-jobs-per-gpu", type=int, default=16)
    ap.add_argument("--launch-delay-sec", type=float, default=6.0)
    ap.add_argument("--poll-sec", type=float, default=10.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pause-on-critical", action="store_true")
    ap.add_argument("--kill-newest-on-critical", action="store_true")
    ap.add_argument("--echo-cmd", action="store_true")
    ap.add_argument(
        "--command-template",
        default="{python} scripts/splatguard_slam.py {config}",
    )
    args = ap.parse_args()

    campaign = Path(args.campaign_dir)
    phase_l = args.phase.lower()

    if args.phase == "B":
        plan_path = campaign / "phase_b_active_plan.csv"
    else:
        plan_path = campaign / "phase_d_validation_plan.csv"

    plan = pd.read_csv(plan_path)

    if args.resume:
        ok = read_ok_runs(campaign, args.phase)
        plan = plan[~plan["run_id"].astype(str).isin(ok)].copy()
        print(f"[RESUME] completed ok skipped: {len(ok)}", flush=True)

    if args.limit > 0:
        plan = plan.head(args.limit).copy()

    gpus = [int(x.strip()) for x in str(args.gpus).split(",") if x.strip()]
    queue = list(plan.index)
    running: list[Job] = []

    log_dir = campaign / "logs" / f"phase_{phase_l}_saturating"
    result_path = campaign / "reports" / f"phase_{phase_l}_saturating_scheduler_results.csv"

    print("=" * 100, flush=True)
    print("GPU SATURATING SCHEDULER", flush=True)
    print("=" * 100, flush=True)
    print("campaign:", campaign, flush=True)
    print("plan:", plan_path, flush=True)
    print("queued:", len(queue), flush=True)
    print("gpus:", gpus, flush=True)
    print("target_free_mib:", args.target_free_mib, flush=True)
    print("critical_free_mib:", args.critical_free_mib, flush=True)
    print("resume_free_mib:", args.resume_free_mib, flush=True)
    print("max_jobs_per_gpu:", args.max_jobs_per_gpu, flush=True)
    print("pause_on_critical:", args.pause_on_critical, flush=True)
    print("kill_newest_on_critical:", args.kill_newest_on_critical, flush=True)
    print("results:", result_path, flush=True)

    last_status = 0.0

    try:
        while queue or running:
            # finalize completed jobs
            alive: list[Job] = []
            for job in running:
                rc = job.proc.poll()
                if rc is None:
                    alive.append(job)
                else:
                    finish_job(job, result_path)
            running = alive

            mem = gpu_mem()

            # critical handling
            for gpu in gpus:
                free = mem.get(gpu, {}).get("free", 0)
                gpu_jobs = [j for j in running if j.gpu == gpu]

                if free and free < args.critical_free_mib and gpu_jobs:
                    newest = sorted(gpu_jobs, key=lambda j: j.started, reverse=True)[0]

                    if args.kill_newest_on_critical:
                        kill_job(newest, result_path, reason=f"free_mib_below_{args.critical_free_mib}")
                        running = [j for j in running if j is not newest]
                        continue

                    if args.pause_on_critical:
                        # WARNING: this does not release VRAM; it only stops more kernels.
                        pause_job(newest)

                if args.pause_on_critical and free > args.resume_free_mib:
                    for job in gpu_jobs:
                        if job.paused:
                            resume_job(job)

            # launch aggressively until target free is reached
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

                job = start_job(
                    row=row,
                    gpu=best_gpu,
                    python_bin=args.python,
                    template=args.command_template,
                    log_dir=log_dir,
                    echo_cmd=args.echo_cmd,
                )
                running.append(job)
                launched = True

                time.sleep(args.launch_delay_sec)

            now = time.time()
            if now - last_status >= args.poll_sec:
                mem = gpu_mem()
                parts = []
                for gpu in gpus:
                    active = sum(1 for j in running if j.gpu == gpu)
                    paused = sum(1 for j in running if j.gpu == gpu and j.paused)
                    m = mem.get(gpu, {})
                    if m:
                        parts.append(
                            f"GPU{gpu}: active={active} paused={paused} "
                            f"free={m['free']}MiB used={m['used']}MiB total={m['total']}MiB"
                        )
                    else:
                        parts.append(f"GPU{gpu}: active={active} paused={paused} mem=unknown")

                print(
                    f"[STATUS] queued={len(queue)} running={len(running)} "
                    + " | ".join(parts),
                    flush=True,
                )
                last_status = now

            if not launched:
                time.sleep(args.poll_sec)

    except KeyboardInterrupt:
        print()
        print("[INTERRUPT] Scheduler interrupted.", flush=True)
        print("[INTERRUPT] Running child processes may still be alive depending on terminal signal handling.", flush=True)
        print("[INTERRUPT] Current PIDs:", flush=True)
        for job in running:
            print(f"  PID={job.proc.pid} GPU={job.gpu} RUN={job.run_id} LOG={job.log_path}", flush=True)
        raise

    print("=" * 100, flush=True)
    print("SATURATING SCHEDULER DONE", flush=True)
    print("=" * 100, flush=True)
    print("results:", result_path, flush=True)

    if result_path.exists():
        df = pd.read_csv(result_path)
        if "status" in df.columns:
            print(df["status"].value_counts(dropna=False).to_string(), flush=True)


if __name__ == "__main__":
    main()

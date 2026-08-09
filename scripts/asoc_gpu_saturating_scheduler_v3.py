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


def live_splatguard() -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,etimes,cmd"], text=True, stderr=subprocess.STDOUT)
    except Exception:
        return []

    rows = []
    for line in out.splitlines():
        if "scripts/splatguard_slam.py" not in line or "grep" in line:
            continue
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid_s, etimes_s, cmd = parts
        if not pid_s.isdigit():
            continue
        m = re.search(r"scripts/splatguard_slam\.py\s+(\S+\.py)", cmd)
        rows.append({
            "pid": int(pid_s),
            "etimes": int(etimes_s) if etimes_s.isdigit() else 999999,
            "cmd": cmd,
            "config": str(Path(m.group(1)).resolve()) if m else "",
        })
    return rows


def read_ok_runs(campaign: Path, phase: str) -> set[str]:
    phase_l = phase.lower()
    paths = [
        campaign / "reports" / f"phase_{phase_l}_scheduler_results.csv",
        campaign / "reports" / f"phase_{phase_l}_dynamic_scheduler_results.csv",
        campaign / "reports" / f"phase_{phase_l}_saturating_scheduler_results.csv",
        campaign / "reports" / f"phase_{phase_l}_saturating_scheduler_v2_results.csv",
        campaign / "reports" / f"phase_{phase_l}_saturating_scheduler_v3_results.csv",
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


def log_has_oom(log_path: Path) -> bool:
    try:
        txt = log_path.read_text(errors="replace")
    except Exception:
        return False
    low = txt.lower()
    needles = [
        "cuda out of memory",
        "outofmemoryerror",
        "cublas_status_alloc_failed",
        "cudnn_status_alloc_failed",
        "cuda error: out of memory",
        "defaultcpuallocator",
        "killed",
    ]
    return any(n in low for n in needles)


def append_result(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fields = [
        "run_id", "status", "returncode", "elapsed_sec", "gpu", "pid",
        "log_path", "output_dir", "config_path", "cmd", "note",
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


def start_job(row: pd.Series, gpu: int, python_bin: str, template: str, log_dir: Path) -> Job:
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


def finish_job(job: Job, result_path: Path, status_override: str | None = None, note: str = "") -> None:
    rc = job.proc.poll()
    elapsed = time.time() - job.started
    status = status_override or ("ok" if rc == 0 else "failed")

    try:
        job.log_handle.write(f"\n[DONE] status={status} rc={rc} elapsed_sec={elapsed:.3f} note={note}\n")
        job.log_handle.close()
    except Exception:
        pass

    append_result(result_path, {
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
    })

    print(f"[DONE][GPU {job.gpu}][PID {job.proc.pid}] {job.run_id} status={status} rc={rc} elapsed={elapsed:.1f}s", flush=True)


def terminate_job(job: Job, result_path: Path, note: str) -> None:
    print(f"[KILL][GPU {job.gpu}][PID {job.proc.pid}] {job.run_id} note={note}", flush=True)
    try:
        os.killpg(os.getpgid(job.proc.pid), signal.SIGTERM)
    except Exception:
        try:
            job.proc.terminate()
        except Exception:
            pass

    time.sleep(10)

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
    ap = argparse.ArgumentParser(description="SplaTAM ASOC GPU saturating scheduler v3 with settle gate")
    ap.add_argument("--campaign-dir", required=True)
    ap.add_argument("--phase", choices=["B", "D"], default="B")
    ap.add_argument("--python", default="/home/tahiti/SplaTAM/.conda_splatguard/bin/python")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--target-free-mib", type=int, default=3500)
    ap.add_argument("--critical-free-mib", type=int, default=1000)
    ap.add_argument("--max-jobs-per-gpu", type=int, default=128)
    ap.add_argument("--settle-sec", type=int, default=75)
    ap.add_argument("--min-stable-samples", type=int, default=3)
    ap.add_argument("--stable-sample-sec", type=float, default=5.0)
    ap.add_argument("--critical-cooldown-sec", type=float, default=120.0)
    ap.add_argument("--poll-sec", type=float, default=10.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--kill-newest-on-critical", action="store_true")
    ap.add_argument("--requeue-oom", action="store_true")
    ap.add_argument("--max-oom-retries", type=int, default=3)
    ap.add_argument("--oom-cooldown-sec", type=float, default=60.0)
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

    live_now = live_splatguard()
    live_configs = {x["config"] for x in live_now if x["config"]}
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
    no_launch_until = 0.0

    result_path = campaign / "reports" / f"phase_{phase_l}_saturating_scheduler_v3_results.csv"
    log_dir = campaign / "logs" / f"phase_{phase_l}_saturating_v3"

    print("=" * 120, flush=True)
    print("ASOC GPU SATURATING SCHEDULER V3", flush=True)
    print("=" * 120, flush=True)
    print("campaign:", campaign, flush=True)
    print("queued:", len(queue), flush=True)
    print("target_free_mib:", args.target_free_mib, flush=True)
    print("critical_free_mib:", args.critical_free_mib, flush=True)
    print("settle_sec:", args.settle_sec, flush=True)
    print("min_stable_samples:", args.min_stable_samples, flush=True)
    print("critical_cooldown_sec:", args.critical_cooldown_sec, flush=True)
    print("results:", result_path, flush=True)

    last_status = 0.0

    while queue or running:
        # Completed managed jobs.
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
                    finish_job(job, result_path, status_override="oom_requeue", note=f"oom_retry_{n+1}_of_{args.max_oom_retries}")
                    match = plan[plan["run_id"].astype(str).eq(job.run_id)]
                    if len(match):
                        queue.insert(0, match.index[0])
                    no_launch_until = max(no_launch_until, time.time() + args.oom_cooldown_sec)
                else:
                    finish_job(job, result_path, status_override="oom_failed", note="max_oom_retries_exceeded")
            else:
                finish_job(job, result_path)
        running = still

        mem = gpu_mem()
        live = live_splatguard()
        young_live = [x for x in live if x["etimes"] < args.settle_sec]

        # Critical gate.
        critical = False
        for gpu in gpus:
            free = mem.get(gpu, {}).get("free", 0)
            if free and free < args.critical_free_mib:
                critical = True
                no_launch_until = max(no_launch_until, time.time() + args.critical_cooldown_sec)

                if args.kill_newest_on_critical:
                    candidates = [j for j in running if j.gpu == gpu and time.time() - j.started > args.settle_sec]
                    if candidates:
                        newest = sorted(candidates, key=lambda j: j.started, reverse=True)[0]
                        terminate_job(newest, result_path, note=f"critical_free_{free}_below_{args.critical_free_mib}")
                        running = [j for j in running if j is not newest]
                        match = plan[plan["run_id"].astype(str).eq(newest.run_id)]
                        if len(match):
                            queue.insert(0, match.index[0])
                break

        # Launch only if no young CUDA processes and no cooldown.
        can_consider_launch = (
            time.time() >= no_launch_until
            and not critical
            and len(young_live) == 0
        )

        # Need stable VRAM samples before launching.
        if can_consider_launch and queue:
            samples = []
            for _ in range(args.min_stable_samples):
                m = gpu_mem()
                samples.append(m)
                time.sleep(args.stable_sample_sec)

            min_free_by_gpu = {}
            for gpu in gpus:
                vals = [s.get(gpu, {}).get("free", 0) for s in samples]
                min_free_by_gpu[gpu] = min(vals) if vals else 0

            best_gpu = None
            best_free = -1
            for gpu in gpus:
                active_managed = sum(1 for j in running if j.gpu == gpu)
                if active_managed >= args.max_jobs_per_gpu:
                    continue
                free = min_free_by_gpu.get(gpu, 0)
                if free > best_free:
                    best_gpu = gpu
                    best_free = free

            if best_gpu is not None and best_free > args.target_free_mib:
                idx = queue.pop(0)
                row = plan.loc[idx]

                live_configs = {x["config"] for x in live_splatguard() if x["config"]}
                cfg_resolved = str(Path(str(row["config_path"])).resolve())
                if cfg_resolved in live_configs:
                    print(f"[SKIP-LIVE] {row['run_id']}", flush=True)
                else:
                    job = start_job(row, best_gpu, args.python, args.command_template, log_dir)
                    running.append(job)
                    no_launch_until = max(no_launch_until, time.time() + args.settle_sec)

        now = time.time()
        if now - last_status >= args.poll_sec:
            mem = gpu_mem()
            live = live_splatguard()
            young_live = [x for x in live if x["etimes"] < args.settle_sec]
            chunks = []
            for gpu in gpus:
                active_managed = sum(1 for j in running if j.gpu == gpu)
                m = mem.get(gpu, {})
                if m:
                    chunks.append(f"GPU{gpu}: managed={active_managed} free={m['free']}MiB used={m['used']}MiB total={m['total']}MiB")
                else:
                    chunks.append(f"GPU{gpu}: managed={active_managed} mem=unknown")
            cooldown_left = max(0, int(no_launch_until - time.time()))
            print(
                f"[STATUS] queued={len(queue)} managed={len(running)} live_total={len(live)} "
                f"young_live={len(young_live)} cooldown_left={cooldown_left}s "
                + " | ".join(chunks),
                flush=True,
            )
            last_status = now

        time.sleep(args.poll_sec)

    print("=" * 120, flush=True)
    print("SATURATING V3 DONE", flush=True)
    print("=" * 120, flush=True)
    print("results:", result_path, flush=True)


if __name__ == "__main__":
    main()

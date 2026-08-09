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


def safe_slug(s: str, max_len: int = 220) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(s))[:max_len].strip("_")


def live_splatguard_configs() -> dict[str, dict[str, Any]]:
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,pgid,etimes,cmd"], text=True, stderr=subprocess.STDOUT)
    except Exception:
        return {}

    ans = {}
    for line in out.splitlines():
        if "scripts/splatguard_slam.py" not in line or "grep" in line:
            continue

        parts = line.strip().split(None, 3)
        if len(parts) < 4:
            continue

        pid_s, pgid_s, etimes_s, cmd = parts
        if not pid_s.isdigit():
            continue

        m = re.search(r"scripts/splatguard_slam\.py\s+(\S+\.py)", cmd)
        if not m:
            continue

        cfg = str(Path(m.group(1)).resolve())
        ans[cfg] = {
            "pid": int(pid_s),
            "pgid": int(pgid_s) if pgid_s.isdigit() else int(pid_s),
            "etimes": int(etimes_s) if etimes_s.isdigit() else -1,
            "cmd": cmd,
        }

    return ans


def log_has_oom(path: Path) -> bool:
    try:
        txt = path.read_text(errors="replace")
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


def output_complete(output_dir: Path, log_path: Path | None = None) -> bool:
    diag = output_dir / "frame_diagnostics.csv"
    if not diag.exists() or diag.stat().st_size < 200:
        return False

    if log_path and log_path.exists():
        try:
            tail = log_path.read_text(errors="replace")[-30000:]
            if "Saving parameters to:" in tail or "Final Average ATE RMSE" in tail or "[DONE]" in tail:
                return True
        except Exception:
            pass

    # fallback: diagnostics + some saved artifact
    for pat in ["*.npz", "*.npy", "*.pt", "*.pth", "*params*", "params*"]:
        if list(output_dir.glob(pat)) or list(output_dir.rglob(pat)):
            return True

    return False


def append_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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
    exists = path.exists()

    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            w.writeheader()
        w.writerow(row)


def read_done(result_path: Path) -> set[str]:
    if not result_path.exists():
        return set()
    try:
        df = pd.read_csv(result_path)
    except Exception:
        return set()
    if not {"run_id", "status"}.issubset(df.columns):
        return set()
    return set(df.loc[df["status"].astype(str).isin(["ok", "ok_by_output"]), "run_id"].astype(str))


def make_cmd(template: str, row: pd.Series, python_bin: str, gpu: int) -> list[str]:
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
    started: float
    config_path: Path
    output_dir: Path
    log_path: Path
    log_handle: Any
    cmd_str: str


def start_job(row: pd.Series, gpu: int, python_bin: str, template: str, log_dir: Path) -> Job:
    run_id = str(row["run_id"])
    config_path = Path(str(row["config_path"])).resolve()
    output_dir = Path(str(row["output_dir"]))

    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    log_path = log_dir / f"{safe_slug(run_id)}.log"
    lf = log_path.open("a", encoding="utf-8", buffering=1)

    cmd = make_cmd(template, row, python_bin, gpu)
    cmd_str = " ".join(shlex.quote(x) for x in cmd)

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
        started=time.time(),
        config_path=config_path,
        output_dir=output_dir,
        log_path=log_path,
        log_handle=lf,
        cmd_str=cmd_str,
    )


def finish_job(job: Job, result_path: Path, status: str | None = None, note: str = "") -> None:
    rc = job.proc.poll()
    elapsed = time.time() - job.started

    if status is None:
        status = "ok" if rc == 0 else "failed"

    try:
        job.log_handle.write(f"\n[DONE] status={status} rc={rc} elapsed_sec={elapsed:.3f} note={note}\n")
        job.log_handle.close()
    except Exception:
        pass

    append_csv(result_path, {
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


def kill_job(job: Job, result_path: Path, note: str) -> None:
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

    finish_job(job, result_path, status="killed_requeue", note=note)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-dir", required=True)
    ap.add_argument("--phase", choices=["B", "D", "D2"], default="B")
    ap.add_argument("--python", default="/home/tahiti/SplaTAM/.conda_splatguard/bin/python")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--target-free-mib", type=int, default=3000)
    ap.add_argument("--critical-free-mib", type=int, default=900)
    ap.add_argument("--settle-sec", type=float, default=70.0)
    ap.add_argument("--stable-samples", type=int, default=3)
    ap.add_argument("--stable-sample-sec", type=float, default=5.0)
    ap.add_argument("--critical-cooldown-sec", type=float, default=120.0)
    ap.add_argument("--oom-cooldown-sec", type=float, default=60.0)
    ap.add_argument("--max-oom-retries", type=int, default=3)
    ap.add_argument("--max-jobs-per-gpu", type=int, default=128)
    ap.add_argument("--poll-sec", type=float, default=10.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--command-template", default="{python} scripts/splatguard_slam.py {config}")
    args = ap.parse_args()

    campaign = Path(args.campaign_dir)
    phase_l = args.phase.lower()

    if args.phase == "B":
        plan_path = campaign / "phase_b_active_plan.csv"
    elif args.phase == "D":
        plan_path = campaign / "phase_d_validation_plan.csv"
    elif args.phase == "D2":
        plan_path = campaign / "phase_d2_validation_plan.csv"
    else:
        raise RuntimeError(f"unknown phase: {args.phase}")
    plan = pd.read_csv(plan_path).copy()

    result_path = campaign / "reports" / f"phase_{phase_l}_clean_supervisor_results.csv"
    log_dir = campaign / "logs" / f"phase_{phase_l}_clean_supervisor"

    done = read_done(result_path) if args.resume else set()
    if done:
        plan = plan[~plan["run_id"].astype(str).isin(done)].copy()

    if args.limit > 0:
        plan = plan.head(args.limit).copy()

    gpus = [int(x.strip()) for x in str(args.gpus).split(",") if x.strip()]
    queue = list(plan.index)
    running: list[Job] = []
    oom_retries: dict[str, int] = {}
    no_launch_until = 0.0

    print("=" * 120, flush=True)
    print("ASOC CLEAN GPU SUPERVISOR", flush=True)
    print("=" * 120, flush=True)
    print("campaign:", campaign, flush=True)
    print("plan:", plan_path, flush=True)
    print("queued:", len(queue), flush=True)
    print("gpus:", gpus, flush=True)
    print("target_free_mib:", args.target_free_mib, flush=True)
    print("critical_free_mib:", args.critical_free_mib, flush=True)
    print("settle_sec:", args.settle_sec, flush=True)
    print("result_path:", result_path, flush=True)

    last_status = 0.0

    while queue or running:
        # finalize managed jobs
        still = []
        for job in running:
            rc = job.proc.poll()
            if rc is None:
                still.append(job)
                continue

            if rc == 0:
                finish_job(job, result_path, status="ok")
                continue

            if log_has_oom(job.log_path):
                n = oom_retries.get(job.run_id, 0)
                if n < args.max_oom_retries:
                    oom_retries[job.run_id] = n + 1
                    finish_job(job, result_path, status="oom_requeue", note=f"retry_{n+1}_of_{args.max_oom_retries}")
                    match = plan[plan["run_id"].astype(str).eq(job.run_id)]
                    if len(match):
                        queue.insert(0, match.index[0])
                    no_launch_until = max(no_launch_until, time.time() + args.oom_cooldown_sec)
                else:
                    finish_job(job, result_path, status="oom_failed", note="max_oom_retries_exceeded")
            else:
                finish_job(job, result_path, status="failed")
        running = still

        mem = gpu_mem()

        # critical VRAM guard
        for gpu in gpus:
            free = mem.get(gpu, {}).get("free", 0)
            if free and free < args.critical_free_mib:
                candidates = [j for j in running if j.gpu == gpu and time.time() - j.started > args.settle_sec]
                if candidates:
                    newest = sorted(candidates, key=lambda j: j.started, reverse=True)[0]
                    kill_job(newest, result_path, note=f"critical_free_{free}_below_{args.critical_free_mib}")
                    running = [j for j in running if j is not newest]
                    match = plan[plan["run_id"].astype(str).eq(newest.run_id)]
                    if len(match):
                        queue.insert(0, match.index[0])
                no_launch_until = max(no_launch_until, time.time() + args.critical_cooldown_sec)

        # launch one job only after CUDA settle and stable VRAM samples
        can_launch = time.time() >= no_launch_until

        if running:
            newest_age = min(time.time() - j.started for j in running)
            if newest_age < args.settle_sec:
                can_launch = False

        live_configs = live_splatguard_configs()
        for cfg, info in live_configs.items():
            if info["etimes"] >= 0 and info["etimes"] < args.settle_sec:
                can_launch = False

        if can_launch and queue:
            samples = []
            for _ in range(args.stable_samples):
                samples.append(gpu_mem())
                time.sleep(args.stable_sample_sec)

            best_gpu = None
            best_free = -1
            for gpu in gpus:
                active = sum(1 for j in running if j.gpu == gpu)
                if active >= args.max_jobs_per_gpu:
                    continue

                vals = [s.get(gpu, {}).get("free", 0) for s in samples]
                free = min(vals) if vals else 0
                if free > best_free:
                    best_free = free
                    best_gpu = gpu

            if best_gpu is not None and best_free > args.target_free_mib:
                idx = queue.pop(0)
                row = plan.loc[idx]

                cfg = str(Path(str(row["config_path"])).resolve())
                live_configs = live_splatguard_configs()
                if cfg in live_configs:
                    print(f"[SKIP-LIVE] {row['run_id']} pid={live_configs[cfg]['pid']}", flush=True)
                else:
                    job = start_job(row, best_gpu, args.python, args.command_template, log_dir)
                    running.append(job)
                    no_launch_until = max(no_launch_until, time.time() + args.settle_sec)

        now = time.time()
        if now - last_status >= args.poll_sec:
            mem = gpu_mem()
            live_total = len(live_splatguard_configs())
            parts = []
            for gpu in gpus:
                active = sum(1 for j in running if j.gpu == gpu)
                m = mem.get(gpu, {})
                if m:
                    parts.append(f"GPU{gpu}: active={active} free={m['free']}MiB used={m['used']}MiB total={m['total']}MiB")
            cooldown = max(0, int(no_launch_until - time.time()))
            print(
                f"[STATUS] queued={len(queue)} managed={len(running)} live_total={live_total} cooldown={cooldown}s "
                + " | ".join(parts),
                flush=True,
            )
            last_status = now

        time.sleep(args.poll_sec)

    print("=" * 120, flush=True)
    print("CLEAN SUPERVISOR DONE", flush=True)
    print("=" * 120, flush=True)
    print("results:", result_path, flush=True)


if __name__ == "__main__":
    main()

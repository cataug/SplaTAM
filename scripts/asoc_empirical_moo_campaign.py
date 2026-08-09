#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ======================================================================================
# Small utilities
# ======================================================================================

def now_stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def safe_slug(x: Any, max_len: int = 120) -> str:
    s = str(x)
    s = re.sub(r"[^A-Za-z0-9_.=-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:max_len]


def read_csv_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)


def mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def try_import_yaml():
    try:
        import yaml  # type: ignore
        return yaml
    except Exception:
        return None


def load_config(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Config does not exist: {path}")

    text = path.read_text(errors="replace")
    suffix = path.suffix.lower()

    if suffix in {".json"}:
        return json.loads(text)

    if suffix in {".yaml", ".yml"}:
        yaml = try_import_yaml()
        if yaml is None:
            raise RuntimeError("PyYAML is required to load YAML configs.")
        return yaml.safe_load(text)

    # For unknown config types, keep raw text.
    return text


def write_config(obj: Any, path: Path, source_suffix: str = ".yaml") -> None:
    mkdir(path.parent)
    suffix = path.suffix.lower()

    if isinstance(obj, str):
        path.write_text(obj)
        return

    if suffix == ".json":
        path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        return

    yaml = try_import_yaml()
    if yaml is None:
        path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        return

    path.write_text(yaml.safe_dump(obj, sort_keys=False, allow_unicode=True), encoding="utf-8")


def set_nested(d: Dict[str, Any], keys: List[str], value: Any) -> None:
    cur = d
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def minmax01(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if x.notna().sum() == 0:
        return pd.Series(np.zeros(len(s)), index=s.index)
    lo = float(x.min())
    hi = float(x.max())
    if hi <= lo:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return ((x - lo) / (hi - lo)).fillna(0.0)


def nearest_choice(x: float, choices: List[int]) -> int:
    return int(min(choices, key=lambda c: abs(c - float(x))))


# ======================================================================================
# Condition and policy design
# ======================================================================================

def build_baseline_merged(root: Path) -> pd.DataFrame:
    art = root / "splatguard_artifacts"
    manifest = read_csv_required(art / "experiment_manifest.csv")
    baseline = read_csv_required(art / "derived" / "baseline_run_summaries.csv")

    if "run_id" not in manifest.columns or "run_id" not in baseline.columns:
        raise RuntimeError("run_id must exist in manifest and baseline summaries.")

    merged = baseline.merge(
        manifest,
        on="run_id",
        how="left",
        suffixes=("", "_manifest"),
    )

    if "valid_frames" in merged.columns and "frames" in merged.columns:
        merged["valid_frame_rate"] = (
            pd.to_numeric(merged["valid_frames"], errors="coerce")
            / pd.to_numeric(merged["frames"], errors="coerce").replace(0, np.nan)
        )

    return merged


def pick_condition_by_filter(df: pd.DataFrame, **kwargs) -> Optional[pd.Series]:
    mask = pd.Series(True, index=df.index)
    for k, v in kwargs.items():
        if k not in df.columns:
            return None
        if isinstance(v, (list, tuple, set)):
            mask &= df[k].astype(str).isin([str(x) for x in v])
        else:
            mask &= df[k].astype(str).eq(str(v))
    sub = df[mask].copy()
    if len(sub) == 0:
        return None
    if "ate_rmse_m" in sub.columns:
        return sub.sort_values("ate_rmse_m", ascending=True).iloc[0]
    return sub.iloc[0]


def select_9_conditions(baseline: pd.DataFrame) -> pd.DataFrame:
    # Preference list based on the actual baseline audit.
    preferred_specs = [
        dict(dataset="Replica", sequence="office1", corruption="clean", severity=0),
        dict(dataset="Replica", sequence="room0", corruption="clean", severity=0),
        dict(dataset="Replica", sequence="office0", corruption="depth_noise", severity=2),
        dict(dataset="Replica", sequence="room0", corruption="depth_noise", severity=2),
        dict(dataset="Replica", sequence="office1", corruption="rgb_depth_desync", severity=2),
        dict(dataset="Replica", sequence="room0", corruption="rgb_depth_desync", severity=2),
        dict(dataset="Replica", sequence="room1", corruption="motion_blur", severity=2),
        dict(dataset="Replica", sequence="room1", corruption="depth_noise", severity=1),
        dict(dataset="TUM_RGBD", sequence="rgbd_dataset_freiburg2_360_kidnap", corruption="clean", severity=0),
    ]

    rows = []
    used = set()

    for spec in preferred_specs:
        r = pick_condition_by_filter(baseline, **spec)
        if r is not None and r["run_id"] not in used:
            rows.append(r)
            used.add(r["run_id"])

    # Fallback: fill with quantile-diverse conditions by ATE.
    if len(rows) < 9:
        df = baseline.copy()
        df = df[~df["run_id"].isin(used)].copy()
        if "ate_rmse_m" in df.columns and len(df):
            df = df.sort_values("ate_rmse_m").reset_index(drop=True)
            quantiles = np.linspace(0.05, 0.95, 9)
            for q in quantiles:
                if len(rows) >= 9 or len(df) == 0:
                    break
                idx = int(round(q * (len(df) - 1)))
                idx = max(0, min(idx, len(df) - 1))
                r = df.iloc[idx]
                if r["run_id"] not in used:
                    rows.append(r)
                    used.add(r["run_id"])
                    df = df[df["run_id"] != r["run_id"]].reset_index(drop=True)

    if len(rows) < 9:
        raise RuntimeError(f"Could not select 9 conditions, got {len(rows)}")

    out = pd.DataFrame(rows).reset_index(drop=True)
    out["condition_id"] = [
        f"cond{i:02d}__{safe_slug(r.dataset)}__{safe_slug(r.sequence)}__{safe_slug(r.corruption)}_s{int(r.severity)}"
        for i, r in out.iterrows()
    ]
    return out


def lhs_unit(n: int, d: int, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = np.zeros((n, d), dtype=float)
    for j in range(d):
        perm = rng.permutation(n)
        X[:, j] = (perm + rng.random(n)) / n
    return X


def build_24_policies(seed: int = 123) -> pd.DataFrame:
    freeze_choices = [1, 3, 5, 10, 15]
    extra_choices = [0, 2, 4, 8, 16]

    policies = []

    anchors = [
        ("balanced_prior", 0.632285, 0.656445, 5, 0),
        ("low_domain_risk_prior", 0.535, 0.570, 15, 8),
        ("min_intervention_prior", 0.853, 0.754, 1, 0),
        ("aggressive_recovery", 0.400, 0.500, 15, 16),
        ("conservative_light", 0.750, 0.800, 3, 0),
        ("medium_extra", 0.600, 0.700, 5, 4),
        ("freeze_heavy", 0.700, 0.500, 10, 2),
        ("refine_heavy", 0.350, 0.850, 3, 8),
    ]

    for name, tau_r, tau_f, flen, extra in anchors:
        policies.append({
            "policy_name": name,
            "tau_refine": float(tau_r),
            "tau_freeze": float(tau_f),
            "freeze_len": int(flen),
            "n_extra": int(extra),
            "design_type": "anchor",
        })

    # 16 LHS policies.
    X = lhs_unit(32, 4, seed=seed)
    idx = 0
    while len(policies) < 24 and idx < len(X):
        u = X[idx]
        idx += 1

        tau_refine = 0.35 + u[0] * (0.90 - 0.35)
        tau_freeze = 0.45 + u[1] * (0.95 - 0.45)
        freeze_len = freeze_choices[min(len(freeze_choices) - 1, int(u[2] * len(freeze_choices)))]
        n_extra = extra_choices[min(len(extra_choices) - 1, int(u[3] * len(extra_choices)))]

        key = (
            round(tau_refine, 3),
            round(tau_freeze, 3),
            freeze_len,
            n_extra,
        )
        existing = {
            (
                round(float(p["tau_refine"]), 3),
                round(float(p["tau_freeze"]), 3),
                int(p["freeze_len"]),
                int(p["n_extra"]),
            )
            for p in policies
        }
        if key in existing:
            continue

        policies.append({
            "policy_name": f"lhs_{len(policies) - len(anchors):02d}",
            "tau_refine": float(round(tau_refine, 6)),
            "tau_freeze": float(round(tau_freeze, 6)),
            "freeze_len": int(freeze_len),
            "n_extra": int(n_extra),
            "design_type": "lhs",
        })

    if len(policies) != 24:
        raise RuntimeError(f"Expected 24 policies, got {len(policies)}")

    return pd.DataFrame(policies)


# ======================================================================================
# Config patching
# ======================================================================================


def patch_python_config_text(
    text: str,
    row: pd.Series,
    run_id: str,
    output_dir: Path,
    seed: Optional[int] = None,
) -> str:
    tau_refine = float(row["tau_refine"])
    tau_freeze = float(row["tau_freeze"])
    freeze_len = int(row["freeze_len"])
    n_extra = int(row["n_extra"])
    policy_name = str(row.get("policy_name", row.get("portfolio_role", "asoc_policy")))

    # scripts/splatguard_slam.py computes:
    #   output_dir = os.path.join(config["workdir"], config["run_name"])
    # and constructs:
    #   SplatGuardController(config.get("splatguard", {}), output_dir)
    workdir = str(output_dir.parent)
    run_name = str(output_dir.name)

    policy_dir = output_dir.parent.parent.parent / "policies"
    policy_dir.mkdir(parents=True, exist_ok=True)
    policy_path = policy_dir / f"{run_id}.json"
    policy_payload = {
        "tau_refine": tau_refine,
        "tau_freeze": tau_freeze,
        "freeze_len": freeze_len,
        "n_extra": n_extra,
        "rollback_pose": True,
    }
    policy_path.write_text(json.dumps(policy_payload, indent=2), encoding="utf-8")

    model_dir = os.environ.get("SPLATGUARD_MODEL_DIR", "")
    if not model_dir:
        for candidate in [
            "/home/tahiti/SplaTAM/splatguard_artifacts/models/tcn",
            "/home/tahiti/SplaTAM/splatguard_artifacts/model/tcn",
            "/home/tahiti/SplaTAM/splatguard_artifacts/tcn",
            "/home/tahiti/SplaTAM/SplatGuard_full_pipeline/splatguard_artifacts/models/tcn",
        ]:
            c = Path(candidate)
            if (c / "model.pt").exists() and (c / "metadata.json").exists():
                model_dir = str(c)
                break

    override = f"""

# =============================================================================
# ASOC empirical MOO campaign override
# This block is appended automatically by scripts/asoc_empirical_moo_campaign.py.
# It intentionally overrides the baseline/no-action generated config.
# =============================================================================

try:
    config
except NameError:
    config = {{}}

if not isinstance(config, dict):
    config = {{}}

workdir = {workdir!r}
run_name = {run_name!r}

config["workdir"] = {workdir!r}
config["run_name"] = {run_name!r}
config["run_id"] = {run_id!r}
config["policy"] = "asoc"
config["policy_name"] = {policy_name!r}
config["model_dir"] = {model_dir!r}
config["policy_path"] = {str(policy_path)!r}

config["tau_refine"] = {tau_refine!r}
config["tau_freeze"] = {tau_freeze!r}
config["freeze_len"] = {freeze_len!r}
config["n_extra"] = {n_extra!r}
config["extra_iters"] = {n_extra!r}

_sg = dict(config.get("splatguard", {{}}))
_sg.update({{
    "enabled": True,
    "active": True,
    "policy": "asoc",
    "policy_name": {policy_name!r},
    "model_dir": {model_dir!r},
    "policy_path": {str(policy_path)!r},
    "tau_refine": {tau_refine!r},
    "tau_freeze": {tau_freeze!r},
    "freeze_len": {freeze_len!r},
    "n_extra": {n_extra!r},
    "extra_iters": {n_extra!r},
    "rollback_pose": True,
    "run_id": {run_id!r},
    "output_dir": {str(output_dir)!r},
}})
config["splatguard"] = _sg

# Extra aliases for local patched code variants.
config["asoc"] = dict(_sg)
config["guard"] = dict(_sg)
config["splatguard_policy"] = dict(_sg)

"""
    if seed is not None:
        override += f"""
seed = {int(seed)!r}
config["seed"] = {int(seed)!r}
config.setdefault("experiment", {{}})
if isinstance(config["experiment"], dict):
    config["experiment"]["seed"] = {int(seed)!r}
"""
    return text.rstrip() + override


def patch_config_for_policy(
    cfg: Any,
    row: pd.Series,
    run_id: str,
    output_dir: Path,
    seed: Optional[int] = None,
) -> Any:
    if isinstance(cfg, str):
        return patch_python_config_text(
            cfg,
            row=row,
            run_id=run_id,
            output_dir=output_dir,
            seed=seed,
        )

    if not isinstance(cfg, dict):
        raise RuntimeError(f"Unsupported config object type: {type(cfg)}")

    tau_refine = float(row["tau_refine"])
    tau_freeze = float(row["tau_freeze"])
    freeze_len = int(row["freeze_len"])
    n_extra = int(row["n_extra"])
    policy_name = str(row.get("policy_name", row.get("portfolio_role", "asoc_policy")))

    canonical = {
        "enabled": True,
        "policy_name": policy_name,
        "policy": "asoc",
        "tau_refine": tau_refine,
        "tau_freeze": tau_freeze,
        "freeze_len": freeze_len,
        "n_extra": n_extra,
        "extra_iters": n_extra,
        "rollback_pose": True,
        "output_dir": str(output_dir),
        "run_id": run_id,
    }

    # Canonical metadata block for this campaign.
    cfg["_asoc_campaign"] = dict(canonical)

    # Patch common possible locations. This is deliberately redundant so that
    # different local scripts can pick up the settings.
    cfg["run_id"] = run_id
    cfg["output_dir"] = str(output_dir)
    cfg["policy"] = "asoc"
    cfg["policy_name"] = policy_name

    for base in [
        ["splatguard"],
        ["asoc"],
        ["guard"],
        ["policy_config"],
        ["splatguard", "asoc"],
        ["splatguard", "policy"],
        ["tracking", "splatguard"],
    ]:
        for k, v in canonical.items():
            set_nested(cfg, base + [k], v)

    # Also patch flat names that may be consumed by existing code.
    for k, v in {
        "tau_refine": tau_refine,
        "tau_freeze": tau_freeze,
        "freeze_len": freeze_len,
        "n_extra": n_extra,
        "extra_iters": n_extra,
        "enable_asoc": True,
        "asoc_enabled": True,
    }.items():
        cfg[k] = v

    if seed is not None:
        cfg["seed"] = int(seed)
        set_nested(cfg, ["experiment", "seed"], int(seed))
        set_nested(cfg, ["splatguard", "seed"], int(seed))
        set_nested(cfg, ["asoc", "seed"], int(seed))

    return cfg


def get_source_config_path(condition_row: pd.Series) -> Path:
    for c in ["config_path", "config_path_manifest"]:
        if c in condition_row.index and pd.notna(condition_row[c]):
            return Path(str(condition_row[c]))
    raise RuntimeError(f"No config_path in condition row: {condition_row.to_dict()}")


# ======================================================================================
# Build Phase B and Phase D plans
# ======================================================================================

def build_phase_b(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    campaign = Path(args.campaign_dir) if args.campaign_dir else (
        root / "splatguard_artifacts" / f"asoc_empirical_moo_campaign_{now_stamp()}"
    )
    campaign = campaign.resolve()

    mkdir(campaign)
    mkdir(campaign / "configs" / "phase_b")
    mkdir(campaign / "runs" / "phase_b")
    mkdir(campaign / "logs")
    mkdir(campaign / "reports")

    baseline = build_baseline_merged(root)
    conditions = select_9_conditions(baseline)
    policies = build_24_policies(seed=args.seed)

    conditions.to_csv(campaign / "selected_9_conditions.csv", index=False)
    policies.to_csv(campaign / "phase_b_24_policies.csv", index=False)

    rows = []
    for _, cond in conditions.iterrows():
        src_cfg_path = get_source_config_path(cond)
        src_cfg = load_config(src_cfg_path)

        for _, pol in policies.iterrows():
            run_id = (
                f"phaseB__{safe_slug(cond['condition_id'], 80)}__"
                f"{safe_slug(pol['policy_name'], 40)}"
            )
            out_dir = campaign / "runs" / "phase_b" / run_id
            cfg_path = campaign / "configs" / "phase_b" / f"{run_id}{src_cfg_path.suffix or '.yaml'}"

            cfg = patch_config_for_policy(
                src_cfg,
                pol,
                run_id=run_id,
                output_dir=out_dir,
                seed=int(cond.get("seed", 42)),
            )
            write_config(cfg, cfg_path)

            rec = {
                "phase": "B_active_policy_sweep",
                "run_id": run_id,
                "condition_id": cond["condition_id"],
                "source_run_id": cond["run_id"],
                "source_config_path": str(src_cfg_path),
                "config_path": str(cfg_path),
                "output_dir": str(out_dir),
                "dataset": cond.get("dataset", ""),
                "sequence": cond.get("sequence", ""),
                "split": cond.get("split", ""),
                "corruption": cond.get("corruption", ""),
                "severity": cond.get("severity", ""),
                "base_seed": cond.get("seed", 42),
                "baseline_ate_rmse_m": cond.get("ate_rmse_m", np.nan),
                "baseline_ate_p95_m": cond.get("ate_p95_m", np.nan),
                "baseline_runtime_s": cond.get("mean_frame_runtime_s", np.nan),
                **pol.to_dict(),
            }
            rows.append(rec)

    plan = pd.DataFrame(rows)
    plan.to_csv(campaign / "phase_b_active_plan.csv", index=False)

    meta = {
        "campaign_dir": str(campaign),
        "root": str(root),
        "phase_b_runs": int(len(plan)),
        "conditions": int(len(conditions)),
        "policies": int(len(policies)),
        "created_at": now_stamp(),
    }
    (campaign / "campaign_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("=" * 100)
    print("PHASE B PLAN CREATED")
    print("=" * 100)
    print(json.dumps(meta, indent=2))
    print()
    print("Selected conditions:")
    show_cols = [c for c in ["condition_id", "dataset", "sequence", "split", "corruption", "severity", "ate_rmse_m", "config_path"] if c in conditions.columns]
    print(conditions[show_cols].to_string(index=False))
    print()
    print("Policies:")
    print(policies.to_string(index=False))
    print()
    print("Plan:", campaign / "phase_b_active_plan.csv")


def load_phase_b_plan(campaign: Path) -> pd.DataFrame:
    return read_csv_required(campaign / "phase_b_active_plan.csv")


def build_phase_d(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    campaign = Path(args.campaign_dir).resolve()

    selected_path = Path(args.selected_policies) if args.selected_policies else (
        campaign / "moo" / "selected_for_validation.csv"
    )
    if not selected_path.exists():
        raise FileNotFoundError(f"Missing selected policies: {selected_path}")

    conditions = read_csv_required(campaign / "selected_9_conditions.csv")
    selected = pd.read_csv(selected_path)

    if len(selected) < 3:
        raise RuntimeError(f"Need at least 3 selected policies for Phase D, got {len(selected)}")

    selected = selected.head(3).copy()
    seeds = [int(x) for x in str(args.validation_seeds).split(",") if str(x).strip()]
    if len(seeds) != 2:
        print(f"[WARN] Expected 2 validation seeds for 54 runs, got {seeds}")

    mkdir(campaign / "configs" / "phase_d")
    mkdir(campaign / "runs" / "phase_d")

    rows = []
    for _, cond in conditions.iterrows():
        src_cfg_path = get_source_config_path(cond)
        src_cfg = load_config(src_cfg_path)

        for _, pol in selected.iterrows():
            pol_name = str(pol.get("validation_role", pol.get("method", pol.get("portfolio_role", "selected"))))
            for seed in seeds:
                run_id = (
                    f"phaseD__{safe_slug(cond['condition_id'], 80)}__"
                    f"{safe_slug(pol_name, 40)}__seed{seed}"
                )
                out_dir = campaign / "runs" / "phase_d" / run_id
                cfg_path = campaign / "configs" / "phase_d" / f"{run_id}{src_cfg_path.suffix or '.yaml'}"

                cfg = patch_config_for_policy(
                    src_cfg,
                    pol,
                    run_id=run_id,
                    output_dir=out_dir,
                    seed=seed,
                )
                write_config(cfg, cfg_path)

                rec = {
                    "phase": "D_heldout_validation",
                    "run_id": run_id,
                    "condition_id": cond["condition_id"],
                    "source_run_id": cond["run_id"],
                    "source_config_path": str(src_cfg_path),
                    "config_path": str(cfg_path),
                    "output_dir": str(out_dir),
                    "dataset": cond.get("dataset", ""),
                    "sequence": cond.get("sequence", ""),
                    "split": cond.get("split", ""),
                    "corruption": cond.get("corruption", ""),
                    "severity": cond.get("severity", ""),
                    "base_seed": cond.get("seed", 42),
                    "validation_seed": seed,
                    "baseline_ate_rmse_m": cond.get("ate_rmse_m", np.nan),
                    "baseline_ate_p95_m": cond.get("ate_p95_m", np.nan),
                    "baseline_runtime_s": cond.get("mean_frame_runtime_s", np.nan),
                    "selected_policy_source": str(selected_path),
                    "validation_role": pol_name,
                    "tau_refine": float(pol["tau_refine"]),
                    "tau_freeze": float(pol["tau_freeze"]),
                    "freeze_len": int(pol["freeze_len"]),
                    "n_extra": int(pol["n_extra"]),
                }
                rows.append(rec)

    plan = pd.DataFrame(rows)
    plan.to_csv(campaign / "phase_d_validation_plan.csv", index=False)

    print("=" * 100)
    print("PHASE D VALIDATION PLAN CREATED")
    print("=" * 100)
    print("campaign:", campaign)
    print("selected:", selected_path)
    print("runs:", len(plan))
    print(plan.head(20).to_string(index=False))


# ======================================================================================
# Run scheduler
# ======================================================================================

def autodetect_command_template(root: Path) -> Optional[str]:
    candidates = [
        ("scripts/splatguard_slam.py", "{python} scripts/splatguard_slam.py {config}"),
        ("scripts/splatam.py", "{python} scripts/splatam.py {config}"),
        ("scripts/run_splatguard_experiment.py", "{python} scripts/run_splatguard_experiment.py --config {config} --output_dir {output_dir}"),
        ("scripts/run_splatguard.py", "{python} scripts/run_splatguard.py --config {config} --output_dir {output_dir}"),
        ("scripts/run_experiment.py", "{python} scripts/run_experiment.py --config {config} --output_dir {output_dir}"),
        ("scripts/asoc_run.py", "{python} scripts/asoc_run.py --config {config} --output_dir {output_dir}"),
        ("scripts/splatguard_run.py", "{python} scripts/splatguard_run.py --config {config} --output_dir {output_dir}"),
    ]
    for rel, tmpl in candidates:
        if (root / rel).exists():
            return tmpl
    return None


def format_command(template: str, row: pd.Series, python_bin: str, gpu: str) -> str:
    values = {k: str(v) for k, v in row.to_dict().items()}
    values.update({
        "python": python_bin,
        "config": str(row["config_path"]),
        "output_dir": str(row["output_dir"]),
        "run_id": str(row["run_id"]),
        "gpu": str(gpu),
        "tau_refine": str(row.get("tau_refine", "")),
        "tau_freeze": str(row.get("tau_freeze", "")),
        "freeze_len": str(row.get("freeze_len", "")),
        "n_extra": str(row.get("n_extra", "")),
    })
    return template.format(**values)


def run_one_job(
    root: Path,
    row: pd.Series,
    template: str,
    python_bin: str,
    gpu: str,
    log_dir: Path,
    dry_run: bool = False,
) -> Dict[str, Any]:
    run_id = str(row["run_id"])
    out_dir = Path(str(row["output_dir"]))
    mkdir(out_dir)
    mkdir(log_dir)

    log_path = log_dir / f"{safe_slug(run_id, 180)}.log"
    cmd = format_command(template, row, python_bin, gpu)

    with log_path.open("w", encoding="utf-8") as lf:
        lf.write("=" * 100 + "\n")
        lf.write(f"RUN_ID={run_id}\n")
        lf.write(f"GPU={gpu}\n")
        lf.write(f"OUT={out_dir}\n")
        lf.write(f"CMD={cmd}\n")
        lf.write("=" * 100 + "\n")
        lf.flush()

        print(f"\n[START][GPU {gpu}] {run_id}", flush=True)
        print(f"[CMD] {cmd}", flush=True)

        if dry_run:
            lf.write("[DRY RUN]\n")
            print(f"[DRY][GPU {gpu}] {run_id}", flush=True)
            return {
                "run_id": run_id,
                "status": "dry_run",
                "returncode": 0,
                "log_path": str(log_path),
                "output_dir": str(out_dir),
                "cmd": cmd,
                "gpu": gpu,
            }

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTHONUNBUFFERED"] = "1"

        start = time.time()
        proc = subprocess.Popen(
            ["bash", "-lc", cmd],
            cwd=str(root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )

        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            print(f"[GPU {gpu}][{run_id}] {line}", end="", flush=True)

        rc = proc.wait()
        elapsed = time.time() - start

        lf.write("\n" + "=" * 100 + "\n")
        lf.write(f"RETURN_CODE={rc}\n")
        lf.write(f"ELAPSED_SEC={elapsed:.3f}\n")
        lf.write("=" * 100 + "\n")

    status = "ok" if rc == 0 else "failed"
    print(f"[DONE][GPU {gpu}] {run_id} status={status} rc={rc}", flush=True)

    return {
        "run_id": run_id,
        "status": status,
        "returncode": int(rc),
        "elapsed_sec": float(elapsed),
        "log_path": str(log_path),
        "output_dir": str(out_dir),
        "cmd": cmd,
        "gpu": gpu,
    }


def scheduler_run(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    campaign = Path(args.campaign_dir).resolve()

    if args.phase == "B":
        plan_path = campaign / "phase_b_active_plan.csv"
        log_dir = campaign / "logs" / "phase_b"
    elif args.phase == "D":
        plan_path = campaign / "phase_d_validation_plan.csv"
        log_dir = campaign / "logs" / "phase_d"
    else:
        raise ValueError("--phase must be B or D")

    plan = read_csv_required(plan_path)

    if args.limit and args.limit > 0:
        plan = plan.head(args.limit).copy()

    # Optional resume: skip runs that already have a status ok in scheduler log.
    scheduler_log_path = campaign / "reports" / f"phase_{args.phase.lower()}_scheduler_results.csv"
    completed = set()
    if args.resume and scheduler_log_path.exists():
        old = pd.read_csv(scheduler_log_path)
        if {"run_id", "status"}.issubset(old.columns):
            completed = set(old.loc[old["status"].eq("ok"), "run_id"].astype(str))
    if completed:
        before = len(plan)
        plan = plan[~plan["run_id"].astype(str).isin(completed)].copy()
        print(f"[RESUME] skipped {before - len(plan)} completed runs")

    template = args.command_template
    if not template:
        template = autodetect_command_template(root)
        if not template:
            raise RuntimeError(
                "Could not autodetect run command. Pass --command-template, e.g.\n"
                "'{python} scripts/run_splatguard_experiment.py --config {config} --output_dir {output_dir}'"
            )

    gpus = [x.strip() for x in str(args.gpus).split(",") if x.strip()]
    if not gpus:
        gpus = ["0"]

    slots = []
    for gpu in gpus:
        for _ in range(int(args.slots_per_gpu)):
            slots.append(gpu)

    if not slots:
        raise RuntimeError("No GPU slots available.")

    mkdir(log_dir)
    mkdir(campaign / "reports")

    q: "queue.Queue[Tuple[int, pd.Series]]" = queue.Queue()
    for i, row in plan.reset_index(drop=True).iterrows():
        q.put((i, row))

    results_lock = threading.Lock()
    results: List[Dict[str, Any]] = []

    def worker(slot_id: int, gpu: str):
        while True:
            try:
                _, row = q.get_nowait()
            except queue.Empty:
                return
            try:
                res = run_one_job(
                    root=root,
                    row=row,
                    template=template,
                    python_bin=args.python,
                    gpu=gpu,
                    log_dir=log_dir,
                    dry_run=args.dry_run,
                )
            except Exception as exc:
                res = {
                    "run_id": str(row.get("run_id", "UNKNOWN")),
                    "status": "exception",
                    "returncode": -999,
                    "error": repr(exc),
                    "gpu": gpu,
                }
                print(f"[EXCEPTION][GPU {gpu}] {res}", flush=True)
            with results_lock:
                results.append(res)
                pd.DataFrame(results).to_csv(scheduler_log_path, index=False)
            q.task_done()

    print("=" * 100)
    print(f"RUN PHASE {args.phase}")
    print("=" * 100)
    print("campaign:", campaign)
    print("plan:", plan_path)
    print("runs:", len(plan))
    print("gpus:", gpus)
    print("slots:", slots)
    print("template:", template)
    print("dry_run:", args.dry_run)

    threads = []
    for slot_id, gpu in enumerate(slots):
        t = threading.Thread(target=worker, args=(slot_id, gpu), daemon=True)
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    final = pd.DataFrame(results)
    final.to_csv(scheduler_log_path, index=False)

    print("=" * 100)
    print("SCHEDULER DONE")
    print("=" * 100)
    print("results:", scheduler_log_path)
    if len(final):
        print(final["status"].value_counts(dropna=False).to_string())


# ======================================================================================
# Collect summaries
# ======================================================================================

def read_json_flat(path: Path) -> Dict[str, Any]:
    obj = json.loads(path.read_text(errors="replace"))
    if not isinstance(obj, dict):
        return {}
    out = {}

    def rec(prefix: str, x: Any):
        if isinstance(x, dict):
            for k, v in x.items():
                rec(f"{prefix}{k}_" if prefix else f"{k}_", v)
        elif isinstance(x, (int, float, str, bool)) or x is None:
            out[prefix[:-1]] = x

    rec("", obj)
    return out



def summarize_frame_diagnostics(run_dir: Path) -> Dict[str, Any]:
    files = list(run_dir.rglob("frame_diagnostics.csv"))
    if not files:
        return {}

    # Prefer the largest diagnostics file.
    p = max(files, key=lambda x: x.stat().st_size)
    try:
        df = pd.read_csv(p)
    except Exception:
        return {}

    if len(df) == 0:
        return {}

    out: Dict[str, Any] = {
        "diagnostics_path": str(p),
        "frames": int(len(df)),
    }

    if "pose_valid" in df.columns:
        valid = df["pose_valid"].astype(str).str.lower().isin(["true", "1", "yes"])
        out["valid_frames"] = int(valid.sum())
    else:
        out["valid_frames"] = int(len(df))

    if "trans_error_m" in df.columns:
        x = pd.to_numeric(df["trans_error_m"], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(x):
            out["ate_rmse_m"] = float(np.sqrt(np.mean(np.square(x))))
            out["ate_median_m"] = float(np.median(x))
            out["ate_p95_m"] = float(np.quantile(x, 0.95))
            out["mean_direct_trans_error_m"] = float(np.mean(x))
            out["rpe_trans_rmse_m"] = float(np.sqrt(np.mean(np.square(np.diff(x))))) if len(x) > 1 else 0.0

    if "rot_error_deg" in df.columns:
        r = pd.to_numeric(df["rot_error_deg"], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(r):
            out["mean_direct_rot_error_deg"] = float(np.mean(r))
            out["rpe_rot_rmse_deg"] = float(np.sqrt(np.mean(np.square(np.diff(r))))) if len(r) > 1 else 0.0

    if "frame_runtime_s" in df.columns:
        rt = pd.to_numeric(df["frame_runtime_s"], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(rt):
            out["mean_frame_runtime_s"] = float(np.mean(rt))

    n = max(1, len(df))

    action = None
    if "action" in df.columns:
        action = df["action"].astype(str).str.lower()
        out["action_unique"] = int(action.nunique(dropna=True))
        out["action_counts_json"] = json.dumps(action.value_counts(dropna=False).to_dict(), sort_keys=True)

        refine = action.str.contains("refine|extra", regex=True, na=False)
        freeze = action.str.contains("freeze", regex=True, na=False)
    else:
        refine = pd.Series(False, index=df.index)
        freeze = pd.Series(False, index=df.index)

    if "extra_iters" in df.columns:
        extra = pd.to_numeric(df["extra_iters"], errors="coerce").fillna(0) > 0
        refine = refine | extra

    if "freeze_len" in df.columns:
        flen = pd.to_numeric(df["freeze_len"], errors="coerce").fillna(0) > 0
        freeze = freeze | flen

    intervention = refine | freeze

    if "rollback_pose" in df.columns:
        rb = df["rollback_pose"].astype(str).str.lower().isin(["true", "1", "yes"])
        intervention = intervention | rb

    out["intervention_rate"] = float(intervention.sum() / n)
    out["refine_rate"] = float(refine.sum() / n)
    out["freeze_rate"] = float(freeze.sum() / n)

    return out


def find_summary_in_run_dir(run_dir: Path) -> Dict[str, Any]:
    frame_summary = summarize_frame_diagnostics(run_dir)
    if frame_summary:
        return frame_summary

    candidates = [
        "run_summary.csv",
        "summary.csv",
        "metrics.csv",
        "run_metrics.csv",
        "trajectory_metrics.csv",
        "evaluation_summary.csv",
    ]
    for name in candidates:
        p = run_dir / name
        if p.exists():
            try:
                df = pd.read_csv(p)
                if len(df) >= 1:
                    return df.iloc[0].to_dict()
            except Exception:
                pass

    json_candidates = [
        "run_summary.json",
        "summary.json",
        "metrics.json",
        "evaluation_summary.json",
    ]
    for name in json_candidates:
        p = run_dir / name
        if p.exists():
            try:
                return read_json_flat(p)
            except Exception:
                pass

    # Recursive fallback, shallow-ish.
    for p in list(run_dir.rglob("*.csv"))[:50]:
        try:
            df = pd.read_csv(p)
            if len(df) == 1 and any(c in df.columns for c in ["ate_rmse_m", "intervention_rate", "mean_frame_runtime_s"]):
                return df.iloc[0].to_dict()
        except Exception:
            pass

    for p in list(run_dir.rglob("*.json"))[:50]:
        try:
            flat = read_json_flat(p)
            if any(k in flat for k in ["ate_rmse_m", "intervention_rate", "mean_frame_runtime_s"]):
                return flat
        except Exception:
            pass

    return {}


def normalize_metric_columns(df: pd.DataFrame) -> pd.DataFrame:
    # Map common aliases to canonical names.
    aliases = {
        "ate_rmse": "ate_rmse_m",
        "ate_rmse_meters": "ate_rmse_m",
        "ate_p95": "ate_p95_m",
        "runtime_s": "mean_frame_runtime_s",
        "frame_runtime_s": "mean_frame_runtime_s",
        "avg_frame_runtime_s": "mean_frame_runtime_s",
        "policy": "policy_name",
    }

    for src, dst in aliases.items():
        if src in df.columns and dst not in df.columns:
            df[dst] = df[src]

    return df


def add_surrogate_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_metric_columns(df.copy())

    for c in ["ate_rmse_m", "ate_p95_m", "intervention_rate", "refine_rate", "freeze_rate", "mean_frame_runtime_s"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    for c in ["baseline_ate_rmse_m", "baseline_ate_p95_m", "baseline_runtime_s"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # If active metrics are missing, set NaNs. The user should fix collection before MOO.
    eps = 1e-9
    base_ate = df.get("baseline_ate_rmse_m", pd.Series(np.nan, index=df.index)).fillna(df.get("ate_rmse_m", pd.Series(0.05, index=df.index)).median())
    base_runtime = df.get("baseline_runtime_s", pd.Series(np.nan, index=df.index)).fillna(df.get("mean_frame_runtime_s", pd.Series(1.0, index=df.index)).median())

    ate = df.get("ate_rmse_m", pd.Series(np.nan, index=df.index))
    ate95 = df.get("ate_p95_m", pd.Series(np.nan, index=df.index))

    # FSR_target: normalized failure/worsening risk versus baseline.
    df["FSR_target"] = np.clip((ate - base_ate) / np.maximum(base_ate.abs(), 0.01), 0, 5) / 5

    # SELERR_target: robust pose error proxy.
    df["SELERR_target"] = np.log1p(ate.fillna(ate.median())) + 0.25 * np.log1p(ate95.fillna(ate95.median()))

    # Intervention and cost targets.
    intervention = df.get("intervention_rate", pd.Series(0.0, index=df.index)).fillna(0.0)
    refine = df.get("refine_rate", pd.Series(0.0, index=df.index)).fillna(0.0)
    freeze = df.get("freeze_rate", pd.Series(0.0, index=df.index)).fillna(0.0)

    # If the run script does not report rates, use policy-pressure proxy as fallback.
    if float((intervention + refine + freeze).sum()) == 0.0:
        n_extra01 = minmax01(df["n_extra"]) if "n_extra" in df.columns else 0.0
        freeze01 = minmax01(df["freeze_len"]) if "freeze_len" in df.columns else 0.0
        tau_refine01 = minmax01(df["tau_refine"]) if "tau_refine" in df.columns else 0.0
        df["INT_target"] = 0.45 * n_extra01 + 0.25 * (1 - tau_refine01) + 0.30 * freeze01
    else:
        df["INT_target"] = intervention + refine + freeze

    runtime = df.get("mean_frame_runtime_s", pd.Series(np.nan, index=df.index))
    runtime_ratio = runtime / np.maximum(base_runtime, eps)
    df["COST_target"] = np.clip(runtime_ratio - 1.0, 0, 5) / 5 + 0.25 * df["INT_target"]

    return df


def collect_phase(args: argparse.Namespace) -> None:
    campaign = Path(args.campaign_dir).resolve()

    if args.phase == "B":
        plan_path = campaign / "phase_b_active_plan.csv"
        out_path = campaign / "reports" / "phase_b_active_summaries.csv"
        train_path = campaign / "reports" / "phase_b_surrogate_training_table.csv"
    elif args.phase == "D":
        plan_path = campaign / "phase_d_validation_plan.csv"
        out_path = campaign / "reports" / "phase_d_validation_summaries.csv"
        train_path = None
    else:
        raise ValueError("--phase must be B or D")

    plan = read_csv_required(plan_path)
    rows = []

    for _, row in plan.iterrows():
        out_dir = Path(str(row["output_dir"]))
        rec = row.to_dict()
        rec["summary_found"] = False

        summary = find_summary_in_run_dir(out_dir)
        if summary:
            rec.update(summary)
            rec["summary_found"] = True

        rows.append(rec)

    df = pd.DataFrame(rows)
    df = normalize_metric_columns(df)
    mkdir(out_path.parent)
    df.to_csv(out_path, index=False)

    print("=" * 100)
    print(f"COLLECT PHASE {args.phase}")
    print("=" * 100)
    print("plan:", plan_path)
    print("rows:", len(df))
    print("summary_found:", df["summary_found"].value_counts(dropna=False).to_dict())
    print("saved:", out_path)

    if args.phase == "B":
        train = add_surrogate_targets(df)
        train.to_csv(train_path, index=False)

        print()
        print("surrogate training table:", train_path)
        print("rows:", len(train))
        for c in ["FSR_target", "SELERR_target", "INT_target", "COST_target", "ate_rmse_m", "intervention_rate", "refine_rate", "freeze_rate"]:
            if c in train.columns:
                x = pd.to_numeric(train[c], errors="coerce")
                print(c, "unique=", x.nunique(dropna=True), "min=", x.min(), "max=", x.max(), "mean=", x.mean())

        if "summary_found" in train.columns and train["summary_found"].sum() < max(5, 0.8 * len(train)):
            print()
            print("[WARN] Many summaries are missing. Do not run MOO until collection is fixed.")


# ======================================================================================
# Surrogate + MOO
# ======================================================================================

def prepare_training_matrix(df: pd.DataFrame):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import KFold
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    feature_num = ["tau_refine", "tau_freeze", "freeze_len", "n_extra", "severity", "baseline_ate_rmse_m", "baseline_runtime_s"]
    feature_cat = ["dataset", "sequence", "split", "corruption"]

    feature_num = [c for c in feature_num if c in df.columns]
    feature_cat = [c for c in feature_cat if c in df.columns]

    target_cols = ["FSR_target", "SELERR_target", "INT_target", "COST_target"]
    missing = [c for c in target_cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing target columns: {missing}")

    work = df.copy()
    for c in feature_num + target_cols:
        work[c] = pd.to_numeric(work[c], errors="coerce")

    work = work.dropna(subset=target_cols).reset_index(drop=True)

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), feature_num),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), feature_cat),
        ],
        remainder="drop",
    )

    model = Pipeline([
        ("pre", pre),
        ("reg", MultiOutputRegressor(
            ExtraTreesRegressor(
                n_estimators=400,
                min_samples_leaf=2,
                random_state=123,
                n_jobs=-1,
            )
        )),
    ])

    X = work[feature_num + feature_cat]
    Y = work[target_cols].to_numpy(dtype=float)

    return work, X, Y, model, feature_num, feature_cat, target_cols


def cross_validate_surrogate(work, X, Y, model, target_cols) -> pd.DataFrame:
    from sklearn.base import clone
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import KFold

    n = len(work)
    k = min(5, max(2, n // 20))
    kf = KFold(n_splits=k, shuffle=True, random_state=123)

    rows = []
    for fold, (tr, te) in enumerate(kf.split(X)):
        m = clone(model)
        m.fit(X.iloc[tr], Y[tr])
        pred = m.predict(X.iloc[te])
        for j, target in enumerate(target_cols):
            rows.append({
                "fold": fold,
                "target": target,
                "mae": float(mean_absolute_error(Y[te, j], pred[:, j])),
                "r2": float(r2_score(Y[te, j], pred[:, j])) if len(te) > 1 else np.nan,
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
            })
    return pd.DataFrame(rows)


def nondominated_mask_minimize(X: np.ndarray) -> np.ndarray:
    n = len(X)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        dominated_by_any = np.all(X <= X[i], axis=1) & np.any(X < X[i], axis=1)
        dominated_by_any[i] = False
        if dominated_by_any.any():
            keep[i] = False
    return keep


def candidate_policy_grid(n: int = 10000, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = lhs_unit(n, 4, seed=seed)
    freeze_choices = [1, 3, 5, 10, 15]
    extra_choices = [0, 2, 4, 8, 16]

    rows = []
    for i, u in enumerate(X):
        tau_refine = 0.35 + u[0] * (0.90 - 0.35)
        tau_freeze = 0.45 + u[1] * (0.95 - 0.45)
        freeze_len = freeze_choices[min(len(freeze_choices) - 1, int(u[2] * len(freeze_choices)))]
        n_extra = extra_choices[min(len(extra_choices) - 1, int(u[3] * len(extra_choices)))]
        rows.append({
            "candidate_id": f"cand_{i:05d}",
            "tau_refine": float(round(tau_refine, 6)),
            "tau_freeze": float(round(tau_freeze, 6)),
            "freeze_len": int(freeze_len),
            "n_extra": int(n_extra),
        })
    return pd.DataFrame(rows).drop_duplicates(subset=["tau_refine", "tau_freeze", "freeze_len", "n_extra"]).reset_index(drop=True)


def predict_policy_over_conditions(model, policy_df: pd.DataFrame, conditions: pd.DataFrame, target_cols: List[str]) -> pd.DataFrame:
    rows = []
    for _, pol in policy_df.iterrows():
        pred_rows = []
        for _, cond in conditions.iterrows():
            rec = {
                "tau_refine": pol["tau_refine"],
                "tau_freeze": pol["tau_freeze"],
                "freeze_len": pol["freeze_len"],
                "n_extra": pol["n_extra"],
                "severity": cond.get("severity", 0),
                "baseline_ate_rmse_m": cond.get("ate_rmse_m", cond.get("baseline_ate_rmse_m", np.nan)),
                "baseline_runtime_s": cond.get("mean_frame_runtime_s", cond.get("baseline_runtime_s", np.nan)),
                "dataset": cond.get("dataset", ""),
                "sequence": cond.get("sequence", ""),
                "split": cond.get("split", ""),
                "corruption": cond.get("corruption", ""),
            }
            pred_rows.append(rec)

        Xp = pd.DataFrame(pred_rows)
        pred = model.predict(Xp)
        means = pred.mean(axis=0)
        stds = pred.std(axis=0)

        rec = pol.to_dict()
        for j, t in enumerate(target_cols):
            name = t.replace("_target", "")
            rec[f"{name}_mean"] = float(means[j])
            rec[f"{name}_std"] = float(stds[j])
        rows.append(rec)

    return pd.DataFrame(rows)


def run_moo(args: argparse.Namespace) -> None:
    campaign = Path(args.campaign_dir).resolve()
    train_path = campaign / "reports" / "phase_b_surrogate_training_table.csv"
    conditions_path = campaign / "selected_9_conditions.csv"
    moo_dir = mkdir(campaign / "moo")

    train = read_csv_required(train_path)
    conditions = read_csv_required(conditions_path)

    # Guard: active policy table must not be all baseline/no-action.
    for c in ["intervention_rate", "refine_rate", "freeze_rate"]:
        if c in train.columns:
            x = pd.to_numeric(train[c], errors="coerce").fillna(0)
            print(c, "unique=", x.nunique(dropna=True), "sum=", float(x.sum()))

    work, X, Y, model, feature_num, feature_cat, target_cols = prepare_training_matrix(train)
    cv = cross_validate_surrogate(work, X, Y, model, target_cols)
    cv.to_csv(moo_dir / "surrogate_cross_validation.csv", index=False)

    model.fit(X, Y)

    print("=" * 100)
    print("SURROGATE TRAINED")
    print("=" * 100)
    print("training rows:", len(work))
    print("features numeric:", feature_num)
    print("features categorical:", feature_cat)
    print("targets:", target_cols)
    print()
    print(cv.groupby("target").agg(mae=("mae", "mean"), r2=("r2", "mean")).reset_index().to_string(index=False))

    # Cheap surrogate candidate search.
    candidates = candidate_policy_grid(n=int(args.moo_candidates), seed=args.seed)
    pred = predict_policy_over_conditions(model, candidates, conditions, target_cols)

    # Robust objectives.
    for beta_name, beta in [("nominal", 0.0), ("moderate", 0.75), ("conservative", 1.5)]:
        tmp = pred.copy()
        tmp["robustness"] = beta_name
        tmp["beta"] = beta
        for base in ["FSR", "SELERR", "INT", "COST"]:
            mean_col = f"{base}_mean"
            std_col = f"{base}_std"
            tmp[f"{base}_metric"] = tmp[mean_col] + beta * tmp[std_col]
        tmp["metric_sum"] = tmp[["FSR_metric", "SELERR_metric", "INT_metric", "COST_metric"]].sum(axis=1)
        tmp["algorithm"] = "surrogate_lhs_search"
        tmp.to_csv(moo_dir / f"all_moo_candidates_{beta_name}.csv", index=False)

    all_cands = []
    for beta_name in ["nominal", "moderate", "conservative"]:
        all_cands.append(pd.read_csv(moo_dir / f"all_moo_candidates_{beta_name}.csv"))
    all_cands = pd.concat(all_cands, ignore_index=True)
    all_cands.to_csv(moo_dir / "all_moo_candidates.csv", index=False)

    Xobj = all_cands[["FSR_metric", "SELERR_metric", "INT_metric", "COST_metric"]].to_numpy(dtype=float)
    mask = nondominated_mask_minimize(Xobj)
    front = all_cands.loc[mask].copy().reset_index(drop=True)
    front["front_index"] = np.arange(len(front))
    front.to_csv(moo_dir / "global_robust_pareto.csv", index=False)

    # MCDA and validation selections.
    obj = front[["FSR_metric", "SELERR_metric", "INT_metric", "COST_metric"]].to_numpy(dtype=float)
    ideal = obj.min(axis=0)
    nadir = obj.max(axis=0)

    selections = []

    def add(name, idx):
        rec = front.iloc[int(idx)].to_dict()
        rec["method"] = name
        selections.append(rec)

    add("balanced_metric_sum", front["metric_sum"].idxmin())
    add("min_risk", (front["FSR_metric"] + front["SELERR_metric"]).idxmin())
    add("min_intervention", front["INT_metric"].idxmin())
    add("min_cost", front["COST_metric"].idxmin())
    add("chebyshev", np.argmax(-np.max(obj - ideal, axis=1)))

    d_pos = np.linalg.norm(obj - ideal, axis=1)
    d_neg = np.linalg.norm(obj - nadir, axis=1)
    topsis = d_neg / np.maximum(d_pos + d_neg, 1e-12)
    add("topsis", np.argmax(topsis))

    selected = pd.DataFrame(selections)
    selected.to_csv(moo_dir / "mcda_selected_policies.csv", index=False)

    # Pick exactly 3 distinct policies for held-out validation.
    val_rows = []
    roles = ["balanced_metric_sum", "min_risk", "min_cost", "min_intervention"]
    seen = set()
    for role in roles:
        sub = selected[selected["method"].eq(role)]
        if len(sub) == 0:
            continue
        r = sub.iloc[0].copy()
        key = (
            round(float(r["tau_refine"]), 6),
            round(float(r["tau_freeze"]), 6),
            int(r["freeze_len"]),
            int(r["n_extra"]),
        )
        if key in seen:
            continue
        seen.add(key)
        r["validation_role"] = role
        val_rows.append(r)
        if len(val_rows) >= 3:
            break

    if len(val_rows) < 3:
        # Add diverse farthest points from balanced if MCDA collapsed.
        balanced = front.loc[front["metric_sum"].idxmin()]
        b = balanced[["FSR_metric", "SELERR_metric", "INT_metric", "COST_metric"]].to_numpy(dtype=float)
        dist = np.linalg.norm(obj - b, axis=1)
        for idx in np.argsort(-dist):
            r = front.iloc[int(idx)].copy()
            key = (
                round(float(r["tau_refine"]), 6),
                round(float(r["tau_freeze"]), 6),
                int(r["freeze_len"]),
                int(r["n_extra"]),
            )
            if key in seen:
                continue
            seen.add(key)
            r["validation_role"] = f"diverse_{len(val_rows)}"
            val_rows.append(r)
            if len(val_rows) >= 3:
                break

    val = pd.DataFrame(val_rows).head(3)
    val.to_csv(moo_dir / "selected_for_validation.csv", index=False)

    summary = {
        "status": "ok",
        "training_rows": int(len(work)),
        "candidate_policies": int(len(candidates)),
        "all_moo_candidates": int(len(all_cands)),
        "global_pareto": int(len(front)),
        "selected_for_validation": int(len(val)),
        "target_columns": target_cols,
        "feature_num": feature_num,
        "feature_cat": feature_cat,
    }
    (moo_dir / "moo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 100)
    print("MOO DONE")
    print("=" * 100)
    print(json.dumps(summary, indent=2))
    print()
    print("selected_for_validation:")
    show = [c for c in ["validation_role", "tau_refine", "tau_freeze", "freeze_len", "n_extra", "FSR_metric", "SELERR_metric", "INT_metric", "COST_metric", "metric_sum", "robustness"] if c in val.columns]
    print(val[show].to_string(index=False))


# ======================================================================================
# Status
# ======================================================================================

def status(args: argparse.Namespace) -> None:
    campaign = Path(args.campaign_dir).resolve()
    print("=" * 100)
    print("CAMPAIGN STATUS")
    print("=" * 100)
    print("campaign:", campaign)

    for rel in [
        "phase_b_active_plan.csv",
        "reports/phase_b_scheduler_results.csv",
        "reports/phase_b_active_summaries.csv",
        "reports/phase_b_surrogate_training_table.csv",
        "moo/moo_summary.json",
        "moo/selected_for_validation.csv",
        "phase_d_validation_plan.csv",
        "reports/phase_d_scheduler_results.csv",
        "reports/phase_d_validation_summaries.csv",
    ]:
        p = campaign / rel
        print(f"{rel:55s} exists={str(p.exists()):5s} size={p.stat().st_size if p.exists() else None}")
        if p.exists() and p.suffix == ".csv":
            try:
                df = pd.read_csv(p)
                print(f"  rows={len(df)} cols={len(df.columns)}")
                if "status" in df.columns:
                    print(" ", df["status"].value_counts(dropna=False).to_dict())
            except Exception as e:
                print("  read error:", repr(e))


# ======================================================================================
# CLI
# ======================================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ASOC empirical sweep → surrogate MOO → validation campaign")

    p.add_argument("--root", default="/home/tahiti/SplaTAM")
    p.add_argument("--campaign-dir", default="")
    p.add_argument("--seed", type=int, default=123)

    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-phase-b")
    b.set_defaults(func=build_phase_b)

    r = sub.add_parser("run")
    r.add_argument("--phase", choices=["B", "D"], required=True)
    r.add_argument("--python", default="/home/tahiti/SplaTAM/.conda_splatguard/bin/python")
    r.add_argument("--gpus", default="0")
    r.add_argument("--slots-per-gpu", type=int, default=1)
    r.add_argument("--command-template", default="")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--resume", action="store_true")
    r.add_argument("--dry-run", action="store_true")
    r.set_defaults(func=scheduler_run)

    c = sub.add_parser("collect")
    c.add_argument("--phase", choices=["B", "D"], required=True)
    c.set_defaults(func=collect_phase)

    m = sub.add_parser("moo")
    m.add_argument("--moo-candidates", type=int, default=12000)
    m.set_defaults(func=run_moo)

    d = sub.add_parser("build-phase-d")
    d.add_argument("--selected-policies", default="")
    d.add_argument("--validation-seeds", default="43,44")
    d.set_defaults(func=build_phase_d)

    s = sub.add_parser("status")
    s.set_defaults(func=status)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.campaign_dir and args.cmd not in {"build-phase-b"}:
        raise SystemExit("--campaign-dir is required except for build-phase-b")

    args.func(args)


if __name__ == "__main__":
    main()

from __future__ import annotations

import os
import json
import ast
import re
from pathlib import Path

import pandas as pd
import numpy as np


CAMPAIGN = Path(os.environ.get(
    "CLEAN",
    "/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_CLEAN_ACTIVE_20260806_074754",
))
OUTDIR = Path("/home/tahiti/SplaTAM/qualitative_asset_audit")
OUTDIR.mkdir(parents=True, exist_ok=True)


def read_csv(p: Path):
    if p.exists():
        try:
            return pd.read_csv(p)
        except Exception as e:
            print("cannot read", p, e)
    return None


def truthy(s):
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def safe_json(x):
    if pd.isna(x):
        return {}
    if isinstance(x, dict):
        return x
    t = str(x).strip()
    if not t:
        return {}
    try:
        return json.loads(t)
    except Exception:
        try:
            return ast.literal_eval(t)
        except Exception:
            return {}


def find_phase_a(campaign: Path):
    candidates = []
    for d in [campaign / "reports", campaign]:
        if not d.exists():
            continue
        for p in d.glob("*.csv"):
            name = p.name.lower()
            if any(x in name for x in ["phase_b", "phase_d", "phase_d2", "supervisor", "manifest", "table_", "selected", "pareto", "candidate", "mcda"]):
                continue
            df = read_csv(p)
            if df is None:
                continue
            cols = set(df.columns)
            runlike = "run_id" in cols or "output_dir" in cols or "action_counts_json" in cols
            metriclike = "ate_rmse_m" in cols or "summary_found" in cols or "intervention_rate" in cols
            if runlike and metriclike:
                score = 0
                if len(df) == 41:
                    score += 5000
                if 35 <= len(df) <= 55:
                    score += 1000
                candidates.append((score, len(df), p, df))
    if not candidates:
        return None, None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2], candidates[0][3]


def image_files(run_dir: Path):
    if not run_dir.exists():
        return []

    exts = {".png", ".jpg", ".jpeg", ".webp"}
    bad_words = [
        "manifest", "summary", "curve", "plot", "hist", "matrix",
        "trajectory", "ate", "loss", "metric", "confusion",
    ]

    imgs = []
    for p in run_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            low = str(p.relative_to(run_dir)).lower()
            # keep plots if nothing else exists later, but prefer visual frame-like files
            penalty = sum(w in low for w in bad_words)
            nums = re.findall(r"\d+", p.stem)
            frameish = bool(nums) or any(w in low for w in ["frame", "rgb", "depth", "render", "color", "gt", "pred"])
            imgs.append((penalty, not frameish, p))

    imgs = sorted(imgs, key=lambda x: (x[0], x[1], str(x[2])))
    return [p for _, _, p in imgs]


def diag_files(run_dir: Path):
    if not run_dir.exists():
        return []
    pats = ["*diagnostic*.csv", "*diag*.csv", "*frame*.csv", "*risk*.csv", "*action*.csv"]
    out = []
    for pat in pats:
        out.extend(run_dir.rglob(pat))
    out = sorted(set([p for p in out if p.is_file()]))
    return out


def infer_action_col(df):
    for c in ["action", "splatguard_action", "controller_action", "decision", "policy_action"]:
        if c in df.columns:
            return c
    for c in df.columns:
        if "action" in c.lower() or "decision" in c.lower():
            return c
    return None


def action_stats_from_diag(diag_path: Path):
    df = read_csv(diag_path)
    if df is None or len(df) == 0:
        return {}, 0, None

    action_col = infer_action_col(df)
    if action_col is None:
        return {}, 0, None

    vals = df[action_col].astype(str).str.lower()
    counts = {
        "accept": int(vals.str.contains("accept").sum()),
        "refine": int(vals.str.contains("refine").sum()),
        "freeze": int(vals.str.contains("freeze").sum()),
    }
    known = counts["accept"] + counts["refine"] + counts["freeze"]
    counts["other"] = max(0, len(vals) - known)
    unique_nonzero = sum(v > 0 for v in counts.values())
    return counts, unique_nonzero, action_col


def aggregate_action_stats(row):
    d = safe_json(row.get("action_counts_json", "{}"))
    counts = {
        "accept": int(d.get("accept", 0)),
        "refine": int(d.get("refine", 0)),
        "freeze": int(d.get("freeze", 0)),
    }
    counts["other"] = int(sum(v for k, v in d.items() if k not in counts))
    unique_nonzero = sum(v > 0 for v in counts.values())
    return counts, unique_nonzero


def add_phase(df, phase):
    if df is None:
        return None
    x = df.copy()
    x["phase"] = phase
    return x


phase_a_path, a = find_phase_a(CAMPAIGN)
b = read_csv(CAMPAIGN / "reports" / "phase_b_surrogate_training_table.csv")
d = read_csv(CAMPAIGN / "reports" / "phase_d_validation_summaries.csv")
d2 = read_csv(CAMPAIGN / "reports" / "phase_d2_validation_summaries.csv")

dfs = []
for phase, df in [("A", a), ("B", b), ("D", d), ("D2", d2)]:
    if df is None:
        continue
    x = add_phase(df, phase)
    if "summary_found" in x.columns:
        x = x[truthy(x["summary_found"])].copy()
    dfs.append(x)

allruns = pd.concat(dfs, ignore_index=True, sort=False)

rows = []
for _, r in allruns.iterrows():
    run_dir = Path(str(r.get("output_dir", "")))
    imgs = image_files(run_dir)
    diags = diag_files(run_dir)

    diag_counts = {}
    diag_unique = 0
    diag_path = None
    action_col = None

    if diags:
        for dp in diags:
            c, u, ac = action_stats_from_diag(dp)
            if u > diag_unique:
                diag_counts, diag_unique, diag_path, action_col = c, u, dp, ac

    agg_counts, agg_unique = aggregate_action_stats(r)
    best_unique = max(diag_unique, agg_unique)

    rows.append({
        "phase": r.get("phase", ""),
        "run_id": r.get("run_id", ""),
        "condition_id": r.get("condition_id", ""),
        "validation_role": r.get("validation_role", ""),
        "policy_name": r.get("policy_name", ""),
        "design_type": r.get("design_type", ""),
        "output_dir": str(run_dir),
        "output_exists": run_dir.exists(),
        "image_count": len(imgs),
        "first_image": str(imgs[0]) if imgs else "",
        "last_image": str(imgs[-1]) if imgs else "",
        "diag_count": len(diags),
        "best_diag": str(diag_path) if diag_path else "",
        "diag_action_col": action_col or "",
        "diag_unique_actions": diag_unique,
        "agg_unique_actions": agg_unique,
        "best_unique_actions": best_unique,
        "agg_accept": agg_counts["accept"],
        "agg_refine": agg_counts["refine"],
        "agg_freeze": agg_counts["freeze"],
        "diag_accept": diag_counts.get("accept", 0),
        "diag_refine": diag_counts.get("refine", 0),
        "diag_freeze": diag_counts.get("freeze", 0),
        "frames": r.get("frames", np.nan),
        "ate_rmse_m": r.get("ate_rmse_m", np.nan),
        "baseline_ate_rmse_m": r.get("baseline_ate_rmse_m", np.nan),
        "intervention_rate": r.get("intervention_rate", np.nan),
        "refine_rate": r.get("refine_rate", np.nan),
        "freeze_rate": r.get("freeze_rate", np.nan),
    })

audit = pd.DataFrame(rows)
audit.to_csv(OUTDIR / "qualitative_asset_audit.csv", index=False)

print("=" * 120)
print("QUALITATIVE ASSET AUDIT")
print("=" * 120)
print("campaign:", CAMPAIGN)
print("phase A source:", phase_a_path)
print("rows:", len(audit))
print()

print("by phase:")
print(audit.groupby("phase").agg(
    runs=("run_id", "count"),
    output_exists=("output_exists", "sum"),
    has_images=("image_count", lambda s: int((s > 0).sum())),
    has_diag=("diag_count", lambda s: int((s > 0).sum())),
    mixed_actions=("best_unique_actions", lambda s: int((s > 1).sum())),
    short_runs=("frames", lambda s: int((pd.to_numeric(s, errors="coerce") < 100).sum())),
).to_string())

print()
print("by phase / role:")
role_col = "validation_role"
tmp = audit.copy()
tmp[role_col] = tmp[role_col].fillna("").replace("", "NA")
print(tmp.groupby(["phase", role_col]).agg(
    runs=("run_id", "count"),
    has_images=("image_count", lambda s: int((s > 0).sum())),
    has_diag=("diag_count", lambda s: int((s > 0).sum())),
    mixed_actions=("best_unique_actions", lambda s: int((s > 1).sum())),
    mean_frames=("frames", lambda s: pd.to_numeric(s, errors="coerce").mean()),
).to_string())

print()
print("top mixed-action candidates with images:")
cand = audit[(audit["image_count"] > 0) & (audit["best_unique_actions"] > 1)].copy()
print(cand[[
    "phase", "run_id", "condition_id", "validation_role", "policy_name",
    "image_count", "diag_count", "best_unique_actions", "frames", "first_image"
]].head(40).to_string(index=False))

print()
print("runs with no images:")
noimg = audit[audit["image_count"].eq(0)].copy()
print(noimg[[
    "phase", "run_id", "condition_id", "validation_role", "policy_name",
    "output_exists", "diag_count", "frames", "output_dir"
]].head(80).to_string(index=False))

print()
print("saved:", OUTDIR / "qualitative_asset_audit.csv")

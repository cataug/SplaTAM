from __future__ import annotations

import os
import re
import ast
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Patch, FancyBboxPatch
from matplotlib.collections import LineCollection


ROOT = Path("/home/tahiti/SplaTAM")
ART = ROOT / "splatguard_artifacts"

DEFAULT_CLEAN = Path(os.environ.get(
    "CLEAN",
    "/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_CLEAN_ACTIVE_20260806_074754",
))
DEFAULT_OUTDIR = ROOT / "wow_figures_v3_DEEP_ALL_RUNS"

BG = "#FCFBF7"
GRID = "#D8D1C7"
BLACK = "#000000"
RED = "#D00000"
WHITE = "#FFFFFF"

PASTELS = [
    "#A8DADC", "#F4A8B8", "#CDB4DB", "#BDE0FE",
    "#FFD6A5", "#D8F3DC", "#E9C46A", "#C7CEEA",
    "#FFDAC1", "#B5EAD7", "#E2F0CB", "#F6DFEB",
    "#F1C0E8", "#CFBAF0", "#90DBF4", "#98F5E1",
]

ACTION_COLORS = {
    "accept": "#D8F3DC",
    "refine": "#BDE0FE",
    "freeze": "#F4A8B8",
    "other": "#E9C46A",
}

ROLE_COLORS = {
    "accept_control": "#D8F3DC",
    "active_refine": "#BDE0FE",
    "active_freeze": "#CDB4DB",
    "balanced_metric_sum": "#A8DADC",
    "min_cost": "#FFD6A5",
    "min_intervention": "#F4A8B8",
}

DESIGN_COLORS = {
    "control": "#D8F3DC",
    "active_refine": "#BDE0FE",
    "active_freeze": "#F4A8B8",
    "low_refine": "#C7CEEA",
    "low_freeze": "#FFDAC1",
    "hybrid": "#CDB4DB",
}

MATRIX_CMAP = "RdYlGn"
DIVERGE_CMAP = "PiYG"


def set_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "axes.facecolor": BG,
        "axes.edgecolor": BLACK,
        "axes.linewidth": 1.2,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "grid.alpha": 0.65,
        "font.family": "DejaVu Sans",
        "font.size": 18,
        "axes.titlesize": 28,
        "axes.labelsize": 23,
        "xtick.labelsize": 17,
        "ytick.labelsize": 17,
        "legend.fontsize": 16,
        "legend.title_fontsize": 18,
        "figure.titlesize": 34,
        "patch.edgecolor": BLACK,
        "patch.linewidth": 0.9,
        "lines.linewidth": 2.5,
        "lines.markersize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def mkdirs(outdir: Path) -> tuple[Path, Path]:
    (outdir / "png").mkdir(parents=True, exist_ok=True)
    (outdir / "pdf").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)
    return outdir / "png", outdir / "pdf"


def save(fig: plt.Figure, outdir: Path, name: str, saved: list[str]) -> None:
    png = outdir / "png" / f"{name}.png"
    pdf = outdir / "pdf" / f"{name}.pdf"
    fig.savefig(png, dpi=270, bbox_inches="tight")
    fig.savefig(pdf, dpi=270, bbox_inches="tight")
    saved.append(str(png))
    saved.append(str(pdf))
    print("saved:", png)
    print("saved:", pdf)
    plt.close(fig)


def read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as e:
        print("[WARN] cannot read", path, e)
        return None


def truthy(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def clean_found(df: pd.DataFrame | None) -> pd.DataFrame | None:
    if df is None:
        return None
    if "summary_found" in df.columns:
        return df[truthy(df["summary_found"])].copy()
    return df.copy()


def numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def safe_json(x) -> dict:
    if pd.isna(x):
        return {}
    if isinstance(x, dict):
        return x
    txt = str(x).strip()
    if not txt:
        return {}
    try:
        return json.loads(txt)
    except Exception:
        try:
            return ast.literal_eval(txt)
        except Exception:
            return {}


def parse_actions(df: pd.DataFrame | None) -> pd.DataFrame | None:
    if df is None:
        return None
    out = df.copy()
    if "action_counts_json" not in out.columns:
        for k in ["accept", "refine", "freeze", "other"]:
            out[f"{k}_count"] = 0.0
            out[f"{k}_prop"] = 0.0
        out["action_total"] = np.nan
        return out

    rows = []
    for s in out["action_counts_json"].fillna("{}"):
        d = safe_json(s)
        accept = float(d.get("accept", 0))
        refine = float(d.get("refine", 0))
        freeze = float(d.get("freeze", 0))
        other = float(sum(v for k, v in d.items() if k not in ["accept", "refine", "freeze"]))
        total = accept + refine + freeze + other
        rows.append((accept, refine, freeze, other, total))

    a = pd.DataFrame(rows, columns=["accept_count", "refine_count", "freeze_count", "other_count", "action_total"], index=out.index)
    out = pd.concat([out, a], axis=1)
    for k in ["accept", "refine", "freeze", "other"]:
        out[f"{k}_prop"] = np.where(out["action_total"] > 0, out[f"{k}_count"] / out["action_total"], 0.0)
    return out


def norm01(x) -> pd.Series:
    x = pd.to_numeric(x, errors="coerce")
    lo = x.min()
    hi = x.max()
    if pd.isna(lo) or pd.isna(hi) or abs(hi - lo) < 1e-12:
        return pd.Series(np.zeros(len(x)), index=x.index)
    return (x - lo) / (hi - lo)


def short(s: str, maxlen: int = 34) -> str:
    s = str(s)
    s = s.replace("rgbd_dataset_freiburg2_360_kidnap", "TUM kidnap")
    s = s.replace("Replica", "Rep")
    s = s.replace("office", "off")
    s = s.replace("room", "rm")
    s = s.replace("rgb_depth_desync", "desync")
    s = s.replace("depth_noise", "depth")
    s = s.replace("motion_blur", "blur")
    s = s.replace("__", "\n")
    s = s.replace("_", "\n")
    if len(s) > maxlen:
        s = s[:maxlen - 1] + "…"
    return s


def short_role(s: str) -> str:
    mapping = {
        "accept_control": "accept\ncontrol",
        "active_refine": "active\nrefine",
        "active_freeze": "active\nfreeze",
        "balanced_metric_sum": "balanced\nmetric",
        "min_cost": "min\ncost",
        "min_intervention": "min\nintervention",
    }
    return mapping.get(str(s), short(s))


def short_campaign(p: Path) -> str:
    name = p.name
    if "CLEAN_ACTIVE" in name:
        return "clean\nactive"
    if "FULL_ACTIVE" in name:
        return "first\nfull active"
    if "PROXY_REBUILT" in name:
        return "proxy\nrebuilt"
    if "072011" in name:
        return "first\nproxy"
    return name.replace("asoc_", "").replace("campaign_", "").replace("_", "\n")[:40]


def discover_campaigns(clean_path: Path, extra: list[str]) -> list[Path]:
    paths = []
    if clean_path.exists():
        paths.append(clean_path)

    known = [
        ART / "asoc_empirical_moo_campaign_FULL_ACTIVE_20260806_065746",
        ART / "asoc_moo_softconstraint_20260805_072011_PROXY_REBUILT_20260805_203927",
    ]
    for p in known:
        if p.exists():
            paths.append(p)

    if os.environ.get("ASOC_VIS_SCAN_ALL", "0") == "1" and ART.exists():
        for p in ART.glob("asoc*campaign*"):
            if p.is_dir():
                paths.append(p)

    for e in extra:
        p = Path(e)
        if p.exists():
            paths.append(p)

    # dedupe stable
    seen = set()
    out = []
    for p in paths:
        rp = str(p.resolve())
        if rp not in seen:
            seen.add(rp)
            out.append(p.resolve())
    return out




# PHASE_A_AUTO_DETECT_V1
# Detect early/pilot empirical runs, e.g. the old 41-run preliminary sweep.
def detect_phase_a_report(camp: Path) -> pd.DataFrame | None:
    candidates = []

    search_dirs = []
    if (camp / "reports").exists():
        search_dirs.append(camp / "reports")
    search_dirs.append(camp)

    for d in search_dirs:
        for p in sorted(d.glob("*.csv")):
            name = p.name.lower()

            # Skip known later phases and housekeeping files.
            if any(x in name for x in [
                "phase_b", "phase_d", "phase_d2",
                "supervisor", "manifest", "figures",
                "table_", "selected_for_validation",
                "pareto", "candidate", "mcda",
            ]):
                continue

            df = read_csv(p)
            if df is None or len(df) == 0:
                continue

            cols = set(df.columns)
            runlike = (
                "run_id" in cols or
                "config_path" in cols or
                "output_dir" in cols or
                "action_counts_json" in cols
            )
            metriclike = (
                "ate_rmse_m" in cols or
                "summary_found" in cols or
                "intervention_rate" in cols or
                "FSR_target" in cols or
                "SELERR_target" in cols
            )

            if not (runlike and metriclike):
                continue

            n = len(df)

            score = 0
            if 35 <= n <= 55:
                score += 1000
            if n == 41:
                score += 5000
            if any(k in name for k in ["phase_a", "pilot", "prelim", "initial", "smoke", "early"]):
                score += 500
            if "summary" in name or "summaries" in name:
                score += 150
            if "run" in name:
                score += 50

            candidates.append((score, n, p, df))

    if not candidates:
        return None

    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    score, n, path, df = candidates[0]

    out = df.copy()
    out["phase_a_source_path"] = str(path)
    out["phase"] = "A"
    print("[Phase A auto-detect]", n, "rows:", path)
    return out


def load_campaign(camp: Path) -> dict[str, pd.DataFrame | None]:
    reports = camp / "reports"

    data = {
        "campaign_dir": camp,
        "B": read_csv(reports / "phase_b_surrogate_training_table.csv"),
        "B_summaries": read_csv(reports / "phase_b_active_summaries.csv"),
        "B_supervisor": read_csv(reports / "phase_b_clean_supervisor_results.csv"),
        "D": read_csv(reports / "phase_d_validation_summaries.csv"),
        "D2": read_csv(reports / "phase_d2_validation_summaries.csv"),
        "phase_b_plan": read_csv(camp / "phase_b_active_plan.csv"),
        "phase_d_plan": read_csv(camp / "phase_d_validation_plan.csv"),
        "phase_d2_plan": read_csv(camp / "phase_d2_validation_plan.csv"),
        "A": detect_phase_a_report(camp),
    }

    # MOO variants
    moo_dir = camp / "moo"
    for name in [
        "selected_for_validation.csv",
        "mcda_selected_policies.csv",
        "global_robust_pareto.csv",
        "candidate_predictions.csv",
        "pareto_candidates.csv",
        "moo_candidates.csv",
    ]:
        data[f"moo_{name.replace('.csv','')}"] = read_csv(moo_dir / name)

    return data


def all_phase_frames(campaigns: list[dict]) -> pd.DataFrame:
    rows = []
    for cd in campaigns:
        camp = cd["campaign_dir"]
        cname = short_campaign(camp)
        for phase in ["A", "B", "D", "D2"]:
            df = cd.get(phase)
            if df is None:
                continue
            tmp = df.copy()
            tmp["campaign"] = cname
            tmp["campaign_path"] = str(camp)
            tmp["phase"] = phase
            rows.append(tmp)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True, sort=False)


def add_deltas(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in [
        "ate_rmse_m", "ate_p95_m", "baseline_ate_rmse_m", "baseline_ate_p95_m",
        "mean_frame_runtime_s", "baseline_runtime_s",
        "intervention_rate", "refine_rate", "freeze_rate", "frames",
        "FSR_target", "SELERR_target", "INT_target", "COST_target",
    ]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")

    if {"ate_rmse_m", "baseline_ate_rmse_m"}.issubset(out.columns):
        out["ate_gain_m"] = out["baseline_ate_rmse_m"] - out["ate_rmse_m"]
        out["rel_ate"] = out["ate_rmse_m"] / out["baseline_ate_rmse_m"].replace(0, np.nan)

    if {"mean_frame_runtime_s", "baseline_runtime_s"}.issubset(out.columns):
        out["runtime_delta_s"] = out["mean_frame_runtime_s"] - out["baseline_runtime_s"]
        out["rel_runtime"] = out["mean_frame_runtime_s"] / out["baseline_runtime_s"].replace(0, np.nan)

    if "frames" in out.columns:
        out["short_run"] = out["frames"] < 100
    return out


def bbox_number(ax, x, y, txt, fontsize=11, color=BLACK):
    ax.text(
        x, y, txt,
        ha="center", va="center",
        fontsize=fontsize,
        color=color,
        bbox=dict(
            boxstyle="round,pad=0.18,rounding_size=0.08",
            facecolor=WHITE,
            edgecolor=RED,
            linewidth=0.9,
            alpha=0.96,
        ),
        zorder=5,
    )


def matrix_plot(
    fig,
    ax,
    mat: pd.DataFrame,
    title: str,
    cbar_label: str,
    cmap: str = MATRIX_CMAP,
    center: float | None = None,
    annotate: bool = True,
    fmt: str = ".2f",
    fontsize: int = 10,
) -> None:
    vals = mat.values.astype(float)

    if center is not None:
        lim = np.nanmax(np.abs(vals - center))
        if not np.isfinite(lim) or lim < 1e-12:
            lim = 1.0
        im = ax.imshow(vals, aspect="auto", cmap=cmap, vmin=center - lim, vmax=center + lim)
    else:
        im = ax.imshow(vals, aspect="auto", cmap=cmap)

    ax.set_title(title, pad=18)
    ax.set_xticks(np.arange(len(mat.columns)))
    ax.set_xticklabels([short_role(c) for c in mat.columns], rotation=0)
    ax.set_yticks(np.arange(len(mat.index)))
    ax.set_yticklabels([short(i, 50) for i in mat.index], rotation=0)

    for i in range(vals.shape[0] + 1):
        ax.axhline(i - 0.5, color=BLACK, lw=0.6)
    for j in range(vals.shape[1] + 1):
        ax.axvline(j - 0.5, color=BLACK, lw=0.6)

    if annotate:
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v = vals[i, j]
                if np.isfinite(v):
                    bbox_number(ax, j, i, format(v, fmt), fontsize=fontsize)

    cb = fig.colorbar(im, ax=ax, fraction=0.030, pad=0.018)
    cb.set_label(cbar_label)


def legend_patches(mapping: dict[str, str]) -> list[Patch]:
    return [Patch(facecolor=v, edgecolor=BLACK, label=k) for k, v in mapping.items()]


# ======================================================================================
# FIGURES
# ======================================================================================

def fig_01_campaign_atlas(outdir: Path, campaigns: list[dict], saved: list[str]) -> None:
    rows = []
    for cd in campaigns:
        camp = cd["campaign_dir"]
        cname = short_campaign(camp)
        for phase in ["A", "B", "D", "D2"]:
            df = cd.get(phase)
            if df is None:
                continue
            total = len(df)
            found = int(truthy(df["summary_found"]).sum()) if "summary_found" in df.columns else total
            missing = total - found
            rows.append({
                "campaign": cname,
                "phase": phase,
                "total": total,
                "found": found,
                "missing": missing,
            })

    if not rows:
        return

    tab = pd.DataFrame(rows)
    labels = [one_line(str(r.campaign) + " " + str(r.phase), 34) for _, r in tab.iterrows()]
    y = np.arange(len(tab))

    fig_h = max(8, 0.55 * len(tab))
    fig, ax = plt.subplots(figsize=(15, fig_h))

    colors = [PASTELS[i % len(PASTELS)] for i in range(len(tab))]
    ax.barh(y, tab["found"], color=colors, edgecolor=BLACK, lw=0.9)
    ax.barh(y, tab["missing"], left=tab["found"], color="#F8EDEB", edgecolor=BLACK, lw=0.9, hatch="//")

    xmax = tab["total"].max()
    for i, r in tab.iterrows():
        bbox_number(ax, r["found"] / 2 if r["found"] else 0, i, str(int(r["found"])), fontsize=15)
        if r["missing"] > 0:
            bbox_number(ax, r["found"] + r["missing"] / 2, i, str(int(r["missing"])), fontsize=15)
        ax.text(r["total"] + xmax * 0.025, i, f"total {int(r['total'])}", va="center", fontsize=16)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("runs")
    ax.set_title("All-campaign atlas: completed vs missing")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, xmax * 1.25)

    ax.legend(
        handles=[
            Patch(facecolor="#D8F3DC", edgecolor=BLACK, label="completed"),
            Patch(facecolor="#F8EDEB", edgecolor=BLACK, hatch="//", label="missing"),
        ],
        frameon=True, facecolor=BG, edgecolor=BLACK, loc="lower right",
    )

    save(fig, outdir, "01_all_campaign_atlas_coverage", saved)


def fig_02_phase_action_flow(outdir: Path, all_df: pd.DataFrame, saved: list[str]) -> None:
    if all_df.empty or "action_counts_json" not in all_df.columns:
        return

    df = parse_actions(clean_found(all_df))
    if df is None or len(df) == 0:
        return

    grp = df.groupby(["campaign", "phase"])[["accept_count", "refine_count", "freeze_count", "other_count"]].sum().reset_index()
    grp["label"] = [one_line(str(c) + " " + str(ph), 34) for c, ph in zip(grp["campaign"], grp["phase"])]

    x = np.arange(len(grp))
    fig, ax = plt.subplots(figsize=(max(16, 1.15 * len(grp)), 9))

    bottom = np.zeros(len(grp))
    for key, lab in [
        ("accept_count", "accept"),
        ("refine_count", "refine"),
        ("freeze_count", "freeze"),
        ("other_count", "other"),
    ]:
        vals = grp[key].values
        ax.bar(x, vals, bottom=bottom, color=ACTION_COLORS[lab], edgecolor=BLACK, lw=0.85, label=lab)
        for i, v in enumerate(vals):
            if v > 0:
                bbox_number(ax, i, bottom[i] + v / 2, f"{int(v)}", fontsize=10)
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(grp["label"], rotation=0)
    ax.set_ylabel("action count")
    ax.set_title("Action flow across campaigns and phases")
    ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK, ncol=4)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)

    save(fig, outdir, "02_action_flow_all_phases", saved)


def fig_03_first_vs_clean_policy_delta(outdir: Path, campaigns: list[dict], saved: list[str]) -> None:
    records = []
    for cd in campaigns:
        cname = short_campaign(cd["campaign_dir"])
        b = clean_found(cd.get("B"))
        if b is None or "policy_name" not in b.columns:
            continue
        cols = [c for c in ["ate_rmse_m", "FSR_target", "SELERR_target", "COST_target", "intervention_rate", "refine_rate", "freeze_rate"] if c in b.columns]
        if not cols:
            continue
        g = b.groupby("policy_name")[cols].mean(numeric_only=True).reset_index()
        g["campaign"] = cname
        records.append(g)

    if len(records) < 2:
        return

    df = pd.concat(records, ignore_index=True)
    pivot = df.pivot_table(index="policy_name", columns="campaign", values="ate_rmse_m", aggfunc="mean")
    if pivot.shape[1] < 2:
        return

    # choose clean and first if present
    cols = list(pivot.columns)
    clean_cols = [c for c in cols if "clean" in c]
    first_cols = [c for c in cols if "first" in c]
    if clean_cols and first_cols:
        a, bcol = first_cols[0], clean_cols[0]
    else:
        a, bcol = cols[0], cols[-1]

    comp = pivot[[a, bcol]].dropna()
    if len(comp) == 0:
        return

    comp["delta"] = comp[bcol] - comp[a]
    comp = comp.sort_values("delta")
    top = pd.concat([comp.head(12), comp.tail(12)]).drop_duplicates()

    fig_h = max(9, 0.55 * len(top))
    fig, ax = plt.subplots(figsize=(14, fig_h))
    y = np.arange(len(top))

    for i, (pol, r) in enumerate(top.iterrows()):
        color = "#BDE0FE" if r["delta"] < 0 else "#F4A8B8"
        ax.plot([r[a], r[bcol]], [i, i], color=BLACK, lw=1.0, alpha=0.75)
        ax.scatter(r[a], i, s=170, color="#D8F3DC", edgecolor=BLACK, lw=0.8, label=a if i == 0 else None)
        ax.scatter(r[bcol], i, s=220, color=color, edgecolor=BLACK, lw=0.8, label=bcol if i == 0 else None)
        bbox_number(ax, r[bcol], i + 0.18, f"{r['delta']:+.2f}", fontsize=10)

    ax.set_yticks(y)
    ax.set_yticklabels([short(p, 45) for p in top.index])
    ax.set_xlabel("mean ATE RMSE")
    ax.set_title(f"Policy drift: {a.replace(chr(10),' ')} → {bcol.replace(chr(10),' ')}")
    ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)

    save(fig, outdir, "03_first_vs_clean_policy_drift_slopegraph", saved)


def fig_04_policy_fingerprint_deep(outdir: Path, all_df: pd.DataFrame, saved: list[str]) -> None:
    if all_df.empty or "policy_name" not in all_df.columns:
        return

    df = clean_found(all_df)
    if df is None:
        return
    cols = [c for c in ["ate_rmse_m", "FSR_target", "SELERR_target", "COST_target", "intervention_rate", "refine_rate", "freeze_rate", "mean_frame_runtime_s"] if c in df.columns]
    if len(cols) < 4:
        return

    g = df.groupby(["phase", "policy_name"])[cols].mean(numeric_only=True).reset_index()
    g["row"] = g["phase"].astype(str) + " :: " + g["policy_name"].astype(str)
    metrics = cols

    mat = g.set_index("row")[metrics].copy()
    mat_norm = mat.apply(norm01, axis=0)
    mat_norm["score"] = mat_norm.mean(axis=1)
    mat_norm = mat_norm.sort_values("score").drop(columns="score")

    # keep readable
    if len(mat_norm) > 45:
        mat_norm = pd.concat([mat_norm.head(25), mat_norm.tail(20)])

    fig_h = max(11, 0.45 * len(mat_norm))
    fig, ax = plt.subplots(figsize=(16, fig_h))
    matrix_plot(
        fig, ax, mat_norm,
        "Deep policy fingerprint matrix across phases",
        "normalized value",
        cmap="Pastel1",
        center=None,
        annotate=True,
        fmt=".2f",
        fontsize=8,
    )
    ax.set_xticklabels([c.replace("_", "\n") for c in mat_norm.columns], rotation=0)
    ax.set_yticklabels([short(x, 52) for x in mat_norm.index], rotation=0)
    save(fig, outdir, "04_deep_policy_fingerprint_matrix", saved)


def fig_05_condition_role_gain_matrix(outdir: Path, all_df: pd.DataFrame, saved: list[str]) -> None:
    df = clean_found(all_df)
    if df is None or df.empty:
        return
    if not {"condition_id", "validation_role", "baseline_ate_rmse_m", "ate_rmse_m"}.issubset(df.columns):
        return

    df = add_deltas(df)
    dd = df[df["phase"].astype(str).isin(["D", "D2"])].copy()
    if dd.empty:
        return

    dd["col"] = dd["phase"].astype(str) + "::" + dd["validation_role"].astype(str)
    piv = dd.pivot_table(index="condition_id", columns="col", values="ate_gain_m", aggfunc="mean")
    piv["mean"] = piv.mean(axis=1)
    piv = piv.sort_values("mean", ascending=False).drop(columns="mean")

    fig_h = max(9, 0.75 * len(piv))
    fig_w = max(15, 1.35 * len(piv.columns))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    matrix_plot(
        fig, ax, piv,
        "Condition × validation-role gain map",
        "baseline ATE − policy ATE, m",
        cmap=DIVERGE_CMAP,
        center=0.0,
        annotate=True,
        fmt=".2f",
        fontsize=9,
    )
    ax.set_xticklabels([short_role(c.replace("D2::", "").replace("D::", "")) + "\n" + c.split("::")[0] for c in piv.columns], rotation=0)
    save(fig, outdir, "05_condition_role_gain_matrix_redboxed_numbers", saved)


def fig_06_intervention_efficacy_quadrants(outdir: Path, all_df: pd.DataFrame, saved: list[str]) -> None:
    df = clean_found(all_df)
    if df is None or df.empty:
        return
    req = ["intervention_rate", "ate_rmse_m", "baseline_ate_rmse_m", "mean_frame_runtime_s"]
    if not all(c in df.columns for c in req):
        return

    df = add_deltas(df)
    df = df[df["phase"].astype(str).isin(["D", "D2", "B"])].copy()
    if df.empty:
        return

    # If B lacks baseline, use FSR/SELERR proxy? Keep only rows with gain.
    df = df[np.isfinite(df.get("ate_gain_m", np.nan))].copy()
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(15, 10))

    roles = sorted(df.get("validation_role", df.get("design_type", pd.Series(["unknown"]))).fillna("unknown").astype(str).unique())
    rng = np.random.default_rng(42)

    for i, role in enumerate(roles):
        col = ROLE_COLORS.get(role, PASTELS[i % len(PASTELS)])
        role_col = df.get("validation_role", pd.Series(["unknown"] * len(df), index=df.index)).fillna("unknown").astype(str)
        sub = df[role_col.eq(role)]
        if len(sub) == 0:
            continue
        x = pd.to_numeric(sub["intervention_rate"], errors="coerce").fillna(0).values
        y = pd.to_numeric(sub["ate_gain_m"], errors="coerce").values
        rt = pd.to_numeric(sub["mean_frame_runtime_s"], errors="coerce").fillna(0).values
        sizes = 90 + 420 * norm01(pd.Series(rt)).values
        jitter = rng.normal(0, 0.008, size=len(x))
        ax.scatter(x + jitter, y, s=sizes, color=col, edgecolor=BLACK, lw=0.75, alpha=0.78, label=role)

    ax.axhline(0, color=BLACK, lw=1.2, ls="--")
    ax.axvline(0.5, color=BLACK, lw=1.0, ls=":")
    ax.text(0.02, ax.get_ylim()[1] * 0.93, "helps without many interventions", fontsize=15,
            bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.25"))
    ax.text(0.62, ax.get_ylim()[1] * 0.93, "active + improves", fontsize=15,
            bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.25"))
    ax.text(0.62, ax.get_ylim()[0] * 0.85, "active but hurts", fontsize=15,
            bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.25"))

    ax.set_xlabel("intervention rate")
    ax.set_ylabel("ATE gain over baseline, m")
    ax.set_title("Intervention efficacy quadrants")
    ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK, ncol=2, loc="best")
    ax.grid(True)
    save(fig, outdir, "06_intervention_efficacy_quadrants", saved)


def fig_07_short_run_failure_radar(outdir: Path, all_df: pd.DataFrame, saved: list[str]) -> None:
    df = clean_found(all_df)
    if df is None or df.empty or "frames" not in df.columns:
        return

    df = add_deltas(df)
    df = df.copy()
    if "validation_role" in df.columns:
        df["group"] = df["phase"].astype(str) + "::" + df["validation_role"].astype(str)
    elif "design_type" in df.columns:
        df["group"] = df["phase"].astype(str) + "::" + df["design_type"].astype(str)
    else:
        df["group"] = df["phase"].astype(str)

    df["frames"] = pd.to_numeric(df["frames"], errors="coerce")
    df["is_short"] = df["frames"] < 100

    g = df.groupby("group").agg(
        runs=("run_id", "count") if "run_id" in df.columns else ("phase", "count"),
        short_rate=("is_short", "mean"),
        mean_frames=("frames", "mean"),
        mean_ate=("ate_rmse_m", "mean") if "ate_rmse_m" in df.columns else ("frames", "mean"),
        mean_intervention=("intervention_rate", "mean") if "intervention_rate" in df.columns else ("frames", "mean"),
    ).reset_index()

    g = g.sort_values("short_rate", ascending=False).head(24)

    fig, ax = plt.subplots(figsize=(15, 9))
    y = np.arange(len(g))
    colors = ["#F4A8B8" if v > 0.1 else "#D8F3DC" for v in g["short_rate"]]

    ax.barh(y, g["short_rate"], color=colors, edgecolor=BLACK, lw=0.8)
    for i, r in g.iterrows():
        bbox_number(ax, r["short_rate"], i, f"{100*r['short_rate']:.0f}%", fontsize=11)
        ax.text(r["short_rate"] + 0.025, i, f"n={int(r['runs'])}, frames={r['mean_frames']:.0f}", va="center", fontsize=14)

    ax.set_yticks(y)
    ax.set_yticklabels([short(x, 42) for x in g["group"]])
    ax.invert_yaxis()
    ax.set_xlabel("share of runs with frames < 100")
    ax.set_xlim(0, max(0.25, g["short_rate"].max() * 1.35))
    ax.set_title("Short-run failure map")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    save(fig, outdir, "07_short_run_failure_map", saved)


def fig_08_policy_topology_bubbles(outdir: Path, all_df: pd.DataFrame, saved: list[str]) -> None:
    df = clean_found(all_df)
    if df is None or df.empty or "policy_name" not in df.columns:
        return

    req = ["tau_refine", "tau_freeze", "ate_rmse_m", "intervention_rate"]
    if not all(c in df.columns for c in req):
        return

    df = add_deltas(df)
    df = df[np.isfinite(pd.to_numeric(df["tau_refine"], errors="coerce")) & np.isfinite(pd.to_numeric(df["tau_freeze"], errors="coerce"))].copy()
    if df.empty:
        return

    gcols = ["tau_refine", "tau_freeze", "ate_rmse_m", "intervention_rate"]
    if "COST_target" in df.columns:
        gcols.append("COST_target")
    if "ate_gain_m" in df.columns:
        gcols.append("ate_gain_m")

    g = df.groupby(["phase", "policy_name"])[gcols].mean(numeric_only=True).reset_index()
    if len(g) == 0:
        return

    fig, ax = plt.subplots(figsize=(15, 10))
    phases = sorted(g["phase"].astype(str).unique())

    for i, ph in enumerate(phases):
        sub = g[g["phase"].astype(str).eq(ph)]
        s = 90 + 600 * norm01(sub["ate_rmse_m"]).values
        color = PASTELS[i % len(PASTELS)]
        ax.scatter(
            sub["tau_refine"], sub["tau_freeze"],
            s=s,
            color=color,
            edgecolor=BLACK,
            lw=0.8,
            alpha=0.75,
            label=ph,
        )

    # annotate extremes only to avoid overlap
    g["score"] = norm01(g["ate_rmse_m"]) + norm01(g["intervention_rate"])
    ann = pd.concat([g.sort_values("score").head(6), g.sort_values("score").tail(6)]).drop_duplicates()
    used = []
    for _, r in ann.iterrows():
        x, y = r["tau_refine"], r["tau_freeze"]
        # simple offset cycling
        dx = 0.015 * ((len(used) % 3) - 1)
        dy = 0.025 * ((len(used) % 4) - 1.5)
        ax.text(
            x + dx, y + dy,
            str(r["policy_name"]),
            fontsize=12,
            bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.18", linewidth=0.8),
        )
        used.append((x, y))

    ax.set_xlabel("tau_refine")
    ax.set_ylabel("tau_freeze")
    ax.set_title("Policy topology: thresholds as design space")
    ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK, title="phase")
    ax.grid(True)
    save(fig, outdir, "08_policy_topology_threshold_bubbles", saved)


def fig_09_pareto_like_frontier(outdir: Path, all_df: pd.DataFrame, saved: list[str]) -> None:
    df = clean_found(all_df)
    if df is None or df.empty:
        return

    if not {"mean_frame_runtime_s", "ate_rmse_m", "intervention_rate"}.issubset(df.columns):
        return

    df = add_deltas(df)
    df = df.copy()
    label_col = "validation_role" if "validation_role" in df.columns else "design_type" if "design_type" in df.columns else "phase"

    fig, ax = plt.subplots(figsize=(15, 10))

    groups = sorted(df[label_col].fillna("unknown").astype(str).unique())
    for i, gname in enumerate(groups):
        sub = df[df[label_col].fillna("unknown").astype(str).eq(gname)]
        color = ROLE_COLORS.get(gname, DESIGN_COLORS.get(gname, PASTELS[i % len(PASTELS)]))
        s = 80 + 500 * pd.to_numeric(sub["intervention_rate"], errors="coerce").fillna(0)
        ax.scatter(
            sub["mean_frame_runtime_s"],
            sub["ate_rmse_m"],
            s=s,
            color=color,
            edgecolor=BLACK,
            lw=0.75,
            alpha=0.72,
            label=gname,
        )

    # empirical lower envelope
    tmp = df[["mean_frame_runtime_s", "ate_rmse_m"]].dropna().sort_values("mean_frame_runtime_s")
    if len(tmp) > 3:
        xs, ys = [], []
        best = np.inf
        for _, r in tmp.iterrows():
            if r["ate_rmse_m"] < best:
                best = r["ate_rmse_m"]
                xs.append(r["mean_frame_runtime_s"])
                ys.append(r["ate_rmse_m"])
        ax.plot(xs, ys, color=BLACK, lw=2.0, ls="--", label="empirical lower envelope")

    ax.set_xlabel("mean frame runtime, s")
    ax.set_ylabel("ATE RMSE, m")
    ax.set_title("Pareto-like frontier: accuracy vs runtime")
    ax.set_yscale("symlog", linthresh=0.05)
    ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK, ncol=2)
    ax.grid(True)
    save(fig, outdir, "09_accuracy_runtime_pareto_like_frontier", saved)


def fig_10_design_small_multiples(outdir: Path, all_df: pd.DataFrame, saved: list[str]) -> None:
    df = clean_found(all_df)
    if df is None or df.empty:
        return

    group_col = "design_type" if "design_type" in df.columns else "validation_role" if "validation_role" in df.columns else None
    if group_col is None:
        return

    metrics = [c for c in ["ate_rmse_m", "mean_frame_runtime_s", "intervention_rate", "refine_rate", "freeze_rate", "frames"] if c in df.columns]
    if len(metrics) < 4:
        return

    g = df.groupby(["phase", group_col])[metrics].mean(numeric_only=True).reset_index()

    fig, axes = plt.subplots(2, 3, figsize=(23, 14))
    axes = axes.ravel()

    for ax, metric in zip(axes, metrics[:6]):
        piv = g.pivot_table(index=group_col, columns="phase", values=metric, aggfunc="mean").fillna(0)
        x = np.arange(len(piv))
        width = 0.78 / max(1, len(piv.columns))
        for j, ph in enumerate(piv.columns):
            ax.bar(
                x + (j - (len(piv.columns)-1)/2) * width,
                piv[ph].values,
                width=width,
                color=PASTELS[j % len(PASTELS)],
                edgecolor=BLACK,
                lw=0.75,
                label=ph,
            )
        ax.set_title(metric.replace("_", " "))
        ax.set_xticks(x)
        ax.set_xticklabels([short_role(v) for v in piv.index], rotation=0)
        ax.grid(axis="y")
        ax.grid(axis="x", visible=False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=True, facecolor=BG, edgecolor=BLACK, ncol=4, loc="upper center")
    fig.suptitle("Design small multiples across phases", y=1.01)
    save(fig, outdir, "10_design_small_multiples_deep", saved)


def fig_11_action_entropy_map(outdir: Path, all_df: pd.DataFrame, saved: list[str]) -> None:
    df = parse_actions(clean_found(all_df))
    if df is None or df.empty:
        return

    if "condition_id" not in df.columns:
        return

    if "validation_role" in df.columns:
        col = "validation_role"
    elif "design_type" in df.columns:
        col = "design_type"
    else:
        col = "phase"

    props = ["accept_prop", "refine_prop", "freeze_prop", "other_prop"]
    for p in props:
        if p not in df.columns:
            return

    def entropy(sub):
        counts = sub[["accept_count", "refine_count", "freeze_count", "other_count"]].sum().values.astype(float)
        total = counts.sum()
        if total <= 0:
            return np.nan
        p = counts / total
        p = p[p > 0]
        return float(-(p * np.log2(p)).sum())

    tmp = df.groupby(["condition_id", col]).apply(entropy, include_groups=False).reset_index(name="action_entropy")
    piv = tmp.pivot_table(index="condition_id", columns=col, values="action_entropy", aggfunc="mean")
    if piv.empty:
        return

    fig_h = max(9, 0.75 * len(piv))
    fig_w = max(14, 1.35 * len(piv.columns))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    matrix_plot(
        fig, ax, piv,
        "Action entropy map",
        "entropy over action mix",
        cmap="Pastel2",
        center=None,
        annotate=True,
        fmt=".2f",
        fontsize=9,
    )
    save(fig, outdir, "11_action_entropy_matrix", saved)


def fig_12_moo_selected_card(outdir: Path, campaigns: list[dict], saved: list[str]) -> None:
    rows = []
    for cd in campaigns:
        camp = cd["campaign_dir"]
        cname = short_campaign(camp)
        sel = cd.get("moo_selected_for_validation")
        if sel is None:
            continue
        tmp = sel.copy()
        tmp["campaign"] = cname
        rows.append(tmp)

    if not rows:
        return

    df = pd.concat(rows, ignore_index=True, sort=False)
    cols = [c for c in ["validation_role", "method", "tau_refine", "tau_freeze", "freeze_len", "n_extra", "campaign"] if c in df.columns]
    if len(cols) < 3:
        return

    # Create a table-like figure with styled boxes.
    display = df[cols].drop_duplicates().head(18)
    fig_h = max(6, 0.55 * len(display) + 2)
    fig, ax = plt.subplots(figsize=(18, fig_h))
    ax.axis("off")
    ax.set_title("MOO-selected policies used for validation", pad=18)

    nrows, ncols = display.shape
    x0, y0 = 0.02, 0.88
    cell_w = 0.96 / ncols
    cell_h = 0.78 / max(1, nrows + 1)

    # header
    for j, c in enumerate(display.columns):
        rect = FancyBboxPatch(
            (x0 + j * cell_w, y0),
            cell_w * 0.98,
            cell_h * 0.9,
            boxstyle="round,pad=0.01,rounding_size=0.01",
            facecolor="#FFD6A5",
            edgecolor=BLACK,
            linewidth=0.9,
            transform=ax.transAxes,
        )
        ax.add_patch(rect)
        ax.text(x0 + j * cell_w + cell_w / 2, y0 + cell_h * 0.45, str(c),
                ha="center", va="center", fontsize=13, fontweight="bold", transform=ax.transAxes)

    for i, (_, r) in enumerate(display.iterrows()):
        y = y0 - (i + 1) * cell_h
        for j, c in enumerate(display.columns):
            val = r[c]
            if isinstance(val, float):
                txt = f"{val:.3g}"
            else:
                txt = str(val)
            rect = FancyBboxPatch(
                (x0 + j * cell_w, y),
                cell_w * 0.98,
                cell_h * 0.9,
                boxstyle="round,pad=0.01,rounding_size=0.01",
                facecolor=WHITE,
                edgecolor=RED,
                linewidth=0.75,
                transform=ax.transAxes,
            )
            ax.add_patch(rect)
            ax.text(x0 + j * cell_w + cell_w / 2, y + cell_h * 0.45, txt[:32],
                    ha="center", va="center", fontsize=11, transform=ax.transAxes)

    save(fig, outdir, "12_moo_selected_policy_card", saved)




# PHASE_B_DEEP_ADDON_V1
# Extra deep visualizations focused on Phase B / first phase.

def phase_b_all(campaigns: list[dict]) -> pd.DataFrame:
    rows = []
    for cd in campaigns:
        camp = cd["campaign_dir"]
        b = cd.get("B")
        if b is None:
            b = cd.get("B_summaries")
        if b is None:
            continue
        tmp = b.copy()
        tmp["campaign"] = short_campaign(camp)
        tmp["campaign_path"] = str(camp)
        tmp["phase"] = "B"
        rows.append(tmp)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True, sort=False)


def primary_phase_b(campaigns: list[dict]) -> tuple[str, pd.DataFrame | None]:
    candidates = []
    for cd in campaigns:
        camp = cd["campaign_dir"]
        b = cd.get("B")
        if b is None:
            b = cd.get("B_summaries")
        if b is None:
            continue
        score = len(b)
        name = short_campaign(camp)
        if "CLEAN_ACTIVE" in str(camp):
            score += 100000
        candidates.append((score, name, b.copy()))
    if not candidates:
        return "phase B", None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1], candidates[0][2]


def fig_13_phase_b_objective_parallel_coordinates(outdir: Path, campaigns: list[dict], saved: list[str]) -> None:
    b = phase_b_all(campaigns)
    b = clean_found(b)
    if b is None or b.empty or "policy_name" not in b.columns:
        return

    metrics = [c for c in [
        "FSR_target", "SELERR_target", "COST_target", "ate_rmse_m",
        "mean_frame_runtime_s", "intervention_rate", "refine_rate", "freeze_rate"
    ] if c in b.columns]
    if len(metrics) < 5:
        return

    g = b.groupby(["campaign", "policy_name"])[metrics].mean(numeric_only=True).reset_index()
    for m in metrics:
        g[m] = pd.to_numeric(g[m], errors="coerce")

    normed = g.copy()
    for m in metrics:
        normed[m + "__norm"] = norm01(g[m])

    norm_cols = [m + "__norm" for m in metrics]
    normed["badness"] = normed[norm_cols].mean(axis=1)
    normed = normed.sort_values("badness")

    # keep both best and worst policies, otherwise it becomes unreadable
    if len(normed) > 42:
        normed = pd.concat([normed.head(24), normed.tail(18)]).drop_duplicates()

    fig, ax = plt.subplots(figsize=(18, 10))
    x = np.arange(len(metrics))

    for i, (_, r) in enumerate(normed.iterrows()):
        y = [r[m + "__norm"] for m in metrics]
        color = PASTELS[i % len(PASTELS)]
        alpha = 0.30
        lw = 1.5
        if i < 7 or i >= len(normed) - 7:
            alpha = 0.92
            lw = 2.8
        ax.plot(x, y, color=color, lw=lw, alpha=alpha)
        ax.scatter(x, y, s=42, color=color, edgecolor=BLACK, lw=0.55, alpha=alpha)

    # annotate safest/best and worst ends with bbox to avoid overlap
    ann = pd.concat([normed.head(6), normed.tail(6)]).drop_duplicates()
    for j, (_, r) in enumerate(ann.iterrows()):
        y = r[metrics[-1] + "__norm"]
        offset = (j % 6 - 2.5) * 0.035
        ax.text(
            x[-1] + 0.14,
            min(1.03, max(-0.03, y + offset)),
            str(r["policy_name"])[:34],
            fontsize=12,
            va="center",
            bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.18", linewidth=0.8),
        )

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_target", "").replace("_", "\n") for m in metrics])
    ax.set_ylabel("normalized value, lower is better")
    ax.set_title("Phase B objective parallel coordinates")
    ax.set_ylim(-0.05, 1.08)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)

    save(fig, outdir, "13_phase_b_objective_parallel_coordinates", saved)


def fig_14_phase_b_action_mosaic(outdir: Path, campaigns: list[dict], saved: list[str]) -> None:
    cname, b = primary_phase_b(campaigns)
    b = parse_actions(clean_found(b))
    if b is None or b.empty:
        return
    if not {"condition_id", "policy_name", "accept_count", "refine_count", "freeze_count"}.issubset(b.columns):
        return

    g = b.groupby(["condition_id", "policy_name"])[["accept_count", "refine_count", "freeze_count", "other_count"]].sum().reset_index()

    def dominant(row):
        vals = {
            "accept": row["accept_count"],
            "refine": row["refine_count"],
            "freeze": row["freeze_count"],
            "other": row.get("other_count", 0),
        }
        total = sum(vals.values())
        if total <= 0:
            return "none"
        best = max(vals, key=vals.get)
        if vals[best] / total < 0.80:
            return "mixed"
        return best

    g["dominant"] = g.apply(dominant, axis=1)

    conditions = sorted(g["condition_id"].astype(str).unique())
    policies = sorted(g["policy_name"].astype(str).unique())

    # nicer policy order: design blocks if available
    if "design_type" in b.columns:
        order_df = b[["policy_name", "design_type"]].drop_duplicates()
        design_order = {
            "control": 0, "low_refine": 1, "active_refine": 2,
            "low_freeze": 3, "active_freeze": 4, "hybrid": 5,
        }
        order_df["ord"] = order_df["design_type"].map(design_order).fillna(99)
        policies = order_df.sort_values(["ord", "policy_name"])["policy_name"].astype(str).tolist()

    code = {"accept": 0, "refine": 1, "freeze": 2, "mixed": 3, "other": 4, "none": 5}
    label = {"accept": "A", "refine": "R", "freeze": "F", "mixed": "M", "other": "O", "none": "·"}

    mat = np.full((len(conditions), len(policies)), code["none"], dtype=float)
    txtmat = np.full((len(conditions), len(policies)), "·", dtype=object)

    lookup = {(str(r["condition_id"]), str(r["policy_name"])): r["dominant"] for _, r in g.iterrows()}
    for i, cond in enumerate(conditions):
        for j, pol in enumerate(policies):
            dom = lookup.get((cond, pol), "none")
            mat[i, j] = code.get(dom, code["none"])
            txtmat[i, j] = label.get(dom, "?")

    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([
        ACTION_COLORS["accept"],
        ACTION_COLORS["refine"],
        ACTION_COLORS["freeze"],
        "#E9C46A",
        "#C7CEEA",
        "#F2F2F2",
    ])

    fig_w = max(22, 0.78 * len(policies))
    fig_h = max(9, 0.72 * len(conditions))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    ax.imshow(mat, cmap=cmap, vmin=0, vmax=5, aspect="auto")
    ax.set_title(f"Phase B action mosaic: condition × policy ({cname.replace(chr(10), ' ')})", pad=20)

    ax.set_xticks(np.arange(len(policies)))
    ax.set_xticklabels([short(p, 24) for p in policies], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(conditions)))
    ax.set_yticklabels([short(c, 46) for c in conditions], rotation=0)

    for i in range(len(conditions) + 1):
        ax.axhline(i - 0.5, color=BLACK, lw=0.55)
    for j in range(len(policies) + 1):
        ax.axvline(j - 0.5, color=BLACK, lw=0.55)

    for i in range(len(conditions)):
        for j in range(len(policies)):
            bbox_number(ax, j, i, txtmat[i, j], fontsize=9)

    handles = [
        Patch(facecolor=ACTION_COLORS["accept"], edgecolor=BLACK, label="accept"),
        Patch(facecolor=ACTION_COLORS["refine"], edgecolor=BLACK, label="refine"),
        Patch(facecolor=ACTION_COLORS["freeze"], edgecolor=BLACK, label="freeze"),
        Patch(facecolor="#E9C46A", edgecolor=BLACK, label="mixed"),
    ]
    ax.legend(handles=handles, frameon=True, facecolor=BG, edgecolor=BLACK, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))

    save(fig, outdir, "14_phase_b_action_mosaic_condition_policy", saved)


def fig_15_phase_b_condition_design_objective_wall(outdir: Path, campaigns: list[dict], saved: list[str]) -> None:
    cname, b = primary_phase_b(campaigns)
    b = clean_found(b)
    if b is None or b.empty:
        return
    if not {"condition_id", "design_type"}.issubset(b.columns):
        return

    metrics = [
        ("FSR_target", "FSR target", ".2f", False),
        ("SELERR_target", "SELERR target", ".2f", False),
        ("COST_target", "COST target", ".2f", False),
        ("ate_rmse_m", "log10 ATE RMSE", ".2f", True),
    ]
    metrics = [m for m in metrics if m[0] in b.columns]
    if len(metrics) < 3:
        return

    conditions = sorted(b["condition_id"].astype(str).unique())
    designs = sorted(b["design_type"].astype(str).unique())

    fig, axes = plt.subplots(2, 2, figsize=(24, 17))
    axes = axes.ravel()

    for ax, (col, title, fmt, logflag) in zip(axes, metrics[:4]):
        tmp = b.copy()
        tmp[col] = pd.to_numeric(tmp[col], errors="coerce")
        if logflag:
            tmp[col] = np.log10(tmp[col].clip(lower=1e-4))
        piv = tmp.pivot_table(index="condition_id", columns="design_type", values=col, aggfunc="mean")
        piv = piv.reindex(index=conditions, columns=designs)

        matrix_plot(
            fig,
            ax,
            piv,
            title,
            title,
            cmap=DIVERGE_CMAP if logflag else "Pastel1",
            center=0.0 if logflag else None,
            annotate=True,
            fmt=fmt,
            fontsize=8,
        )
        ax.set_xticklabels([short_role(x.get_text()) for x in ax.get_xticklabels()], rotation=0)
        ax.set_yticklabels([short(x.get_text(), 46) for x in ax.get_yticklabels()], rotation=0)

    for ax in axes[len(metrics):]:
        ax.axis("off")

    fig.suptitle(f"Phase B condition × design objective wall ({cname.replace(chr(10), ' ')})", y=1.01)
    save(fig, outdir, "15_phase_b_condition_design_objective_wall", saved)


def fig_16_phase_b_policy_rank_regret_matrix(outdir: Path, campaigns: list[dict], saved: list[str]) -> None:
    cname, b = primary_phase_b(campaigns)
    b = clean_found(b)
    if b is None or b.empty or "policy_name" not in b.columns:
        return

    metrics = [c for c in [
        "FSR_target", "SELERR_target", "INT_target", "COST_target",
        "ate_rmse_m", "mean_frame_runtime_s"
    ] if c in b.columns]
    if len(metrics) < 4:
        return

    g = b.groupby("policy_name")[metrics].mean(numeric_only=True)
    ranks = g.rank(axis=0, method="average", ascending=True)
    ranks["mean_rank"] = ranks.mean(axis=1)
    ranks = ranks.sort_values("mean_rank")
    mat = ranks.drop(columns="mean_rank")

    fig_h = max(10, 0.46 * len(mat))
    fig, ax = plt.subplots(figsize=(14, fig_h))

    matrix_plot(
        fig,
        ax,
        mat,
        "Phase B policy regret/rank matrix",
        "rank, lower is better",
        cmap="Pastel2",
        center=None,
        annotate=True,
        fmt=".0f",
        fontsize=8,
    )
    ax.set_xticklabels([x.get_text().replace("_target", "").replace("_", "\n") for x in ax.get_xticklabels()], rotation=0)
    ax.set_yticklabels([short(x.get_text(), 42) for x in ax.get_yticklabels()], rotation=0)

    save(fig, outdir, "16_phase_b_policy_rank_regret_matrix", saved)


def fig_17_phase_b_intervention_roi_map(outdir: Path, campaigns: list[dict], saved: list[str]) -> None:
    cname, b = primary_phase_b(campaigns)
    b = clean_found(b)
    if b is None or b.empty or "policy_name" not in b.columns:
        return

    req = ["COST_target", "SELERR_target", "intervention_rate", "mean_frame_runtime_s"]
    if not all(c in b.columns for c in req):
        return

    group_cols = ["policy_name"]
    if "design_type" in b.columns:
        group_cols.append("design_type")

    g = b.groupby(group_cols)[req + [c for c in ["ate_rmse_m", "FSR_target"] if c in b.columns]].mean(numeric_only=True).reset_index()
    g["score"] = norm01(g["COST_target"]) + norm01(g["SELERR_target"]) + norm01(g["mean_frame_runtime_s"])

    fig, ax = plt.subplots(figsize=(15, 10))

    if "design_type" in g.columns:
        groups = sorted(g["design_type"].astype(str).unique())
        for i, dsgn in enumerate(groups):
            sub = g[g["design_type"].astype(str).eq(dsgn)]
            color = DESIGN_COLORS.get(dsgn, PASTELS[i % len(PASTELS)])
            ax.scatter(
                sub["COST_target"],
                sub["SELERR_target"],
                s=100 + 720 * pd.to_numeric(sub["intervention_rate"], errors="coerce").fillna(0),
                color=color,
                edgecolor=BLACK,
                lw=0.85,
                alpha=0.78,
                label=dsgn,
            )
    else:
        ax.scatter(
            g["COST_target"],
            g["SELERR_target"],
            s=100 + 720 * pd.to_numeric(g["intervention_rate"], errors="coerce").fillna(0),
            color="#BDE0FE",
            edgecolor=BLACK,
            lw=0.85,
            alpha=0.78,
        )

    ann = pd.concat([g.sort_values("score").head(8), g.sort_values("score").tail(8)]).drop_duplicates()
    for k, (_, r) in enumerate(ann.iterrows()):
        dx = 0.012 * ((k % 3) - 1)
        dy = 0.08 * ((k % 5) - 2)
        ax.text(
            r["COST_target"] + dx,
            r["SELERR_target"] + dy,
            str(r["policy_name"])[:30],
            fontsize=12,
            bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.18", linewidth=0.8),
        )

    ax.set_xlabel("COST target")
    ax.set_ylabel("SELERR target")
    ax.set_title(f"Phase B intervention ROI map ({cname.replace(chr(10), ' ')})")
    ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK, ncol=2)
    ax.grid(True)

    save(fig, outdir, "17_phase_b_intervention_roi_map", saved)


def fig_18_phase_b_action_ternary_policy_map(outdir: Path, campaigns: list[dict], saved: list[str]) -> None:
    cname, b = primary_phase_b(campaigns)
    b = parse_actions(clean_found(b))
    if b is None or b.empty or "policy_name" not in b.columns:
        return
    if not {"accept_count", "refine_count", "freeze_count"}.issubset(b.columns):
        return

    gcols = ["accept_count", "refine_count", "freeze_count"]
    if "ate_rmse_m" in b.columns:
        gcols.append("ate_rmse_m")
    if "design_type" in b.columns:
        group_cols = ["policy_name", "design_type"]
    else:
        group_cols = ["policy_name"]

    g = b.groupby(group_cols)[gcols].sum(numeric_only=True).reset_index()
    total = g["accept_count"] + g["refine_count"] + g["freeze_count"]
    g = g[total > 0].copy()
    total = g["accept_count"] + g["refine_count"] + g["freeze_count"]

    g["p_accept"] = g["accept_count"] / total
    g["p_refine"] = g["refine_count"] / total
    g["p_freeze"] = g["freeze_count"] / total

    # barycentric: accept=(0,0), refine=(1,0), freeze=(0.5,sqrt(3)/2)
    sqrt3 = np.sqrt(3)
    g["x"] = g["p_refine"] + 0.5 * g["p_freeze"]
    g["y"] = (sqrt3 / 2) * g["p_freeze"]

    fig, ax = plt.subplots(figsize=(13, 12))

    tri_x = [0, 1, 0.5, 0]
    tri_y = [0, 0, sqrt3 / 2, 0]
    ax.plot(tri_x, tri_y, color=BLACK, lw=1.4)

    # inner grid
    for t in np.linspace(0.2, 0.8, 4):
        ax.plot([t, 0.5 + 0.5 * t], [0, sqrt3 / 2 * (1 - t)], color=GRID, lw=0.9)
        ax.plot([1 - t, 0.5 * (1 - t)], [0, sqrt3 / 2 * t], color=GRID, lw=0.9)
        ax.plot([0.5 * t, 1 - 0.5 * t], [sqrt3 / 2 * t, sqrt3 / 2 * t], color=GRID, lw=0.9)

    if "design_type" in g.columns:
        groups = sorted(g["design_type"].astype(str).unique())
        for i, dsgn in enumerate(groups):
            sub = g[g["design_type"].astype(str).eq(dsgn)]
            color = DESIGN_COLORS.get(dsgn, PASTELS[i % len(PASTELS)])
            ax.scatter(sub["x"], sub["y"], s=260, color=color, edgecolor=BLACK, lw=0.9, alpha=0.86, label=dsgn)
    else:
        ax.scatter(g["x"], g["y"], s=260, color="#BDE0FE", edgecolor=BLACK, lw=0.9, alpha=0.86)

    # label the corners and the most pure policies
    ax.text(-0.04, -0.04, "accept", fontsize=20, fontweight="bold", ha="right", va="top")
    ax.text(1.04, -0.04, "refine", fontsize=20, fontweight="bold", ha="left", va="top")
    ax.text(0.5, sqrt3 / 2 + 0.045, "freeze", fontsize=20, fontweight="bold", ha="center", va="bottom")

    g["purity"] = g[["p_accept", "p_refine", "p_freeze"]].max(axis=1)
    ann = pd.concat([
        g.sort_values("p_accept", ascending=False).head(4),
        g.sort_values("p_refine", ascending=False).head(4),
        g.sort_values("p_freeze", ascending=False).head(4),
    ]).drop_duplicates()

    for k, (_, r) in enumerate(ann.iterrows()):
        dx = 0.025 * ((k % 3) - 1)
        dy = 0.025 * ((k % 4) - 1.5)
        ax.text(
            r["x"] + dx,
            r["y"] + dy,
            str(r["policy_name"])[:28],
            fontsize=12,
            bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.16", linewidth=0.8),
        )

    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(-0.10, sqrt3 / 2 + 0.14)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Phase B action ternary map ({cname.replace(chr(10), ' ')})", pad=28)
    ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.08))

    save(fig, outdir, "18_phase_b_action_ternary_policy_map", saved)


def fig_19_phase_b_design_ladder(outdir: Path, campaigns: list[dict], saved: list[str]) -> None:
    cname, b = primary_phase_b(campaigns)
    b = clean_found(b)
    if b is None or b.empty or "design_type" not in b.columns:
        return

    metrics = [c for c in [
        "ate_rmse_m", "FSR_target", "SELERR_target",
        "COST_target", "mean_frame_runtime_s", "intervention_rate"
    ] if c in b.columns]
    if len(metrics) < 4:
        return

    g = b.groupby("design_type")[metrics].mean(numeric_only=True)
    gn = g.apply(norm01, axis=0)

    fig, ax = plt.subplots(figsize=(17, 9))
    x = np.arange(len(metrics))

    for i, (design, row) in enumerate(gn.iterrows()):
        color = DESIGN_COLORS.get(design, PASTELS[i % len(PASTELS)])
        y = row.values
        ax.plot(x, y, color=color, lw=3.0, marker="o", markeredgecolor=BLACK, markeredgewidth=0.8, label=design)
        bbox_number(ax, x[-1] + 0.10, y[-1], short_role(design), fontsize=11)

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_target", "").replace("_", "\n") for m in metrics])
    ax.set_ylabel("normalized mean value")
    ax.set_title(f"Phase B design ladder ({cname.replace(chr(10), ' ')})")
    ax.set_xlim(-0.25, len(metrics) - 0.35)
    ax.set_ylim(-0.08, 1.10)
    ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)

    save(fig, outdir, "19_phase_b_design_ladder", saved)




# PHASE_A_FIGURES_V1
# Dedicated figures for Phase A / pilot sweep.

def phase_a_all(campaigns: list[dict]) -> pd.DataFrame:
    rows = []
    for cd in campaigns:
        a = cd.get("A")
        if a is None:
            continue
        tmp = a.copy()
        tmp["campaign"] = short_campaign(cd["campaign_dir"])
        tmp["campaign_path"] = str(cd["campaign_dir"])
        tmp["phase"] = "A"
        rows.append(tmp)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True, sort=False)


def fig_20_phase_a_pilot_overview_card(outdir: Path, campaigns: list[dict], saved: list[str]) -> None:
    a = phase_a_all(campaigns)
    if a.empty:
        return

    a = parse_actions(clean_found(a))
    a = add_deltas(a)

    rows = []
    rows.append(("runs", len(a)))
    if "summary_found" in a.columns:
        rows.append(("completed", int(truthy(a["summary_found"]).sum())))
        rows.append(("missing", int((~truthy(a["summary_found"])).sum())))
    if "frames" in a.columns:
        rows.append(("median frames", float(pd.to_numeric(a["frames"], errors="coerce").median())))
        rows.append(("short <100", int((pd.to_numeric(a["frames"], errors="coerce") < 100).sum())))
    if "ate_rmse_m" in a.columns:
        rows.append(("median ATE", float(pd.to_numeric(a["ate_rmse_m"], errors="coerce").median())))
        rows.append(("mean ATE", float(pd.to_numeric(a["ate_rmse_m"], errors="coerce").mean())))
    if "intervention_rate" in a.columns:
        rows.append(("mean intervention", float(pd.to_numeric(a["intervention_rate"], errors="coerce").mean())))
    if "action_total" in a.columns:
        rows.append(("accept count", int(a.get("accept_count", 0).sum())))
        rows.append(("refine count", int(a.get("refine_count", 0).sum())))
        rows.append(("freeze count", int(a.get("freeze_count", 0).sum())))

    fig, ax = plt.subplots(figsize=(15, max(8, 0.65 * len(rows))))
    ax.axis("off")
    ax.set_title("Phase A pilot sweep overview", pad=20)

    x0, y0 = 0.08, 0.86
    w1, w2 = 0.42, 0.34
    h = 0.72 / max(1, len(rows))

    for i, (k, v) in enumerate(rows):
        y = y0 - i * h
        for j, txt in enumerate([k, f"{v:.4g}" if isinstance(v, float) else str(v)]):
            x = x0 + j * w1
            rect = FancyBboxPatch(
                (x, y),
                w1 if j == 0 else w2,
                h * 0.78,
                boxstyle="round,pad=0.015,rounding_size=0.015",
                facecolor=WHITE if j else "#FFD6A5",
                edgecolor=RED if j else BLACK,
                linewidth=0.9,
                transform=ax.transAxes,
            )
            ax.add_patch(rect)
            ax.text(
                x + (w1 if j == 0 else w2) / 2,
                y + h * 0.39,
                txt,
                ha="center",
                va="center",
                fontsize=19 if j else 17,
                fontweight="bold" if j else "normal",
                transform=ax.transAxes,
            )

    save(fig, outdir, "20_phase_a_pilot_overview_card", saved)


def fig_21_phase_a_action_barcode(outdir: Path, campaigns: list[dict], saved: list[str]) -> None:
    a = phase_a_all(campaigns)
    if a.empty:
        return
    a = parse_actions(clean_found(a))
    if a is None or a.empty:
        return

    if "run_id" not in a.columns:
        a["run_id"] = [f"A{i:03d}" for i in range(len(a))]

    # Sort by condition/policy if available for visual structure.
    sort_cols = [c for c in ["condition_id", "design_type", "policy_name", "run_id"] if c in a.columns]
    a = a.sort_values(sort_cols).reset_index(drop=True)

    props = ["accept_prop", "refine_prop", "freeze_prop"]
    if not all(c in a.columns for c in props):
        return

    fig, ax = plt.subplots(figsize=(max(16, 0.42 * len(a)), 9))
    x = np.arange(len(a))
    bottom = np.zeros(len(a))

    for key, label in [("accept_prop", "accept"), ("refine_prop", "refine"), ("freeze_prop", "freeze")]:
        vals = a[key].fillna(0).values
        ax.bar(x, vals, bottom=bottom, color=ACTION_COLORS[label], edgecolor=BLACK, lw=0.45, label=label)
        bottom += vals

    if "frames" in a.columns:
        frames = pd.to_numeric(a["frames"], errors="coerce")
        short_mask = frames < 100
        for idx in np.where(short_mask.values)[0]:
            ax.axvspan(idx - 0.45, idx + 0.45, color="#FFFFFF", alpha=0.42, hatch="//", edgecolor=RED, linewidth=0.6)

    ax.set_ylim(0, 1.04)
    ax.set_xlabel("Phase A run, sorted")
    ax.set_ylabel("action share")
    ax.set_title("Phase A action barcode")
    ax.set_xticks(x[::max(1, len(x)//20)])
    ax.set_xticklabels([str(i) for i in x[::max(1, len(x)//20)]])
    ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK, ncol=3)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)

    save(fig, outdir, "21_phase_a_action_barcode", saved)


def fig_22_phase_a_metric_sparkline_wall(outdir: Path, campaigns: list[dict], saved: list[str]) -> None:
    a = phase_a_all(campaigns)
    if a.empty:
        return
    a = clean_found(a)
    if a is None or a.empty:
        return

    if "run_id" not in a.columns:
        a["run_id"] = [f"A{i:03d}" for i in range(len(a))]

    metrics = [c for c in [
        "ate_rmse_m", "ate_p95_m", "mean_frame_runtime_s",
        "intervention_rate", "refine_rate", "freeze_rate", "frames",
        "FSR_target", "SELERR_target", "COST_target"
    ] if c in a.columns]
    if len(metrics) < 4:
        return

    sort_cols = [c for c in ["condition_id", "policy_name", "run_id"] if c in a.columns]
    a = a.sort_values(sort_cols).reset_index(drop=True)

    n = len(metrics)
    fig, axes = plt.subplots(n, 1, figsize=(18, max(10, 2.2 * n)), sharex=True)
    if n == 1:
        axes = [axes]

    x = np.arange(len(a))
    for i, (ax, m) in enumerate(zip(axes, metrics)):
        y = pd.to_numeric(a[m], errors="coerce")
        yn = norm01(y)
        ax.fill_between(x, 0, yn, color=PASTELS[i % len(PASTELS)], alpha=0.75, edgecolor=BLACK, linewidth=0.7)
        ax.plot(x, yn, color=BLACK, lw=1.0)
        ax.set_ylabel(m.replace("_", "\n"), rotation=0, ha="right", va="center", labelpad=62)
        ax.set_ylim(-0.04, 1.04)
        ax.grid(axis="y")

        # annotate max
        if y.notna().any():
            j = int(yn.idxmax())
            bbox_number(ax, j, yn.iloc[j], f"max {y.iloc[j]:.2g}", fontsize=9)

    axes[0].set_title("Phase A normalized metric sparkline wall")
    axes[-1].set_xlabel("Phase A run, sorted")
    axes[-1].set_xticks(x[::max(1, len(x)//25)])
    axes[-1].set_xticklabels([str(i) for i in x[::max(1, len(x)//25)]])

    save(fig, outdir, "22_phase_a_metric_sparkline_wall", saved)


def fig_23_phase_a_condition_policy_bubbles(outdir: Path, campaigns: list[dict], saved: list[str]) -> None:
    a = phase_a_all(campaigns)
    if a.empty:
        return
    a = parse_actions(clean_found(a))
    a = add_deltas(a)
    if a is None or a.empty:
        return

    if not {"condition_id", "ate_rmse_m", "mean_frame_runtime_s"}.issubset(a.columns):
        return

    color_col = "design_type" if "design_type" in a.columns else "policy_name" if "policy_name" in a.columns else None

    fig, ax = plt.subplots(figsize=(15, 10))

    if color_col:
        groups = sorted(a[color_col].fillna("unknown").astype(str).unique())
        for i, gname in enumerate(groups):
            sub = a[a[color_col].fillna("unknown").astype(str).eq(gname)]
            color = DESIGN_COLORS.get(gname, PASTELS[i % len(PASTELS)])
            size_base = pd.to_numeric(sub.get("intervention_rate", 0), errors="coerce").fillna(0)
            ax.scatter(
                sub["mean_frame_runtime_s"],
                sub["ate_rmse_m"],
                s=90 + 520 * size_base,
                color=color,
                edgecolor=BLACK,
                lw=0.8,
                alpha=0.78,
                label=gname,
            )
    else:
        ax.scatter(a["mean_frame_runtime_s"], a["ate_rmse_m"], s=180, color="#BDE0FE", edgecolor=BLACK, lw=0.8)

    # Annotate worst few and short few.
    a2 = a.copy()
    a2["frames_num"] = pd.to_numeric(a2.get("frames", np.nan), errors="coerce")
    ann = []
    if "ate_rmse_m" in a2.columns:
        ann.append(a2.sort_values("ate_rmse_m", ascending=False).head(5))
    if "frames_num" in a2.columns:
        ann.append(a2.sort_values("frames_num", ascending=True).head(5))
    if ann:
        ann = pd.concat(ann).drop_duplicates()
        for k, (_, r) in enumerate(ann.iterrows()):
            label = str(r.get("run_id", r.get("policy_name", "run")))[:28]
            dx = 0.03 * ((k % 3) - 1)
            dy = 0.05 * ((k % 5) - 2)
            ax.text(
                r["mean_frame_runtime_s"] + dx,
                r["ate_rmse_m"] + dy,
                label,
                fontsize=11,
                bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.16", linewidth=0.8),
            )

    ax.set_xlabel("mean frame runtime, s")
    ax.set_ylabel("ATE RMSE, m")
    ax.set_yscale("symlog", linthresh=0.05)
    ax.set_title("Phase A pilot map: runtime vs error")
    if color_col:
        ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK, ncol=2)
    ax.grid(True)

    save(fig, outdir, "23_phase_a_runtime_error_bubble_map", saved)


def fig_24_phase_a_to_b_transition(outdir: Path, campaigns: list[dict], saved: list[str]) -> None:
    a = phase_a_all(campaigns)
    b = phase_b_all(campaigns)

    a = parse_actions(clean_found(a))
    b = parse_actions(clean_found(b))

    if a is None or b is None or a.empty or b.empty:
        return

    metrics = [c for c in [
        "ate_rmse_m", "mean_frame_runtime_s", "intervention_rate",
        "refine_rate", "freeze_rate", "frames"
    ] if c in a.columns and c in b.columns]
    if len(metrics) < 3:
        return

    rows = []
    for phase, df in [("A pilot", a), ("B full grid", b)]:
        row = {"phase_label": phase}
        for m in metrics:
            row[m] = pd.to_numeric(df[m], errors="coerce").median()
        rows.append(row)

    g = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(16, 9))

    x = np.arange(len(metrics))
    for _, r in g.iterrows():
        y = []
        for m in metrics:
            vals = pd.concat([pd.Series([g.loc[0, m]]), pd.Series([g.loc[1, m]])])
            lo, hi = vals.min(), vals.max()
            if abs(hi - lo) < 1e-12:
                y.append(0.5)
            else:
                y.append((r[m] - lo) / (hi - lo))
        color = "#F4A8B8" if "A" in r["phase_label"] else "#A8DADC"
        ax.plot(x, y, marker="o", color=color, markeredgecolor=BLACK, markeredgewidth=0.9, lw=3.2, label=r["phase_label"])
        for xi, yi, m in zip(x, y, metrics):
            bbox_number(ax, xi, yi, f"{r[m]:.2g}", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", "\n") for m in metrics])
    ax.set_ylabel("min-max normalized median")
    ax.set_title("Phase A → Phase B transition profile")
    ax.set_ylim(-0.10, 1.12)
    ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)

    save(fig, outdir, "24_phase_a_to_b_transition_profile", saved)


def write_tables(outdir: Path, all_df: pd.DataFrame, campaigns: list[dict]) -> None:
    tdir = outdir / "tables"
    if all_df.empty:
        return

    df = parse_actions(add_deltas(all_df))
    df.to_csv(tdir / "all_runs_merged_long.csv", index=False)

    found = clean_found(df)
    if found is not None and not found.empty:
        group_cols = [c for c in ["campaign", "phase", "validation_role", "design_type", "policy_name"] if c in found.columns]
        metrics = [c for c in [
            "ate_rmse_m", "ate_gain_m", "rel_ate", "mean_frame_runtime_s", "runtime_delta_s",
            "intervention_rate", "refine_rate", "freeze_rate", "frames",
            "accept_count", "refine_count", "freeze_count",
            "FSR_target", "SELERR_target", "INT_target", "COST_target",
        ] if c in found.columns]
        if group_cols and metrics:
            found.groupby(group_cols)[metrics].mean(numeric_only=True).to_csv(tdir / "grouped_metric_summary.csv")

    # campaign file inventory
    inv = []
    for cd in campaigns:
        camp = cd["campaign_dir"]
        for k, v in cd.items():
            if k == "campaign_dir":
                continue
            inv.append({
                "campaign": str(camp),
                "key": k,
                "loaded": v is not None,
                "rows": None if v is None else len(v),
                "cols": None if v is None else len(v.columns),
            })
    pd.DataFrame(inv).to_csv(tdir / "campaign_inventory.csv", index=False)



# VISUAL_READABILITY_PATCH_V2
# Global readable-label override. This is intentionally placed late so all
# plotting functions use these versions at runtime.

def one_line(s, maxlen: int = 42) -> str:
    s = str(s)
    s = s.replace("\n", " ")
    s = s.replace("__", " / ")
    s = s.replace("_", " ")
    s = s.replace("asoc empirical moo campaign", "")
    s = s.replace("asoc moo softconstraint", "")
    s = s.replace("CLEAN ACTIVE", "clean")
    s = s.replace("FULL ACTIVE", "first-full")
    s = s.replace("PROXY REBUILT", "proxy")
    s = s.replace("rgbd dataset freiburg2 360 kidnap", "TUM kidnap")
    s = s.replace("rgb depth desync", "desync")
    s = s.replace("depth noise", "depth")
    s = s.replace("motion blur", "blur")
    s = s.replace("Replica", "Rep")
    s = s.replace("office", "off")
    s = s.replace("room", "rm")
    s = " ".join(s.split())
    if len(s) > maxlen:
        s = s[:maxlen - 1] + "…"
    return s


def short(s: str, maxlen: int = 42) -> str:
    return one_line(s, maxlen=maxlen)


def short_role(s: str) -> str:
    mapping = {
        "accept_control": "accept ctrl",
        "active_refine": "active refine",
        "active_freeze": "active freeze",
        "balanced_metric_sum": "balanced",
        "min_cost": "min cost",
        "min_intervention": "min interv.",
        "control": "control",
        "active_refine": "active refine",
        "active_freeze": "active freeze",
        "low_refine": "low refine",
        "low_freeze": "low freeze",
        "hybrid": "hybrid",
    }
    return mapping.get(str(s), one_line(s, maxlen=28))


def short_campaign(p) -> str:
    name = Path(p).name if not isinstance(p, str) else str(p)
    if "CLEAN_ACTIVE" in name:
        return "clean-active"
    if "FULL_ACTIVE" in name:
        return "first-full"
    if "PROXY_REBUILT" in name:
        return "proxy-rebuilt"
    if "072011" in name:
        return "first-proxy"
    name = name.replace("asoc_empirical_moo_campaign_", "")
    name = name.replace("asoc_moo_softconstraint_", "")
    return one_line(name, maxlen=26)


def _safe_tight(fig: plt.Figure) -> None:
    # Make left side large enough for labels, without crushing the plot.
    try:
        fig.canvas.draw()
    except Exception:
        pass

    max_y = 0
    max_x = 0
    n_y = 0
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        ytexts = [t.get_text() for t in ax.get_yticklabels() if t.get_text()]
        xtexts = [t.get_text() for t in ax.get_xticklabels() if t.get_text()]
        if ytexts:
            max_y = max(max_y, max(len(t) for t in ytexts))
            n_y = max(n_y, len(ytexts))
        if xtexts:
            max_x = max(max_x, max(len(t) for t in xtexts))

    left = 0.12
    bottom = 0.12

    if max_y > 18:
        left = min(0.42, 0.11 + 0.0058 * max_y)
    if n_y > 25:
        left = min(0.48, left + 0.04)

    if max_x > 12:
        bottom = min(0.32, 0.12 + 0.0045 * max_x)

    try:
        fig.subplots_adjust(left=left, right=0.965, bottom=bottom, top=0.90)
    except Exception:
        pass


def save(fig: plt.Figure, outdir: Path, name: str, saved: list[str]) -> None:
    _safe_tight(fig)
    png = outdir / "png" / f"{name}.png"
    pdf = outdir / "pdf" / f"{name}.pdf"
    fig.savefig(png, dpi=280, bbox_inches="tight")
    fig.savefig(pdf, dpi=280, bbox_inches="tight")
    saved.append(str(png))
    saved.append(str(pdf))
    print("saved:", png)
    print("saved:", pdf)
    plt.close(fig)


def matrix_plot(
    fig,
    ax,
    mat: pd.DataFrame,
    title: str,
    cbar_label: str,
    cmap: str = MATRIX_CMAP,
    center: float | None = None,
    annotate: bool = True,
    fmt: str = ".2f",
    fontsize: int = 10,
) -> None:
    vals = mat.values.astype(float)

    if center is not None:
        lim = np.nanmax(np.abs(vals - center))
        if not np.isfinite(lim) or lim < 1e-12:
            lim = 1.0
        im = ax.imshow(vals, aspect="auto", cmap=cmap, vmin=center - lim, vmax=center + lim)
    else:
        im = ax.imshow(vals, aspect="auto", cmap=cmap)

    ax.set_title(title, pad=20)
    ax.set_xticks(np.arange(len(mat.columns)))
    ax.set_xticklabels([one_line(c, 18) for c in mat.columns], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(mat.index)))
    ax.set_yticklabels([one_line(i, 46) for i in mat.index], rotation=0)

    for i in range(vals.shape[0] + 1):
        ax.axhline(i - 0.5, color=BLACK, lw=0.55)
    for j in range(vals.shape[1] + 1):
        ax.axvline(j - 0.5, color=BLACK, lw=0.55)

    if annotate:
        # Red-bordered white number boxes. Downscale a bit only for very dense matrices.
        dense = vals.shape[0] * vals.shape[1]
        fs = fontsize
        if dense > 420:
            fs = max(6, fontsize - 2)
        elif dense > 250:
            fs = max(7, fontsize - 1)

        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v = vals[i, j]
                if np.isfinite(v):
                    bbox_number(ax, j, i, format(v, fmt), fontsize=fs)

    cb = fig.colorbar(im, ax=ax, fraction=0.030, pad=0.018)
    cb.set_label(cbar_label)


# Fix typo/mismatch from the Phase-A addon.
def fig_23_phase_a_runtime_error_bubble_map(outdir: Path, campaigns: list[dict], saved: list[str]) -> None:
    if "fig_23_phase_a_condition_policy_bubbles" in globals():
        return fig_23_phase_a_condition_policy_bubbles(outdir, campaigns, saved)
    print("[WARN] fig_23 source function is missing; skipping Phase A runtime-error bubble map")
    return None



def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign-dir", default=str(DEFAULT_CLEAN))
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    parser.add_argument("--extra-campaign", action="append", default=[])
    args = parser.parse_args()

    set_style()

    outdir = Path(args.outdir)
    mkdirs(outdir)

    camps = discover_campaigns(Path(args.campaign_dir), args.extra_campaign)
    loaded = [load_campaign(p) for p in camps]
    all_df = all_phase_frames(loaded)

    saved = []

    print("=" * 120)
    print("WOW FIGURES V3 DEEP / ALL RUNS / NO SEABORN")
    print("=" * 120)
    print("outdir:", outdir)
    print("campaigns:")
    for p in camps:
        print(" -", p)

    if all_df.empty:
        print("[WARN] no phase CSVs loaded")
    else:
        print("merged rows:", len(all_df))
        print("phases:", all_df["phase"].value_counts(dropna=False).to_string())

    write_tables(outdir, all_df, loaded)

    fig_01_campaign_atlas(outdir, loaded, saved)
    fig_02_phase_action_flow(outdir, all_df, saved)
    fig_03_first_vs_clean_policy_delta(outdir, loaded, saved)
    fig_04_policy_fingerprint_deep(outdir, all_df, saved)
    fig_05_condition_role_gain_matrix(outdir, all_df, saved)
    fig_06_intervention_efficacy_quadrants(outdir, all_df, saved)
    fig_07_short_run_failure_radar(outdir, all_df, saved)
    fig_08_policy_topology_bubbles(outdir, all_df, saved)
    fig_09_pareto_like_frontier(outdir, all_df, saved)
    fig_10_design_small_multiples(outdir, all_df, saved)
    fig_11_action_entropy_map(outdir, all_df, saved)
    fig_12_moo_selected_card(outdir, loaded, saved)

    # Phase-B / first-phase deep addon
    fig_13_phase_b_objective_parallel_coordinates(outdir, loaded, saved)
    fig_14_phase_b_action_mosaic(outdir, loaded, saved)
    fig_15_phase_b_condition_design_objective_wall(outdir, loaded, saved)
    fig_16_phase_b_policy_rank_regret_matrix(outdir, loaded, saved)
    fig_17_phase_b_intervention_roi_map(outdir, loaded, saved)
    fig_18_phase_b_action_ternary_policy_map(outdir, loaded, saved)
    fig_19_phase_b_design_ladder(outdir, loaded, saved)

    # Phase-A / pilot sweep addon
    fig_20_phase_a_pilot_overview_card(outdir, loaded, saved)
    fig_21_phase_a_action_barcode(outdir, loaded, saved)
    fig_22_phase_a_metric_sparkline_wall(outdir, loaded, saved)
    fig_23_phase_a_runtime_error_bubble_map(outdir, loaded, saved)
    fig_24_phase_a_to_b_transition(outdir, loaded, saved)

    pd.DataFrame({"file": sorted(saved)}).to_csv(outdir / "figures_manifest.csv", index=False)

    print()
    print("=" * 120)
    print("DONE")
    print("=" * 120)
    print("figures:", len(saved))
    print("manifest:", outdir / "figures_manifest.csv")
    print("tables:", outdir / "tables")


if __name__ == "__main__":
    main()

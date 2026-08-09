from __future__ import annotations

import os
import ast
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns


# ======================================================================================
# CONFIG
# ======================================================================================

ROOT = Path("/home/tahiti/SplaTAM")
DEFAULT_CAMPAIGN = os.environ.get(
    "CLEAN",
    "/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_CLEAN_ACTIVE_20260806_074754",
)
DEFAULT_OUTDIR = ROOT / "wow_figures_v2"

BG = "#FCFBF7"
GRID = "#D9D3C7"
BLACK = "#000000"

PALETTE = [
    "#A8DADC",  # pastel teal
    "#F4A8B8",  # pastel rose
    "#CDB4DB",  # lavender
    "#BDE0FE",  # baby blue
    "#FFD6A5",  # peach
    "#D8F3DC",  # mint
    "#E9C46A",  # muted gold
    "#C7CEEA",  # periwinkle
    "#FFDAC1",  # blush peach
    "#B5EAD7",  # aqua mint
    "#E2F0CB",  # pale green
    "#F6DFEB",  # pale pink
]

PHASE_COLORS = {
    "B": "#A8DADC",
    "D": "#CDB4DB",
    "D2": "#FFD6A5",
    "MOO": "#BDE0FE",
}

ROLE_COLORS = {
    "balanced_metric_sum": "#A8DADC",
    "min_cost": "#FFD6A5",
    "min_intervention": "#F4A8B8",
    "active_refine": "#BDE0FE",
    "active_freeze": "#CDB4DB",
    "accept_control": "#D8F3DC",
}

ACTION_COLORS = {
    "accept": "#D8F3DC",
    "refine": "#BDE0FE",
    "freeze": "#F4A8B8",
    "other": "#E9C46A",
}


def set_style():
    sns.set_theme(style="whitegrid")
    mpl.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "axes.edgecolor": BLACK,
        "axes.linewidth": 1.2,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "grid.alpha": 0.75,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "font.family": "DejaVu Sans",
        "font.size": 18,
        "axes.titlesize": 26,
        "axes.labelsize": 22,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
        "legend.fontsize": 16,
        "legend.title_fontsize": 18,
        "figure.titlesize": 30,
        "patch.edgecolor": BLACK,
        "patch.linewidth": 0.8,
        "lines.linewidth": 2.6,
        "lines.markersize": 9,
        "xtick.major.width": 1.1,
        "ytick.major.width": 1.1,
        "xtick.major.size": 6,
        "ytick.major.size": 6,
    })


# ======================================================================================
# IO / HELPERS
# ======================================================================================

def ensure_dirs(outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "png").mkdir(parents=True, exist_ok=True)
    (outdir / "pdf").mkdir(parents=True, exist_ok=True)
    return outdir / "png", outdir / "pdf"


def savefig(fig: plt.Figure, stem: str, out_png: Path, out_pdf: Path, saved: list[Path]):
    png = out_png / f"{stem}.png"
    pdf = out_pdf / f"{stem}.pdf"
    fig.savefig(png, dpi=260, bbox_inches="tight")
    fig.savefig(pdf, dpi=260, bbox_inches="tight")
    saved.extend([png, pdf])
    plt.close(fig)


def load_csv(path: Path) -> pd.DataFrame | None:
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception as e:
            print(f"[WARN] failed to read {path}: {e}")
    return None


def to_bool_series(s: pd.Series) -> pd.Series:
    if s is None:
        return pd.Series(dtype=bool)
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def safe_json_dict(x):
    if pd.isna(x):
        return {}
    if isinstance(x, dict):
        return x
    if isinstance(x, str):
        t = x.strip()
        if not t:
            return {}
        try:
            return json.loads(t)
        except Exception:
            try:
                return ast.literal_eval(t)
            except Exception:
                return {}
    return {}


def norm01(series: pd.Series) -> pd.Series:
    x = pd.to_numeric(series, errors="coerce")
    lo = x.min()
    hi = x.max()
    if pd.isna(lo) or pd.isna(hi) or abs(hi - lo) < 1e-12:
        return pd.Series(np.zeros(len(x)), index=x.index)
    return (x - lo) / (hi - lo)


def short_role(x: str) -> str:
    x = str(x)
    mapping = {
        "balanced_metric_sum": "balanced\nmetric-sum",
        "min_cost": "min\ncost",
        "min_intervention": "min\nintervention",
        "active_refine": "active\nrefine",
        "active_freeze": "active\nfreeze",
        "accept_control": "accept\ncontrol",
    }
    return mapping.get(x, x.replace("_", "\n"))


def short_policy(x: str) -> str:
    x = str(x)
    return x.replace("_", "\n")


def short_condition(x: str) -> str:
    x = str(x)
    x = x.replace("cond", "c")
    parts = x.split("__")
    if len(parts) >= 4:
        return f"{parts[0]}\n{parts[1]}\n{parts[2]}\n{parts[3]}"
    return x.replace("__", "\n")


def parse_action_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or "action_counts_json" not in df.columns:
        return df

    rows = []
    for _, r in df.iterrows():
        d = safe_json_dict(r.get("action_counts_json"))
        acc = float(d.get("accept", 0))
        ref = float(d.get("refine", 0))
        frz = float(d.get("freeze", 0))
        known = {"accept", "refine", "freeze"}
        other = float(sum(v for k, v in d.items() if k not in known))
        total = acc + ref + frz + other
        rows.append({
            "accept_count": acc,
            "refine_count": ref,
            "freeze_count": frz,
            "other_count": other,
            "action_total": total,
        })

    add = pd.DataFrame(rows, index=df.index)
    out = df.copy()
    out = pd.concat([out, add], axis=1)

    for c in ["accept", "refine", "freeze", "other"]:
        cnt = f"{c}_count"
        prop = f"{c}_prop"
        out[prop] = np.where(out["action_total"] > 0, out[cnt] / out["action_total"], np.nan)
    return out


# ======================================================================================
# PLOTTING
# ======================================================================================

def plot_phase_coverage(phase_b, phase_d, phase_d2, out_png, out_pdf, saved):
    rows = []
    for phase_name, df in [("B", phase_b), ("D", phase_d), ("D2", phase_d2)]:
        if df is None:
            continue
        total = len(df)
        found = int(to_bool_series(df["summary_found"]).sum()) if "summary_found" in df.columns else total
        missing = total - found
        rows.append({"phase": phase_name, "total": total, "found": found, "missing": missing})

    if not rows:
        return

    cov = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(12, 7))
    y = np.arange(len(cov))

    ax.barh(y, cov["found"], color=[PHASE_COLORS.get(p, PALETTE[i % len(PALETTE)]) for i, p in enumerate(cov["phase"])],
            edgecolor=BLACK, linewidth=0.9, label="completed")
    ax.barh(y, cov["missing"], left=cov["found"], color="#F6EDE3",
            edgecolor=BLACK, linewidth=0.9, hatch="//", label="missing")

    for i, row in cov.iterrows():
        ax.text(row["found"] / 2, i, f'{row["found"]}', va="center", ha="center", fontsize=20, fontweight="bold")
        if row["missing"] > 0:
            ax.text(row["found"] + row["missing"] / 2, i, f'{row["missing"]}', va="center", ha="center",
                    fontsize=18, fontweight="bold")
        ax.text(row["total"] + max(cov["total"]) * 0.02, i, f'total={row["total"]}', va="center", ha="left",
                fontsize=17)

    ax.set_yticks(y)
    ax.set_yticklabels(cov["phase"])
    ax.set_xlabel("number of runs")
    ax.set_title("Campaign phase coverage")
    ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK, loc="lower right")
    ax.set_xlim(0, cov["total"].max() * 1.20)
    sns.despine(ax=ax, left=False, bottom=False)
    savefig(fig, "01_phase_coverage_dashboard", out_png, out_pdf, saved)


def plot_phase_b_policy_fingerprint(phase_b, out_png, out_pdf, saved):
    if phase_b is None:
        return

    df = phase_b.copy()
    if "summary_found" in df.columns:
        df = df[to_bool_series(df["summary_found"])].copy()
    needed = ["policy_name", "FSR_target", "SELERR_target", "INT_target", "COST_target"]
    if not all(c in df.columns for c in needed):
        return
    if len(df) == 0:
        return

    grp = df.groupby("policy_name")[["FSR_target", "SELERR_target", "INT_target", "COST_target"]].mean()
    normed = grp.apply(norm01, axis=0)
    normed["composite"] = normed.mean(axis=1)
    normed = normed.sort_values("composite")
    heat = normed.drop(columns=["composite"])

    fig_h = max(10, 0.45 * len(heat))
    fig, ax = plt.subplots(figsize=(10.5, fig_h))
    cmap = sns.blend_palette(["#D8F3DC", "#BDE0FE", "#CDB4DB", "#F4A8B8"], as_cmap=True)

    sns.heatmap(
        heat,
        cmap=cmap,
        linewidths=0.8,
        linecolor=BLACK,
        cbar_kws={"label": "normalized score (lower is better)"},
        ax=ax,
    )
    ax.set_title("Phase B policy fingerprints", pad=18)
    ax.set_xlabel("objective")
    ax.set_ylabel("policy")
    ax.set_yticklabels([short_policy(x.get_text()) for x in ax.get_yticklabels()], rotation=0)
    ax.set_xticklabels([x.get_text().replace("_target", "") for x in ax.get_xticklabels()], rotation=0)
    savefig(fig, "02_phase_b_policy_fingerprint_heatmap", out_png, out_pdf, saved)


def plot_phase_b_objective_constellation(phase_b, out_png, out_pdf, saved):
    if phase_b is None:
        return

    df = phase_b.copy()
    if "summary_found" in df.columns:
        df = df[to_bool_series(df["summary_found"])].copy()

    required = ["FSR_target", "COST_target", "INT_target", "SELERR_target", "policy_name"]
    if not all(c in df.columns for c in required):
        return
    if len(df) == 0:
        return

    df = df.copy()
    df["composite"] = (
        norm01(df["FSR_target"]) +
        norm01(df["SELERR_target"]) +
        norm01(df["INT_target"]) +
        norm01(df["COST_target"])
    ) / 4.0

    fig, ax = plt.subplots(figsize=(12.5, 9))
    sc = ax.scatter(
        df["COST_target"],
        df["FSR_target"],
        c=df["INT_target"],
        s=80 + 420 * norm01(df["SELERR_target"]),
        cmap=sns.blend_palette(["#D8F3DC", "#BDE0FE", "#F4A8B8"], as_cmap=True),
        alpha=0.78,
        edgecolor=BLACK,
        linewidth=0.7,
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("INT target")

    ax.set_xlabel("COST target")
    ax.set_ylabel("FSR target")
    ax.set_title("Phase B objective constellation")

    # annotate best policy centroids
    g = df.groupby("policy_name")[["FSR_target", "COST_target", "INT_target", "SELERR_target", "composite"]].mean()
    best = g.sort_values("composite").head(8)
    for policy, row in best.iterrows():
        ax.scatter(row["COST_target"], row["FSR_target"], s=280, marker="*", color="#E9C46A",
                   edgecolor=BLACK, linewidth=1.0, zorder=5)
        ax.text(row["COST_target"], row["FSR_target"], " " + policy, fontsize=14, ha="left", va="center")

    sns.despine(ax=ax, left=False, bottom=False)
    savefig(fig, "03_phase_b_objective_constellation", out_png, out_pdf, saved)


def plot_moo_pareto(moo_pareto, mcda, out_png, out_pdf, saved):
    if moo_pareto is None or len(moo_pareto) == 0:
        return
    if not all(c in moo_pareto.columns for c in ["domain_distance", "metric_sum"]):
        return

    fig, ax = plt.subplots(figsize=(13, 9))

    algos = list(pd.Series(moo_pareto.get("algorithm", "unknown")).astype(str).unique())
    algo_colors = {a: PALETTE[i % len(PALETTE)] for i, a in enumerate(algos)}

    for algo in algos:
        sub = moo_pareto[pd.Series(moo_pareto.get("algorithm", "")).astype(str) == algo]
        ax.scatter(
            sub["domain_distance"],
            sub["metric_sum"],
            s=120,
            color=algo_colors[algo],
            edgecolor=BLACK,
            linewidth=0.8,
            alpha=0.75,
            label=algo,
        )

    if mcda is not None and len(mcda) > 0:
        ax.scatter(
            mcda["domain_distance"],
            mcda["metric_sum"],
            s=480,
            marker="*",
            color="#E9C46A",
            edgecolor=BLACK,
            linewidth=1.1,
            zorder=6,
            label="MCDA-selected",
        )
        if "method" in mcda.columns:
            for _, r in mcda.iterrows():
                ax.text(r["domain_distance"], r["metric_sum"], " " + str(r["method"]),
                        fontsize=14, ha="left", va="center")

    ax.set_xlabel("domain distance")
    ax.set_ylabel("metric sum")
    ax.set_title("Phase C / MOO Pareto map (lower-left is better)")
    ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK, loc="upper right", ncol=2)
    sns.despine(ax=ax, left=False, bottom=False)
    savefig(fig, "04_moo_pareto_map", out_png, out_pdf, saved)


def plot_d_vs_d2_slope(phase_d, phase_d2, out_png, out_pdf, saved):
    if phase_d is None or phase_d2 is None:
        return

    d = phase_d.copy()
    d2 = phase_d2.copy()
    if "summary_found" in d.columns:
        d = d[to_bool_series(d["summary_found"])].copy()
    if "summary_found" in d2.columns:
        d2 = d2[to_bool_series(d2["summary_found"])].copy()
    if len(d) == 0 or len(d2) == 0:
        return
    if "validation_role" not in d.columns or "validation_role" not in d2.columns:
        return

    metrics = ["ate_rmse_m", "mean_frame_runtime_s", "intervention_rate"]
    existing = [m for m in metrics if m in d.columns and m in d2.columns]
    if not existing:
        return

    common_roles = sorted(set(d["validation_role"].astype(str)) & set(d2["validation_role"].astype(str)))
    if not common_roles:
        return

    gd = d.groupby("validation_role")[existing].mean(numeric_only=True)
    gd2 = d2.groupby("validation_role")[existing].mean(numeric_only=True)

    fig, axes = plt.subplots(1, len(existing), figsize=(8 * len(existing), 9), squeeze=False)
    axes = axes[0]

    for ax, metric in zip(axes, existing):
        for i, role in enumerate(common_roles):
            c = ROLE_COLORS.get(role, PALETTE[i % len(PALETTE)])
            y1 = gd.loc[role, metric]
            y2 = gd2.loc[role, metric]
            ax.plot([0, 1], [y1, y2], marker="o", color=c, markeredgecolor=BLACK,
                    markeredgewidth=0.9, alpha=0.95)
            ax.text(-0.03, y1, short_role(role), ha="right", va="center", fontsize=15)
            ax.text(1.03, y2, f"{y2:.3g}", ha="left", va="center", fontsize=15, fontweight="bold")

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["D", "D2"])
        ax.set_title(metric.replace("_", " "))
        ax.set_xlim(-0.35, 1.35)

    fig.suptitle("Validation shift from D to D2", y=1.02)
    savefig(fig, "05_d_to_d2_slopegraph", out_png, out_pdf, saved)


def plot_d2_action_mix(phase_d2, out_png, out_pdf, saved):
    if phase_d2 is None:
        return
    df = phase_d2.copy()
    if "summary_found" in df.columns:
        df = df[to_bool_series(df["summary_found"])].copy()
    if len(df) == 0 or "validation_role" not in df.columns:
        return

    df = parse_action_columns(df)
    needed = ["accept_count", "refine_count", "freeze_count", "other_count"]
    if not all(c in df.columns for c in needed):
        return

    grp = df.groupby("validation_role")[needed].sum()
    total = grp.sum(axis=1).replace(0, np.nan)
    prop = grp.div(total, axis=0).fillna(0)

    role_order = list(prop.index)
    fig, ax = plt.subplots(figsize=(12, 8))

    bottom = np.zeros(len(prop))
    x = np.arange(len(prop))
    for col, lab in [("accept_count", "accept"), ("refine_count", "refine"),
                     ("freeze_count", "freeze"), ("other_count", "other")]:
        vals = prop[col].values
        ax.bar(
            x, vals,
            bottom=bottom,
            color=ACTION_COLORS[lab],
            edgecolor=BLACK,
            linewidth=0.8,
            label=lab,
        )
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels([short_role(r) for r in role_order], rotation=0)
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("action proportion")
    ax.set_title("D2 action mix by validation role")
    ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK, loc="upper right")
    savefig(fig, "06_d2_action_mix_stacked", out_png, out_pdf, saved)


def plot_d2_gain_heatmap(phase_d2, out_png, out_pdf, saved):
    if phase_d2 is None:
        return
    df = phase_d2.copy()
    if "summary_found" in df.columns:
        df = df[to_bool_series(df["summary_found"])].copy()
    needed = ["validation_role", "condition_id", "baseline_ate_rmse_m", "ate_rmse_m"]
    if len(df) == 0 or not all(c in df.columns for c in needed):
        return

    df = df.copy()
    df["ate_gain_m"] = pd.to_numeric(df["baseline_ate_rmse_m"], errors="coerce") - pd.to_numeric(df["ate_rmse_m"], errors="coerce")
    piv = df.pivot_table(index="condition_id", columns="validation_role", values="ate_gain_m", aggfunc="mean")

    if piv.empty:
        return

    # sort by average gain
    piv["__mean__"] = piv.mean(axis=1)
    piv = piv.sort_values("__mean__", ascending=False).drop(columns="__mean__")

    fig_h = max(9, 0.45 * len(piv))
    fig, ax = plt.subplots(figsize=(12, fig_h))
    cmap = sns.diverging_palette(220, 15, s=75, l=72, as_cmap=True)

    sns.heatmap(
        piv,
        cmap=cmap,
        center=0.0,
        linewidths=0.7,
        linecolor=BLACK,
        cbar_kws={"label": "ATE gain over baseline (m)"},
        ax=ax,
    )
    ax.set_title("D2 gain-over-baseline heatmap")
    ax.set_xlabel("validation role")
    ax.set_ylabel("condition")
    ax.set_yticklabels([short_condition(x.get_text()) for x in ax.get_yticklabels()], rotation=0)
    ax.set_xticklabels([short_role(x.get_text()) for x in ax.get_xticklabels()], rotation=0)
    savefig(fig, "07_d2_gain_heatmap", out_png, out_pdf, saved)


def plot_d2_distribution_panels(phase_d2, out_png, out_pdf, saved):
    if phase_d2 is None:
        return
    df = phase_d2.copy()
    if "summary_found" in df.columns:
        df = df[to_bool_series(df["summary_found"])].copy()
    needed = ["validation_role", "ate_rmse_m", "baseline_ate_rmse_m"]
    if len(df) == 0 or not all(c in df.columns for c in needed):
        return

    df = df.copy()
    df["ate_gain_m"] = pd.to_numeric(df["baseline_ate_rmse_m"], errors="coerce") - pd.to_numeric(df["ate_rmse_m"], errors="coerce")

    order = sorted(df["validation_role"].astype(str).unique())
    palette = [ROLE_COLORS.get(r, PALETTE[i % len(PALETTE)]) for i, r in enumerate(order)]

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    sns.violinplot(
        data=df, x="validation_role", y="ate_rmse_m",
        order=order, palette=palette, cut=0, inner=None,
        linewidth=0.8, ax=axes[0]
    )
    sns.boxplot(
        data=df, x="validation_role", y="ate_rmse_m",
        order=order, palette=palette, width=0.25,
        showcaps=True, showfliers=False,
        boxprops={"edgecolor": BLACK, "linewidth": 0.9, "alpha": 0.85},
        whiskerprops={"color": BLACK, "linewidth": 0.9},
        medianprops={"color": BLACK, "linewidth": 1.4},
        ax=axes[0]
    )
    sns.stripplot(
        data=df, x="validation_role", y="ate_rmse_m",
        order=order, color="white", edgecolor=BLACK,
        linewidth=0.7, size=6.5, alpha=0.85, ax=axes[0]
    )
    axes[0].set_title("D2 ATE distribution")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("ATE RMSE (m)")
    axes[0].set_xticklabels([short_role(x.get_text()) for x in axes[0].get_xticklabels()], rotation=0)

    sns.violinplot(
        data=df, x="validation_role", y="ate_gain_m",
        order=order, palette=palette, cut=0, inner=None,
        linewidth=0.8, ax=axes[1]
    )
    sns.boxplot(
        data=df, x="validation_role", y="ate_gain_m",
        order=order, palette=palette, width=0.25,
        showcaps=True, showfliers=False,
        boxprops={"edgecolor": BLACK, "linewidth": 0.9, "alpha": 0.85},
        whiskerprops={"color": BLACK, "linewidth": 0.9},
        medianprops={"color": BLACK, "linewidth": 1.4},
        ax=axes[1]
    )
    sns.stripplot(
        data=df, x="validation_role", y="ate_gain_m",
        order=order, color="white", edgecolor=BLACK,
        linewidth=0.7, size=6.5, alpha=0.85, ax=axes[1]
    )
    axes[1].axhline(0, color=BLACK, lw=1.0, linestyle="--")
    axes[1].set_title("D2 gain over baseline")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("baseline ATE − policy ATE (m)")
    axes[1].set_xticklabels([short_role(x.get_text()) for x in axes[1].get_xticklabels()], rotation=0)

    fig.suptitle("D2 validation distributions", y=1.02)
    savefig(fig, "08_d2_distribution_panels", out_png, out_pdf, saved)


def plot_phase_d_quick_role_bars(phase_d, phase_d2, out_png, out_pdf, saved):
    # Nice extra compact plot
    rows = []
    for phase_name, df in [("D", phase_d), ("D2", phase_d2)]:
        if df is None:
            continue
        dd = df.copy()
        if "summary_found" in dd.columns:
            dd = dd[to_bool_series(dd["summary_found"])].copy()
        if len(dd) == 0 or "validation_role" not in dd.columns:
            continue
        grp = dd.groupby("validation_role")[["ate_rmse_m", "mean_frame_runtime_s"]].mean(numeric_only=True).reset_index()
        grp["phase"] = phase_name
        rows.append(grp)
    if not rows:
        return
    allg = pd.concat(rows, ignore_index=True)

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    sns.barplot(
        data=allg, x="validation_role", y="ate_rmse_m", hue="phase",
        palette=[PHASE_COLORS.get("D"), PHASE_COLORS.get("D2")],
        edgecolor=BLACK, linewidth=0.8, ax=axes[0]
    )
    axes[0].set_title("Role-wise ATE means")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("ATE RMSE (m)")
    axes[0].set_xticklabels([short_role(x.get_text()) for x in axes[0].get_xticklabels()], rotation=0)
    axes[0].legend(frameon=True, facecolor=BG, edgecolor=BLACK)

    sns.barplot(
        data=allg, x="validation_role", y="mean_frame_runtime_s", hue="phase",
        palette=[PHASE_COLORS.get("D"), PHASE_COLORS.get("D2")],
        edgecolor=BLACK, linewidth=0.8, ax=axes[1]
    )
    axes[1].set_title("Role-wise runtime means")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("mean frame runtime (s)")
    axes[1].set_xticklabels([short_role(x.get_text()) for x in axes[1].get_xticklabels()], rotation=0)
    axes[1].legend(frameon=True, facecolor=BG, edgecolor=BLACK)

    fig.suptitle("Phase D vs D2 role summary", y=1.02)
    savefig(fig, "09_phase_d_role_summary_bars", out_png, out_pdf, saved)


def write_summary_tables(phase_b, phase_d, phase_d2, outdir: Path):
    tables = []

    if phase_b is not None:
        df = phase_b.copy()
        if "summary_found" in df.columns:
            df = df[to_bool_series(df["summary_found"])].copy()
        if len(df) > 0 and "policy_name" in df.columns:
            keep = [c for c in ["policy_name", "FSR_target", "SELERR_target", "INT_target", "COST_target", "ate_rmse_m", "mean_frame_runtime_s"] if c in df.columns]
            g = df.groupby("policy_name")[keep[1:]].mean(numeric_only=True).reset_index()
            g.to_csv(outdir / "table_phase_b_policy_summary.csv", index=False)
            tables.append(outdir / "table_phase_b_policy_summary.csv")

    if phase_d2 is not None:
        df = phase_d2.copy()
        if "summary_found" in df.columns:
            df = df[to_bool_series(df["summary_found"])].copy()
        if len(df) > 0 and "validation_role" in df.columns:
            df = parse_action_columns(df)
            keep = [c for c in [
                "validation_role", "ate_rmse_m", "ate_p95_m", "mean_frame_runtime_s",
                "intervention_rate", "refine_rate", "freeze_rate",
                "accept_prop", "refine_prop", "freeze_prop"
            ] if c in df.columns]
            g = df.groupby("validation_role")[keep[1:]].mean(numeric_only=True).reset_index()
            g.to_csv(outdir / "table_phase_d2_role_summary.csv", index=False)
            tables.append(outdir / "table_phase_d2_role_summary.csv")

    return tables


# ======================================================================================
# MAIN
# ======================================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign-dir", type=str, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--outdir", type=str, default=str(DEFAULT_OUTDIR))
    args = parser.parse_args()

    set_style()

    campaign = Path(args.campaign_dir)
    outdir = Path(args.outdir)
    out_png, out_pdf = ensure_dirs(outdir)
    saved = []

    print("=" * 100)
    print("WOW FIGURES V2")
    print("=" * 100)
    print("campaign:", campaign)
    print("outdir:", outdir)

    # phase files
    phase_b = load_csv(campaign / "reports" / "phase_b_surrogate_training_table.csv")
    phase_d = load_csv(campaign / "reports" / "phase_d_validation_summaries.csv")
    phase_d2 = load_csv(campaign / "reports" / "phase_d2_validation_summaries.csv")

    # moo files
    moo_pareto = load_csv(campaign / "moo" / "global_robust_pareto.csv")
    mcda = load_csv(campaign / "moo" / "mcda_selected_policies.csv")

    print()
    print("loaded:")
    for name, df in [
        ("phase_b_surrogate_training_table.csv", phase_b),
        ("phase_d_validation_summaries.csv", phase_d),
        ("phase_d2_validation_summaries.csv", phase_d2),
        ("moo/global_robust_pareto.csv", moo_pareto),
        ("moo/mcda_selected_policies.csv", mcda),
    ]:
        if df is None:
            print(f"  {name}: MISSING")
        else:
            print(f"  {name}: rows={len(df)} cols={len(df.columns)}")

    # figures
    plot_phase_coverage(phase_b, phase_d, phase_d2, out_png, out_pdf, saved)
    plot_phase_b_policy_fingerprint(phase_b, out_png, out_pdf, saved)
    plot_phase_b_objective_constellation(phase_b, out_png, out_pdf, saved)
    plot_moo_pareto(moo_pareto, mcda, out_png, out_pdf, saved)
    plot_d_vs_d2_slope(phase_d, phase_d2, out_png, out_pdf, saved)
    plot_d2_action_mix(phase_d2, out_png, out_pdf, saved)
    plot_d2_gain_heatmap(phase_d2, out_png, out_pdf, saved)
    plot_d2_distribution_panels(phase_d2, out_png, out_pdf, saved)
    plot_phase_d_quick_role_bars(phase_d, phase_d2, out_png, out_pdf, saved)

    tables = write_summary_tables(phase_b, phase_d, phase_d2, outdir)

    manifest = pd.DataFrame({"file": [str(x) for x in saved + tables]})
    manifest.to_csv(outdir / "figures_manifest.csv", index=False)

    print()
    print("=" * 100)
    print("SAVED FIGURES")
    print("=" * 100)
    for p in saved:
        print(p)
    print()
    print("TABLES")
    for p in tables:
        print(p)
    print()
    print("manifest:", outdir / "figures_manifest.csv")


if __name__ == "__main__":
    main()

from __future__ import annotations

import os
import json
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Patch


ROOT = Path("/home/tahiti/SplaTAM")
DEFAULT_CAMPAIGN = os.environ.get(
    "CLEAN",
    "/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_CLEAN_ACTIVE_20260806_074754",
)
DEFAULT_OUTDIR = ROOT / "wow_figures_v2_CLEAN_ACTIVE"

BG = "#FCFBF7"
GRID = "#D8D1C7"
BLACK = "#000000"

PASTELS = [
    "#A8DADC", "#F4A8B8", "#CDB4DB", "#BDE0FE",
    "#FFD6A5", "#D8F3DC", "#E9C46A", "#C7CEEA",
    "#FFDAC1", "#B5EAD7", "#E2F0CB", "#F6DFEB",
]

PHASE_COLORS = {"B": "#A8DADC", "D": "#CDB4DB", "D2": "#FFD6A5"}
ROLE_COLORS = {
    "accept_control": "#D8F3DC",
    "active_refine": "#BDE0FE",
    "active_freeze": "#CDB4DB",
    "balanced_metric_sum": "#A8DADC",
    "min_cost": "#FFD6A5",
    "min_intervention": "#F4A8B8",
}
ACTION_COLORS = {"accept": "#D8F3DC", "refine": "#BDE0FE", "freeze": "#F4A8B8", "other": "#E9C46A"}


def style():
    mpl.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "axes.edgecolor": BLACK,
        "axes.linewidth": 1.25,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "grid.alpha": 0.75,
        "font.family": "DejaVu Sans",
        "font.size": 18,
        "axes.titlesize": 28,
        "axes.labelsize": 22,
        "xtick.labelsize": 17,
        "ytick.labelsize": 17,
        "legend.fontsize": 16,
        "legend.title_fontsize": 18,
        "figure.titlesize": 32,
        "patch.edgecolor": BLACK,
        "patch.linewidth": 0.9,
    })


def save(fig, outdir, name):
    png = outdir / "png" / f"{name}.png"
    pdf = outdir / "pdf" / f"{name}.pdf"
    fig.savefig(png, dpi=260, bbox_inches="tight")
    fig.savefig(pdf, dpi=260, bbox_inches="tight")
    plt.close(fig)
    print("saved:", png)
    print("saved:", pdf)


def read_csv(path):
    path = Path(path)
    if path.exists():
        return pd.read_csv(path)
    return None


def truthy(s):
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def clean(df):
    if df is None:
        return None
    if "summary_found" in df.columns:
        return df[truthy(df["summary_found"])].copy()
    return df.copy()


def norm01(x):
    x = pd.to_numeric(x, errors="coerce")
    lo, hi = x.min(), x.max()
    if pd.isna(lo) or pd.isna(hi) or abs(hi - lo) < 1e-12:
        return pd.Series(np.zeros(len(x)), index=x.index)
    return (x - lo) / (hi - lo)


def short(s):
    return str(s).replace("__", "\n").replace("_", "\n")


def short_role(s):
    return {
        "accept_control": "accept\ncontrol",
        "active_refine": "active\nrefine",
        "active_freeze": "active\nfreeze",
        "balanced_metric_sum": "balanced\nmetric",
        "min_cost": "min\ncost",
        "min_intervention": "min\nintervention",
    }.get(str(s), short(s))


def parse_actions(df):
    if df is None or "action_counts_json" not in df.columns:
        return df
    out = df.copy()
    rows = []
    for s in out["action_counts_json"].fillna("{}"):
        d = {}
        try:
            d = json.loads(str(s))
        except Exception:
            try:
                d = ast.literal_eval(str(s))
            except Exception:
                d = {}
        acc = float(d.get("accept", 0))
        ref = float(d.get("refine", 0))
        frz = float(d.get("freeze", 0))
        oth = float(sum(v for k, v in d.items() if k not in ["accept", "refine", "freeze"]))
        total = acc + ref + frz + oth
        rows.append((acc, ref, frz, oth, total))
    a = pd.DataFrame(rows, columns=["accept_count", "refine_count", "freeze_count", "other_count", "action_total"], index=out.index)
    out = pd.concat([out, a], axis=1)
    for k in ["accept", "refine", "freeze", "other"]:
        out[f"{k}_prop"] = np.where(out["action_total"] > 0, out[f"{k}_count"] / out["action_total"], 0)
    return out


def heatmap(ax, mat, row_labels, col_labels, title, cbar_label="", center=None):
    mat = np.asarray(mat, dtype=float)
    if center is None:
        im = ax.imshow(mat, aspect="auto", cmap="Pastel1")
    else:
        lim = np.nanmax(np.abs(mat - center))
        if not np.isfinite(lim) or lim == 0:
            lim = 1
        im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=center - lim, vmax=center + lim)

    ax.set_title(title, pad=18)
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=0)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)

    for i in range(mat.shape[0] + 1):
        ax.axhline(i - 0.5, color=BLACK, lw=0.55)
    for j in range(mat.shape[1] + 1):
        ax.axvline(j - 0.5, color=BLACK, lw=0.55)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=11, color=BLACK)

    cb = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(cbar_label)
    return im


def fig_coverage(outdir, b, d, d2):
    rows = []
    for name, df in [("B", b), ("D", d), ("D2", d2)]:
        if df is None:
            continue
        total = len(df)
        found = int(truthy(df["summary_found"]).sum()) if "summary_found" in df.columns else total
        rows.append((name, found, total - found, total))

    if not rows:
        return

    fig, ax = plt.subplots(figsize=(13, 7))
    y = np.arange(len(rows))
    found = np.array([r[1] for r in rows])
    miss = np.array([r[2] for r in rows])
    labels = [r[0] for r in rows]

    ax.barh(y, found, color=[PHASE_COLORS.get(x, PASTELS[i]) for i, x in enumerate(labels)], edgecolor=BLACK)
    ax.barh(y, miss, left=found, color="#F8EDEB", edgecolor=BLACK, hatch="//")

    for i, (name, f, m, t) in enumerate(rows):
        ax.text(f / 2, i, str(f), ha="center", va="center", fontsize=23, fontweight="bold")
        if m:
            ax.text(f + m / 2, i, str(m), ha="center", va="center", fontsize=22, fontweight="bold")
        ax.text(t + max([r[3] for r in rows]) * 0.02, i, f"total={t}", va="center", fontsize=18)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("runs")
    ax.set_title("Campaign coverage: completed vs missing")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    save(fig, outdir, "01_campaign_coverage")


def fig_phase_b_policy_heatmap(outdir, b):
    b = clean(b)
    if b is None or "policy_name" not in b.columns:
        return
    cols = [c for c in ["FSR_target", "SELERR_target", "INT_target", "COST_target", "ate_rmse_m"] if c in b.columns]
    if len(cols) < 3:
        return

    g = b.groupby("policy_name")[cols].mean(numeric_only=True)
    g_norm = g.apply(norm01, axis=0)
    g_norm["mean"] = g_norm.mean(axis=1)
    g_norm = g_norm.sort_values("mean").drop(columns="mean")

    fig_h = max(10, 0.45 * len(g_norm))
    fig, ax = plt.subplots(figsize=(11, fig_h))
    heatmap(
        ax,
        g_norm.values,
        [short(x) for x in g_norm.index],
        [c.replace("_target", "").replace("_", "\n") for c in g_norm.columns],
        "Phase B policy fingerprint map",
        "normalized score, lower is better",
    )
    save(fig, outdir, "02_phase_b_policy_fingerprint_heatmap")


def fig_phase_b_constellation(outdir, b):
    b = clean(b)
    if b is None:
        return
    req = ["COST_target", "FSR_target", "SELERR_target", "INT_target"]
    if not all(c in b.columns for c in req):
        return

    x = pd.to_numeric(b["COST_target"], errors="coerce")
    y = pd.to_numeric(b["FSR_target"], errors="coerce")
    s = 80 + 520 * norm01(b["SELERR_target"])
    c = pd.to_numeric(b["INT_target"], errors="coerce")

    fig, ax = plt.subplots(figsize=(13.5, 9))
    sc = ax.scatter(x, y, s=s, c=c, cmap="Pastel2", edgecolor=BLACK, lw=0.75, alpha=0.82)
    cb = plt.colorbar(sc, ax=ax)
    cb.set_label("INT target")

    ax.set_xlabel("COST target")
    ax.set_ylabel("FSR target")
    ax.set_title("Phase B objective constellation")
    ax.grid(True)

    if "policy_name" in b.columns:
        tmp = b.copy()
        tmp["score"] = norm01(tmp["FSR_target"]) + norm01(tmp["SELERR_target"]) + norm01(tmp["INT_target"]) + norm01(tmp["COST_target"])
        best = tmp.groupby("policy_name")[["COST_target", "FSR_target", "score"]].mean(numeric_only=True).sort_values("score").head(8)
        for p, r in best.iterrows():
            ax.scatter(r["COST_target"], r["FSR_target"], marker="*", s=430, color="#E9C46A", edgecolor=BLACK, lw=1.1, zorder=5)
            ax.text(r["COST_target"], r["FSR_target"], " " + str(p), fontsize=13, va="center")

    save(fig, outdir, "03_phase_b_objective_constellation")


def fig_d_d2_action_mix(outdir, d, d2):
    rows = []
    for phase, df in [("D", d), ("D2", d2)]:
        df = parse_actions(clean(df))
        if df is None or "validation_role" not in df.columns:
            continue
        for role, sub in df.groupby("validation_role"):
            row = {"phase_role": f"{phase}: {role}", "phase": phase, "role": role}
            for k in ["accept", "refine", "freeze", "other"]:
                row[k] = sub[f"{k}_count"].sum() if f"{k}_count" in sub.columns else 0
            rows.append(row)

    if not rows:
        return

    g = pd.DataFrame(rows)
    total = g[["accept", "refine", "freeze", "other"]].sum(axis=1).replace(0, np.nan)
    for k in ["accept", "refine", "freeze", "other"]:
        g[k] = g[k] / total

    fig, ax = plt.subplots(figsize=(15, 8))
    x = np.arange(len(g))
    bottom = np.zeros(len(g))

    for k in ["accept", "refine", "freeze", "other"]:
        ax.bar(x, g[k].values, bottom=bottom, color=ACTION_COLORS[k], edgecolor=BLACK, lw=0.8, label=k)
        bottom += g[k].values

    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['phase']}\n{short_role(r['role'])}" for _, r in g.iterrows()])
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("action proportion")
    ax.set_title("Action composition: D vs D2")
    ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK, ncol=4)
    save(fig, outdir, "04_d_vs_d2_action_composition")


def fig_d2_gain_heatmap(outdir, d2):
    d2 = clean(d2)
    if d2 is None:
        return
    req = ["condition_id", "validation_role", "baseline_ate_rmse_m", "ate_rmse_m"]
    if not all(c in d2.columns for c in req):
        return

    d2 = d2.copy()
    d2["gain"] = pd.to_numeric(d2["baseline_ate_rmse_m"], errors="coerce") - pd.to_numeric(d2["ate_rmse_m"], errors="coerce")
    piv = d2.pivot_table(index="condition_id", columns="validation_role", values="gain", aggfunc="mean")
    piv["mean"] = piv.mean(axis=1)
    piv = piv.sort_values("mean", ascending=False).drop(columns="mean")

    fig_h = max(9, 0.75 * len(piv))
    fig, ax = plt.subplots(figsize=(13, fig_h))
    heatmap(
        ax,
        piv.values,
        [short(x) for x in piv.index],
        [short_role(x) for x in piv.columns],
        "D2 gain over baseline by condition",
        "baseline ATE − policy ATE, m",
        center=0,
    )
    save(fig, outdir, "05_d2_gain_over_baseline_heatmap")


def fig_d2_role_distributions(outdir, d2):
    d2 = clean(d2)
    if d2 is None or "validation_role" not in d2.columns:
        return

    d2 = d2.copy()
    if "baseline_ate_rmse_m" in d2.columns and "ate_rmse_m" in d2.columns:
        d2["gain"] = pd.to_numeric(d2["baseline_ate_rmse_m"], errors="coerce") - pd.to_numeric(d2["ate_rmse_m"], errors="coerce")
    else:
        return

    roles = list(d2["validation_role"].dropna().astype(str).unique())
    fig, axes = plt.subplots(1, 2, figsize=(21, 8))

    for ax, metric, title, ylabel in [
        (axes[0], "ate_rmse_m", "D2 ATE distribution", "ATE RMSE, m"),
        (axes[1], "gain", "D2 gain distribution", "baseline ATE − policy ATE, m"),
    ]:
        data = [pd.to_numeric(d2[d2["validation_role"].astype(str).eq(r)][metric], errors="coerce").dropna().values for r in roles]
        parts = ax.violinplot(data, positions=np.arange(len(roles)), showmeans=False, showmedians=False, showextrema=False)
        for i, body in enumerate(parts["bodies"]):
            body.set_facecolor(ROLE_COLORS.get(roles[i], PASTELS[i % len(PASTELS)]))
            body.set_edgecolor(BLACK)
            body.set_linewidth(0.8)
            body.set_alpha(0.80)

        bp = ax.boxplot(data, positions=np.arange(len(roles)), widths=0.20, patch_artist=True, showfliers=False)
        for i, box in enumerate(bp["boxes"]):
            box.set(facecolor="#FFFFFF", edgecolor=BLACK, linewidth=1.0, alpha=0.75)
        for k in ["whiskers", "caps", "medians"]:
            for item in bp[k]:
                item.set(color=BLACK, linewidth=1.0)

        rng = np.random.default_rng(123)
        for i, vals in enumerate(data):
            jitter = rng.normal(0, 0.035, size=len(vals))
            ax.scatter(np.full(len(vals), i) + jitter, vals, s=45, color="#FFFFFF", edgecolor=BLACK, lw=0.7, zorder=5)

        if metric == "gain":
            ax.axhline(0, color=BLACK, ls="--", lw=1.1)

        ax.set_xticks(np.arange(len(roles)))
        ax.set_xticklabels([short_role(r) for r in roles])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y")

    save(fig, outdir, "06_d2_violin_box_strip_distributions")


def fig_role_lollipop(outdir, d2):
    d2 = clean(d2)
    if d2 is None or "validation_role" not in d2.columns:
        return

    d2 = d2.copy()
    d2["gain"] = pd.to_numeric(d2["baseline_ate_rmse_m"], errors="coerce") - pd.to_numeric(d2["ate_rmse_m"], errors="coerce")
    g = d2.groupby("validation_role").agg(
        ate=("ate_rmse_m", "mean"),
        gain=("gain", "mean"),
        intervention=("intervention_rate", "mean"),
        runtime=("mean_frame_runtime_s", "mean"),
        frames=("frames", "mean"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(13, 8))
    y = np.arange(len(g))
    vals = g["gain"].values
    colors = [ROLE_COLORS.get(r, PASTELS[i % len(PASTELS)]) for i, r in enumerate(g["validation_role"])]

    ax.axvline(0, color=BLACK, lw=1.1, ls="--")
    for i, v in enumerate(vals):
        ax.plot([0, v], [i, i], color=BLACK, lw=1.1)
        ax.scatter(v, i, s=360 + 420 * g.loc[i, "intervention"], color=colors[i], edgecolor=BLACK, lw=1.0, zorder=5)
        ax.text(v, i + 0.18, f"{v:+.2f} m", ha="center", va="bottom", fontsize=16, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([short_role(r) for r in g["validation_role"]])
    ax.set_xlabel("mean gain over baseline, m")
    ax.set_title("D2 role ranking: who actually improves ATE?")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    save(fig, outdir, "07_d2_role_lollipop_gain_ranking")


def fig_frames_vs_error(outdir, d2):
    d2 = clean(d2)
    if d2 is None:
        return
    req = ["frames", "ate_rmse_m", "validation_role", "intervention_rate"]
    if not all(c in d2.columns for c in req):
        return

    fig, ax = plt.subplots(figsize=(13, 9))
    roles = list(d2["validation_role"].astype(str).unique())
    for i, role in enumerate(roles):
        sub = d2[d2["validation_role"].astype(str).eq(role)]
        ax.scatter(
            sub["frames"], sub["ate_rmse_m"],
            s=120 + 320 * pd.to_numeric(sub["intervention_rate"], errors="coerce").fillna(0),
            color=ROLE_COLORS.get(role, PASTELS[i % len(PASTELS)]),
            edgecolor=BLACK,
            lw=0.8,
            alpha=0.82,
            label=role,
        )

    ax.set_xscale("symlog", linthresh=20)
    ax.set_yscale("symlog", linthresh=0.05)
    ax.set_xlabel("frames, symlog")
    ax.set_ylabel("ATE RMSE, symlog")
    ax.set_title("D2 stability map: short runs vs tracking error")
    ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK)
    ax.grid(True)
    save(fig, outdir, "08_d2_frames_vs_error_stability_map")


def fig_phase_b_design_bubbles(outdir, b):
    b = clean(b)
    if b is None or "design_type" not in b.columns:
        return

    cols = ["ate_rmse_m", "mean_frame_runtime_s", "intervention_rate", "FSR_target"]
    if not all(c in b.columns for c in cols):
        return

    g = b.groupby("design_type")[cols].mean(numeric_only=True).reset_index()
    fig, ax = plt.subplots(figsize=(13, 9))

    for i, r in g.iterrows():
        ax.scatter(
            r["mean_frame_runtime_s"], r["ate_rmse_m"],
            s=450 + 1600 * r["intervention_rate"],
            color=PASTELS[i % len(PASTELS)],
            edgecolor=BLACK,
            lw=1.0,
            alpha=0.82,
        )
        ax.text(r["mean_frame_runtime_s"], r["ate_rmse_m"], " " + str(r["design_type"]), fontsize=16, va="center")

    ax.set_xlabel("mean frame runtime, s")
    ax.set_ylabel("ATE RMSE, m")
    ax.set_title("Phase B design trade-off bubbles")
    ax.grid(True)
    save(fig, outdir, "09_phase_b_design_tradeoff_bubbles")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign-dir", default=DEFAULT_CAMPAIGN)
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    args = parser.parse_args()

    style()

    campaign = Path(args.campaign_dir)
    outdir = Path(args.outdir)
    (outdir / "png").mkdir(parents=True, exist_ok=True)
    (outdir / "pdf").mkdir(parents=True, exist_ok=True)

    reports = campaign / "reports"

    b = read_csv(reports / "phase_b_surrogate_training_table.csv")
    d = read_csv(reports / "phase_d_validation_summaries.csv")
    d2 = read_csv(reports / "phase_d2_validation_summaries.csv")

    print("=" * 100)
    print("WOW FIGURES V2 FIXED / NO SEABORN")
    print("=" * 100)
    print("campaign:", campaign)
    print("outdir:", outdir)
    print("B:", None if b is None else b.shape)
    print("D:", None if d is None else d.shape)
    print("D2:", None if d2 is None else d2.shape)

    fig_coverage(outdir, b, d, d2)
    fig_phase_b_policy_heatmap(outdir, b)
    fig_phase_b_constellation(outdir, b)
    fig_d_d2_action_mix(outdir, d, d2)
    fig_d2_gain_heatmap(outdir, d2)
    fig_d2_role_distributions(outdir, d2)
    fig_role_lollipop(outdir, d2)
    fig_frames_vs_error(outdir, d2)
    fig_phase_b_design_bubbles(outdir, b)

    # tables
    if b is not None:
        bb = clean(b)
        if bb is not None and "policy_name" in bb.columns:
            cols = [c for c in ["FSR_target", "SELERR_target", "INT_target", "COST_target", "ate_rmse_m", "mean_frame_runtime_s", "intervention_rate", "refine_rate", "freeze_rate"] if c in bb.columns]
            bb.groupby("policy_name")[cols].mean(numeric_only=True).to_csv(outdir / "table_phase_b_policy_summary.csv")

    if d2 is not None:
        dd = parse_actions(clean(d2))
        if dd is not None and "validation_role" in dd.columns:
            cols = [c for c in ["ate_rmse_m", "baseline_ate_rmse_m", "mean_frame_runtime_s", "intervention_rate", "refine_rate", "freeze_rate", "accept_prop", "refine_prop", "freeze_prop", "frames"] if c in dd.columns]
            dd.groupby("validation_role")[cols].mean(numeric_only=True).to_csv(outdir / "table_phase_d2_role_summary.csv")

    files = sorted([str(p) for p in outdir.rglob("*") if p.is_file()])
    pd.DataFrame({"file": files}).to_csv(outdir / "figures_manifest.csv", index=False)

    print()
    print("=" * 100)
    print("DONE")
    print("=" * 100)
    print("files:", len(files))
    print("manifest:", outdir / "figures_manifest.csv")


if __name__ == "__main__":
    main()

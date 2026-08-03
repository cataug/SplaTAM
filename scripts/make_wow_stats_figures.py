from __future__ import annotations

from pathlib import Path
from datetime import datetime
import math
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


ROOT = Path("/home/tahiti/SplaTAM")
OUT = ROOT / "figures_stats_wow"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 18,
    "axes.titlesize": 24,
    "axes.labelsize": 20,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 15,
    "figure.titlesize": 26,
    "axes.linewidth": 1.6,
    "lines.linewidth": 2.5,
    "savefig.dpi": 220,
})

PALETTE = [
    "#88CCEE", "#CC6677", "#DDCC77", "#117733",
    "#332288", "#AA4499", "#44AA99", "#999933",
    "#882255", "#661100"
]


def latest_folder(pattern: str) -> Path | None:
    matches = sorted(ROOT.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


def load_runs() -> tuple[pd.DataFrame, Path]:
    src = latest_folder("splatguard_artifacts/paper_ready_partial_*")
    if src and (src / "complete_trajectory_runs.csv").exists():
        df = pd.read_csv(src / "complete_trajectory_runs.csv")
        return df, src

    src = latest_folder("splatguard_artifacts/partial_statistics_*")
    if src and (src / "json_metrics_all.csv").exists():
        raw = pd.read_csv(src / "json_metrics_all.csv")
        df = raw[raw["json_name"].eq("trajectory_summary.json")].copy()
        if "status" in df.columns:
            df = df[df["status"].eq("complete")].copy()
        return df, src

    raise FileNotFoundError("No paper_ready_partial_* or partial_statistics_* folder with usable CSV found.")


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    for col in [
        "severity", "frames", "valid_frames",
        "ate_rmse_m", "ate_median_m", "ate_p95_m",
        "rpe_trans_rmse_m", "rpe_rot_rmse_deg",
        "mean_direct_trans_error_m", "mean_direct_rot_error_deg",
        "intervention_rate", "refine_rate", "freeze_rate",
        "mean_frame_runtime_s"
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "valid_frames" not in df.columns and "frames" in df.columns:
        df["valid_frames"] = df["frames"]

    if "severity" not in df.columns:
        df["severity"] = 0.0

    df["ate_rmse_cm"] = df["ate_rmse_m"] * 100.0
    df["ate_p95_cm"] = df["ate_p95_m"] * 100.0
    df["direct_trans_cm"] = df["mean_direct_trans_error_m"] * 100.0
    df["runtime_s"] = df["mean_frame_runtime_s"]

    if "policy_name" not in df.columns:
        df["policy_name"] = "unknown"

    if "corruption" not in df.columns:
        df["corruption"] = "unknown"

    if "split" not in df.columns:
        df["split"] = "unknown"

    if "sequence" not in df.columns:
        df["sequence"] = "unknown"

    df["scene_id"] = df["sequence"].astype(str) + " / " + df["split"].astype(str)
    return df


def save_csv(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT / name, index=False)


def fig_scene_tradeoff(df: pd.DataFrame) -> None:
    scene = (
        df.groupby(["dataset", "sequence", "split"], dropna=False)
        .agg(
            runs=("run_id", "count"),
            frames=("valid_frames", "sum"),
            ate_rmse_cm=("ate_rmse_cm", "mean"),
            runtime_s=("runtime_s", "mean"),
        )
        .reset_index()
    )
    save_csv(scene, "scene_tradeoff_data.csv")

    fig, ax = plt.subplots(figsize=(14, 10))
    sizes = 150 + 0.08 * scene["frames"].fillna(0).to_numpy()

    for i, row in scene.iterrows():
        ax.scatter(
            row["runtime_s"],
            row["ate_rmse_cm"],
            s=sizes[i],
            alpha=0.8,
            edgecolor="black",
            linewidth=1.2,
            color=PALETTE[i % len(PALETTE)],
            label=f"{row['sequence']} ({row['split']})"
        )
        ax.annotate(
            f"{row['sequence']}\n{row['split']}",
            (row["runtime_s"], row["ate_rmse_cm"]),
            xytext=(8, 8),
            textcoords="offset points",
        )

    ax.set_title("Scene-level Accuracy / Runtime Trade-off")
    ax.set_xlabel("Mean runtime per frame (s)")
    ax.set_ylabel("Mean ATE RMSE (cm)")
    ax.grid(True, alpha=0.25)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8))
    plt.tight_layout()
    plt.savefig(OUT / "01_scene_tradeoff_bubble.png")
    plt.savefig(OUT / "01_scene_tradeoff_bubble.pdf")
    plt.close(fig)


def fig_corruption_heatmap(df: pd.DataFrame) -> None:
    tmp = df.copy()
    tmp["severity_str"] = tmp["severity"].fillna(0).astype(int).astype(str)
    tmp.loc[tmp["corruption"].eq("clean"), "severity_str"] = "0"

    pivot = (
        tmp.groupby(["corruption", "severity_str"], dropna=False)["ate_rmse_cm"]
        .mean()
        .unstack(fill_value=np.nan)
    )

    severity_order = sorted(
        pivot.columns,
        key=lambda x: int(x) if str(x).isdigit() else 999
    )
    pivot = pivot[severity_order]

    save_csv(pivot.reset_index(), "corruption_heatmap_data.csv")

    fig, ax = plt.subplots(figsize=(12, 8))
    data = pivot.to_numpy(dtype=float)

    im = ax.imshow(data, aspect="auto")
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Mean ATE RMSE (cm)")

    ax.set_title("Robustness Heatmap Across Corruptions")
    ax.set_xlabel("Severity")
    ax.set_ylabel("Corruption")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(list(pivot.columns))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(list(pivot.index))

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=13)

    plt.tight_layout()
    plt.savefig(OUT / "02_corruption_heatmap.png")
    plt.savefig(OUT / "02_corruption_heatmap.pdf")
    plt.close(fig)


def fig_ranked_runs(df: pd.DataFrame, top_n: int = 20) -> None:
    ranked = df.sort_values("ate_rmse_cm", ascending=False).head(top_n).copy()
    ranked["label"] = (
        ranked["sequence"].astype(str) + " | " +
        ranked["corruption"].astype(str) + " | s" +
        ranked["severity"].fillna(0).astype(int).astype(str)
    )
    save_csv(ranked, "ranked_worst_runs.csv")

    fig, ax = plt.subplots(figsize=(16, 11))
    y = np.arange(len(ranked))
    ax.barh(y, ranked["ate_rmse_cm"], edgecolor="black")
    ax.set_yticks(y)
    ax.set_yticklabels(ranked["label"])
    ax.invert_yaxis()
    ax.set_title(f"Top-{top_n} Hardest Runs by ATE")
    ax.set_xlabel("ATE RMSE (cm)")
    ax.grid(True, axis="x", alpha=0.25)

    for i, v in enumerate(ranked["ate_rmse_cm"]):
        ax.text(v, i, f"  {v:.2f}", va="center")

    plt.tight_layout()
    plt.savefig(OUT / "03_ranked_worst_runs.png")
    plt.savefig(OUT / "03_ranked_worst_runs.pdf")
    plt.close(fig)


def fig_split_summary(df: pd.DataFrame) -> None:
    split = (
        df.groupby(["split", "corruption"], dropna=False)
        .agg(
            runs=("run_id", "count"),
            ate_rmse_cm=("ate_rmse_cm", "mean"),
        )
        .reset_index()
    )

    pivot = split.pivot(index="split", columns="corruption", values="ate_rmse_cm").fillna(np.nan)
    save_csv(split, "split_summary_data.csv")

    fig, ax = plt.subplots(figsize=(16, 9))

    x = np.arange(len(pivot.index))
    n_groups = max(len(pivot.columns), 1)
    width = 0.8 / n_groups

    for idx, column in enumerate(pivot.columns):
        values = pivot[column].to_numpy(dtype=float)
        ax.bar(
            x + idx * width - 0.4 + width / 2,
            values,
            width=width,
            label=str(column),
            edgecolor="black",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index)
    ax.set_title("Average ATE by Split and Corruption Type")
    ax.set_ylabel("ATE RMSE (cm)")
    ax.set_xlabel("Split")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(ncol=2, frameon=True)
    plt.tight_layout()
    plt.savefig(OUT / "04_split_grouped_bars.png")
    plt.savefig(OUT / "04_split_grouped_bars.pdf")
    plt.close(fig)


def fig_pareto_runtime_accuracy(df: pd.DataFrame) -> None:
    view = df.copy().sort_values(["runtime_s", "ate_rmse_cm"]).reset_index(drop=True)
    save_csv(view, "runtime_accuracy_points.csv")

    fig, ax = plt.subplots(figsize=(14, 10))

    groups = list(view["sequence"].dropna().unique())
    color_map = {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(groups)}

    for seq, part in view.groupby("sequence", dropna=False):
        ax.scatter(
            part["runtime_s"],
            part["ate_rmse_cm"],
            s=180,
            alpha=0.75,
            edgecolor="black",
            linewidth=1.0,
            color=color_map.get(seq, "#999999"),
            label=str(seq),
        )

    frontier = []
    best_y = np.inf
    for _, row in view.sort_values("runtime_s").iterrows():
        if row["ate_rmse_cm"] < best_y:
            frontier.append(row)
            best_y = row["ate_rmse_cm"]

    if frontier:
        fx = [r["runtime_s"] for r in frontier]
        fy = [r["ate_rmse_cm"] for r in frontier]
        ax.plot(fx, fy, marker="o", linewidth=3.0)

    ax.set_title("Runtime vs Accuracy with Pareto-like Frontier")
    ax.set_xlabel("Mean runtime per frame (s)")
    ax.set_ylabel("ATE RMSE (cm)")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, frameon=True)
    plt.tight_layout()
    plt.savefig(OUT / "05_runtime_accuracy_frontier.png")
    plt.savefig(OUT / "05_runtime_accuracy_frontier.pdf")
    plt.close(fig)


def fig_scene_stripplot_like(df: pd.DataFrame) -> None:
    order = (
        df.groupby("scene_id")["ate_rmse_cm"]
        .median()
        .sort_values()
        .index
        .tolist()
    )

    fig, ax = plt.subplots(figsize=(16, 10))
    positions = {scene: i for i, scene in enumerate(order)}

    for i, (_, row) in enumerate(df.iterrows()):
        scene = row["scene_id"]
        x = positions[scene]
        jitter = ((i % 7) - 3) * 0.04
        ax.scatter(
            x + jitter,
            row["ate_rmse_cm"],
            s=120,
            alpha=0.7,
            edgecolor="black",
            linewidth=0.8,
            color=PALETTE[i % len(PALETTE)],
        )

    med = df.groupby("scene_id")["ate_rmse_cm"].median()
    for scene, val in med.items():
        x = positions[scene]
        ax.plot([x - 0.22, x + 0.22], [val, val], linewidth=3.2)

    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(order, rotation=25, ha="right")
    ax.set_ylabel("ATE RMSE (cm)")
    ax.set_title("Distribution of Run Difficulty by Scene")
    ax.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT / "06_scene_distribution.png")
    plt.savefig(OUT / "06_scene_distribution.pdf")
    plt.close(fig)


def main() -> None:
    df, src = load_runs()
    df = preprocess(df)

    fig_scene_tradeoff(df)
    fig_corruption_heatmap(df)
    fig_ranked_runs(df, top_n=min(20, len(df)))
    fig_split_summary(df)
    fig_pareto_runtime_accuracy(df)
    fig_scene_stripplot_like(df)

    summary = {
        "created_at": datetime.now().isoformat(),
        "source_folder": str(src),
        "output_folder": str(OUT),
        "num_runs": int(len(df)),
        "num_sequences": int(df["sequence"].nunique()),
        "num_splits": int(df["split"].nunique()),
        "mean_ate_rmse_cm": float(df["ate_rmse_cm"].mean()),
        "median_ate_rmse_cm": float(df["ate_rmse_cm"].median()),
        "mean_runtime_s": float(df["runtime_s"].mean()),
    }

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=== WOW STATS FIGURES READY ===")
    print(f"Source: {src}")
    print(f"Output: {OUT}")
    for p in sorted(OUT.glob("*.png")):
        print(p.name)


if __name__ == "__main__":
    main()

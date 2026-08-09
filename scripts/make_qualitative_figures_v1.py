from __future__ import annotations

import os
import re
import ast
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Patch
from PIL import Image, ImageOps, ImageDraw


ROOT = Path("/home/tahiti/SplaTAM")
DEFAULT_CAMPAIGN = Path(os.environ.get(
    "CLEAN",
    "/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_CLEAN_ACTIVE_20260806_074754",
))
DEFAULT_OUTDIR = ROOT / "qualitative_figures_v1"

BG = "#FCFBF7"
WHITE = "#FFFFFF"
BLACK = "#000000"
RED = "#D00000"
GRID = "#D8D1C7"

PASTELS = {
    "accept": "#D8F3DC",
    "refine": "#BDE0FE",
    "freeze": "#F4A8B8",
    "other": "#E9C46A",
    "baseline": "#E2F0CB",
    "good": "#B5EAD7",
    "bad": "#FFB3C1",
    "neutral": "#CDB4DB",
    "warn": "#FFD6A5",
}

ROLE_COLORS = {
    "accept_control": "#D8F3DC",
    "active_refine": "#BDE0FE",
    "active_freeze": "#CDB4DB",
    "balanced_metric_sum": "#A8DADC",
    "min_cost": "#FFD6A5",
    "min_intervention": "#F4A8B8",
}

ACTION_COLORS = {
    "accept": "#D8F3DC",
    "refine": "#BDE0FE",
    "freeze": "#F4A8B8",
    "other": "#E9C46A",
    "unknown": "#EAEAEA",
}


# ======================================================================================
# STYLE
# ======================================================================================

def set_style():
    mpl.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "font.family": "DejaVu Sans",
        "font.size": 18,
        "axes.titlesize": 25,
        "axes.labelsize": 20,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "legend.fontsize": 15,
        "legend.title_fontsize": 16,
        "axes.edgecolor": BLACK,
        "axes.linewidth": 1.1,
        "grid.color": GRID,
        "grid.linewidth": 0.9,
        "grid.alpha": 0.65,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save(fig, outdir: Path, name: str, saved: list[str]):
    png = outdir / "png" / f"{name}.png"
    pdf = outdir / "pdf" / f"{name}.pdf"

    try:
        fig.subplots_adjust(left=0.055, right=0.985, bottom=0.055, top=0.93, hspace=0.35, wspace=0.22)
    except Exception:
        pass

    fig.savefig(png, dpi=260, bbox_inches="tight")
    fig.savefig(pdf, dpi=260, bbox_inches="tight")
    saved.append(str(png))
    saved.append(str(pdf))
    print("saved:", png)
    print("saved:", pdf)
    plt.close(fig)


# ======================================================================================
# HELPERS
# ======================================================================================

def read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as e:
        print("[WARN] cannot read:", path, e)
        return None


def truthy(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def clean_found(df: pd.DataFrame | None) -> pd.DataFrame | None:
    if df is None:
        return None
    if "summary_found" in df.columns:
        return df[truthy(df["summary_found"])].copy()
    return df.copy()


def safe_num(x, default=np.nan):
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def safe_json(x) -> dict:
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


def short(s, maxlen=54):
    s = str(s)
    s = s.replace("cond", "c")
    s = s.replace("Replica", "Rep")
    s = s.replace("TUM_RGBD", "TUM")
    s = s.replace("rgbd_dataset_freiburg2_360_kidnap", "kidnap")
    s = s.replace("rgb_depth_desync", "desync")
    s = s.replace("depth_noise", "depth")
    s = s.replace("motion_blur", "blur")
    s = s.replace("office", "off")
    s = s.replace("room", "rm")
    s = s.replace("__", " / ")
    s = s.replace("_", " ")
    s = " ".join(s.split())
    if len(s) > maxlen:
        s = s[:maxlen - 1] + "…"
    return s


def short_role(s):
    m = {
        "accept_control": "Accept control",
        "active_refine": "Active refine",
        "active_freeze": "Active freeze",
        "balanced_metric_sum": "Balanced MOO",
        "min_cost": "Min cost",
        "min_intervention": "Min intervention",
    }
    return m.get(str(s), short(s, 30).title())


def ensure_dirs(outdir: Path):
    (outdir / "png").mkdir(parents=True, exist_ok=True)
    (outdir / "pdf").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)


def parse_action_counts(row) -> dict:
    d = safe_json(row.get("action_counts_json", "{}"))
    out = {
        "accept": int(d.get("accept", 0)),
        "refine": int(d.get("refine", 0)),
        "freeze": int(d.get("freeze", 0)),
    }
    other = 0
    for k, v in d.items():
        if k not in out:
            try:
                other += int(v)
            except Exception:
                pass
    out["other"] = other
    return out


def add_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in [
        "ate_rmse_m", "ate_p95_m", "baseline_ate_rmse_m", "baseline_ate_p95_m",
        "mean_frame_runtime_s", "baseline_runtime_s",
        "intervention_rate", "refine_rate", "freeze_rate", "frames", "valid_frames",
        "FSR_target", "SELERR_target", "INT_target", "COST_target",
    ]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")

    if {"baseline_ate_rmse_m", "ate_rmse_m"}.issubset(out.columns):
        out["ate_gain_m"] = out["baseline_ate_rmse_m"] - out["ate_rmse_m"]
        out["delta_ate_rmse_m"] = out["ate_rmse_m"] - out["baseline_ate_rmse_m"]
        out["rel_ate_rmse"] = out["ate_rmse_m"] / out["baseline_ate_rmse_m"].replace(0, np.nan)

    if {"baseline_runtime_s", "mean_frame_runtime_s"}.issubset(out.columns):
        out["runtime_delta_s"] = out["mean_frame_runtime_s"] - out["baseline_runtime_s"]
        out["rel_runtime"] = out["mean_frame_runtime_s"] / out["baseline_runtime_s"].replace(0, np.nan)

    if "frames" in out.columns:
        out["short_run"] = out["frames"] < 100

    return out


def find_image_frames(run_dir: Path) -> list[Path]:
    if not run_dir.exists():
        return []

    candidates = []
    for pattern in [
        "eval/plots/*.png",
        "eval/*.png",
        "plots/*.png",
        "*.png",
    ]:
        candidates.extend(run_dir.glob(pattern))

    def frame_key(p: Path):
        nums = re.findall(r"\d+", p.stem)
        return int(nums[-1]) if nums else -1

    candidates = sorted(set(candidates), key=frame_key)
    return candidates


def select_images(run_dir: Path, n=4) -> list[Path]:
    imgs = find_image_frames(run_dir)
    if not imgs:
        return []
    if len(imgs) <= n:
        return imgs
    idx = np.linspace(0, len(imgs) - 1, n).round().astype(int)
    return [imgs[i] for i in idx]


def open_image_or_blank(path: Path | None, size=(900, 560), label="no image"):
    if path is None or not Path(path).exists():
        im = Image.new("RGB", size, BG)
        draw = ImageDraw.Draw(im)
        draw.rectangle([4, 4, size[0] - 5, size[1] - 5], outline=BLACK, width=2)
        draw.text((size[0] // 2 - 70, size[1] // 2), label, fill=BLACK)
        return im
    try:
        im = Image.open(path).convert("RGB")
        im = ImageOps.contain(im, size)
        canvas = Image.new("RGB", size, BG)
        x = (size[0] - im.width) // 2
        y = (size[1] - im.height) // 2
        canvas.paste(im, (x, y))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([3, 3, size[0] - 4, size[1] - 4], outline=BLACK, width=2)
        return canvas
    except Exception:
        return open_image_or_blank(None, size=size, label="image error")


def read_diagnostics(run_dir: Path) -> pd.DataFrame | None:
    if not run_dir.exists():
        return None
    candidates = [
        run_dir / "frame_diagnostics.csv",
        run_dir / "diagnostics.csv",
        run_dir / "eval" / "frame_diagnostics.csv",
    ]
    for p in candidates:
        if p.exists():
            return read_csv(p)
    found = list(run_dir.rglob("*diagnostic*.csv"))
    if found:
        return read_csv(found[0])
    return None


def infer_frame_col(df: pd.DataFrame) -> str | None:
    for c in ["frame_idx", "frame", "t", "idx", "iter", "step"]:
        if c in df.columns:
            return c
    return None


def infer_action_col(df: pd.DataFrame) -> str | None:
    for c in ["action", "splatguard_action", "controller_action", "decision", "policy_action"]:
        if c in df.columns:
            return c
    return None


def infer_risk_cols(df: pd.DataFrame) -> list[str]:
    preferred = [
        "risk", "risk_score", "splatguard_risk", "asoc_risk",
        "uncertainty", "risk_total", "pred_risk", "tcn_risk",
    ]
    found = [c for c in preferred if c in df.columns]
    if found:
        return found[:3]

    out = []
    for c in df.columns:
        cl = c.lower()
        if any(k in cl for k in ["risk", "uncert", "score"]):
            if pd.api.types.is_numeric_dtype(pd.to_numeric(df[c], errors="coerce")):
                out.append(c)
    return out[:3]


def infer_error_cols(df: pd.DataFrame) -> list[str]:
    preferred = [
        "ate_rmse_m", "ate_m", "pose_error", "trans_error", "tracking_error",
        "rmse", "l1", "psnr", "ssim", "lpips",
    ]
    found = [c for c in preferred if c in df.columns]
    if found:
        return found[:3]

    out = []
    for c in df.columns:
        cl = c.lower()
        if any(k in cl for k in ["ate", "error", "rmse", "psnr", "ssim", "lpips"]):
            if pd.api.types.is_numeric_dtype(pd.to_numeric(df[c], errors="coerce")):
                out.append(c)
    return out[:3]


def infer_runtime_cols(df: pd.DataFrame) -> list[str]:
    preferred = ["frame_runtime_s", "runtime_s", "time_s", "elapsed_s", "tracking_time_s"]
    found = [c for c in preferred if c in df.columns]
    if found:
        return found[:2]

    out = []
    for c in df.columns:
        cl = c.lower()
        if any(k in cl for k in ["runtime", "time", "elapsed"]):
            if pd.api.types.is_numeric_dtype(pd.to_numeric(df[c], errors="coerce")):
                out.append(c)
    return out[:2]


def draw_action_strip(ax, diag: pd.DataFrame | None, summary_row=None):
    ax.set_facecolor(BG)
    ax.set_yticks([])
    ax.set_xlabel("frame")
    ax.set_title("Action timeline", fontsize=18)

    if diag is None or diag.empty:
        counts = parse_action_counts(summary_row) if summary_row is not None else {}
        total = sum(counts.values())
        if total <= 0:
            ax.text(0.5, 0.5, "no diagnostics", transform=ax.transAxes, ha="center", va="center",
                    bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.25"))
            return

        x0 = 0
        for k in ["accept", "refine", "freeze", "other"]:
            v = counts.get(k, 0)
            if v <= 0:
                continue
            ax.barh([0], [v], left=[x0], color=ACTION_COLORS.get(k, ACTION_COLORS["other"]),
                    edgecolor=BLACK, lw=0.8, label=k)
            ax.text(x0 + v / 2, 0, f"{k}\n{v}", ha="center", va="center", fontsize=12,
                    bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.16", linewidth=0.8))
            x0 += v
        ax.set_xlim(0, max(1, total))
        return

    frame_col = infer_frame_col(diag)
    action_col = infer_action_col(diag)

    if frame_col is None:
        x = np.arange(len(diag))
    else:
        x = pd.to_numeric(diag[frame_col], errors="coerce").fillna(np.arange(len(diag))).values

    if action_col is None:
        ax.text(0.5, 0.5, "no action column", transform=ax.transAxes, ha="center", va="center",
                bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.25"))
        return

    actions = diag[action_col].astype(str).str.lower().values
    y = np.zeros(len(actions))
    for act in ["accept", "refine", "freeze"]:
        mask = np.array([act in a for a in actions])
        if mask.any():
            ax.scatter(x[mask], y[mask], s=22, color=ACTION_COLORS[act], edgecolor=BLACK, lw=0.25, label=act)

    other = ~np.array([("accept" in a) or ("refine" in a) or ("freeze" in a) for a in actions])
    if other.any():
        ax.scatter(x[other], y[other], s=18, color=ACTION_COLORS["other"], edgecolor=BLACK, lw=0.25, label="other")

    ax.set_ylim(-0.5, 0.5)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK, ncol=4, loc="upper right")


def draw_signal_plot(ax, diag: pd.DataFrame | None):
    ax.set_facecolor(BG)
    ax.set_title("Risk / error signals", fontsize=18)
    ax.set_xlabel("frame")
    ax.grid(True)

    if diag is None or diag.empty:
        ax.text(0.5, 0.5, "no diagnostics", transform=ax.transAxes, ha="center", va="center",
                bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.25"))
        return

    frame_col = infer_frame_col(diag)
    if frame_col is None:
        x = np.arange(len(diag))
    else:
        x = pd.to_numeric(diag[frame_col], errors="coerce").fillna(np.arange(len(diag))).values

    cols = infer_risk_cols(diag) + infer_error_cols(diag) + infer_runtime_cols(diag)
    seen = []
    cols2 = []
    for c in cols:
        if c not in seen:
            seen.append(c)
            cols2.append(c)
    cols2 = cols2[:4]

    if not cols2:
        ax.text(0.5, 0.5, "no numeric risk/error signals", transform=ax.transAxes, ha="center", va="center",
                bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.25"))
        return

    colors = ["#457B9D", "#E76F51", "#2A9D8F", "#9D4EDD"]
    for i, c in enumerate(cols2):
        y = pd.to_numeric(diag[c], errors="coerce")
        if y.notna().sum() == 0:
            continue
        yv = y.values.astype(float)
        # normalize each signal for joint readability
        lo, hi = np.nanmin(yv), np.nanmax(yv)
        if np.isfinite(lo) and np.isfinite(hi) and abs(hi - lo) > 1e-12:
            yn = (yv - lo) / (hi - lo)
        else:
            yn = np.zeros_like(yv)
        ax.plot(x, yn, color=colors[i % len(colors)], lw=2.0, label=f"{c} norm")

    ax.set_ylabel("normalized signal")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK, loc="upper right")


def metric_card(ax, row, title="Run summary"):
    ax.axis("off")
    ax.set_title(title, fontsize=18, pad=8)

    fields = []
    for k, label, fmt in [
        ("condition_id", "condition", "{}"),
        ("validation_role", "role", "{}"),
        ("policy_name", "policy", "{}"),
        ("design_type", "design", "{}"),
        ("frames", "frames", "{:.0f}"),
        ("ate_rmse_m", "ATE", "{:.3g}"),
        ("baseline_ate_rmse_m", "baseline ATE", "{:.3g}"),
        ("ate_gain_m", "ATE gain", "{:+.3g}"),
        ("mean_frame_runtime_s", "runtime/frame", "{:.3g}s"),
        ("intervention_rate", "intervention", "{:.2f}"),
        ("refine_rate", "refine", "{:.2f}"),
        ("freeze_rate", "freeze", "{:.2f}"),
    ]:
        if k in row.index and not pd.isna(row[k]):
            v = row[k]
            if isinstance(v, str):
                val = short(v, 34)
            else:
                try:
                    val = fmt.format(float(v))
                except Exception:
                    val = str(v)
            fields.append((label, val))

    counts = parse_action_counts(row)
    if sum(counts.values()) > 0:
        fields.append(("actions", f"A {counts['accept']} / R {counts['refine']} / F {counts['freeze']}"))

    if not fields:
        fields = [("summary", "no metrics")]

    n = len(fields)
    y0 = 0.92
    h = min(0.10, 0.84 / max(1, n))
    for i, (k, v) in enumerate(fields):
        y = y0 - i * h
        ax.text(
            0.03, y, k,
            transform=ax.transAxes,
            ha="left", va="center",
            fontsize=12,
            bbox=dict(facecolor="#FFD6A5", edgecolor=BLACK, boxstyle="round,pad=0.16", linewidth=0.7),
        )
        ax.text(
            0.39, y, v,
            transform=ax.transAxes,
            ha="left", va="center",
            fontsize=12,
            bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.16", linewidth=0.75),
        )


def image_panel(ax, image_path: Path | None, title: str):
    im = open_image_or_blank(image_path, size=(900, 560))
    ax.imshow(im)
    ax.set_title(title, fontsize=16, pad=6)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(1.0)
        sp.set_color(BLACK)


def make_run_story_figure(row: pd.Series, outdir: Path, name: str, saved: list[str], title_prefix="Qualitative run"):
    run_dir = Path(str(row.get("output_dir", "")))
    diag = read_diagnostics(run_dir)
    imgs = select_images(run_dir, n=4)

    fig = plt.figure(figsize=(24, 14))
    gs = fig.add_gridspec(
        4, 4,
        height_ratios=[0.42, 2.15, 0.95, 0.95],
        width_ratios=[1, 1, 1, 1],
    )

    title_ax = fig.add_subplot(gs[0, :])
    title_ax.axis("off")

    cond = short(row.get("condition_id", "unknown condition"), 90)
    role = short_role(row.get("validation_role", row.get("design_type", "unknown role")))
    pol = short(row.get("policy_name", "unknown policy"), 60)
    runid = short(row.get("run_id", "unknown run"), 115)

    title_ax.text(
        0.01, 0.62,
        f"{title_prefix}: {cond}",
        fontsize=28,
        fontweight="bold",
        ha="left",
        va="center",
    )
    title_ax.text(
        0.01, 0.12,
        f"{role} / {pol} / {runid}",
        fontsize=17,
        ha="left",
        va="center",
        bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.25", linewidth=0.9),
    )

    for i in range(4):
        ax = fig.add_subplot(gs[1, i])
        img_path = imgs[i] if i < len(imgs) else None
        frame_label = "no frame"
        if img_path is not None:
            nums = re.findall(r"\d+", img_path.stem)
            frame_label = f"frame {nums[-1]}" if nums else img_path.stem
        image_panel(ax, img_path, frame_label)

    ax_t = fig.add_subplot(gs[2, :2])
    draw_action_strip(ax_t, diag, row)

    ax_s = fig.add_subplot(gs[2, 2:])
    draw_signal_plot(ax_s, diag)

    ax_m = fig.add_subplot(gs[3, :])
    metric_card(ax_m, add_metrics(pd.DataFrame([row])).iloc[0], title="What happened in this run")

    save(fig, outdir, name, saved)


def select_representative_d2(d2: pd.DataFrame) -> dict[str, pd.DataFrame]:
    d2 = add_metrics(clean_found(d2))
    if d2 is None or d2.empty:
        return {}

    out = {}
    if "ate_gain_m" in d2.columns:
        out["best_gain"] = d2.sort_values("ate_gain_m", ascending=False).head(8)
        out["worst_harm"] = d2.sort_values("ate_gain_m", ascending=True).head(8)

    if "frames" in d2.columns:
        out["short_runs"] = d2[pd.to_numeric(d2["frames"], errors="coerce") < 100].sort_values("frames").head(8)

    if "validation_role" in d2.columns:
        for role in sorted(d2["validation_role"].dropna().astype(str).unique()):
            out[f"role_{role}"] = d2[d2["validation_role"].astype(str).eq(role)].head(4)

    return out


def detect_phase_a_report(campaign: Path) -> pd.DataFrame | None:
    candidates = []
    for d in [campaign / "reports", campaign]:
        if not d.exists():
            continue
        for p in d.glob("*.csv"):
            name = p.name.lower()
            if any(x in name for x in [
                "phase_b", "phase_d", "phase_d2", "supervisor", "figures",
                "manifest", "table_", "selected", "pareto", "candidate", "mcda"
            ]):
                continue
            df = read_csv(p)
            if df is None:
                continue
            cols = set(df.columns)
            runlike = "run_id" in cols or "output_dir" in cols or "action_counts_json" in cols
            metriclike = "ate_rmse_m" in cols or "summary_found" in cols or "intervention_rate" in cols
            if not (runlike and metriclike):
                continue
            score = 0
            if len(df) == 41:
                score += 5000
            if 35 <= len(df) <= 55:
                score += 1000
            if any(k in name for k in ["phase_a", "pilot", "prelim", "initial", "summary"]):
                score += 500
            candidates.append((score, len(df), p, df))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    print("[Phase A detected]", candidates[0][1], candidates[0][2])
    return candidates[0][3].copy()


# ======================================================================================
# QUALITATIVE FIGURES
# ======================================================================================

def fig_q01_d2_condition_triptychs(d2: pd.DataFrame, outdir: Path, saved: list[str], max_conditions=9):
    d2 = add_metrics(clean_found(d2))
    if d2 is None or d2.empty:
        return
    if not {"condition_id", "validation_role"}.issubset(d2.columns):
        return

    preferred_roles = ["accept_control", "active_refine", "active_freeze"]
    conditions = sorted(d2["condition_id"].dropna().astype(str).unique())[:max_conditions]

    for ci, cond in enumerate(conditions):
        sub = d2[d2["condition_id"].astype(str).eq(cond)].copy()
        rows = []
        for role in preferred_roles:
            rr = sub[sub["validation_role"].astype(str).eq(role)].copy()
            if len(rr) == 0:
                continue
            if "ate_gain_m" in rr.columns:
                # choose most informative seed: biggest absolute change
                rr["abs_gain"] = rr["ate_gain_m"].abs()
                rows.append(rr.sort_values("abs_gain", ascending=False).iloc[0])
            else:
                rows.append(rr.iloc[0])

        if not rows:
            continue

        fig = plt.figure(figsize=(25, 13))
        gs = fig.add_gridspec(4, len(rows), height_ratios=[0.45, 2.2, 0.9, 0.95])

        title_ax = fig.add_subplot(gs[0, :])
        title_ax.axis("off")
        title_ax.text(
            0.01, 0.55,
            f"Q01 D2 condition story: {short(cond, 100)}",
            fontsize=29,
            fontweight="bold",
            ha="left",
            va="center",
        )

        for j, row in enumerate(rows):
            run_dir = Path(str(row.get("output_dir", "")))
            imgs = select_images(run_dir, n=3)
            img = imgs[-1] if imgs else None

            ax_img = fig.add_subplot(gs[1, j])
            role = str(row.get("validation_role", "role"))
            image_panel(ax_img, img, short_role(role))

            ax_act = fig.add_subplot(gs[2, j])
            diag = read_diagnostics(run_dir)
            draw_action_strip(ax_act, diag, row)

            ax_card = fig.add_subplot(gs[3, j])
            metric_card(ax_card, row, title=short_role(role))

        save(fig, outdir, f"Q01_d2_triptych_{ci:02d}_{safe_name(cond)}", saved)


def fig_q02_casebook(d2: pd.DataFrame, outdir: Path, saved: list[str], case_kind: str, rows: pd.DataFrame, max_cases=6):
    if rows is None or len(rows) == 0:
        return

    rows = rows.head(max_cases).copy()

    for i, (_, row) in enumerate(rows.iterrows()):
        make_run_story_figure(
            row,
            outdir,
            f"Q02_{case_kind}_{i:02d}_{safe_name(row.get('run_id', i))}",
            saved,
            title_prefix=f"Q02 {case_kind.replace('_', ' ')}",
        )


def fig_q03_phase_b_policy_cards(b: pd.DataFrame, outdir: Path, saved: list[str], max_cards=10):
    b = parse_actions(add_metrics(clean_found(b)))
    if b is None or b.empty:
        return
    if "policy_name" not in b.columns:
        return

    # Pick informative policies: best ATE, worst ATE, refine-heavy, freeze-heavy, accept-heavy.
    picks = []

    if "ate_rmse_m" in b.columns:
        picks.append(b.sort_values("ate_rmse_m", ascending=True).head(3))
        picks.append(b.sort_values("ate_rmse_m", ascending=False).head(3))

    for col in ["refine_rate", "freeze_rate", "intervention_rate"]:
        if col in b.columns:
            picks.append(b.sort_values(col, ascending=False).head(2))

    if not picks:
        picks = [b.head(max_cards)]

    cases = pd.concat(picks, ignore_index=False).drop_duplicates(subset=["run_id"] if "run_id" in b.columns else None).head(max_cards)

    for i, (_, row) in enumerate(cases.iterrows()):
        make_run_story_figure(
            row,
            outdir,
            f"Q03_phase_b_policy_card_{i:02d}_{safe_name(row.get('run_id', i))}",
            saved,
            title_prefix="Q03 Phase B policy behavior",
        )


def fig_q04_phase_a_pilot_cards(a: pd.DataFrame | None, outdir: Path, saved: list[str], max_cards=8):
    a = parse_actions(add_metrics(clean_found(a)))
    if a is None or a.empty:
        return

    picks = []
    if "ate_rmse_m" in a.columns:
        picks.append(a.sort_values("ate_rmse_m", ascending=True).head(2))
        picks.append(a.sort_values("ate_rmse_m", ascending=False).head(2))
    if "frames" in a.columns:
        picks.append(a.sort_values("frames", ascending=True).head(2))
    if "intervention_rate" in a.columns:
        picks.append(a.sort_values("intervention_rate", ascending=False).head(2))

    if not picks:
        cases = a.head(max_cards)
    else:
        cases = pd.concat(picks, ignore_index=False)
        if "run_id" in cases.columns:
            cases = cases.drop_duplicates(subset=["run_id"])
        else:
            cases = cases.drop_duplicates()
        cases = cases.head(max_cards)

    for i, (_, row) in enumerate(cases.iterrows()):
        make_run_story_figure(
            row,
            outdir,
            f"Q04_phase_a_pilot_card_{i:02d}_{safe_name(row.get('run_id', i))}",
            saved,
            title_prefix="Q04 Phase A pilot behavior",
        )


def fig_q05_timeline_atlas(df: pd.DataFrame, outdir: Path, saved: list[str], name_prefix="Q05", max_runs=12):
    df = add_metrics(clean_found(df))
    if df is None or df.empty:
        return

    # Prefer active runs with diagnostics and enough frames.
    if "intervention_rate" in df.columns:
        df = df.sort_values(["intervention_rate", "frames" if "frames" in df.columns else "intervention_rate"], ascending=False)
    df = df.head(max_runs)

    n = len(df)
    if n == 0:
        return

    fig_h = max(9, 1.7 * n)
    fig, axes = plt.subplots(n, 2, figsize=(22, fig_h), squeeze=False)

    for i, (_, row) in enumerate(df.iterrows()):
        run_dir = Path(str(row.get("output_dir", "")))
        diag = read_diagnostics(run_dir)

        ax1 = axes[i, 0]
        draw_action_strip(ax1, diag, row)
        ax1.set_title(short(row.get("run_id", f"run {i}"), 80), fontsize=13)

        ax2 = axes[i, 1]
        draw_signal_plot(ax2, diag)
        ax2.set_title(short(row.get("condition_id", ""), 75), fontsize=13)

    fig.suptitle("Q05 timeline atlas: actions and signals", fontsize=31, fontweight="bold", y=0.995)
    save(fig, outdir, f"{name_prefix}_timeline_atlas_actions_signals", saved)


def safe_name(s):
    s = str(s)
    s = re.sub(r"[^a-zA-Z0-9_.-]+", "_", s)
    s = s.strip("_")
    if len(s) > 120:
        s = s[:120]
    return s or "run"


def make_manifest(outdir: Path, saved: list[str]):
    pd.DataFrame({"file": sorted(saved)}).to_csv(outdir / "qualitative_manifest.csv", index=False)


# ======================================================================================
# MAIN
# ======================================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign-dir", default=str(DEFAULT_CAMPAIGN))
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    parser.add_argument("--max-cases", type=int, default=6)
    parser.add_argument("--max-timeline-runs", type=int, default=12)
    args = parser.parse_args()

    set_style()

    campaign = Path(args.campaign_dir)
    outdir = Path(args.outdir)
    ensure_dirs(outdir)

    reports = campaign / "reports"

    b = read_csv(reports / "phase_b_surrogate_training_table.csv")
    d = read_csv(reports / "phase_d_validation_summaries.csv")
    d2 = read_csv(reports / "phase_d2_validation_summaries.csv")
    a = detect_phase_a_report(campaign)

    saved = []

    print("=" * 110)
    print("QUALITATIVE FIGURES V1")
    print("=" * 110)
    print("campaign:", campaign)
    print("outdir:", outdir)
    print("Phase A:", None if a is None else a.shape)
    print("Phase B:", None if b is None else b.shape)
    print("Phase D:", None if d is None else d.shape)
    print("Phase D2:", None if d2 is None else d2.shape)

    # Summary tables for debugging/paper selection.
    for name, df in [("phase_a", a), ("phase_b", b), ("phase_d", d), ("phase_d2", d2)]:
        if df is not None:
            add_metrics(df).to_csv(outdir / "tables" / f"{name}_qualitative_source.csv", index=False)

    # Q01: condition triptychs across D2 roles.
    fig_q01_d2_condition_triptychs(d2, outdir, saved, max_conditions=9)

    # Q02: D2 casebook.
    rep = select_representative_d2(d2)
    if "best_gain" in rep:
        fig_q02_casebook(d2, outdir, saved, "best_intervention_gain", rep["best_gain"], max_cases=args.max_cases)
    if "worst_harm" in rep:
        fig_q02_casebook(d2, outdir, saved, "worst_intervention_harm", rep["worst_harm"], max_cases=args.max_cases)
    if "short_runs" in rep:
        fig_q02_casebook(d2, outdir, saved, "short_run_failure", rep["short_runs"], max_cases=args.max_cases)

    # Q03: Phase B qualitative cards.
    fig_q03_phase_b_policy_cards(b, outdir, saved, max_cards=args.max_cases + 4)

    # Q04: Phase A pilot qualitative cards.
    fig_q04_phase_a_pilot_cards(a, outdir, saved, max_cards=args.max_cases)

    # Q05: timeline atlases.
    fig_q05_timeline_atlas(d2, outdir, saved, name_prefix="Q05_d2", max_runs=args.max_timeline_runs)
    fig_q05_timeline_atlas(b, outdir, saved, name_prefix="Q06_phase_b", max_runs=args.max_timeline_runs)
    if a is not None:
        fig_q05_timeline_atlas(a, outdir, saved, name_prefix="Q07_phase_a", max_runs=args.max_timeline_runs)

    make_manifest(outdir, saved)

    print()
    print("=" * 110)
    print("DONE")
    print("=" * 110)
    print("saved files:", len(saved))
    print("manifest:", outdir / "qualitative_manifest.csv")


if __name__ == "__main__":
    main()

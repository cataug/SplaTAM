from __future__ import annotations

import os
import re
import json
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, ImageDraw


ROOT = Path("/home/tahiti/SplaTAM")
CAMPAIGN = Path(os.environ.get(
    "CLEAN",
    "/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_CLEAN_ACTIVE_20260806_074754",
))
AUDIT_PATH = Path("/home/tahiti/SplaTAM/qualitative_asset_audit/qualitative_asset_audit.csv")
OUTDIR = Path("/home/tahiti/SplaTAM/qualitative_figures_v2_REAL")

BG = "#FCFBF7"
WHITE = "#FFFFFF"
BLACK = "#000000"
RED = "#D00000"

ACTION_COLORS = {
    "accept": "#D8F3DC",
    "refine": "#BDE0FE",
    "freeze": "#F4A8B8",
    "other": "#E9C46A",
    "missing": "#EEEEEE",
}


def style():
    mpl.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "font.family": "DejaVu Sans",
        "font.size": 18,
        "axes.titlesize": 24,
        "axes.labelsize": 20,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "axes.edgecolor": BLACK,
        "axes.linewidth": 1.1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save(fig, name, saved):
    (OUTDIR / "png").mkdir(parents=True, exist_ok=True)
    (OUTDIR / "pdf").mkdir(parents=True, exist_ok=True)
    png = OUTDIR / "png" / f"{name}.png"
    pdf = OUTDIR / "pdf" / f"{name}.pdf"
    fig.savefig(png, dpi=270, bbox_inches="tight")
    fig.savefig(pdf, dpi=270, bbox_inches="tight")
    saved.extend([str(png), str(pdf)])
    print("saved:", png)
    print("saved:", pdf)
    plt.close(fig)


def read_csv(p):
    p = Path(p)
    if p.exists():
        try:
            return pd.read_csv(p)
        except Exception:
            return None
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


def short(s, n=70):
    s = str(s)
    s = s.replace("cond", "c")
    s = s.replace("Replica", "Rep")
    s = s.replace("rgbd_dataset_freiburg2_360_kidnap", "kidnap")
    s = s.replace("rgb_depth_desync", "desync")
    s = s.replace("depth_noise", "depth")
    s = s.replace("motion_blur", "blur")
    s = s.replace("office", "off")
    s = s.replace("room", "rm")
    s = s.replace("__", " / ")
    s = s.replace("_", " ")
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n - 1] + "…"


def safe_name(s):
    s = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(s))
    return s[:120].strip("_") or "run"


def load_sources():
    reports = CAMPAIGN / "reports"
    sources = {}

    for phase, p in [
        ("B", reports / "phase_b_surrogate_training_table.csv"),
        ("D", reports / "phase_d_validation_summaries.csv"),
        ("D2", reports / "phase_d2_validation_summaries.csv"),
    ]:
        df = read_csv(p)
        if df is not None:
            df["phase"] = phase
            if "summary_found" in df.columns:
                df = df[truthy(df["summary_found"])].copy()
            sources[phase] = df

    all_rows = []
    for df in sources.values():
        all_rows.append(df)
    all_df = pd.concat(all_rows, ignore_index=True, sort=False) if all_rows else pd.DataFrame()

    audit = read_csv(AUDIT_PATH)
    if audit is None:
        raise FileNotFoundError(f"Run audit first: {AUDIT_PATH}")

    return sources, all_df, audit


def get_row(all_df, run_id):
    sub = all_df[all_df["run_id"].astype(str).eq(str(run_id))]
    if len(sub):
        return sub.iloc[0]
    return None


def image_files_from_audit(audit_row):
    imgs = []
    for c in ["first_image", "last_image"]:
        p = str(audit_row.get(c, ""))
        if p and Path(p).exists():
            imgs.append(Path(p))

    run_dir = Path(str(audit_row.get("output_dir", "")))
    if run_dir.exists():
        found = []
        for ext in ["*.png", "*.jpg", "*.jpeg", "*.webp"]:
            found.extend(run_dir.rglob(ext))
        found = sorted(set(found))
        # prefer frame/render/rgb/depth/gt-like images
        def score(p):
            low = str(p).lower()
            good = any(k in low for k in ["frame", "rgb", "depth", "render", "color", "gt", "pred"])
            bad = any(k in low for k in ["hist", "matrix", "loss", "curve", "ate", "metric"])
            return (bad, not good, str(p))
        found = sorted(found, key=score)
        for p in found:
            if p not in imgs:
                imgs.append(p)

    return imgs


def open_img(p, size=(840, 520)):
    if p is None or not Path(p).exists():
        img = Image.new("RGB", size, BG)
        d = ImageDraw.Draw(img)
        d.rectangle([4, 4, size[0] - 5, size[1] - 5], outline=BLACK, width=2)
        d.text((size[0] // 2 - 70, size[1] // 2), "no visual frame", fill=BLACK)
        return img

    try:
        im = Image.open(p).convert("RGB")
        im = ImageOps.contain(im, size)
        canvas = Image.new("RGB", size, BG)
        x = (size[0] - im.width) // 2
        y = (size[1] - im.height) // 2
        canvas.paste(im, (x, y))
        d = ImageDraw.Draw(canvas)
        d.rectangle([4, 4, size[0] - 5, size[1] - 5], outline=BLACK, width=2)
        return canvas
    except Exception:
        return open_img(None, size=size)


def read_diag(audit_row):
    p = str(audit_row.get("best_diag", ""))
    if p and Path(p).exists():
        return read_csv(p)
    return None


def infer_frame_col(df):
    if df is None:
        return None
    for c in ["frame_idx", "frame", "idx", "t", "step"]:
        if c in df.columns:
            return c
    return None


def infer_action_col(df):
    if df is None:
        return None
    for c in ["action", "splatguard_action", "controller_action", "decision", "policy_action"]:
        if c in df.columns:
            return c
    for c in df.columns:
        if "action" in c.lower() or "decision" in c.lower():
            return c
    return None


def infer_signal_cols(df):
    if df is None:
        return []
    out = []
    for c in df.columns:
        cl = c.lower()
        if any(k in cl for k in ["risk", "uncert", "error", "ate", "runtime", "time"]):
            vals = pd.to_numeric(df[c], errors="coerce")
            if vals.notna().sum() > 3:
                out.append(c)
    return out[:4]


def action_counts_from_row(row):
    d = safe_json(row.get("action_counts_json", "{}"))
    return {
        "accept": int(d.get("accept", 0)),
        "refine": int(d.get("refine", 0)),
        "freeze": int(d.get("freeze", 0)),
        "other": int(sum(v for k, v in d.items() if k not in ["accept", "refine", "freeze"])),
    }


def draw_action_axis(ax, audit_row, summary_row=None):
    diag = read_diag(audit_row)
    ax.set_title("Controller actions", fontsize=18)
    ax.set_yticks([])
    ax.set_xlabel("frame")
    ax.grid(axis="x")

    if diag is not None and len(diag):
        frame_col = infer_frame_col(diag)
        action_col = infer_action_col(diag)
        if frame_col is not None:
            x = pd.to_numeric(diag[frame_col], errors="coerce").fillna(np.arange(len(diag))).values
        else:
            x = np.arange(len(diag))

        if action_col is not None:
            acts = diag[action_col].astype(str).str.lower().values
            any_drawn = False
            for act in ["accept", "refine", "freeze"]:
                mask = np.array([act in a for a in acts])
                if mask.any():
                    ax.scatter(x[mask], np.zeros(mask.sum()), s=22, color=ACTION_COLORS[act], edgecolor=BLACK, lw=0.25, label=act)
                    any_drawn = True
            if any_drawn:
                ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK, ncol=3)
                ax.set_ylim(-0.5, 0.5)
                return

    # fallback aggregate
    counts = action_counts_from_row(summary_row) if summary_row is not None else {
        "accept": int(audit_row.get("agg_accept", 0)),
        "refine": int(audit_row.get("agg_refine", 0)),
        "freeze": int(audit_row.get("agg_freeze", 0)),
        "other": 0,
    }
    total = sum(counts.values())
    if total <= 0:
        ax.text(0.5, 0.5, "no action diagnostics", transform=ax.transAxes, ha="center", va="center",
                bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.25"))
        return

    left = 0
    for act in ["accept", "refine", "freeze", "other"]:
        v = counts.get(act, 0)
        if v <= 0:
            continue
        ax.barh([0], [v], left=[left], color=ACTION_COLORS[act], edgecolor=BLACK, lw=0.8)
        ax.text(left + v / 2, 0, f"{act}\n{v}", ha="center", va="center", fontsize=13,
                bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.15", linewidth=0.8))
        left += v
    ax.set_xlim(0, max(1, total))


def draw_signals(ax, audit_row):
    diag = read_diag(audit_row)
    ax.set_title("Risk / signal trace", fontsize=18)
    ax.set_xlabel("frame")
    ax.set_ylabel("normalized")
    ax.grid(True)

    if diag is None or len(diag) == 0:
        ax.text(0.5, 0.5, "no per-frame signals", transform=ax.transAxes, ha="center", va="center",
                bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.25"))
        return

    frame_col = infer_frame_col(diag)
    if frame_col is not None:
        x = pd.to_numeric(diag[frame_col], errors="coerce").fillna(np.arange(len(diag))).values
    else:
        x = np.arange(len(diag))

    cols = infer_signal_cols(diag)
    if not cols:
        ax.text(0.5, 0.5, "no numeric risk/error columns", transform=ax.transAxes, ha="center", va="center",
                bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.25"))
        return

    colors = ["#457B9D", "#E76F51", "#2A9D8F", "#9D4EDD"]
    for i, c in enumerate(cols):
        y = pd.to_numeric(diag[c], errors="coerce").values.astype(float)
        if np.isfinite(y).sum() < 3:
            continue
        lo, hi = np.nanmin(y), np.nanmax(y)
        if abs(hi - lo) > 1e-12:
            yn = (y - lo) / (hi - lo)
        else:
            yn = np.zeros_like(y)
        ax.plot(x, yn, color=colors[i % len(colors)], lw=2.0, label=c)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(frameon=True, facecolor=BG, edgecolor=BLACK, loc="upper right", fontsize=12)


def metric_text(ax, audit_row, summary_row=None):
    ax.axis("off")
    fields = []

    for k in ["phase", "condition_id", "validation_role", "policy_name", "design_type"]:
        v = audit_row.get(k, "")
        if pd.notna(v) and str(v):
            fields.append((k, short(v, 52)))

    for k in ["frames", "ate_rmse_m", "baseline_ate_rmse_m", "intervention_rate", "refine_rate", "freeze_rate"]:
        v = audit_row.get(k, np.nan)
        if pd.notna(v):
            try:
                fields.append((k, f"{float(v):.4g}"))
            except Exception:
                fields.append((k, str(v)))

    for k in ["image_count", "diag_count", "best_unique_actions"]:
        v = audit_row.get(k, "")
        fields.append((k, str(v)))

    y = 0.94
    for key, val in fields[:15]:
        ax.text(0.02, y, key, transform=ax.transAxes, ha="left", va="center", fontsize=12,
                bbox=dict(facecolor="#FFD6A5", edgecolor=BLACK, boxstyle="round,pad=0.15", linewidth=0.7))
        ax.text(0.38, y, val, transform=ax.transAxes, ha="left", va="center", fontsize=12,
                bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.15", linewidth=0.75))
        y -= 0.065


def draw_case(audit_row, all_df, name, title, saved):
    run_id = audit_row["run_id"]
    summary = get_summary_row(all_df, run_id)
    imgs = image_files_from_audit(audit_row)

    # select up to 4 visual frames
    selected = []
    if imgs:
        idx = np.linspace(0, len(imgs) - 1, min(4, len(imgs))).round().astype(int)
        selected = [imgs[i] for i in idx]

    fig = plt.figure(figsize=(25, 14))
    gs = fig.add_gridspec(4, 4, height_ratios=[0.38, 2.1, 0.9, 0.95])

    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis("off")
    ax_title.text(0.01, 0.62, title, ha="left", va="center", fontsize=29, fontweight="bold")
    ax_title.text(0.01, 0.10, short(run_id, 130), ha="left", va="center", fontsize=15,
                  bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.25", linewidth=0.9))

    for i in range(4):
        ax = fig.add_subplot(gs[1, i])
        p = selected[i] if i < len(selected) else None
        ax.imshow(open_img(p))
        ax.set_title(short(Path(p).name if p else "no frame", 40), fontsize=14)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(BLACK)
            sp.set_linewidth(1.0)

    ax_a = fig.add_subplot(gs[2, :2])
    draw_action_axis(ax_a, audit_row, summary)

    ax_s = fig.add_subplot(gs[2, 2:])
    draw_signals(ax_s, audit_row)

    ax_m = fig.add_subplot(gs[3, :])
    metric_text(ax_m, audit_row, summary)

    save(fig, name, saved)


def get_summary_row(all_df, run_id):
    if all_df is None or all_df.empty or "run_id" not in all_df.columns:
        return None
    sub = all_df[all_df["run_id"].astype(str).eq(str(run_id))]
    if len(sub):
        return sub.iloc[0]
    return None


def make_casebook(audit, all_df, saved):
    audit = audit.copy()
    audit["frames_num"] = pd.to_numeric(audit["frames"], errors="coerce")
    audit["ate"] = pd.to_numeric(audit["ate_rmse_m"], errors="coerce")
    audit["base"] = pd.to_numeric(audit["baseline_ate_rmse_m"], errors="coerce")
    audit["gain"] = audit["base"] - audit["ate"]

    good_visual = audit[(audit["image_count"] > 0) & (audit["frames_num"] >= 100)].copy()
    mixed = good_visual[good_visual["best_unique_actions"] > 1].copy()
    constant = good_visual[good_visual["best_unique_actions"] <= 1].copy()
    noimg = audit[audit["image_count"] <= 0].copy()
    short = audit[audit["frames_num"] < 100].copy()

    # real adaptive-looking cases
    if len(mixed):
        mixed = mixed.sort_values(["best_unique_actions", "frames_num"], ascending=False).head(10)
        for i, (_, r) in enumerate(mixed.iterrows()):
            draw_case(r, all_df, f"QV2_01_mixed_action_case_{i:02d}_{safe_name(r['run_id'])}",
                      "QV2 mixed-action qualitative case", saved)

    # constant actions are not “adaptive timeline”; show as mechanism cards
    if len(constant):
        c2 = constant.sort_values(["phase", "frames_num"], ascending=[True, False]).head(10)
        for i, (_, r) in enumerate(c2.iterrows()):
            action_type = "constant action"
            if r.get("agg_refine", 0) > 0 and r.get("agg_accept", 0) == 0:
                action_type = "constant refine mechanism"
            elif r.get("agg_freeze", 0) > 0 and r.get("agg_accept", 0) == 0:
                action_type = "constant freeze mechanism"
            elif r.get("agg_accept", 0) > 0 and r.get("agg_refine", 0) == 0 and r.get("agg_freeze", 0) == 0:
                action_type = "accept-only control"
            draw_case(r, all_df, f"QV2_02_constant_mechanism_{i:02d}_{safe_name(r['run_id'])}",
                      f"QV2 {action_type}", saved)

    # best/worst by gain among visual cases
    if "gain" in good_visual.columns and good_visual["gain"].notna().any():
        best = good_visual.sort_values("gain", ascending=False).head(6)
        worst = good_visual.sort_values("gain", ascending=True).head(6)

        for i, (_, r) in enumerate(best.iterrows()):
            draw_case(r, all_df, f"QV2_03_best_gain_{i:02d}_{safe_name(r['run_id'])}",
                      "QV2 best visual gain case", saved)

        for i, (_, r) in enumerate(worst.iterrows()):
            draw_case(r, all_df, f"QV2_04_worst_harm_{i:02d}_{safe_name(r['run_id'])}",
                      "QV2 worst visual harm case", saved)

    # debug sheet for missing frames, not fake qualitative
    make_missing_debug_sheet(noimg, short, saved)


def make_missing_debug_sheet(noimg, short, saved):
    rows = []
    for label, df in [("no images", noimg), ("short run", short)]:
        if df is None or len(df) == 0:
            continue
        for _, r in df.head(28).iterrows():
            rows.append({
                "issue": label,
                "phase": r.get("phase", ""),
                "run_id": short_text(r.get("run_id", ""), 52),
                "role": short_text(r.get("validation_role", ""), 22),
                "policy": short_text(r.get("policy_name", ""), 26),
                "frames": r.get("frames", ""),
                "image_count": r.get("image_count", ""),
                "diag_count": r.get("diag_count", ""),
            })

    if not rows:
        return

    df = pd.DataFrame(rows)
    fig_h = max(8, 0.38 * len(df) + 2.0)
    fig, ax = plt.subplots(figsize=(24, fig_h))
    ax.axis("off")
    ax.set_title("QV2 debug: why some qualitative panels have no frames", fontsize=28, fontweight="bold", pad=18)

    cols = list(df.columns)
    x0 = 0.02
    y0 = 0.90
    colw = [0.09, 0.05, 0.36, 0.11, 0.18, 0.07, 0.07, 0.07]
    h = 0.78 / max(1, len(df) + 1)

    x = x0
    for j, c in enumerate(cols):
        ax.text(x + colw[j] / 2, y0, c, transform=ax.transAxes, ha="center", va="center", fontsize=12, fontweight="bold",
                bbox=dict(facecolor="#FFD6A5", edgecolor=BLACK, boxstyle="round,pad=0.16", linewidth=0.8))
        x += colw[j]

    for i, (_, r) in enumerate(df.iterrows()):
        y = y0 - (i + 1) * h
        x = x0
        for j, c in enumerate(cols):
            ax.text(x + colw[j] / 2, y, str(r[c]), transform=ax.transAxes, ha="center", va="center", fontsize=10,
                    bbox=dict(facecolor=WHITE, edgecolor=RED, boxstyle="round,pad=0.12", linewidth=0.65))
            x += colw[j]

    save(fig, "QV2_99_missing_frames_debug_sheet", saved)


def short_text(s, n):
    s = str(s)
    s = s.replace("__", "/").replace("_", " ")
    return s if len(s) <= n else s[:n - 1] + "…"


def main():
    style()

    if not AUDIT_PATH.exists():
        raise FileNotFoundError(f"Run scripts/audit_qualitative_assets.py first. Missing: {AUDIT_PATH}")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "tables").mkdir(parents=True, exist_ok=True)

    sources, all_df, audit = load_sources()

    # Merge source rows are useful later.
    all_df.to_csv(OUTDIR / "tables" / "summary_rows_used.csv", index=False)
    audit.to_csv(OUTDIR / "tables" / "audit_rows_used.csv", index=False)

    print("=" * 120)
    print("QUALITATIVE FIGURES V2 REAL")
    print("=" * 120)
    print("campaign:", CAMPAIGN)
    print("outdir:", OUTDIR)
    print("audit rows:", len(audit))
    print("with images:", int((audit["image_count"] > 0).sum()))
    print("mixed actions:", int((audit["best_unique_actions"] > 1).sum()))
    print("mixed + images:", int(((audit["image_count"] > 0) & (audit["best_unique_actions"] > 1)).sum()))
    print("no images:", int((audit["image_count"] <= 0).sum()))

    saved = []
    make_casebook(audit, all_df, saved)

    pd.DataFrame({"file": sorted(saved)}).to_csv(OUTDIR / "qualitative_v2_manifest.csv", index=False)

    print()
    print("=" * 120)
    print("DONE")
    print("=" * 120)
    print("saved:", len(saved))
    print("manifest:", OUTDIR / "qualitative_v2_manifest.csv")


if __name__ == "__main__":
    main()

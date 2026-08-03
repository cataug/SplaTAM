from __future__ import annotations

from pathlib import Path
from datetime import datetime
import json
import math

import pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFont


ROOT = Path("/home/tahiti/SplaTAM")
OUT = ROOT / "figures_qualitative_wow"
OUT.mkdir(parents=True, exist_ok=True)

PANEL_W = 1700
CARD_H = 420
MARGIN = 30
IMG_W = 520
IMG_H = 300
TITLE_H = 90
TEXT_X = 600

CANDIDATE_SUBSTRINGS = [
    "render", "rgb", "color", "frame", "viz", "tracking",
    "mapping", "gt", "pred", "qual"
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

    raise FileNotFoundError("No usable paper_ready_partial_* or partial_statistics_* folder found.")


def get_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


FONT_BIG = get_font(34)
FONT_MED = get_font(24)
FONT_SMALL = get_font(20)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["ate_rmse_m", "ate_p95_m", "severity", "valid_frames", "frames"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "valid_frames" not in df.columns and "frames" in df.columns:
        df["valid_frames"] = df["frames"]

    if "severity" not in df.columns:
        df["severity"] = 0

    df["ate_rmse_cm"] = df["ate_rmse_m"] * 100.0
    df["ate_p95_cm"] = df["ate_p95_m"] * 100.0

    if "output_dir" not in df.columns:
        df["output_dir"] = ""

    return df


def candidate_images(run_dir: Path) -> list[Path]:
    if not run_dir.exists():
        return []

    files = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
        files.extend(run_dir.rglob(ext))

    ranked = []
    for path in files:
        name = path.name.lower()
        score = 0
        for token in CANDIDATE_SUBSTRINGS:
            if token in name:
                score += 2
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        score += min(size / 1_000_000, 20)
        ranked.append((score, size, path))

    ranked.sort(reverse=True)
    return [p for _, _, p in ranked]


def open_and_fit(path: Path, width: int, height: int) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img = ImageOps.contain(img, (width, height))
    canvas = Image.new("RGB", (width, height), (245, 245, 245))
    ox = (width - img.width) // 2
    oy = (height - img.height) // 2
    canvas.paste(img, (ox, oy))
    return canvas


def draw_card(row: pd.Series, image_path: Path | None, title: str) -> Image.Image:
    card = Image.new("RGB", (PANEL_W, CARD_H), (250, 250, 250))
    draw = ImageDraw.Draw(card)

    draw.rectangle([0, 0, PANEL_W, TITLE_H], fill=(228, 236, 245))
    draw.text((24, 20), title, font=FONT_BIG, fill=(25, 25, 25))

    if image_path and image_path.exists():
        try:
            img = open_and_fit(image_path, IMG_W, IMG_H)
            card.paste(img, (MARGIN, TITLE_H + 20))
            draw.rectangle(
                [MARGIN, TITLE_H + 20, MARGIN + IMG_W, TITLE_H + 20 + IMG_H],
                outline=(80, 80, 80),
                width=2,
            )
        except Exception:
            draw.rectangle(
                [MARGIN, TITLE_H + 20, MARGIN + IMG_W, TITLE_H + 20 + IMG_H],
                fill=(240, 240, 240),
                outline=(100, 100, 100),
                width=2,
            )
            draw.text((MARGIN + 20, TITLE_H + 140), "Image load failed", font=FONT_MED, fill=(30, 30, 30))
    else:
        draw.rectangle(
            [MARGIN, TITLE_H + 20, MARGIN + IMG_W, TITLE_H + 20 + IMG_H],
            fill=(240, 240, 240),
            outline=(100, 100, 100),
            width=2,
        )
        draw.text((MARGIN + 20, TITLE_H + 140), "No image found", font=FONT_MED, fill=(30, 30, 30))

    info = [
        f"Run: {row.get('run_id', 'unknown')}",
        f"Dataset: {row.get('dataset', 'unknown')}    Sequence: {row.get('sequence', 'unknown')}    Split: {row.get('split', 'unknown')}",
        f"Corruption: {row.get('corruption', 'unknown')}    Severity: {int(row.get('severity', 0) if pd.notna(row.get('severity', 0)) else 0)}",
        f"ATE RMSE: {row.get('ate_rmse_cm', float('nan')):.2f} cm    ATE P95: {row.get('ate_p95_cm', float('nan')):.2f} cm",
        f"Valid frames: {int(row.get('valid_frames', 0) if pd.notna(row.get('valid_frames', 0)) else 0)}",
    ]

    y = TITLE_H + 28
    for line in info:
        draw.text((TEXT_X, y), str(line), font=FONT_MED, fill=(25, 25, 25))
        y += 52

    if image_path:
        draw.text((TEXT_X, y + 12), f"Representative image: {image_path.name}", font=FONT_SMALL, fill=(55, 55, 55))

    return card


def save_vertical_panel(cards: list[Image.Image], out_path: Path, title: str) -> None:
    if not cards:
        return

    header_h = 100
    total_h = header_h + len(cards) * (CARD_H + 20) + 20
    canvas = Image.new("RGB", (PANEL_W + 60, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    draw.rectangle([0, 0, canvas.width, header_h], fill=(236, 241, 248))
    draw.text((30, 28), title, font=FONT_BIG, fill=(20, 20, 20))

    y = header_h + 10
    for card in cards:
        canvas.paste(card, (30, y))
        y += CARD_H + 20

    canvas.save(out_path)


def main() -> None:
    df, src = load_runs()
    df = preprocess(df)

    df = df[df["ate_rmse_cm"].notna()].copy()
    df = df.sort_values("ate_rmse_cm", ascending=False)

    manifest_rows = []

    worst = df.head(min(6, len(df))).copy()
    best = df.sort_values("ate_rmse_cm", ascending=True).head(min(6, len(df))).copy()

    clean = df[df["corruption"].astype(str).eq("clean")].copy()
    if not clean.empty:
        clean = clean.sort_values("ate_rmse_cm", ascending=True).head(min(6, len(clean)))

    cards_worst = []
    cards_best = []
    cards_clean = []

    for subset_name, subset, collector in [
        ("worst", worst, cards_worst),
        ("best", best, cards_best),
        ("clean", clean, cards_clean),
    ]:
        for _, row in subset.iterrows():
            run_dir = Path(str(row.get("output_dir", "")))
            images = candidate_images(run_dir)
            chosen = images[0] if images else None

            manifest_rows.append({
                "panel": subset_name,
                "run_id": row.get("run_id", ""),
                "output_dir": str(run_dir),
                "image_path": str(chosen) if chosen else "",
                "ate_rmse_cm": row.get("ate_rmse_cm", None),
                "sequence": row.get("sequence", ""),
                "split": row.get("split", ""),
                "corruption": row.get("corruption", ""),
                "severity": row.get("severity", ""),
            })

            title = {
                "worst": "Hard Failure / Challenging Example",
                "best": "Strong Example",
                "clean": "Clean Reference Example",
            }[subset_name]

            collector.append(draw_card(row, chosen, title))

    save_vertical_panel(cards_worst, OUT / "01_worst_cases_gallery.png", "Qualitative Gallery — Worst / Challenging Runs")
    save_vertical_panel(cards_best, OUT / "02_best_cases_gallery.png", "Qualitative Gallery — Best Runs")
    save_vertical_panel(cards_clean, OUT / "03_clean_reference_gallery.png", "Qualitative Gallery — Clean Reference Runs")

    pd.DataFrame(manifest_rows).to_csv(OUT / "qualitative_manifest.csv", index=False)

    summary = {
        "created_at": datetime.now().isoformat(),
        "source_folder": str(src),
        "output_folder": str(OUT),
        "num_candidates": int(len(df)),
        "num_worst_cards": len(cards_worst),
        "num_best_cards": len(cards_best),
        "num_clean_cards": len(cards_clean),
    }

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=== WOW QUALITATIVE PANELS READY ===")
    print(f"Source: {src}")
    print(f"Output: {OUT}")
    for p in sorted(OUT.glob("*.png")):
        print(p.name)


if __name__ == "__main__":
    main()

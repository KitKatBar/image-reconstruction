"""Create repeated balanced aspect-ratio summaries from saved metrics."""

import argparse
import csv
import random
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--per-group", type=int, default=100)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 2026])
    args = parser.parse_args()

    rows = list(csv.DictReader(Path(args.metrics_csv).open(encoding="utf-8")))
    groups = {group: [] for group in ["portrait", "near_square", "landscape"]}
    for row in rows:
        groups[row["aspect_group"]].append(row)

    for group, items in groups.items():
        if len(items) < args.per_group:
            raise RuntimeError(
                f"{group} has {len(items)} rows; "
                f"cannot sample {args.per_group}."
            )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for seed in args.seeds:
        rng = random.Random(seed)
        selected = []
        for group, items in groups.items():
            selected.extend((group, row) for row in rng.sample(items, args.per_group))

        for group in groups:
            group_rows = [row for current_group, row in selected if current_group == group]
            summary_rows.append({
                "seed": seed,
                "aspect_group": group,
                "image_count": len(group_rows),
                "mae_mean": float(np.mean([float(r["mae"]) for r in group_rows])),
                "mae_std": float(np.std([float(r["mae"]) for r in group_rows])),
                "psnr_db_mean": float(np.mean([float(r["psnr_db"]) for r in group_rows])),
                "psnr_db_std": float(np.std([float(r["psnr_db"]) for r in group_rows])),
                "ssim_mean": float(np.mean([float(r["ssim"]) for r in group_rows])),
                "ssim_std": float(np.std([float(r["ssim"]) for r in group_rows])),
            })

    path = output_dir / "resampled_aspect_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()

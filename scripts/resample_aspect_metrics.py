"""Repeatedly sample aspect-ratio groups and summarize saved metrics.

The input CSV must be a per-image evaluation file containing:

    aspect_group, mae, psnr_db, ssim, lpips

The script does not run a model. It reuses the already-computed metrics and
adds LPIPS to the random-seed summaries.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np


GROUPS = ["portrait", "near_square", "landscape"]
METRICS = ["mae", "psnr_db", "ssim", "lpips"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=50)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 123, 456, 789, 2026],
    )
    return parser.parse_args()


def to_float(row: dict, column: str, row_number: int) -> float:
    value = row.get(column)
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Row {row_number} has an invalid {column!r} value: {value!r}"
        ) from exc


def summarize(seed: int, group: str, rows: list[dict]) -> dict:
    result = {
        "seed": seed,
        "aspect_group": group,
        "image_count": len(rows),
    }
    for metric in METRICS:
        values = np.asarray([float(row[metric]) for row in rows], dtype=float)
        result[f"{metric}_mean"] = float(np.mean(values))
        result[f"{metric}_std"] = float(np.std(values))
    return result


def main() -> None:
    args = parse_args()
    if args.per_group <= 0:
        raise ValueError("--per-group must be greater than zero.")

    with args.metrics_csv.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise RuntimeError(f"No rows found in {args.metrics_csv}")

    required = {"aspect_group", *METRICS}
    missing = sorted(required - set(rows[0].keys()))
    if missing:
        raise RuntimeError(
            "The input CSV is missing required columns: "
            + ", ".join(missing)
            + ". Make sure the LPIPS-enabled evaluation was completed first."
        )

    groups = {group: [] for group in GROUPS}
    for row_number, row in enumerate(rows, start=2):
        group = row.get("aspect_group")
        if group not in groups:
            continue
        # Validate all metric values before sampling so a bad row is reported
        # immediately instead of producing a partial summary.
        for metric in METRICS:
            row[metric] = to_float(row, metric, row_number)
        groups[group].append(row)

    for group, items in groups.items():
        if len(items) < args.per_group:
            raise RuntimeError(
                f"{group} has {len(items)} rows; cannot sample "
                f"{args.per_group}."
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for seed in args.seeds:
        rng = random.Random(seed)
        for group in GROUPS:
            selected = rng.sample(groups[group], args.per_group)
            summary_rows.append(summarize(seed, group, selected))

    fieldnames = [
        "seed",
        "aspect_group",
        "image_count",
        "mae_mean",
        "mae_std",
        "psnr_db_mean",
        "psnr_db_std",
        "ssim_mean",
        "ssim_std",
        "lpips_mean",
        "lpips_std",
    ]

    csv_path = args.output_dir / "resampled_aspect_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path = args.output_dir / "resampled_aspect_summary.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summary_rows, file, indent=2)

    print(f"Saved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()

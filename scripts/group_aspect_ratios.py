import argparse
import csv
import shutil
from pathlib import Path

from PIL import Image


def classify_aspect_ratio(width, height):
    ratio = width / height

    if ratio < 0.90:
        return "portrait"
    if ratio <= 1.10:
        return "near_square"
    return "landscape"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target-dir",
        default="data/processed/DIV2K/valid/targets",
    )
    parser.add_argument(
        "--output-csv",
        default="results/aspect_ratio/validation_aspect_groups.csv",
    )
    parser.add_argument(
        "--copy-to",
        default=None,
        help="Optional directory for copying images into group folders.",
    )
    args = parser.parse_args()

    target_dir = Path(args.target_dir)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    for image_path in sorted(target_dir.glob("*.png")):
        with Image.open(image_path) as image:
            width, height = image.size

        ratio = width / height
        group = classify_aspect_ratio(width, height)

        rows.append({
            "filename": image_path.name,
            "width": width,
            "height": height,
            "aspect_ratio": round(ratio, 4),
            "aspect_group": group,
        })

        if args.copy_to:
            destination = Path(args.copy_to) / group
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, destination / image_path.name)

    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "filename",
                "width",
                "height",
                "aspect_ratio",
                "aspect_group",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    counts = {}
    for row in rows:
        counts[row["aspect_group"]] = counts.get(row["aspect_group"], 0) + 1

    print(f"Processed {len(rows)} images")
    print(f"Portrait: {counts.get('portrait', 0)}")
    print(f"Near-square: {counts.get('near_square', 0)}")
    print(f"Landscape: {counts.get('landscape', 0)}")
    print(f"Saved metadata to: {output_csv}")


if __name__ == "__main__":
    main()
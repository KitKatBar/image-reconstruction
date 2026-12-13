"""Evaluate trained reconstruction checkpoints by image aspect ratio.

The script performs evaluation only; it does not retrain models.

Example:
python scripts/evaluate_aspect_groups.py --model CNN --scale 4 --device xpu
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn import ResidualCNN
from models.unet import UNet
from models.autoencoder import Autoencoder


def choose_device(name):
    if name == "xpu":
        if not hasattr(torch, "xpu") or not torch.xpu.is_available():
            raise RuntimeError("XPU requested but unavailable.")
        return torch.device("xpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def image_to_tensor(path):
    image = Image.open(path).convert("RGB")
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def save_tensor_image(image, path):
    array = (
        image.detach()
        .cpu()
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .numpy()
    )
    array = np.round(array * 255.0).astype(np.uint8)
    Image.fromarray(array).save(path)


def resize_for_lpips(image, max_size):
    _, height, width = image.shape

    if max(height, width) <= max_size:
        return image

    scale = max_size / max(height, width)
    new_height = max(1, round(height * scale))
    new_width = max(1, round(width * scale))

    return F.interpolate(
        image.unsqueeze(0),
        size=(new_height, new_width),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)


def aspect_group(width, height):
    ratio = width / height
    if ratio < 0.90:
        return "portrait"
    if ratio <= 1.10:
        return "near_square"
    return "landscape"


def build_model(model_name):
    if model_name == "CNN":
        # ResidualCNN already assumes RGB input/output. Its constructor only
        # accepts channels and blocks.
        return ResidualCNN(channels=64, blocks=6)
    if model_name == "UNet":
        return UNet(in_channels=3, out_channels=3, base_channels=32)
    if model_name == "Autoencoder":
        return Autoencoder(in_channels=3, out_channels=3, base_channels=32)
    if model_name == "GAN":
        # The GAN uses the same U-Net generator.
        return UNet(in_channels=3, out_channels=3, base_channels=32)
    raise ValueError(f"Unsupported model: {model_name}")


def load_checkpoint(model, checkpoint_path, model_name, device):
    payload = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if model_name == "GAN":
        state = payload.get("generator_state_dict", payload)
    else:
        state = payload.get("model_state_dict", payload)

    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_tiled(model, image, device, tile_size, overlap):
    _, height, width = image.shape
    tile_size = min(tile_size, height, width)
    stride = max(1, tile_size - overlap)

    output = torch.zeros_like(image, device=device)
    weights = torch.zeros((1, height, width), device=device)

    ys = list(range(0, max(1, height - tile_size + 1), stride))
    xs = list(range(0, max(1, width - tile_size + 1), stride))

    if not ys or ys[-1] != height - tile_size:
        ys.append(max(0, height - tile_size))
    if not xs or xs[-1] != width - tile_size:
        xs.append(max(0, width - tile_size))

    for top in ys:
        for left in xs:
            tile = image[:, top:top + tile_size, left:left + tile_size]
            prediction = model(tile.unsqueeze(0).to(device))[0]
            output[:, top:top + tile_size, left:left + tile_size] += prediction
            weights[:, top:top + tile_size, left:left + tile_size] += 1.0

    return (output / weights.clamp_min(1.0)).clamp(0.0, 1.0).cpu()


def summarize(rows):
    groups = defaultdict(list)

    for row in rows:
        groups[row["aspect_group"]].append(row)

    summary = []

    for group in ["portrait", "near_square", "landscape"]:
        items = groups.get(group, [])

        if not items:
            continue

        lpips_values = [
            item["lpips"]
            for item in items
            if item.get("lpips") is not None
        ]

        summary.append({
            "aspect_group": group,
            "image_count": len(items),
            "mae_mean": float(np.mean([x["mae"] for x in items])),
            "psnr_db_mean": float(np.mean([x["psnr_db"] for x in items])),
            "ssim_mean": float(np.mean([x["ssim"] for x in items])),
            "lpips_mean": (
                float(np.mean(lpips_values))
                if lpips_values else ""
            ),
            "mae_std": float(np.std([x["mae"] for x in items])),
            "psnr_db_std": float(np.std([x["psnr_db"] for x in items])),
            "ssim_std": float(np.std([x["ssim"] for x in items])),
            "lpips_std": (
                float(np.std(lpips_values))
                if lpips_values else ""
            ),
        })

    if summary:
        lpips_group_values = [
            x["lpips_mean"]
            for x in summary
            if x["lpips_mean"] != ""
        ]

        summary.append({
            "aspect_group": "macro_average",
            "image_count": sum(
                x["image_count"] for x in summary
            ),
            "mae_mean": float(np.mean([
                x["mae_mean"] for x in summary
            ])),
            "psnr_db_mean": float(np.mean([
                x["psnr_db_mean"] for x in summary
            ])),
            "ssim_mean": float(np.mean([
                x["ssim_mean"] for x in summary
            ])),
            "lpips_mean": (
                float(np.mean(lpips_group_values))
                if lpips_group_values else ""
            ),
            "mae_std": "",
            "psnr_db_std": "",
            "ssim_std": "",
            "lpips_std": "",
        })

    return summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["CNN", "UNet", "Autoencoder", "GAN"], required=True)
    parser.add_argument("--scale", type=int, choices=[2, 4, 8, 16], required=True)
    parser.add_argument("--dataset-name", default="DIV2K")
    parser.add_argument("--split-name", default="valid")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--tile-overlap", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "xpu"], default="auto")
    parser.add_argument("--use-lpips", action="store_true", help="Compute LPIPS in addition to MAE, PSNR, and SSIM")
    parser.add_argument("--lpips-net", choices=["alex", "vgg", "squeeze"], default="alex")
    parser.add_argument("--lpips-max-size", type=int, default=512)
    parser.add_argument("--save-aspect-examples", action="store_true", help="Save one input, target, and reconstruction per aspect group")
    parser.add_argument("--max-images", type=int, default=None, help="Limit the number of images for a smoke test")
    return parser.parse_args()


def main():
    args = parse_args()
    device = choose_device(args.device)
    print(f"Device: {device}")

    processed = Path(args.processed_dir) / args.dataset_name
    input_dir = processed / args.split_name / f"scale_x{args.scale}" / "inputs"
    target_dir = processed / args.split_name / "targets"

    checkpoint = Path(args.checkpoint) if args.checkpoint else (
        Path("checkpoints") / args.dataset_name / args.model
        / f"scale_x{args.scale}" / "best.pt"
    )
    output_dir = Path(args.output_dir) if args.output_dir else (
        Path("results") / "aspect_ratio" / args.model
        / f"scale_x{args.scale}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(args.model)
    model = load_checkpoint(model, checkpoint, args.model, device)

    lpips_metric = None

    if args.use_lpips:
        try:
            import lpips
        except ImportError as error:
            raise RuntimeError(
                "LPIPS is not installed. Run: python -m pip install lpips"
            ) from error

        # Compute LPIPS on CPU for better compatibility with Intel XPU.
        lpips_metric = lpips.LPIPS(net=args.lpips_net).to("cpu")
        lpips_metric.eval()

    rows = []
    input_paths = sorted(input_dir.glob("*.png"))

    if args.max_images is not None:
        input_paths = input_paths[:args.max_images]
    print(f"Validation images: {len(input_paths)}")

    saved_groups = set()
    visualization_dir = output_dir / "visualizations"

    if args.save_aspect_examples:
        visualization_dir.mkdir(parents=True, exist_ok=True)
    
    for index, input_path in enumerate(input_paths, start=1):
        target_path = target_dir / input_path.name
        if not target_path.exists():
            continue

        source = image_to_tensor(input_path)
        target = image_to_tensor(target_path)
        height, width = target.shape[-2:]
        
        prediction_tensor = predict_tiled(
            model, source, device, args.tile_size, args.tile_overlap
        )

        prediction = prediction_tensor.numpy().transpose(1, 2, 0)
        target_np = target.numpy().transpose(1, 2, 0)

        group = aspect_group(width, height)

        lpips_value = None

        if lpips_metric is not None:
            prediction_lpips = resize_for_lpips(
                prediction_tensor,
                args.lpips_max_size,
            )

            target_lpips = resize_for_lpips(
                target,
                args.lpips_max_size,
            )

            prediction_lpips = prediction_lpips.unsqueeze(0) * 2.0 - 1.0
            target_lpips = target_lpips.unsqueeze(0) * 2.0 - 1.0

            with torch.no_grad():
                lpips_value = float(
                    lpips_metric(
                        prediction_lpips,
                        target_lpips,
                    ).mean().item()
                )

        if (
            args.save_aspect_examples
            and group not in saved_groups
        ):
            stem = input_path.stem

            save_tensor_image(
                source,
                visualization_dir / f"{group}_{stem}_input.png",
            )

            save_tensor_image(
                target,
                visualization_dir / f"{group}_{stem}_target.png",
            )

            save_tensor_image(
                prediction_tensor,
                visualization_dir / f"{group}_{stem}_reconstruction.png",
            )

            saved_groups.add(group)

        rows.append({
            "filename": target_path.name,
            "width": width,
            "height": height,
            "aspect_ratio": width / height,
            "aspect_group": aspect_group(width, height),
            "mae": float(np.mean(np.abs(prediction - target_np))),
            "psnr_db": float(peak_signal_noise_ratio(
                target_np, prediction, data_range=1.0
            )),
            "ssim": float(structural_similarity(
                target_np, prediction, channel_axis=2, data_range=1.0
            )),
            "lpips": lpips_value,
        })

        if index % 10 == 0:
            print(f"Evaluated {index}/{len(input_paths)}")

    per_image_path = output_dir / "per_image_metrics.csv"
    with per_image_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    grouped = summarize(rows)
    grouped_path = output_dir / "aspect_group_summary.csv"
    with grouped_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=grouped[0].keys())
        writer.writeheader()
        writer.writerows(grouped)

    with (output_dir / "aspect_group_summary.json").open("w", encoding="utf-8") as file:
        json.dump(grouped, file, indent=2)

    print(f"Saved per-image metrics to: {per_image_path}")
    print(f"Saved grouped summary to: {grouped_path}")
    print(json.dumps(grouped, indent=2))


if __name__ == "__main__":
    main()

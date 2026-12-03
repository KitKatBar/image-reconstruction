"""Train a conditional GAN for paired image reconstruction.

Expected processed data layout:

data/processed/<dataset>/<split>/scale_xN/inputs/*.png
data/processed/<dataset>/<split>/targets/*.png

The generator is the existing models.unet.UNet. The discriminator is the
conditional PatchGAN in gan.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# Allow this script to import models/ and gan.py when launched as:
# python scripts/train_gan.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.unet import UNet
from models.gan import PatchDiscriminator


def choose_device(requested):
    if requested == "xpu":
        if not hasattr(torch, "xpu") or not torch.xpu.is_available():
            raise RuntimeError("XPU was requested but is unavailable.")
        return torch.device("xpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def synchronize(device):
    if device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "xpu"):
        try:
            torch.xpu.manual_seed_all(seed)
        except Exception:
            pass


def image_to_tensor(path):
    image = Image.open(path).convert("RGB")
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


class PairedPatchDataset(Dataset):
    def __init__(self, input_dir, target_dir, patch_size=128,
                 patches_per_image=8, training=True, max_images=None):
        self.input_dir = Path(input_dir)
        self.target_dir = Path(target_dir)
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.training = training

        target_paths = sorted(self.target_dir.glob("*.png"))
        pairs = []
        for target_path in target_paths:
            input_path = self.input_dir / target_path.name
            if input_path.exists():
                pairs.append((input_path, target_path))

        if max_images is not None:
            pairs = pairs[:max_images]
        if not pairs:
            raise FileNotFoundError(
                f"No matching PNG pairs found in {self.input_dir} and "
                f"{self.target_dir}"
            )
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs) * (
            self.patches_per_image if self.training else 1
        )

    def __getitem__(self, index):
        image_index = index // self.patches_per_image if self.training else index
        input_path, target_path = self.pairs[image_index]
        source = image_to_tensor(input_path)
        target = image_to_tensor(target_path)

        height, width = target.shape[-2:]
        patch = min(self.patch_size, height, width)

        if self.training:
            top = random.randint(0, max(0, height - patch))
            left = random.randint(0, max(0, width - patch))
        else:
            top = max(0, (height - patch) // 2)
            left = max(0, (width - patch) // 2)

        source = source[:, top:top + patch, left:left + patch]
        target = target[:, top:top + patch, left:left + patch]
        return source, target


def list_pairs(input_dir, target_dir, max_images=None):
    target_paths = sorted(Path(target_dir).glob("*.png"))
    pairs = []
    for target_path in target_paths:
        input_path = Path(input_dir) / target_path.name
        if input_path.exists():
            pairs.append((input_path, target_path))
    return pairs[:max_images] if max_images else pairs


@torch.no_grad()
def predict_tiled(generator, image, device, tile_size=256, overlap=32):
    """Run the generator on a full image using overlapping tiles."""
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
            prediction = generator(tile.unsqueeze(0).to(device))[0]
            output[:, top:top + tile_size, left:left + tile_size] += prediction
            weights[:, top:top + tile_size, left:left + tile_size] += 1.0

    return (output / weights.clamp_min(1.0)).clamp(0.0, 1.0)


def evaluate_generator(generator, pairs, device, tile_size, overlap):
    generator.eval()
    maes, psnrs, ssims = [], [], []

    for input_path, target_path in pairs:
        source = image_to_tensor(input_path)
        target = image_to_tensor(target_path)
        prediction = predict_tiled(
            generator, source, device, tile_size, overlap
        ).cpu().numpy().transpose(1, 2, 0)
        target_np = target.numpy().transpose(1, 2, 0)

        maes.append(float(np.mean(np.abs(prediction - target_np))))
        psnrs.append(float(peak_signal_noise_ratio(
            target_np, prediction, data_range=1.0
        )))
        ssims.append(float(structural_similarity(
            target_np, prediction, channel_axis=2, data_range=1.0
        )))

    return {
        "image_count": len(pairs),
        "mae_mean": float(np.mean(maes)),
        "psnr_db_mean": float(np.mean(psnrs)),
        "ssim_mean": float(np.mean(ssims)),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", default="DIV2K")
    parser.add_argument("--scale", type=int, required=True)
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--checkpoints-dir", default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--patches-per-image", type=int, default=8)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--disc-channels", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--reconstruction-weight", type=float, default=100.0)
    parser.add_argument("--adversarial-weight", type=float, default=0.001)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--tile-overlap", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-images", type=int, default=None)
    parser.add_argument("--max-valid-images", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "xpu"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = choose_device(args.device)
    print(f"Device: {device}")

    processed = Path(args.processed_dir) / args.dataset_name
    train_input = processed / "train" / f"scale_x{args.scale}" / "inputs"
    train_target = processed / "train" / "targets"
    valid_input = processed / "valid" / f"scale_x{args.scale}" / "inputs"
    valid_target = processed / "valid" / "targets"

    train_data = PairedPatchDataset(
        train_input, train_target, args.patch_size,
        args.patches_per_image, True, args.max_train_images
    )
    valid_data = PairedPatchDataset(
        valid_input, valid_target, args.patch_size,
        args.patches_per_image, False, args.max_valid_images
    )

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False,
    )
    valid_loader = DataLoader(
        valid_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
    )

    print(f"Training pairs: {len(train_data.pairs)}")
    print(f"Validation pairs: {len(valid_data.pairs)}")

    generator = UNet(
        in_channels=3,
        out_channels=3,
        base_channels=args.channels,
    ).to(device)
    discriminator = PatchDiscriminator(
        in_channels=3,
        base_channels=args.disc_channels,
    ).to(device)

    optimizer_g = torch.optim.Adam(
        generator.parameters(), lr=args.learning_rate, betas=(0.5, 0.999)
    )
    optimizer_d = torch.optim.Adam(
        discriminator.parameters(), lr=args.learning_rate, betas=(0.5, 0.999)
    )

    adversarial_loss = nn.BCEWithLogitsLoss()
    reconstruction_loss = nn.L1Loss()

    results_dir = (
        Path(args.results_dir)
        if args.results_dir
        else Path("results") / args.dataset_name / "GAN" / f"scale_x{args.scale}"
    )
    checkpoint_dir = (
        Path(args.checkpoints_dir)
        if args.checkpoints_dir
        else Path("checkpoints") / args.dataset_name / "GAN" / f"scale_x{args.scale}"
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best_valid = float("inf")

    for epoch in range(1, args.epochs + 1):
        generator.train()
        discriminator.train()
        total_g = 0.0
        total_d = 0.0

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            # Train discriminator.
            optimizer_d.zero_grad(set_to_none=True)
            with torch.no_grad():
                fake = generator(inputs)
            real_logits = discriminator(inputs, targets)
            fake_logits = discriminator(inputs, fake.detach())
            real_labels = torch.ones_like(real_logits)
            fake_labels = torch.zeros_like(fake_logits)
            d_loss = 0.5 * (
                adversarial_loss(real_logits, real_labels)
                + adversarial_loss(fake_logits, fake_labels)
            )
            d_loss.backward()
            optimizer_d.step()

            # Train generator.
            optimizer_g.zero_grad(set_to_none=True)
            fake = generator(inputs)
            fake_logits = discriminator(inputs, fake)
            g_reconstruction = reconstruction_loss(fake, targets)
            g_adversarial = adversarial_loss(
                fake_logits, torch.ones_like(fake_logits)
            )
            g_loss = (
                args.reconstruction_weight * g_reconstruction
                + args.adversarial_weight * g_adversarial
            )
            g_loss.backward()
            optimizer_g.step()

            total_g += float(g_loss.detach().cpu())
            total_d += float(d_loss.detach().cpu())

        generator.eval()
        valid_l1 = 0.0
        with torch.no_grad():
            for inputs, targets in valid_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                predictions = generator(inputs)
                valid_l1 += float(
                    reconstruction_loss(predictions, targets).cpu()
                )
        valid_l1 /= max(1, len(valid_loader))

        row = {
            "epoch": epoch,
            "generator_loss": total_g / max(1, len(train_loader)),
            "discriminator_loss": total_d / max(1, len(train_loader)),
            "valid_l1": valid_l1,
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{args.epochs}: "
            f"G={row['generator_loss']:.6f}, "
            f"D={row['discriminator_loss']:.6f}, "
            f"valid_l1={valid_l1:.6f}"
        )

        if valid_l1 < best_valid:
            best_valid = valid_l1
            torch.save(
                {
                    "generator_state_dict": generator.state_dict(),
                    "discriminator_state_dict": discriminator.state_dict(),
                    "epoch": epoch,
                    "args": vars(args),
                },
                checkpoint_dir / "best.pt",
            )

    with (results_dir / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    checkpoint = torch.load(
        checkpoint_dir / "best.pt",
        map_location=device,
        weights_only=False,
    )
    generator.load_state_dict(checkpoint["generator_state_dict"])

    valid_pairs = list_pairs(
        valid_input, valid_target, args.max_valid_images
    )
    metrics = evaluate_generator(
        generator,
        valid_pairs,
        device,
        args.tile_size,
        args.tile_overlap,
    )
    metrics.update({
        "dataset": args.dataset_name,
        "model": "GAN",
        "scale": args.scale,
        "checkpoint": str(checkpoint_dir / "best.pt"),
    })

    with (results_dir / "validation_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with (results_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    print("Final validation metrics:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

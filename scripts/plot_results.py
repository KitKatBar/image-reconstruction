"""Generate readable report plots from saved reconstruction results.

Run from the repository root:
    python scripts/plot_results.py --results-root results --output-dir results/plots

The script only reads CSV/JSON files. It does not retrain or reevaluate models.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

MODELS = ["CNN", "UNet", "Autoencoder", "GAN"]
SCALES = [2, 4, 8, 16]
DISPLAY_NAMES = {
    "CNN": "Residual CNN",
    "UNet": "U-Net",
    "Autoencoder": "CAE",
    "GAN": "CGAN",
    "CNN_Tuned": "Residual CNN tuned",
}
METRICS = ["mae_mean", "psnr_db_mean", "ssim_mean", "lpips_mean"]
LABELS = {"mae_mean": "MAE", "psnr_db_mean": "PSNR (dB)",
          "ssim_mean": "SSIM", "lpips_mean": "LPIPS"}
GROUPS = ["portrait", "near_square", "landscape"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", type=Path, default=Path("results"))
    p.add_argument("--output-dir", type=Path, default=Path("results/plots"))
    p.add_argument("--external-name", default="Flickr2K_Final")
    p.add_argument("--aspect-name", default="Flickr2K_Aspect")
    p.add_argument("--resample-name", default="Flickr2K_Final",
                   help="Dataset folder containing resampled aspect summaries.")
    p.add_argument("--include-tuned-cnn", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def num(value):
    try:
        return None if value in (None, "") else float(value)
    except (TypeError, ValueError):
        return None


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path):
    if not path.exists():
        return None
    try:
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def available(rows, metric):
    return any(num(row.get(metric)) is not None for row in rows)


def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def load_div2k(root):
    rows = []
    for model in MODELS:
        for scale in SCALES:
            data = read_json(root / "DIV2K" / model / f"scale_x{scale}" / "validation_metrics.json")
            if isinstance(data, dict):
                row = {m: data.get(m) for m in METRICS}
                row.update(model=model, display_model=DISPLAY_NAMES[model], scale=scale, split="DIV2K validation")
                rows.append(row)
    return rows


def load_external(root, name, include_tuned=True):
    rows = []
    models = MODELS + (["CNN_Tuned"] if include_tuned else [])
    for model in models:
        for scale in SCALES:
            data = read_json(root / name / model / f"scale_x{scale}" / "aspect_group_summary.json")
            if not isinstance(data, list):
                continue
            macro = next((r for r in data if r.get("aspect_group") == "macro_average"), None)
            if macro is None:
                continue
            row = {m: macro.get(m) for m in METRICS}
            row.update(model=model, display_model=DISPLAY_NAMES.get(model, model),
                       scale=scale, split="Flickr2K external")
            rows.append(row)
    return rows


def load_interpolation(root):
    locations = [
        ("DIV2K train", root / "batch_pipeline" / "DIV2K" / "interpolation" / "train" / "summary_metrics.csv"),
        ("DIV2K validation", root / "batch_pipeline" / "DIV2K" / "interpolation" / "valid" / "summary_metrics.csv"),
        ("Flickr2K external", root / "batch_pipeline" / "Flickr2K_Aspect" / "interpolation" / "external" / "summary_metrics.csv"),
    ]
    result = []
    for split, path in locations:
        for source in read_csv(path):
            row = {"split": split, "method": source.get("method", "unknown"),
                   "scale": int(float(source["scale"]))}
            row.update({m: source.get(m) for m in METRICS})
            result.append(row)
    return result


def plot_model_scales(rows, out, prefix, title):
    if not rows:
        return
    names = list(dict.fromkeys(r["display_model"] for r in rows))
    for scale in SCALES:
        selected = [r for r in rows if r["scale"] == scale]
        if not selected:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
        for ax, metric in zip(axes.ravel(), METRICS):
            pairs = [(r["display_model"], num(r.get(metric))) for r in selected]
            pairs = [(n, v) for n, v in pairs if v is not None]
            if not pairs:
                ax.set_visible(False); continue
            ax.bar([n for n, _ in pairs], [v for _, v in pairs])
            ax.set_title(f"{title}: {LABELS[metric]} at x{scale}")
            ax.set_ylabel(LABELS[metric]); ax.tick_params(axis="x", rotation=25); ax.grid(axis="y", alpha=.3)
        save(fig, out / f"{prefix}_at_x{scale}.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, metric in zip(axes.ravel(), METRICS):
        if not available(rows, metric):
            ax.set_visible(False); continue
        for model in names:
            points = sorted((r["scale"], num(r.get(metric))) for r in rows
                            if r["display_model"] == model and num(r.get(metric)) is not None)
            if points:
                ax.plot([x for x, _ in points], [y for _, y in points], marker="o", label=model)
        ax.set_title(f"{title}: {LABELS[metric]} across scales")
        ax.set_xlabel("Degradation scale"); ax.set_ylabel(LABELS[metric]); ax.set_xticks(SCALES)
        ax.grid(alpha=.3); ax.legend()
    save(fig, out / f"{prefix}_across_scales.png")


def plot_heatmaps(rows, out, prefix, title):
    names = list(dict.fromkeys(r["display_model"] for r in rows))
    for metric in METRICS:
        if not available(rows, metric):
            continue
        matrix = np.full((len(names), len(SCALES)), np.nan)
        for row in rows:
            value = num(row.get(metric))
            if value is not None:
                matrix[names.index(row["display_model"]), SCALES.index(row["scale"])] = value
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        image = ax.imshow(matrix, aspect="auto", cmap="viridis")
        ax.set_xticks(range(4), [f"x{s}" for s in SCALES]); ax.set_yticks(range(len(names)), names)
        ax.set_title(f"{title}: {LABELS[metric]}")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if not np.isnan(matrix[i, j]):
                    ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", color="white")
        fig.colorbar(image, ax=ax, label=LABELS[metric])
        save(fig, out / f"{prefix}_heatmap_{metric}.png")


def plot_interpolation_only(rows, out):
    selected = [r for r in rows if r["split"] == "DIV2K train"]
    if not selected:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, metric in zip(axes.ravel(), METRICS):
        if not available(selected, metric):
            ax.set_visible(False); continue
        for method in sorted({r["method"] for r in selected}):
            points = sorted((r["scale"], num(r.get(metric))) for r in selected
                            if r["method"] == method and num(r.get(metric)) is not None)
            if points:
                ax.plot([x for x, _ in points], [y for _, y in points], marker="o", label=method)
        ax.set_title(f"DIV2K train interpolation: {LABELS[metric]}")
        ax.set_xlabel("Degradation scale"); ax.set_ylabel(LABELS[metric]); ax.set_xticks(SCALES)
        ax.grid(alpha=.3); ax.legend()
    save(fig, out / "interpolation_div2k_train_only.png")


def plot_combined_models_baselines(models, interpolation, out, split, prefix):
    """Compare learned models and interpolation methods across all scales.

    LPIPS is intentionally plotted only for learned models because the
    interpolation baseline was not evaluated with LPIPS.
    """
    entries = [(r["display_model"], r) for r in models]
    entries += [(r["method"], r) for r in interpolation if r["split"] == split]
    if not entries:
        return

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    any_plot = False
    for ax, metric in zip(axes.ravel(), METRICS):
        plotted = False
        for label in dict.fromkeys(label for label, _ in entries):
            points = sorted(
                (row["scale"], num(row.get(metric)))
                for current_label, row in entries
                if current_label == label and num(row.get(metric)) is not None
            )
            if points:
                ax.plot([x for x, _ in points], [y for _, y in points],
                        marker="o", linewidth=2, label=label)
                plotted = True
        if not plotted:
            ax.set_visible(False)
            continue
        any_plot = True
        suffix = "learned models only" if metric == "lpips_mean" else "including interpolation"
        ax.set_title(f"{LABELS[metric]} ({suffix})")
        ax.set_xlabel("Degradation scale")
        ax.set_ylabel(LABELS[metric])
        ax.set_xticks(SCALES)
        ax.grid(alpha=.3)
        ax.legend()
    if any_plot:
        fig.suptitle(f"{split}: models and interpolation baselines")
        save(fig, out / f"{prefix}_with_interpolation.png")
    else:
        plt.close(fig)


def plot_training_histories(root, out):
    """Plot available loss columns; GAN uses generator/discriminator losses."""
    candidate_pairs = [("train_loss", "valid_loss"), ("generator_loss", "discriminator_loss"),
                       ("g_loss", "d_loss"), ("train_g_loss", "train_d_loss")]
    for model in MODELS:
        histories = []
        for scale in SCALES:
            rows = read_csv(root / "DIV2K" / model / f"scale_x{scale}" / "training_history.csv")
            if rows:
                histories.append((scale, rows))
        if not histories:
            continue
        pair = next((pair for pair in candidate_pairs if any(num(r.get(pair[0])) is not None for _, h in histories for r in h)
                     and any(num(r.get(pair[1])) is not None for _, h in histories for r in h)), None)
        if pair is None:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
        plotted = False
        for scale, history in histories:
            epochs = [int(float(r["epoch"])) for r in history if num(r.get("epoch")) is not None]
            left = [num(r.get(pair[0])) for r in history]
            right = [num(r.get(pair[1])) for r in history]
            if any(v is not None for v in left):
                axes[0].plot(epochs[:len(left)], left, marker="o", label=f"x{scale}"); plotted = True
            if any(v is not None for v in right):
                axes[1].plot(epochs[:len(right)], right, marker="o", label=f"x{scale}"); plotted = True
        if not plotted:
            plt.close(fig); continue
        axes[0].set_title(f"{DISPLAY_NAMES.get(model, model)}: {pair[0]}")
        axes[1].set_title(f"{DISPLAY_NAMES.get(model, model)}: {pair[1]}")
        for ax in axes:
            ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.grid(alpha=.3); ax.legend()
        save(fig, out / f"loss_curves_{model}.png")


def plot_cnn_tuning_losses(root, out):
    """Restore the CNN x4 baseline-versus-tuned loss comparison."""
    base = root / "DIV2K" / "CNN" / "scale_x4"
    candidates = [("Residual CNN baseline", base / "training_history.csv")]
    if base.exists():
        for child in sorted(base.iterdir()):
            history = child / "training_history.csv"
            if child.is_dir() and history.exists():
                label = ("Residual CNN tuned" if child.name == "lr_00020_final"
                         else f"Residual CNN {child.name}")
                candidates.append((label, history))

    histories = []
    for label, path in candidates:
        rows = read_csv(path)
        if rows and any(num(row.get("train_loss")) is not None for row in rows):
            histories.append((label, rows))
    if len(histories) < 2:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for label, rows in histories:
        epochs = [int(float(row["epoch"])) for row in rows]
        axes[0].plot(epochs, [num(row.get("train_loss")) for row in rows], marker="o", label=label)
        axes[1].plot(epochs, [num(row.get("valid_loss")) for row in rows], marker="o", label=label)
    axes[0].set_title("Residual CNN x4 training loss")
    axes[1].set_title("Residual CNN x4 validation loss")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.set_ylabel("L1 loss")
        axis.grid(alpha=.3)
        axis.legend()
    save(fig, out / "cnn_x4_tuning_loss_curves.png")


def plot_split_metrics(div2k, external, out):
    """Make one four-panel DIV2K-vs-Flickr2K figure for each scale."""
    for scale in SCALES:
        models = [m for m in MODELS if any(r["model"] == m and r["scale"] == scale for r in div2k)
                  and any(r["model"] == m and r["scale"] == scale for r in external)]
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
        any_plot = False
        for ax, metric in zip(axes.ravel(), METRICS):
            labels, valid_values, external_values = [], [], []
            for model in models:
                a = next((num(r.get(metric)) for r in div2k if r["model"] == model and r["scale"] == scale), None)
                b = next((num(r.get(metric)) for r in external if r["model"] == model and r["scale"] == scale), None)
                if a is not None and b is not None:
                    labels.append(model); valid_values.append(a); external_values.append(b)
            if not labels:
                ax.set_visible(False)
                continue
            any_plot = True
            x = np.arange(len(labels)); width = .38
            ax.bar(x - width/2, valid_values, width, label="DIV2K validation")
            ax.bar(x + width/2, external_values, width, label="Flickr2K external")
            ax.set_title(LABELS[metric])
            ax.set_ylabel(LABELS[metric]); ax.set_xticks(x, [DISPLAY_NAMES[m] for m in labels])
            ax.tick_params(axis="x", rotation=25)
            ax.grid(axis="y", alpha=.3); ax.legend()
        if any_plot:
            fig.suptitle(f"Dataset split comparison at x{scale}")
            save(fig, out / f"dataset_split_scales_x{scale}.png")
        else:
            plt.close(fig)


def plot_tuned_cnn(external, out, scale=4):
    rows = [r for r in external if r["scale"] == scale and r["model"] in {"CNN", "CNN_Tuned"}]
    if len(rows) < 2:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, metric in zip(axes.ravel(), METRICS):
        pairs = [(r["display_model"], num(r.get(metric))) for r in rows if num(r.get(metric)) is not None]
        if not pairs:
            ax.set_visible(False); continue
        ax.bar([p[0] for p in pairs], [p[1] for p in pairs])
        ax.set_title(f"Flickr2K external x{scale}: {LABELS[metric]}"); ax.grid(axis="y", alpha=.3)
    save(fig, out / "flickr2k_external_cnn_tuned_x4.png")


def resample_path(root, names, model, scale):
    for name in names:
        path = root / name / model / f"scale_x{scale}" / "resampled" / "resampled_aspect_summary.csv"
        if path.exists():
            return path
    return None


def plot_random_seed_aspects(root, names, out, include_tuned=True):
    models = MODELS + (["CNN_Tuned"] if include_tuned else [])
    for model in models:
        for scale in SCALES:
            path = resample_path(root, names, model, scale)
            rows = read_csv(path) if path else []
            if not rows:
                continue
            label = DISPLAY_NAMES.get(model, model)
            fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
            for ax, metric in zip(axes.ravel(), METRICS):
                means, errors = [], []
                for group in GROUPS:
                    values = [num(r.get(metric)) for r in rows if r.get("aspect_group") == group]
                    values = [v for v in values if v is not None]
                    means.append(np.mean(values) if values else np.nan)
                    errors.append(np.std(values, ddof=1) if len(values) > 1 else 0.0)
                if all(np.isnan(means)):
                    ax.set_visible(False); continue
                ax.bar(GROUPS, means, yerr=errors, capsize=4)
                ax.set_title(f"{label} x{scale}: {LABELS[metric]} across random seeds")
                ax.tick_params(axis="x", rotation=25); ax.grid(axis="y", alpha=.3)
            save(fig, out / f"aspect_random_seeds_{model}_x{scale}.png")


def load_aspect_rows(root, names, include_tuned=True):
    """Load resampled aspect summaries for model/scale comparisons."""
    models = MODELS + (["CNN_Tuned"] if include_tuned else [])
    result = []
    for model in models:
        for scale in SCALES:
            path = resample_path(root, names, model, scale)
            for row in read_csv(path) if path else []:
                row = dict(row)
                row.update(model=model, display_model=DISPLAY_NAMES.get(model, model), scale=scale)
                result.append(row)
    return result


def plot_aspect_models_at_scale(rows, out):
    """Compare all models by aspect group at each degradation scale."""
    for scale in SCALES:
        selected = [r for r in rows if r["scale"] == scale]
        models = list(dict.fromkeys(r["display_model"] for r in selected))
        if not selected:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
        for ax, metric in zip(axes.ravel(), METRICS):
            x = np.arange(len(GROUPS))
            width = 0.8 / max(len(models), 1)
            plotted = False
            for index, model in enumerate(models):
                means, errors = [], []
                for group in GROUPS:
                    values = [num(r.get(metric)) for r in selected
                              if r["display_model"] == model and r["aspect_group"] == group]
                    values = [v for v in values if v is not None]
                    means.append(np.mean(values) if values else np.nan)
                    errors.append(np.std(values, ddof=1) if len(values) > 1 else 0.0)
                if not all(np.isnan(means)):
                    ax.bar(x + (index - (len(models) - 1) / 2) * width,
                           means, width, yerr=errors, capsize=3, label=model)
                    plotted = True
            if not plotted:
                ax.set_visible(False)
                continue
            ax.set_title(LABELS[metric])
            ax.set_ylabel(LABELS[metric])
            ax.set_xticks(x, GROUPS)
            ax.grid(axis="y", alpha=.3)
            ax.legend(fontsize=8)
        fig.suptitle(f"Aspect-ratio model comparison at x{scale} (mean ± seed std)")
        save(fig, out / f"aspect_random_seeds_models_at_x{scale}.png")


def plot_aspect_model_across_scales(rows, out):
    """Compare each model across scales, with one line per aspect group."""
    for model in list(dict.fromkeys(r["display_model"] for r in rows)):
        selected = [r for r in rows if r["display_model"] == model]
        if not selected:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
        for ax, metric in zip(axes.ravel(), METRICS):
            plotted = False
            for group in GROUPS:
                x_values, means, errors = [], [], []
                for scale in SCALES:
                    values = [num(r.get(metric)) for r in selected
                              if r["scale"] == scale and r["aspect_group"] == group]
                    values = [v for v in values if v is not None]
                    if values:
                        x_values.append(scale)
                        means.append(np.mean(values))
                        errors.append(np.std(values, ddof=1) if len(values) > 1 else 0.0)
                if x_values:
                    ax.errorbar(x_values, means, yerr=errors, marker="o",
                                capsize=3, linewidth=2, label=group)
                    plotted = True
            if not plotted:
                ax.set_visible(False)
                continue
            ax.set_title(LABELS[metric])
            ax.set_xlabel("Degradation scale")
            ax.set_ylabel(LABELS[metric])
            ax.set_xticks(SCALES)
            ax.grid(alpha=.3)
            ax.legend()
        fig.suptitle(f"{model}: aspect-ratio performance across scales (mean ± seed std)")
        safe_model = model.lower().replace(" ", "_")
        save(fig, out / f"aspect_{safe_model}_across_scales.png")


def main():
    args = parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    div2k = load_div2k(args.results_root)
    external = load_external(args.results_root, args.external_name, args.include_tuned_cnn)
    external_base = [r for r in external if r["model"] in MODELS]
    interpolation = load_interpolation(args.results_root)

    # Remove the old overcrowded filename so it cannot be mistaken for the new plots.
    for old_name in ["dataset_split_comparison_x4.png", "interpolation_div2k_train.png"]:
        old = args.output_dir / old_name
        if old.exists():
            old.unlink()

    if div2k:
        plot_model_scales(div2k, args.output_dir, "div2k_validation_models", "DIV2K validation")
        plot_heatmaps(div2k, args.output_dir, "div2k_validation", "DIV2K validation")
        plot_training_histories(args.results_root, args.output_dir)
        plot_cnn_tuning_losses(args.results_root, args.output_dir)
    if external_base:
        plot_model_scales(external_base, args.output_dir, "flickr2k_external_models", "Flickr2K external")
        plot_heatmaps(external_base, args.output_dir, "flickr2k_external", "Flickr2K external")
    if args.include_tuned_cnn:
        plot_tuned_cnn(external, args.output_dir)
    if div2k and external_base:
        plot_split_metrics(div2k, external_base, args.output_dir)
    plot_interpolation_only(interpolation, args.output_dir)
    plot_combined_models_baselines(div2k, interpolation, args.output_dir, "DIV2K validation", "div2k_validation")
    plot_combined_models_baselines(external_base, interpolation, args.output_dir, "Flickr2K external", "flickr2k_external")
    aspect_names = [args.resample_name, args.aspect_name]
    plot_random_seed_aspects(args.results_root, aspect_names, args.output_dir, args.include_tuned_cnn)
    aspect_rows = load_aspect_rows(args.results_root, aspect_names, args.include_tuned_cnn)
    plot_aspect_models_at_scale(aspect_rows, args.output_dir)
    plot_aspect_model_across_scales(aspect_rows, args.output_dir)
    print(f"Saved plots to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

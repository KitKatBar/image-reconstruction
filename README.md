# Single-Image Reconstruction from Degraded Inputs

This repository contains the code for a graduate-level AI and Data Engineering project on single-image reconstruction. The project starts with a high-resolution image, creates a degraded same-size input by downsampling and upsampling it, and trains image-to-image models to reconstruct the original image.

The experiments compare classical interpolation with four learned reconstruction approaches:

- Bicubic and Lanczos interpolation baselines
- A residual convolutional neural network (ResNet)
- A convolutional autoencoder (CAE)
- A U-Net reconstruction model
- A conditional GAN-style model with a U-Net generator and PatchGAN discriminator (CGAN)

The models are evaluated at degradation scales x2, x4, x8, and x16 using MAE, PSNR, SSIM, and optional LPIPS. The repository also contains an aspect-ratio analysis using portrait, near-square, and landscape images.

## Project Structure

```text
image-reconstruction/
├── data/
│   ├── raw/              # Downloaded datasets; not committed
│   ├── processed/        # Generated input-target pairs; not committed
│   └── splits/           # Optional split metadata
├── models/
│   ├── cnn.py            # Residual CNN
│   ├── autoencoder.py    # Convolutional Autoencoder
│   ├── unet.py           # U-Net
│   └── gan.py            # Conditional GAN
├── scripts/
│   ├── batch_pipeline.py
│   ├── image_reconstruction_pipeline.py
│   ├── train_cnn.py
│   ├── train_autoencoder.py
│   ├── train_unet.py
│   ├── train_gan.py
│   ├── evaluate_aspect_groups.py
│   ├── group_aspect_ratios.py
│   └── resample_aspect_metrics.py
├── results/              # Selected experiment summaries and plots
├── checkpoints/          # Local model checkpoints; not committed
├── requirements-pipeline.txt
└── requirements-cnn.txt
```

Large datasets, generated image pairs, checkpoints, and full visualization archives are intentionally kept out of version control. They can be reproduced using the scripts and commands below.

## Environment Setup

The commands below are written for PowerShell. Python 3.10 is supported by the project and is recommended for compatibility with the installed scientific Python packages.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-pipeline.txt
python -m pip install -r requirements-cnn.txt
```

For an Intel XPU installation, use a separate environment and install the compatible PyTorch XPU packages supplied by the PyTorch/Intel distribution. The training scripts accept `--device xpu` when `torch.xpu.is_available()` is true.

## Data Preparation

Place downloaded datasets under `data/raw/`. For DIV2K, the high-resolution training and validation folders should look similar to:

```text
data/raw/DIV2K/
├── DIV2K_train_HR/
└── DIV2K_valid_HR/
```

Create degraded input-target pairs with the batch pipeline:

```powershell
python scripts\batch_pipeline.py `
  --input-dir "data\raw\DIV2K\DIV2K_train_HR" `
  --split-name train `
  --scales 2 4 8 16

python scripts\batch_pipeline.py `
  --input-dir "data\raw\DIV2K\DIV2K_valid_HR" `
  --split-name valid `
  --scales 2 4 8 16
```

The processed data uses same-size degraded inputs and original high-resolution targets:

```text
data/processed/DIV2K/train/
├── targets/
├── scale_x2/inputs/
├── scale_x4/inputs/
├── scale_x8/inputs/
└── scale_x16/inputs/
```

The original image dimensions do not need to be square. Training uses random square patches, while validation and external evaluation use tiled full-image inference so that portrait and landscape images can still be evaluated.

## Classical Baselines

The batch pipeline evaluates bicubic and Lanczos interpolation at each degradation scale and writes per-image metrics, summary metrics, and plots to the selected results directory.

For a single-image demonstration:

```powershell
python scripts\image_reconstruction_pipeline.py `
  --image "data\example.jpg" `
  --scale 4
```

LPIPS is optional because it requires PyTorch and the `lpips` package. It should be treated as a perceptual complement to, not a replacement for, MAE, PSNR, and SSIM.

## Training Learned Models

Run a smoke test before a full experiment. The smoke test verifies the data paths, model construction, checkpoint writing, and validation code without committing to a long run.

```powershell
python scripts\train_cnn.py `
  --dataset-name DIV2K `
  --scale 4 `
  --epochs 2 `
  --max-train-images 20 `
  --max-valid-images 10 `
  --device xpu
```

After the smoke test succeeds, a full run follows the same pattern:

```powershell
python scripts\train_cnn.py `
  --dataset-name DIV2K `
  --scale 4 `
  --epochs 20 `
  --batch-size 8 `
  --patch-size 128 `
  --patches-per-image 8 `
  --device xpu
```

The corresponding scripts are:

```text
scripts/train_cnn.py
scripts/train_unet.py
scripts/train_autoencoder.py
scripts/train_gan.py
```

Change `--scale` to `2`, `4`, `8`, or `16`. Each model and scale should have its own results and checkpoint directory so experiments do not overwrite one another. The training scripts save training histories and the best validation checkpoint under paths similar to:

```text
results/DIV2K/<model>/scale_x4/
checkpoints/DIV2K/<model>/scale_x4/
```

## Evaluation

Evaluate a trained checkpoint on the validation or external processed images:

```powershell
python scripts\evaluate_aspect_groups.py `
  --model CNN `
  --scale 4 `
  --dataset-name Flickr2K_Aspect `
  --split-name external `
  --processed-dir "data\processed" `
  --checkpoint "checkpoints\DIV2K\CNN\scale_x4\best.pt" `
  --output-dir "results\Flickr2K_Aspect\CNN\scale_x4" `
  --device xpu `
  --use-lpips
```

For a short smoke test, add `--max-images 10`. To save one visual example from each aspect-ratio group, add `--save-aspect-examples`.

Aspect-ratio groups use the following definitions:

```text
Portrait:    width / height < 0.90
Near-square: 0.90 ≤ width / height ≤ 1.10
Landscape:   width / height > 1.10
```

Use `group_aspect_ratios.py` to inspect image dimensions and `resample_aspect_metrics.py` to repeat balanced random samples with fixed seeds.

## Metrics

- **MAE:** mean absolute pixel error; lower is better.
- **PSNR:** logarithmic pixel-fidelity measure; higher is better.
- **SSIM:** structural similarity based on local luminance, contrast, and structure; higher is better.
- **LPIPS:** learned perceptual distance; lower is better.

No single metric fully represents reconstruction quality. Pixel metrics can favor smooth outputs, while perceptual metrics may reward plausible texture that is not identical to the ground truth. Results should therefore be interpreted together with visual comparisons.

## Reproducibility

Experiments should record the dataset, split, degradation scale, model, learning rate, patch size, number of patches, batch size, device, and random seed. Training scripts expose these values through command-line arguments and save histories and checkpoints for later comparison.

## Code Provenance and Assistance

This repository is coursework code developed and adapted for the image-reconstruction experiment. Any external implementation, architecture, library, dataset, or reference code should be cited in the report and identified in the relevant source file or documentation.

Generative AI tools were used as an educational programming aid for brainstorming, debugging, documentation, and code review. The student remains responsible for understanding, testing, modifying, and explaining the code. The final repository should contain only code that the author can explain and defend, with course-required disclosure of AI assistance.

## License and Datasets

This repository does not redistribute DIV2K or Flickr2K. Download those datasets from their official sources and follow their respective terms of use. The repository code is intended for educational and research purposes.

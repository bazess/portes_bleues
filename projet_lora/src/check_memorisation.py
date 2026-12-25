"""Find visual neighbors among the training photos for the nine LoRA outputs."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def features(image):
    rgb = np.asarray(image.convert("RGB").resize((128, 128)), dtype=np.float32) / 255
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    mean = gaussian_filter(gray, 1.5)
    variance = gaussian_filter(gray * gray, 1.5) - mean * mean
    return rgb, gray, mean, variance


def similarity(a, b):
    rgb_a, gray_a, mean_a, var_a = a
    rgb_b, gray_b, mean_b, var_b = b
    covariance = gaussian_filter(gray_a * gray_b, 1.5) - mean_a * mean_b
    score = (2 * mean_a * mean_b + 0.0001) * (2 * covariance + 0.0009)
    score /= (mean_a**2 + mean_b**2 + 0.0001) * (var_a + var_b + 0.0009)
    return float(score.mean()), float(np.abs(rgb_a - rgb_b).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--grids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    training = {}
    for path in sorted(args.train.iterdir()):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            with Image.open(path) as image:
                training[path.name] = features(image)
    if not training:
        parser.error("No training images found.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["prompt", "run", "train_file", "ssim", "rgb_mean_absolute_error"])
        for n in range(1, 4):
            with Image.open(args.grids / f"prompt_{n:02}.png") as grid:
                if grid.size != (1024, 1088):
                    parser.error(f"Unexpected size for prompt {n}: {grid.size}")
                for run, x, y in [("r4_500", 512, 32), ("r8_500", 0, 576), ("r4_1000", 512, 576)]:
                    query = features(grid.crop((x, y, x + 512, y + 512)))
                    for name, ref in training.items():
                        score, error = similarity(query, ref)
                        writer.writerow([n, run, name, f"{score:.6f}", f"{error:.6f}"])


if __name__ == "__main__":
    main()

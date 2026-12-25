"""Stable Diffusion baseline and LoRA comparison."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw
import torch
from diffusers import StableDiffusionPipeline

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/experiences.json").read_text())
WEIGHTS = "pytorch_lora_weights.safetensors"


def load_pipeline():
    if not torch.cuda.is_available():
        raise RuntimeError("Activez le GPU NVIDIA.")
    return StableDiffusionPipeline.from_pretrained(
        CONFIG["model"], torch_dtype=torch.float16, use_safetensors=True
    ).to("cuda")


def generate(pipeline, prompt):
    return pipeline(prompt, generator=torch.Generator(device="cpu").manual_seed(CONFIG["seed"]),
                    **CONFIG["generation"]).images[0]


def compare(weights_root, output):
    runs = [("Modele de base", None), ("Rang 4 / 500", "r4_500"),
            ("Rang 8 / 500", "r8_500"), ("Rang 4 / 1000", "r4_1000")]
    for _, run in runs[1:]:
        candidate = weights_root / f"lora_{run}" / WEIGHTS
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
    pipeline = load_pipeline()
    images = []
    for label, name in runs:
        if name:
            pipeline.load_lora_weights(str(weights_root / f"lora_{name}"), weight_name=WEIGHTS)
        images.append([generate(pipeline, prompt) for prompt in CONFIG["prompts"]])
        if name:
            pipeline.unload_lora_weights()
    output.mkdir(parents=True, exist_ok=True)
    for i, _ in enumerate(CONFIG["prompts"]):
        canvas = Image.new("RGB", (1024, 1088), "white")
        draw = ImageDraw.Draw(canvas)
        for j, (name, _) in enumerate(runs):
            x, y = (j % 2) * 512, (j // 2) * 544
            draw.text((x + 12, y + 9), name, fill="black")
            canvas.paste(images[j][i], (x, y + 32))
        canvas.save(output / f"prompt_{i+1:02}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "outputs")
    parser.add_argument("--out", type=Path, default=ROOT / "results/reproduction")
    args = parser.parse_args()
    compare(args.weights, args.out)

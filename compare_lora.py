import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw


def make_comparisons(baseline_path, weights_path, output_path):
    import torch
    from diffusers import PNDMScheduler, StableDiffusionPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("This comparison requires a CUDA-enabled PyTorch runtime.")

    with ZipFile(baseline_path) as baseline:
        settings = json.loads(baseline.read("parametres.json"))
        if settings["scheduler"] != "PNDMScheduler":
            raise ValueError(f"Unexpected baseline scheduler: {settings['scheduler']}")

        pipe = StableDiffusionPipeline.from_pretrained(
            settings["modele"], torch_dtype=torch.float16, use_safetensors=True
        ).to("cuda")
        pipe.scheduler = PNDMScheduler.from_config(pipe.scheduler.config)
        pipe.load_lora_weights(str(weights_path.parent), weight_name=weights_path.name)

        output_path.mkdir(parents=True, exist_ok=True)
        for index, item in enumerate(settings["images"], 1):
            with Image.open(io.BytesIO(baseline.read(item["fichier"]))) as original:
                before = original.convert("RGB")
            generator = torch.Generator(device="cpu").manual_seed(item["seed"])
            after = pipe(item["prompt"], generator=generator, **settings["reglages"]).images[0]
            if before.size != after.size:
                raise ValueError(f"Image dimensions differ for prompt {index}")

            after.save(output_path / f"apres_lora_{index:02}.png")
            width, height = before.size
            panel = Image.new("RGB", (width * 2, height + 30), "#15243c")
            panel.paste(before, (0, 30))
            panel.paste(after, (width, 30))
            labels = ImageDraw.Draw(panel)
            labels.text((12, 8), "Stable Diffusion 1.5", fill="white")
            labels.text((width + 12, 8), "Stable Diffusion 1.5 + LoRA", fill="white")
            panel.save(output_path / f"comparaison_{index:02}.png")

        (output_path / "parametres.json").write_text(
            json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare a trained LoRA with the saved baseline.")
    parser.add_argument("weights", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("outputs/baseline_portes_bleues.zip"))
    parser.add_argument("--output", type=Path, default=Path("outputs/comparaison_r4_500"))
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"LoRA weights were not found: {args.weights}")
    make_comparisons(args.baseline, args.weights.resolve(), args.output)

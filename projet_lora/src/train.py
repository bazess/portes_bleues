"""Reproduce the three text-to-image LoRA experiments on an NVIDIA GPU."""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_URL = "https://raw.githubusercontent.com/huggingface/diffusers/v0.36.0/examples/text_to_image/train_text_to_image_lora.py"
WEIGHTS = "pytorch_lora_weights.safetensors"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Folder containing images and metadata.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--run", choices=["r4_500", "r8_500", "r4_1000", "all"], default="all")
    args = parser.parse_args()

    config = json.loads((ROOT / "configs/experiences.json").read_text())
    images = [json.loads(line) for line in (args.data / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if not images or any(not item["text"].strip() or not (args.data / item["file_name"]).is_file() for item in images):
        parser.error("Each metadata row must have a nonempty caption and refer to a local image.")
    subprocess.run(["nvidia-smi", "-L"], check=True)
    imports = (
        "import accelerate, datasets, diffusers, peft, tensorboard; "
        "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'"
    )
    subprocess.run([sys.executable, "-c", imports], check=True)
    script = ROOT / ".cache/train_text_to_image_lora.py"
    if not script.is_file():
        script.parent.mkdir(parents=True, exist_ok=True)
        temp = script.with_suffix(".tmp")
        urlretrieve(SCRIPT_URL, temp)
        temp.replace(script)
    for name, (rank, steps) in config["runs"].items():
        if args.run in (name, "all"):
            train(config["model"], script, args.data.resolve(), args.output / f"lora_{name}", rank, steps)


def train(model, script, data, output, rank, steps):
    if (output / WEIGHTS).is_file():
        print(f"{output.name}: final weights already exist.", flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-u", "-m", "accelerate.commands.launch",
        "--num_processes=1", "--num_machines=1", "--mixed_precision=fp16", "--dynamo_backend=no",
        str(script), "--mixed_precision=fp16", f"--pretrained_model_name_or_path={model}",
        f"--train_data_dir={data}", "--caption_column=text", "--resolution=512",
        "--train_batch_size=1", "--gradient_checkpointing", f"--rank={rank}",
        f"--max_train_steps={steps}", "--learning_rate=1e-4", "--lr_scheduler=constant",
        "--lr_warmup_steps=0", "--seed=42", "--report_to=tensorboard",
        "--checkpointing_steps=250", f"--output_dir={output.resolve()}",
    ]
    checkpoints = [
        path for path in output.glob("checkpoint-*")
        if re.fullmatch(r"checkpoint-\d+", path.name)
        and (path / WEIGHTS).is_file()
        and (path / "optimizer.bin").is_file()
        and (path / "scheduler.bin").is_file()
        and (path / "random_states_0.pkl").is_file()
    ]
    if checkpoints:
        last = max(checkpoints, key=lambda path: int(path.name.split("-")[-1]))
        command.append(f"--resume_from_checkpoint={last.name}")
    with (output / "vram_mio.txt").open("a") as measurements, (output / "entrainement.log").open("a") as log:
        start = time.monotonic()
        monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used",
            "--format=csv,noheader,nounits", "-l", "1"], stdout=measurements)
        try:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                if process.wait():
                    raise RuntimeError(f"See {output / 'entrainement.log'}")
        finally:
            if monitor.poll() is None:
                monitor.terminate()
            monitor.wait()
            with (output / "durees_sessions.txt").open("a") as times:
                times.write(f"{time.monotonic() - start:.2f}\n")
    if not (output / WEIGHTS).is_file():
        raise FileNotFoundError(output / WEIGHTS)
    seconds = sum(map(float, (output / "durees_sessions.txt").read_text().splitlines()))
    readings = [int(v) for v in (output / "vram_mio.txt").read_text().splitlines() if v.strip().isdigit()]
    summary = f"Durée mesurée des sessions : {seconds:.0f} s\n"
    if readings:
        summary += f"Pic de VRAM relevé : {max(readings)} Mio\n"
    (output / "mesures.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()

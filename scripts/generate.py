#!/usr/bin/env python
"""Build our new test set from 2024-25 generators that GenImage does not cover.

Prompts follow the GenImage protocol, "photo of a <ImageNet class>", so the
content of fake images matches the real ImageNet photos they are paired with.

    python scripts/generate.py --model sdxl_turbo --n 1000
    python scripts/generate.py --model flux_schnell --n 1000      # needs ~24 GB GPU (A100/L4) or offload
    python scripts/generate.py --model sana --n 1000              # fallback if FLUX does not fit (free Colab T4)
    python scripts/generate.py --model sd35_medium --n 1000       # gated: accept the licence on the Hub + HF token

Output: data_raw/test/<model>/fake/*.png  and  data/test/<model>/fake/*.jpg (normalised)
Then run `python scripts/prepare_data.py build --pair-only` to add real photos.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aigi.common import normalize_image  # noqa: E402

MODELS = {
    # name: (hub id, pipeline kwargs, steps, guidance, resolution)
    "sdxl_turbo": ("stabilityai/sdxl-turbo", 1, 0.0, 512),
    "flux_schnell": ("black-forest-labs/FLUX.1-schnell", 4, 0.0, 512),
    "sd35_medium": ("stabilityai/stable-diffusion-3.5-medium", 28, 4.5, 512),
    "sd21": ("stabilityai/stable-diffusion-2-1-base", 25, 7.5, 512),
    "sana": ("Efficient-Large-Model/Sana_600M_512px_diffusers", 20, 4.5, 512),
}


def imagenet_classes() -> list[str]:
    from torchvision.models import ResNet50_Weights

    return list(ResNet50_Weights.IMAGENET1K_V2.meta["categories"])


def load_pipe(name: str, offload: bool):
    from diffusers import AutoPipelineForText2Image, DiffusionPipeline

    hub_id = MODELS[name][0]
    bf16_ok = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8  # T4 (7.5) lacks fast bf16
    dtype = torch.bfloat16 if name.startswith(("flux", "sd35", "sana")) and bf16_ok else torch.float16
    if name == "flux_schnell":
        from diffusers import FluxPipeline

        pipe = FluxPipeline.from_pretrained(hub_id, torch_dtype=dtype)
    elif name == "sana":
        from diffusers import SanaPipeline

        pipe = SanaPipeline.from_pretrained(hub_id, torch_dtype=dtype)
        if dtype == torch.float16:  # keep the text encoder in fp32 on GPUs without bf16
            pipe.text_encoder.to(torch.float32)
    elif name == "sd35_medium":
        pipe = DiffusionPipeline.from_pretrained(hub_id, torch_dtype=dtype)
    else:
        pipe = AutoPipelineForText2Image.from_pretrained(hub_id, torch_dtype=dtype, variant="fp16")
    if offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda" if torch.cuda.is_available() else "mps")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--offload", action="store_true", help="CPU offload for small GPUs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--raw", default="data_raw")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    _, steps, guidance, res = MODELS[args.model]
    raw_dir = Path(args.raw) / "test" / args.model / "fake"
    out_dir = Path(args.data) / "test" / args.model / "fake"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = len(list(raw_dir.glob("*.png")))
    if start >= args.n:
        print("already done")
        return

    classes = imagenet_classes()
    rng = random.Random(args.seed)
    prompts = [f"photo of a {rng.choice(classes)}" for _ in range(args.n)]
    (raw_dir.parent / "prompts.txt").write_text("\n".join(prompts))

    pipe = load_pipe(args.model, args.offload)
    from tqdm import tqdm

    for i in tqdm(range(start, args.n, args.batch), desc=args.model):
        batch = prompts[i:i + args.batch]
        g = torch.Generator("cpu").manual_seed(args.seed * 100000 + i)
        kw = dict(prompt=batch, num_inference_steps=steps, guidance_scale=guidance,
                  height=res, width=res, generator=g)
        if args.model == "flux_schnell":
            kw["max_sequence_length"] = 256
        images = pipe(**kw).images
        for j, im in enumerate(images):
            idx = i + j
            im.save(raw_dir / f"{idx:06d}.png")
            normalize_image(im).save(out_dir / f"{idx:06d}.jpg", quality=100)


if __name__ == "__main__":
    main()

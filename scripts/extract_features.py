#!/usr/bin/env python
"""Run frozen backbones once over every split / generator / distortion and cache
the features, so that every probe trains in seconds.

    python scripts/extract_features.py --backbone clip_l14 dinov2_l14
    python scripts/extract_features.py --backbone clip_l14 --root data_raw --tag raw   # format-shortcut ablation

Writes  features/<backbone>[_<tag>]/<split>/<generator>/<variant>.npz
  variant = clean | aug (train only) | one of aigi.common.DISTORTIONS (test only)
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aigi.backbones import FeatureExtractor  # noqa: E402
from aigi.common import DISTORTIONS, device, gather, generators_in, random_augment, seed_everything  # noqa: E402


def save(path: Path, f, y):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=f, y=y)
    print(f"  {path}  {f.shape}  fake={int(y.sum())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", nargs="+", default=["clip_l14", "dinov2_l14"])
    ap.add_argument("--root", default="data")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="features")
    ap.add_argument("--train-gen", default="sd14")
    ap.add_argument("--distortions", nargs="+", default=list(DISTORTIONS))
    ap.add_argument("--aug-copies", type=int, default=1, help="augmented copies of the training set")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    seed_everything(0)
    dev = device()
    root = Path(args.root)

    for bb in args.backbone:
        name = bb + (f"_{args.tag}" if args.tag else "")
        out = Path(args.out) / name
        print(f"== {name} on {dev}")
        fx = FeatureExtractor(bb, dev)
        ex = lambda p, y, fn=None: fx.extract(p, y, fn, args.batch, args.workers)  # noqa: E731

        for split in ("train", "val"):
            paths, y = gather(root, split, args.train_gen)
            if not paths:
                continue
            if not (out / split / args.train_gen / "clean.npz").exists():
                save(out / split / args.train_gen / "clean.npz", *ex(paths, y))
            if split == "train" and args.aug_copies and args.tag == "":
                p = out / split / args.train_gen / "aug.npz"
                if not p.exists():
                    fs, ys = [], []
                    for c in range(args.aug_copies):
                        rngs = [random.Random(c * 10_000_000 + i) for i in range(len(paths))]
                        f, yy = ex(paths, y, lambda im, i, r=rngs: random_augment(im, r[i]))
                        fs.append(f)
                        ys.append(yy)
                    save(p, np.concatenate(fs), np.concatenate(ys))

        for gen in generators_in(root, "test"):
            paths, y = gather(root, "test", gen)
            if not paths or y.sum() == 0 or y.sum() == len(y):
                continue  # skip the real-photo pool and incomplete folders
            for d in args.distortions:
                p = out / "test" / gen / f"{d}.npz"
                if p.exists():
                    continue
                fn = DISTORTIONS[d]
                save(p, *ex(paths, y, lambda im, i, fn=fn: fn(im)))


if __name__ == "__main__":
    main()

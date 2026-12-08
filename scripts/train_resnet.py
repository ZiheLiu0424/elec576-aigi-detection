#!/usr/bin/env python
"""Baseline: fine-tune an ImageNet-pretrained ResNet-50 end to end
(the recipe of Wang et al., CVPR 2020) on Stable Diffusion v1.4 vs. real.

    python scripts/train_resnet.py                 # no augmentation
    python scripts/train_resnet.py --aug           # + blur/JPEG augmentation
    python scripts/train_resnet.py --root data_raw --tag raw   # format-shortcut ablation
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aigi.backbones import IMNET_MEAN, IMNET_STD, ImageList, eval_transform  # noqa: E402
from aigi.common import (DISTORTIONS, device, gather, generators_in, metrics,  # noqa: E402
                         random_augment, seed_everything)


class AugFn:
    """Picklable per-sample augmentation (works with spawn-based workers too)."""

    def __init__(self, on: bool):
        self.on = on

    def __call__(self, im, i):
        return random_augment(im, random.Random()) if self.on else im


class DistFn:
    def __init__(self, name):
        self.name = name

    def __call__(self, im, i):
        return DISTORTIONS[self.name](im)


@torch.no_grad()
def predict(model, paths, y, pil_fn, dev, bs, workers):
    dl = DataLoader(ImageList(paths, y, pil_fn, eval_transform(IMNET_MEAN, IMNET_STD)),
                    batch_size=bs, num_workers=workers)
    model.eval()
    out = []
    for x, _ in dl:
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            out.append(torch.sigmoid(model(x.to(dev)).float().squeeze(1)).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--tag", default="")
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--train-gen", default="sd14")
    ap.add_argument("--distortions", nargs="+", default=list(DISTORTIONS))
    ap.add_argument("--out", default="results/resnet.csv")
    ap.add_argument("--scores", default="results/scores")
    ap.add_argument("--ckpt", default="checkpoints")
    ap.add_argument("--eval-only", action="store_true", help="load checkpoints/<name>__<variant>.pt and only evaluate")
    ap.add_argument("--no-pretrained", action="store_true", help="offline smoke test only")
    args = ap.parse_args()
    seed_everything(0)
    dev = device()
    root = Path(args.root)
    name = "resnet50_ft" + (f"_{args.tag}" if args.tag else "")
    var = "aug" if args.aug else "clean"

    if args.eval_only:
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 1)
        model.load_state_dict(torch.load(Path(args.ckpt) / f"{name}__{var}.pt", map_location="cpu"))
        model.to(dev)
    else:
        train_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0), ratio=(0.9, 1.1)),
                              T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(IMNET_MEAN, IMNET_STD)])
        ptr, ytr = gather(root, "train", args.train_gen)
        pva, yva = gather(root, "val", args.train_gen)
        dl = DataLoader(ImageList(ptr, ytr, AugFn(args.aug), train_tf), batch_size=args.batch,
                        shuffle=True, num_workers=args.workers, drop_last=True)

        model = models.resnet50(weights=None if args.no_pretrained else models.ResNet50_Weights.IMAGENET1K_V2)
        model.fc = nn.Linear(model.fc.in_features, 1)
        model.to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(dl))
        scaler = torch.cuda.amp.GradScaler(enabled=dev.type == "cuda")
        lossf = nn.BCEWithLogitsLoss()
        history = []
        for ep in range(args.epochs):
            model.train()
            t0, tot, n = time.time(), 0.0, 0
            for x, y in dl:
                x, y = x.to(dev), y.float().to(dev)
                with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                    loss = lossf(model(x).squeeze(1), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += loss.item() * len(y)
                n += len(y)
            s = predict(model, pva, yva, None, dev, args.batch, args.workers)
            m = metrics(yva, s)
            history.append({"epoch": ep + 1, "train_loss": tot / n, "val_auc": m["auc"], "val_acc": m["acc"]})
            print(f"epoch {ep + 1}: loss {tot / n:.4f}  val AUC {m['auc']:.4f}  acc {m['acc']:.4f}  ({time.time() - t0:.0f}s)")
        Path(args.ckpt).mkdir(exist_ok=True)
        torch.save(model.state_dict(), Path(args.ckpt) / f"{name}__{var}.pt")
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(Path(args.out).with_name(f"history_{name}__{var}.csv"), index=False)

    rows = []
    for gen in generators_in(root, "test"):
        pt, yt = gather(root, "test", gen)
        if not pt or yt.sum() in (0, len(yt)):
            continue
        for d in args.distortions:
            s = predict(model, pt, yt, DistFn(d), dev, args.batch, args.workers)
            rows.append({"detector": name, "train": var, "test_gen": gen, "distortion": d, **metrics(yt, s)})
            sp = Path(args.scores) / f"{name}__{var}" / f"{gen}__{d}.npz"
            sp.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(sp, y=yt, s=s.astype(np.float32))
        r = [r for r in rows if r["test_gen"] == gen and r["distortion"] == "clean"][0]
        print(f"  {gen:14s} AUC {r['auc']:.3f} acc {r['acc']:.3f}")
    out = Path(args.out)
    df = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out)
        keys = set(zip(df.detector, df.train, df.test_gen, df.distortion))
        old = old[[k not in keys for k in zip(old.detector, old.train, old.test_gen, old.distortion)]]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

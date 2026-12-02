#!/usr/bin/env python
"""Train linear probes on cached frozen features and evaluate on every test
generator and distortion.

Detectors (each trained only on Stable Diffusion v1.4):
    clip        logistic regression on CLIP ViT-L/14 image embeddings  (Ojha et al., 2023)
    dino        logistic regression on DINOv2 ViT-L/14 CLS+mean-patch features
    fused       logistic regression on [CLIP ; DINOv2] (each L2-normalised)
  x train variant:
    clean       original training images
    aug         clean + blur/JPEG/resize augmented copies

    python scripts/train_probes.py                       # main experiments
    python scripts/train_probes.py --tag raw --detectors clip   # format-shortcut ablation
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aigi.common import metrics  # noqa: E402

DETECTORS = {"clip": ["clip_l14"], "dino": ["dinov2_l14"], "fused": ["clip_l14", "dinov2_l14"]}


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def load(feat_root: Path, backbones, tag, rel):
    xs, y = [], None
    for bb in backbones:
        d = np.load(feat_root / (bb + (f"_{tag}" if tag else "")) / rel)
        xs.append(l2n(d["x"]) if len(backbones) > 1 else d["x"])
        y = d["y"] if y is None else y
        assert (y == d["y"]).all(), "feature files are not aligned"
    return np.concatenate(xs, 1), y


def fit(xtr, ytr, xva, yva, Cs=(0.01, 0.1, 1.0, 10.0)):
    best = None
    for C in Cs:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
        clf.fit(xtr, ytr)
        loss = log_loss(yva, clf.predict_proba(xva)[:, 1], labels=[0, 1])
        if best is None or loss < best[0]:
            best = (loss, C, clf)
    print(f"    chose C={best[1]} (val log-loss {best[0]:.4f})")
    return best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features")
    ap.add_argument("--detectors", nargs="+", default=list(DETECTORS))
    ap.add_argument("--map", nargs="*", default=[], help="override backbones, e.g. clip=clip_b16 dino=dinov2_b14")
    ap.add_argument("--variants", nargs="+", default=["clean", "aug"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--train-gen", default="sd14")
    ap.add_argument("--out", default="results/probes.csv")
    ap.add_argument("--scores", default="results/scores")
    args = ap.parse_args()
    fr = Path(args.features)
    for kv in args.map:  # e.g. smaller backbones on a laptop
        k, v = kv.split("=")
        DETECTORS[k] = v.split("+")
        if k in ("clip", "dino"):
            DETECTORS["fused"] = [v if b.startswith(k[:4]) else b for b in DETECTORS["fused"]]
    rows = []
    for det in args.detectors:
        bbs = DETECTORS[det]
        test_root = fr / (bbs[0] + (f"_{args.tag}" if args.tag else "")) / "test"
        xtr, ytr = load(fr, bbs, args.tag, f"train/{args.train_gen}/clean.npz")
        xva, yva = load(fr, bbs, args.tag, f"val/{args.train_gen}/clean.npz")
        for var in args.variants:
            if var == "aug":
                try:
                    xa, ya = load(fr, bbs, args.tag, f"train/{args.train_gen}/aug.npz")
                except FileNotFoundError:
                    print(f"  no aug features for {det}{args.tag}, skipping")
                    continue
                X, Y = np.concatenate([xtr, xa]), np.concatenate([ytr, ya])
            else:
                X, Y = xtr, ytr
            name = f"{det}_lp" + (f"_{args.tag}" if args.tag else "")
            print(f"== {name} [{var}] on {len(Y)} train samples, dim {X.shape[1]}")
            clf = fit(X, Y, xva, yva)
            for gdir in sorted(p for p in test_root.iterdir() if p.is_dir()):
                for f in sorted(gdir.glob("*.npz")):
                    xt, yt = load(fr, bbs, args.tag, f"test/{gdir.name}/{f.name}")
                    s = clf.predict_proba(xt)[:, 1]
                    m = metrics(yt, s)
                    rows.append({"detector": name, "train": var, "test_gen": gdir.name,
                                 "distortion": f.stem, **m})
                    sp = Path(args.scores) / f"{name}__{var}" / f"{gdir.name}__{f.stem}.npz"
                    sp.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(sp, y=yt, s=s.astype(np.float32))
                clean = [r for r in rows if r["detector"] == name and r["train"] == var
                         and r["test_gen"] == gdir.name and r["distortion"] == "clean"]
                if clean:
                    r = clean[0]
                    print(f"    {gdir.name:14s} AUC {r['auc']:.3f}  acc {r['acc']:.3f}  "
                          f"real {r.get('real_acc', float('nan')):.3f}  fake {r.get('fake_acc', float('nan')):.3f}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out)
        keys = set(zip(df.detector, df.train))
        old = old[[(d, t) not in keys for d, t in zip(old.detector, old.train)]]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()

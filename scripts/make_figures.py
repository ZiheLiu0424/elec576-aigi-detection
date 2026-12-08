#!/usr/bin/env python
"""Make every figure and table for the poster and report from results/*.csv.

    python scripts/make_figures.py --results results --data data --out figures
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUES = ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, MUTED, GRID, AXIS = "#1a1a1a", "#6b6b6b", "#e7e7e7", "#c2c2c2"

GEN_ORDER = ["sd14", "sd15", "wukong", "midjourney", "adm", "glide", "vqdm", "biggan",
             "sdxl_turbo", "flux_schnell", "sd35_medium", "sd21", "sana"]
GEN_LABEL = {"sd14": "SD 1.4*", "sd15": "SD 1.5", "wukong": "Wukong", "midjourney": "Midjourney v5",
             "adm": "ADM", "glide": "GLIDE", "vqdm": "VQDM", "biggan": "BigGAN",
             "sdxl_turbo": "SDXL-Turbo", "flux_schnell": "FLUX.1-schnell", "sd35_medium": "SD 3.5 M",
             "sd21": "SD 2.1", "sana": "Sana 0.6B"}
GEN_GROUP = {"sd14": "train family", "sd15": "seen family", "wukong": "seen family",
             "midjourney": "unseen (GenImage)", "adm": "unseen (GenImage)", "glide": "unseen (GenImage)",
             "vqdm": "unseen (GenImage)", "biggan": "unseen (GenImage)",
             "sdxl_turbo": "new (ours)", "flux_schnell": "new (ours)", "sd35_medium": "new (ours)", "sd21": "new (ours)", "sana": "new (ours)"}
DET_LABEL = {"resnet50_ft": "ResNet-50 fine-tuned", "clip_lp": "CLIP ViT-L/14 probe",
             "dino_lp": "DINOv2 ViT-L/14 probe", "fused_lp": "CLIP+DINOv2 probe"}
DET_ORDER = ["resnet50_ft", "clip_lp", "dino_lp", "fused_lp"]
JPEG_Q = {"clean": 100, "jpeg90": 90, "jpeg75": 75, "jpeg50": 50, "jpeg30": 30}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "lines.linewidth": 2,
    })


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", out / f"{name}.png")


def load_results(res: Path) -> pd.DataFrame:
    dfs = [pd.read_csv(p) for p in sorted(res.glob("*.csv")) if not p.name.startswith(("history", "summary"))]
    df = pd.concat(dfs, ignore_index=True)
    df["row"] = df.detector + np.where(df.train == "aug", " +aug", "")
    return df


def det_label(row_name: str) -> str:
    base, _, aug = row_name.partition(" ")
    return DET_LABEL.get(base, base) + (" + aug" if aug else "")


def gens_present(df):
    return [g for g in GEN_ORDER if g in set(df.test_gen)] + sorted(set(df.test_gen) - set(GEN_ORDER))


def fig_heatmap(df, out, metric="auc"):
    d = df[(df.distortion == "clean") & ~df.detector.str.endswith("_raw")]
    gens = gens_present(d)
    rows = [r for det in DET_ORDER for r in (det, det + " +aug") if r in set(d.row)]
    M = d.pivot_table(index="row", columns="test_gen", values=metric).reindex(index=rows, columns=gens)
    fig, ax = plt.subplots(figsize=(1.6 + 0.62 * len(gens), 0.9 + 0.3 * len(rows)))
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    ax.imshow(M.values, cmap=cmap, vmin=0.5, vmax=1.0, aspect="auto")
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.82 else INK)
    ax.set_xticks(range(len(gens)), [GEN_LABEL.get(g, g) for g in gens], rotation=35, ha="right")
    ax.set_yticks(range(len(rows)), [det_label(r) for r in rows])
    # group separators
    groups = [GEN_GROUP.get(g, "") for g in gens]
    for j in range(1, len(gens)):
        if groups[j] != groups[j - 1]:
            ax.axvline(j - 0.5, color="white", lw=3)
    for j, g in enumerate(groups):
        if j == 0 or g != groups[j - 1]:
            span = sum(1 for k in range(j, len(groups)) if groups[k] == g and all(groups[m] == g for m in range(j, k + 1)))
            ax.text(j - 0.5 + span / 2, -0.75, g, ha="center", va="bottom", fontsize=8, color=MUTED)
    ax.set_title(f"Detection {metric.upper()} per test generator (trained on SD 1.4 only)", color=INK,
                 fontsize=10, pad=22, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, out, f"heatmap_{metric}")


def fig_jpeg_curve(df, out):
    d = df[df.distortion.isin(JPEG_Q) & ~df.detector.str.endswith("_raw")].copy()
    d["q"] = d.distortion.map(JPEG_Q)
    d = d[d.test_gen.map(GEN_GROUP).isin(["unseen (GenImage)", "new (ours)"])]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    for k, det in enumerate([x for x in DET_ORDER if x in set(d.detector)]):
        for tr, ls in (("clean", "-"), ("aug", "--")):
            g = d[(d.detector == det) & (d.train == tr)].groupby("q").auc.mean().sort_index(ascending=False)
            if g.empty:
                continue
            ax.plot(g.index, g.values, ls=ls, color=SERIES[k], marker="o", ms=4,
                    label=DET_LABEL[det] + (" + aug" if tr == "aug" else ""))
    ax.invert_xaxis()
    ax.set_xticks(sorted(JPEG_Q.values()), ["30", "50", "75", "90", "none"])
    ax.set_xlabel("JPEG quality applied at test time")
    ax.set_ylabel("mean AUC over unseen generators")
    ax.set_ylim(0.45, 1.0)
    ax.axhline(0.5, color=AXIS, lw=1, ls=":")
    ax.legend(fontsize=7, ncol=2, loc="lower left")
    ax.set_title("Robustness to JPEG compression (solid: no aug, dashed: + aug)", loc="left", fontsize=10, color=INK)
    save(fig, out, "jpeg_robustness")


def fig_distortions(df, out):
    d = df[~df.detector.str.endswith("_raw") & df.test_gen.map(GEN_GROUP).isin(["unseen (GenImage)", "new (ours)"])]
    dists = [x for x in ["clean", "jpeg75", "jpeg50", "resize0.5", "blur1", "blur2"] if x in set(d.distortion)]
    rows = [r for det in DET_ORDER for r in (det, det + " +aug") if r in set(d.row)]
    M = d.groupby(["row", "distortion"]).auc.mean().unstack().reindex(index=rows, columns=dists)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    w = 0.8 / len(rows)
    for i, r in enumerate(rows):
        base = r.split(" ")[0]
        col = SERIES[DET_ORDER.index(base)]
        aug = r.endswith("+aug")
        ax.bar(np.arange(len(dists)) + i * w - 0.4 + w / 2, M.loc[r].values - 0.5, w * 0.9, bottom=0.5,
               color=col if aug else "white", edgecolor=col, lw=1.2, label=det_label(r))
    ax.set_xticks(range(len(dists)), dists)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("mean AUC over unseen generators")
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    ax.set_title("Effect of everyday image processing (outline: no aug, filled: + aug)", loc="left", fontsize=10, color=INK)
    save(fig, out, "distortions")


def fig_shortcut(df, out):
    """Format-bias control: detectors trained on the raw GenImage files (real = JPEG, fake = PNG)
    vs. on normalised images, scored on the five unseen GenImage generators, as stored and after
    one JPEG q90 save (which removes the PNG/JPEG difference)."""
    un = [g for g, k in GEN_GROUP.items() if k == "unseen (GenImage)"]
    d = df[(df.train == "clean") & df.test_gen.isin(un) & df.distortion.isin(["clean", "jpeg90"])]
    raws = sorted(x for x in set(d.detector) if x.endswith("_raw"))
    if not raws:
        return
    rows = []
    for det_raw in raws:
        det = det_raw[: -len("_raw")]
        for lab, name in (("normalised (ours)", det), ("raw files", det_raw)):
            for dist, dl in (("clean", "test files as stored"), ("jpeg90", "after one JPEG q90 save")):
                v = d[(d.detector == name) & (d.distortion == dist)].auc.mean()
                rows.append({"det": DET_LABEL.get(det, det), "train": lab, "test": dl, "auc": v})
    t = pd.DataFrame(rows)
    t.to_csv(out / "shortcut_table.csv", index=False)
    dets = list(dict.fromkeys(t.det))
    fig, axes = plt.subplots(1, len(dets), figsize=(3.3 * len(dets), 2.9), squeeze=False, sharey=True)
    for ax, det in zip(axes[0], dets):
        s_ = t[t.det == det]
        trains = list(dict.fromkeys(s_.train))
        tests = list(dict.fromkeys(s_.test))
        for k, te in enumerate(tests):
            v = [s_[(s_.train == tr) & (s_.test == te)].auc.mean() for tr in trains]
            xs = np.arange(len(trains)) + (k - 0.5) * 0.38
            ax.bar(xs, np.array(v) - 0.5, 0.36, bottom=0.5, color=SERIES[k], label=te)
            for x, y in zip(xs, v):
                ax.text(x, y + 0.008, f"{y:.2f}", ha="center", fontsize=7.5, color=INK)
        ax.set_xticks(range(len(trains)), ["trained on\n" + tr for tr in trains], fontsize=8)
        ax.set_ylim(0.5, 1.0)
        ax.set_title(det, fontsize=9, loc="left", color=INK)
    axes[0][0].set_ylabel("mean AUC, 5 unseen GenImage gens")
    axes[0][-1].legend(fontsize=7, loc="upper left")
    save(fig, out, "format_shortcut")


def fig_training_curves(res, out):
    hs = sorted(res.glob("history_*.csv"))
    if not hs:
        return
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for k, h in enumerate(hs):
        d = pd.read_csv(h)
        ax.plot(d.epoch, d.train_loss, color=SERIES[k], marker="o", ms=4, label=h.stem.replace("history_", ""))
    ax.set_xlabel("epoch")
    ax.set_ylabel("training BCE loss")
    ax.legend(fontsize=7)
    save(fig, out, "resnet_training")


def fig_examples(data: Path, out: Path, n=4):
    from PIL import Image

    gens = [g for g in GEN_ORDER if (data / "test" / g / "fake").exists()]
    if not gens:
        return
    cols = ["real"] + gens
    fig, axes = plt.subplots(n, len(cols), figsize=(1.3 * len(cols), 1.35 * n))
    for j, c in enumerate(cols):
        if c == "real":
            d = next((data / "test" / g / "real" for g in GEN_ORDER + ["real_pool"]
                      if (data / "test" / g / "real").exists() and any((data / "test" / g / "real").iterdir())),
                     data / "test" / "sd14" / "real")
        else:
            d = data / "test" / c / "fake"
        files = sorted(d.glob("*.jpg"))[:: max(1, len(list(d.glob('*.jpg'))) // (n * 5))][:n]
        for i in range(n):
            ax = axes[i, j]
            ax.axis("off")
            if i < len(files):
                ax.imshow(Image.open(files[i]).resize((160, 160)))
            if i == 0:
                ax.set_title("Real (ImageNet)" if c == "real" else GEN_LABEL.get(c, c), fontsize=7)
    save(fig, out, "examples")


def fig_tsne(features: Path, out: Path, bb="clip_l14", per=250):
    from sklearn.manifold import TSNE

    root = features / bb / "test"
    if not root.exists():
        return
    xs, labs = [], []
    real_done = False
    for g in [g for g in GEN_ORDER if (root / g / "clean.npz").exists()]:
        d = np.load(root / g / "clean.npz")
        x, y = d["x"], d["y"]
        xs.append(x[y == 1][:per])
        labs += [GEN_LABEL.get(g, g)] * len(xs[-1])
        if not real_done:
            xs.append(x[y == 0][: per * 2])
            labs += ["Real"] * len(xs[-1])
            real_done = True
    X = np.concatenate(xs)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    Z = TSNE(2, init="pca", perplexity=30, random_state=0).fit_transform(X)
    labs = np.array(labs)
    groups = ["Real"] + [l for l in dict.fromkeys(labs) if l != "Real"]
    # cap identity colours: real, train family and each new generator; GenImage-unseen gets one gray
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    ax.grid(False)
    cmap = {"Real": INK}
    k = 0
    for gname in groups[1:]:
        key = [g for g, l in GEN_LABEL.items() if l == gname]
        grp = GEN_GROUP.get(key[0], "") if key else ""
        if grp == "unseen (GenImage)":
            cmap[gname] = "#b0b0b0"
        else:
            cmap[gname] = SERIES[k]
            k += 1
    for gname in groups:
        m = labs == gname
        lab = gname if cmap[gname] != "#b0b0b0" else None
        ax.scatter(Z[m, 0], Z[m, 1], s=6, color=cmap[gname], label=lab, lw=0, alpha=0.8)
    ax.scatter([], [], s=6, color="#b0b0b0", label="Other GenImage generators")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=7, markerscale=2, loc="best")
    ax.set_title(f"t-SNE of frozen {bb} features", loc="left", fontsize=10, color=INK)
    save(fig, out, f"tsne_{bb}")


def tables(df, out):
    d = df[(df.distortion == "clean")]
    for m in ("auc", "acc", "ap"):
        t = d.pivot_table(index="row", columns="test_gen", values=m)
        t = t[[g for g in gens_present(d) if g in t.columns]]
        t["mean_unseen"] = t[[c for c in t.columns if GEN_GROUP.get(c) in ("unseen (GenImage)", "new (ours)")]].mean(axis=1)
        t.round(4).to_csv(out / f"table_{m}.csv")
    print(d.pivot_table(index="row", columns="test_gen", values="auc").round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--features", default="features")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--tsne-backbone", default="clip_l14")
    args = ap.parse_args()
    style()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_results(Path(args.results))
    tables(df, out)
    fig_heatmap(df, out, "auc")
    fig_heatmap(df, out, "acc")
    fig_jpeg_curve(df, out)
    fig_distortions(df, out)
    fig_shortcut(df, out)
    fig_training_curves(Path(args.results), out)
    fig_examples(Path(args.data), out)
    fig_tsne(Path(args.features), out, args.tsne_backbone)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Draw the method overview figure (Fig. 1 of poster and report)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, MUTED = "#1a1a1a", "#6b6b6b"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"


def box(ax, x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc="white", ec=color, lw=1.6))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.32), w, 0.32, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=color, ec=color, lw=1.6))
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="center", color="white", fontsize=9, weight="bold")
    ax.text(x + 0.08, y + h - 0.45, body, ha="left", va="top", color=INK, fontsize=7.4, linespacing=1.45)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=MUTED, lw=1.3))


fig, ax = plt.subplots(figsize=(10, 3.6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 3.6)
ax.axis("off")
box(ax, 0.05, 1.25, 2.0, 2.25, "Training data",
    "GenImage: Stable Diff. 1.4\n10k fake + 10k real ImageNet\n\nevery image normalised:\nresize 256, center crop,\nJPEG q95 (removes the\nPNG-vs-JPEG shortcut)", BLUE)
box(ax, 2.45, 1.25, 2.55, 2.25, "Detectors",
    "ResNet-50, fine-tuned end to end\nCLIP ViT-L/14, frozen + linear\nDINOv2 ViT-L/14, frozen + linear\nCLIP + DINOv2 fused, linear\n\neach with / without blur+JPEG\naugmentation", ORANGE)
box(ax, 5.4, 1.25, 2.35, 2.25, "Test generators (unseen)",
    "same family: SD 1.5, Wukong\nGenImage: Midjourney v5, ADM,\nGLIDE, VQDM, BigGAN\nnew, sampled by us:\nSDXL-Turbo, Sana, FLUX.1\n(1k fake + 1k real each)", AQUA)
box(ax, 8.15, 1.25, 1.8, 2.25, "Evaluation",
    "AUC, AP, accuracy\nper generator\n\nunder JPEG 90-30,\n0.5x resize, blur", VIOLET)
for a, b in [((2.05, 2.4), (2.45, 2.4)), ((5.0, 2.4), (5.4, 2.4)), ((7.75, 2.4), (8.15, 2.4))]:
    arrow(ax, a, b)
ax.text(0.05, 0.85, "Question 1: how far does accuracy drop on generators never seen in training, especially 2024-25 models?",
        fontsize=8, color=INK)
ax.text(0.05, 0.5, "Question 2: which pretrained features transfer best?    Question 3: how much survives everyday JPEG / resizing?",
        fontsize=8, color=INK)
ax.text(0.05, 0.15, "Control: does the detector learn the generator, or just the file format? (raw-file ablation)", fontsize=8, color=MUTED)
fig.savefig("figures_static/pipeline.png", dpi=300, bbox_inches="tight")
fig.savefig("figures_static/pipeline.pdf", bbox_inches="tight")

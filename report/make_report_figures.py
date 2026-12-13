#!/usr/bin/env python
"""Paper versions of the figures (no in-plot titles; captions live in the LaTeX).

    python report/make_report_figures.py      # run from the repository root
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_figures as mf  # noqa: E402

OUT = ROOT / "report" / "figs"


def no_titles():
    plt.Axes.set_title = lambda self, *a, **k: None


def fig_jpeg_two_panel(df):
    groups = {"(a) same family: SD 1.5, Wukong, SDXL-Turbo": ["sd15", "wukong", "sdxl_turbo"],
              "(b) 5 unseen GenImage generators": ["midjourney", "adm", "glide", "vqdm", "biggan"]}
    d = df[df.distortion.isin(mf.JPEG_Q) & ~df.detector.str.endswith("_raw")].copy()
    d["q"] = d.distortion.map(mf.JPEG_Q)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, (name, gens) in zip(axes, groups.items()):
        x = d[d.test_gen.isin(gens)]
        for k, det in enumerate(mf.DET_ORDER):
            for tr, ls in (("clean", "-"), ("aug", "--")):
                g = x[(x.detector == det) & (x.train == tr)].groupby("q").auc.mean().sort_index(ascending=False)
                ax.plot(g.index, g.values, ls=ls, color=mf.SERIES[k], marker="o", ms=3, lw=1.6,
                        label=mf.DET_LABEL[det] + (" + aug" if tr == "aug" else ""))
        ax.invert_xaxis()
        ax.set_xticks(sorted(mf.JPEG_Q.values()), ["30", "50", "75", "90", "none"])
        ax.set_xlabel("JPEG quality at test time")
        ax.set_ylim(0.6, 1.0)
        ax.text(0.0, 1.03, name, transform=ax.transAxes, fontsize=8.5, color=mf.INK)
    axes[0].set_ylabel("mean ROC-AUC")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.2))
    mf.save(fig, OUT, "jpeg_two_panel")


def main():
    mf.style()
    no_titles()
    df = mf.load_results(ROOT / "results")
    mf.fig_heatmap(df, OUT, "auc")
    mf.fig_shortcut(df, OUT)
    fig_jpeg_two_panel(df)


if __name__ == "__main__":
    main()

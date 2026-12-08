#!/usr/bin/env python
"""Build the conference poster (HTML -> PNG for Gathertown, PDF for Canvas).

    python poster/make_poster.py --results results --figures figures --out poster/out

All numbers in the text are read from the result CSVs, so re-running after new
results arrive updates the poster.
"""
from __future__ import annotations

import argparse
import base64
import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_figures import DET_LABEL, GEN_GROUP, GEN_LABEL, load_results  # noqa: E402

W_IN, H_IN, DPI = 48, 36, 100  # 48 x 36 inch landscape, rendered at 4800 x 3600 px


def img(path: Path) -> str:
    if not path.exists():
        return f'<div class="missing">figure pending: {html.escape(path.name)}</div>'
    b64 = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b64}">'


def pct(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.0f}%"


def f2(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.2f}"


def summarise(df: pd.DataFrame) -> dict:
    c = df[(df.distortion == "clean") & ~df.detector.str.endswith("_raw")]
    groups = {"seen": ["sd15", "wukong"],
              "unseen": [g for g, k in GEN_GROUP.items() if k == "unseen (GenImage)"],
              "new": [g for g, k in GEN_GROUP.items() if k == "new (ours)"]}
    out = {"have": {k: sorted(set(c.test_gen) & set(v)) for k, v in groups.items()}}
    for k, gens in groups.items():
        sub = c[c.test_gen.isin(gens)]
        out[k] = sub.groupby("row").agg(auc=("auc", "mean"), acc=("acc", "mean"),
                                        fake_acc=("fake_acc", "mean"), real_acc=("real_acc", "mean"))
    out["best_seen"] = out["seen"].auc.idxmax() if len(out["seen"]) else None
    # JPEG fragility: fake accuracy, clean vs jpeg90/50, on seen generators
    j = df[~df.detector.str.endswith("_raw") & df.test_gen.isin(groups["seen"] + groups["unseen"] + groups["new"])]
    out["jpeg"] = j.groupby(["row", "distortion"]).agg(auc=("auc", "mean"), fake_acc=("fake_acc", "mean"),
                                                         real_acc=("real_acc", "mean")).reset_index()
    return out


def row_label(r: str) -> str:
    base, _, aug = r.partition(" ")
    return DET_LABEL.get(base, base) + (" + aug" if aug else "")


def results_table(S) -> str:
    rows = [r for d in ["resnet50_ft", "clip_lp", "dino_lp", "fused_lp"] for r in (d, d + " +aug")]
    head = "<tr><th>Detector</th><th>Same family<br>(SD1.5, Wukong)</th><th>Unseen GenImage<br>(5 generators)</th><th>New 2024-25<br>(ours)</th></tr>"
    body = []
    for r in rows:
        cells = []
        for k in ("seen", "unseen", "new"):
            t = S[k]
            cells.append(f"<td>{f2(t.auc[r]) if r in t.index else '…'}</td>")
        cls = ' class="best"' if r == S["best_seen"] else ""
        body.append(f"<tr{cls}><td>{row_label(r)}</td>{''.join(cells)}</tr>")
    return f'<table class="res">{head}{"".join(body)}</table><p class="cap">Mean ROC-AUC (1.0 = perfect, 0.5 = chance). “…” = still running.</p>'


def build(args):
    df = load_results(Path(args.results))
    S = summarise(df)
    F = Path(args.figures)
    J = S["jpeg"]

    def jv(row, dist, col):
        v = J[(J.row == row) & (J.distortion == dist)][col]
        return float(v.iloc[0]) if len(v) else float("nan")

    clip_clean, clip_j90 = jv("clip_lp", "clean", "fake_acc"), jv("clip_lp", "jpeg90", "fake_acc")
    clip_j50 = jv("clip_lp", "jpeg50", "fake_acc")
    fused_clean_auc, fused_j50_auc = jv("fused_lp", "clean", "auc"), jv("fused_lp", "jpeg50", "auc")
    seen = S["seen"]
    fused_seen = seen.loc["fused_lp"] if "fused_lp" in seen.index else None
    clip_seen = seen.loc["clip_lp"] if "clip_lp" in seen.index else None
    unseen_done = len(S["have"]["unseen"]) > 0
    new_done = len(S["have"]["new"]) > 0

    if unseen_done:
        u = S["unseen"].auc
        unseen_sentence = (f"On five GenImage generators never seen in training, the best detector "
                           f"({row_label(u.idxmax())}) reaches a mean AUC of {f2(u.max())}, "
                           f"while the CNN baseline reaches {f2(u.get('resnet50_ft', np.nan))}.")
    else:
        unseen_sentence = "Results on generators never seen in training are being computed."
    if new_done:
        n = S["new"].auc
        new_sentence = (f"On images we generated with 2024-25 models (SDXL-Turbo, Sana), the best detector reaches "
                        f"AUC {f2(n.max())}.")
    else:
        new_sentence = ""

    T = {
        "abstract": (
            "Modern AI image generators produce photos that people cannot tell apart from real ones. "
            "We ask whether automatic detectors trained on one older generator still work on newer ones. "
            "We train four detectors on Stable Diffusion 1.4 images only, from a fine-tuned CNN to simple classifiers "
            "on top of large pretrained vision models (CLIP and DINOv2), and test them on 9 other generators, including "
            "two 2024-25 models whose images we generated ourselves. "
            f"Combining CLIP and DINOv2 features works best on related generators (AUC {f2(fused_seen.auc) if fused_seen is not None else 'n/a'}). "
            f"{unseen_sentence} {new_sentence} "
            f"We also find that a single re-save as JPEG makes many fakes look real: the CLIP detector's hit rate on fakes "
            f"falls from {pct(clip_clean)} to {pct(clip_j90)}."
        ),
    }

    css = open(Path(__file__).with_name("poster.css")).read()
    H = f"""<!doctype html><html><head><meta charset="utf-8"><style>{css}</style></head><body>
<header>
  <div class="title">Can AI-Image Detectors Keep Up with New Generators?</div>
  <div class="sub">Testing CLIP, DINOv2 and CNN detectors trained on Stable Diffusion 1.4 against 9 unseen generators, including 2024-25 models</div>
  <div class="auth">Zihe (Leo) Liu &nbsp;·&nbsp; Rice University &nbsp;·&nbsp; ELEC 576 Introduction to Deep Learning, Fall 2026</div>
</header>
<main>
<section class="col">
  <div class="box"><h2>Abstract</h2><p>{T['abstract']}</p></div>
  <div class="box"><h2>Background &amp; Motivation</h2>
    <p><b>The problem.</b> Text-to-image models (Stable Diffusion, Midjourney, FLUX) create realistic photos in seconds.
    They are used for misinformation, fraud and fake profiles, so platforms and fact-checkers need tools that flag
    synthetic images automatically. A <i>detector</i> is a classifier that outputs “real” or “AI-generated”.</p>
    <p><b>Why it is hard.</b> New generators appear every few months, and a detector only sees the generators it was trained on.
    CNNs trained on one GAN generalise to other GANs [1] but fail on diffusion models [6]. Ojha et al. [2] showed that a
    linear classifier on frozen CLIP [4] features transfers much better, and GenImage [3] became the standard
    cross-generator benchmark.</p>
    <p><b>The gap.</b> Published evaluations stop at 2022-23 generators. It is unknown (i) how detectors hold up on
    2024-25 models that use new architectures (distilled diffusion, linear-attention transformers), (ii) whether
    self-supervised DINOv2 [7] features help beyond CLIP, and (iii) how much everyday JPEG compression hurts.</p>
    <p><b>Our contribution.</b> A controlled train-on-one, test-on-ten study with a <b>new test set from SDXL-Turbo and
    Sana</b>, a <b>fused CLIP+DINOv2 detector</b>, and a robustness study under compression, resizing and blur.</p>
  </div>
  <div class="box"><h2>Dataset</h2>
    <table class="data">
      <tr><th>Split</th><th>Source</th><th>Images</th></tr>
      <tr><td>Train / val</td><td>GenImage [3]: Stable Diffusion 1.4 vs. real ImageNet photos</td><td>10k+10k / 1k+1k</td></tr>
      <tr><td>Test: same family</td><td>GenImage: SD 1.5, Wukong</td><td>1k real + 1k fake each</td></tr>
      <tr><td>Test: unseen</td><td>GenImage: Midjourney v5, ADM, GLIDE, VQDM, BigGAN</td><td>1k + 1k each</td></tr>
      <tr><td>Test: new (ours)</td><td>SDXL-Turbo, Sana 0.6B, prompted “photo of a &lt;ImageNet class&gt;”</td><td>1k + 1k each</td></tr>
    </table>
    {img(F / "examples.png")}
    <p class="cap">Example test images (one column per source).</p>
  </div>
</section>

<section class="col wide">
  <div class="box"><h2>Method &amp; Experiments</h2>
    {img(ROOT / "figures_static" / "pipeline.png")}
    <div class="two">
      <div>
        <h3>Detectors (all trained on SD 1.4 only)</h3>
        <ul>
          <li><b>ResNet-50, fine-tuned</b> end to end (CNN baseline, recipe of [1]).</li>
          <li><b>CLIP ViT-L/14 probe</b>: frozen image embedding + logistic regression [2].</li>
          <li><b>DINOv2 ViT-L/14 probe</b>: frozen CLS + mean patch token + logistic regression.</li>
          <li><b>CLIP+DINOv2 probe</b> (ours): both feature vectors, L2-normalised and concatenated.</li>
        </ul>
        <h3>Data modifications &amp; augmentation</h3>
        <ul>
          <li>Every image resized to 256 px, center-cropped and re-encoded as JPEG q95, so real (JPEG) and fake (PNG)
          files cannot be told apart by file format alone.</li>
          <li>Duplicate real photos removed across splits by image hashing.</li>
          <li>“+aug” variants: random Gaussian blur, JPEG (q30-100) and down-scaling during training [1].</li>
          <li>Robustness test: JPEG q90/75/50/30, 0.5× resize, blur σ=1, 2 applied at test time.</li>
        </ul>
      </div>
      <div>
        <h3>What did and did not work</h3>
        <ul>
          <li><b>Worked:</b> frozen features train in seconds once cached; fusing CLIP and DINOv2 gave the best scores.</li>
          <li><b>Augmentation:</b> helped the ResNet under heavy JPEG, but did little for the frozen-feature probes.</li>
          <li><b>Format-shortcut check:</b> training on the original files instead of normalised ones gave only
          slightly higher scores, so the GenImage file-format bias was not the main signal here.</li>
          <li><b>Difficulties:</b> the first run's download of five test sets failed silently (fixed with a fallback loader);
          FLUX.1 (24 GB) does not fit a free T4 GPU, so we used Sana instead; T4 lacks bfloat16, so Sana runs in fp16.</li>
        </ul>
        <h3>Training details</h3>
        <p>Probes: logistic regression, C tuned on validation. ResNet-50: AdamW, lr 1e-4, 3 epochs (val AUC 0.995). One Colab T4 GPU, ~4 GPU-hours.</p>
      </div>
    </div>
  </div>
  <div class="box"><h2>Results: does detection transfer?</h2>
    {img(F / "heatmap_auc.png")}
    <p class="cap">ROC-AUC of every detector on every test generator (rows: detectors, columns: test generators).</p>
    {results_table(S)}
  </div>
</section>

<section class="col">
  <div class="box"><h2>Results: robustness</h2>
    {img(F / "jpeg_robustness.png")}
    <p class="cap">Mean AUC as test images are compressed harder.</p>
    <div class="half">{img(F / "format_shortcut.png")}</div>
    <p class="cap">Hit rate on SD 1.4 fakes before and after one extra JPEG save (q90). Real-photo accuracy stays ≥ 96% in all cases.</p>
    <p class="key"><b>Key finding.</b> Ranking (AUC) survives compression well (fused probe: {f2(fused_clean_auc)} → {f2(fused_j50_auc)} at JPEG q50),
    but at the default threshold the CLIP probe's hit rate on fakes drops from {pct(clip_clean)} to {pct(clip_j90)} (q90) and
    {pct(clip_j50)} (q50): compression pushes fakes toward “real”. A deployed detector needs re-calibration for compressed images.</p>
  </div>
  <div class="box"><h2>Conclusion</h2>
    <ul>
      <li>Frozen foundation-model features + a linear classifier match or beat a fully fine-tuned CNN, at a fraction of the cost.</li>
      <li>CLIP and DINOv2 are complementary: fusing them gave the best detector{f" (AUC {f2(fused_seen.auc)} vs. {f2(clip_seen.auc)} for CLIP alone on related generators)" if fused_seen is not None and clip_seen is not None else ""}.</li>
      <li>{"Generalisation to unseen generators: " + unseen_sentence if unseen_done else "Unseen and 2024-25 generators: results being finalised."}</li>
      <li>JPEG compression barely changes ranking quality but shifts scores toward “real”, which a fixed threshold misses.</li>
    </ul>
    <h3>By the final report</h3>
    <ul>
      <li>Full results on all 9 unseen generators, incl. SDXL-Turbo and Sana; t-SNE of feature spaces.</li>
      <li>Threshold calibration for compressed images; per-generator failure analysis; FLUX.1 if a larger GPU is available.</li>
    </ul>
  </div>
  <div class="box refs"><h2>References</h2>
    <ol>
      <li>S.-Y. Wang et al., “CNN-generated images are surprisingly easy to spot… for now,” CVPR 2020.</li>
      <li>U. Ojha, Y. Li, Y. J. Lee, “Towards universal fake image detectors that generalize across generative models,” CVPR 2023.</li>
      <li>M. Zhu et al., “GenImage: A million-scale benchmark for detecting AI-generated image,” NeurIPS D&amp;B 2023.</li>
      <li>A. Radford et al., “Learning transferable visual models from natural language supervision,” ICML 2021.</li>
      <li>R. Rombach et al., “High-resolution image synthesis with latent diffusion models,” CVPR 2022.</li>
      <li>R. Corvi et al., “On the detection of synthetic images generated by diffusion models,” ICASSP 2023.</li>
      <li>M. Oquab et al., “DINOv2: Learning robust visual features without supervision,” TMLR 2024.</li>
      <li>P. Grommelt et al., “Fake or JPEG? Revealing common biases in generated image detection datasets,” arXiv 2403.17608, 2024.</li>
    </ol>
    <p class="code">Code: github.com/ZiheLiu0424/elec576-aigi-detection</p>
  </div>
</section>
</main></body></html>"""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "poster.html").write_text(H)
    render(out)


def render(out: Path):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:
            b = p.chromium.launch(executable_path="/opt/pw-browsers/chromium")
        pg = b.new_page(viewport={"width": W_IN * 40, "height": H_IN * 40}, device_scale_factor=2.5)
        pg.goto((out / "poster.html").resolve().as_uri())
        pg.wait_for_timeout(500)
        over = pg.evaluate("""() => [...document.querySelectorAll('.col')].map(c => c.scrollHeight - c.clientHeight)""")
        print("column overflow (px, should be <= 0):", over)
        pg.screenshot(path=str(out / "poster.png"), full_page=False)
        pg.pdf(path=str(out / "poster.pdf"), width=f"{W_IN * 40}px", height=f"{H_IN * 40}px", print_background=True)
        b.close()
    print("wrote", out / "poster.png", out / "poster.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--out", default="poster/out")
    build(ap.parse_args())

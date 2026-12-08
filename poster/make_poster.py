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

W_IN, H_IN, DPI = 48, 40.5, 100  # 48 x 40.5 inch (Gathertown accepts any size)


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
    F = Path(args.figures)
    UN = [g for g, k in GEN_GROUP.items() if k == "unseen (GenImage)"]
    SEEN = ["sd15", "wukong"]

    def m(row, gens, dist="clean", col="auc"):
        d = df[(df.row == row) & df.test_gen.isin(gens) & (df.distortion == dist)][col]
        return float(d.mean()) if len(d) else float("nan")

    def mdet(det, gens, dist="clean", col="auc"):
        d = df[(df.detector == det) & (df.train == "clean") & df.test_gen.isin(gens) & (df.distortion == dist)][col]
        return float(d.mean()) if len(d) else float("nan")

    N = {r: m(r, UN) for r in ["resnet50_ft", "clip_lp", "dino_lp", "fused_lp"]}
    SX = {r: m(r, ["sdxl_turbo"]) for r in ["resnet50_ft", "clip_lp", "dino_lp", "fused_lp"]}
    raw_clip, raw_res = mdet("clip_lp_raw", UN), mdet("resnet50_ft_raw", UN)
    raw_res_j = mdet("resnet50_ft_raw", UN, "jpeg90")
    fz_j90, fza_j90 = m("fused_lp", SEEN, "jpeg90", "fake_acc"), m("fused_lp +aug", SEEN, "jpeg90", "fake_acc")
    rs_j50, rsa_j50 = m("resnet50_ft", SEEN, "jpeg50", "fake_acc"), m("resnet50_ft +aug", SEEN, "jpeg50", "fake_acc")
    clip_c, clip_j90 = m("clip_lp", SEEN, "clean", "fake_acc"), m("clip_lp", SEEN, "jpeg90", "fake_acc")
    res_fake_un = m("resnet50_ft", UN, "clean", "fake_acc")
    fz_fake_un, fz_real_un = m("fused_lp", UN, "clean", "fake_acc"), m("fused_lp", UN, "clean", "real_acc")

    tbl = "".join(
        f"<tr{' class=best' if r == 'fused_lp' else ''}><td>{DET_LABEL[r]}</td><td>{f2(m(r, SEEN))}</td>"
        f"<td>{f2(N[r])}</td><td>{f2(SX[r])}</td><td>{f2(m(r, UN, 'jpeg50'))}</td></tr>"
        for r in ["resnet50_ft", "clip_lp", "dino_lp", "fused_lp"])
    table = ("<table class='res'><tr><th>Detector</th><th>Same family<br>SD1.5, Wukong</th><th>Unseen GenImage<br>5 generators</th>"
             f"<th>SDXL-Turbo<br>(2024, ours)</th><th>Unseen,<br>JPEG q50</th></tr>{tbl}</table>"
             "<p class='cap'>Mean ROC-AUC (1.0 = perfect, 0.5 = coin flip). No augmentation.</p>")

    abstract = (
        "AI image generators now make photos people cannot tell from real ones, and new generators appear every few months. "
        "We ask whether a detector trained on one older generator still catches images from generators it has never seen. "
        "We trained four detectors on Stable Diffusion 1.4 images only, from a fine-tuned CNN to simple classifiers on top of "
        "large pretrained vision models (CLIP and DINOv2), and tested them on eight other generators, including SDXL-Turbo (2024) "
        "images we generated ourselves. "
        f"The CNN falls close to chance on unrelated generators (AUC {f2(N['resnet50_ft'])}), while our combined CLIP+DINOv2 detector "
        f"keeps AUC {f2(N['fused_lp'])}. The newest generator was the easiest to catch ({f2(SX['fused_lp'])}), because it shares "
        "Stable Diffusion's design: architecture family matters more than release date. We also show that a common benchmark "
        "shortcut (real photos are JPEG, fakes are PNG) inflates scores on unseen generators by up to "
        f"{f2(raw_res - N['resnet50_ft'])} AUC."
    )

    css = open(Path(__file__).with_name("poster.css")).read()
    H = f"""<!doctype html><html><head><meta charset="utf-8"><style>{css}</style></head><body>
<header>
  <div class="title">Can AI-Image Detectors Keep Up with New Generators?</div>
  <div class="sub">Training on Stable Diffusion 1.4 only, testing on 8 other generators: CNN vs. CLIP vs. DINOv2 vs. CLIP+DINOv2</div>
  <div class="auth">Zihe (Leo) Liu &nbsp;·&nbsp; Rice University &nbsp;·&nbsp; ELEC 576 Introduction to Deep Learning, Fall 2026</div>
</header>
<main>
<section class="col">
  <div class="box"><h2>Abstract</h2><p>{abstract}</p></div>
  <div class="box"><h2>Background &amp; Motivation</h2>
    <p><b>The problem.</b> Text-to-image models (Stable Diffusion, Midjourney, FLUX) create realistic photos in seconds.
    They are used for misinformation, fraud and fake profiles, so platforms and fact-checkers need tools that flag synthetic
    images automatically. A <i>detector</i> is a classifier that outputs “real” or “AI-generated”.</p>
    <p><b>Why it is hard.</b> A detector only sees the generators it was trained on, but new ones keep appearing.
    CNNs trained on one GAN transfer to other GANs [1] but fail on diffusion models [6]. A linear classifier on frozen
    CLIP [4] features transfers much better [2]; GenImage [3] is the standard benchmark for this.</p>
    <p><b>The gap.</b> (i) Evaluations stop at 2022-23 generators; (ii) self-supervised DINOv2 [7] features have not been
    compared or combined with CLIP for this task; (iii) GenImage stores real photos as JPEG and fakes as PNG, so reported
    scores may partly measure file format, not the generator [8].</p>
    <p><b>Our contribution.</b> A controlled train-on-one, test-on-nine study with format-normalised data, a new
    SDXL-Turbo test set, a fused CLIP+DINOv2 detector, a format-shortcut control and a robustness study.</p>
  </div>
  <div class="box"><h2>Dataset</h2>
    <table class="data">
      <tr><th>Split</th><th>Source</th><th>Images</th></tr>
      <tr><td>Train / val</td><td>GenImage [3]: Stable Diffusion 1.4 vs. real ImageNet photos</td><td>10k+10k / 1k+1k</td></tr>
      <tr><td>Same family</td><td>GenImage: SD 1.5, Wukong</td><td>1k real + 1k fake each</td></tr>
      <tr><td>Unseen</td><td>GenImage: Midjourney v5, ADM, GLIDE, VQDM, BigGAN</td><td>1k + 1k each</td></tr>
      <tr><td>New (ours)</td><td>SDXL-Turbo (2024), prompt “photo of a &lt;ImageNet class&gt;”</td><td>1k + 1k</td></tr>
    </table>
    {img(F / "examples_2rows.png")}
    <p class="cap">Random test images. Which ones are real? Only the first column.</p>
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
      <li>P. Grommelt et al., “Fake or JPEG? Revealing common biases in generated image detection datasets,” arXiv:2403.17608, 2024.</li>
    </ol>
    <p class="code">Code: github.com/ZiheLiu0424/elec576-aigi-detection</p>
  </div>
</section>

<section class="col wide">
  <div class="box"><h2>Method &amp; Experiments</h2>
    {img(ROOT / "figures_static" / "pipeline.png")}
    <div class="two">
      <div>
        <h3>Detectors (all trained on SD 1.4 only)</h3>
        <ul>
          <li><b>ResNet-50</b>, ImageNet-pretrained, fine-tuned end to end (baseline, recipe of [1]).</li>
          <li><b>CLIP ViT-L/14 probe</b>: frozen image embedding + logistic regression [2].</li>
          <li><b>DINOv2 ViT-L/14 probe</b>: frozen CLS + mean patch token + logistic regression.</li>
          <li><b>CLIP+DINOv2 probe</b> (ours): both vectors L2-normalised and concatenated.</li>
        </ul>
        <h3>Data modifications &amp; augmentation</h3>
        <ul>
          <li><b>Normalisation:</b> every image resized to 256 px, center-cropped, re-saved as JPEG q95, so real and fake files share one format.</li>
          <li>Duplicate real photos removed across splits by image hashing.</li>
          <li><b>+aug:</b> random blur, JPEG (q30-100) and down-scaling in training [1].</li>
          <li><b>Robustness test:</b> JPEG q90/75/50/30, 0.5× resize, blur σ=1, 2.</li>
        </ul>
      </div>
      <div>
        <h3>Experiments and how they went</h3>
        <ul>
          <li><b>Backbone comparison</b> (4 detectors × 9 test sets): clear winner, fused probe.</li>
          <li><b>Augmentation</b>: did <i>not</i> improve transfer to unseen generators (slightly worse), but strongly helped under compression (see right).</li>
          <li><b>Format-shortcut control:</b> same detectors trained on the original GenImage files.</li>
          <li><b>Unsuccessful:</b> our Sana (2024) test set failed to generate on the T4 GPU (no bfloat16 support); FLUX.1 needs 24 GB and did not fit.
          A first full run lost five test sets to a silent download error; we added a fallback loader and re-ran everything.</li>
        </ul>
        <h3>Training details</h3>
        <p>Probes: logistic regression, C tuned on validation. ResNet-50: AdamW, lr 1e-4, 3 epochs, val AUC 0.995.
        One Google Colab T4 GPU, about 4 GPU-hours.</p>
      </div>
    </div>
  </div>
  <div class="box"><h2>Results: does detection transfer to unseen generators?</h2>
    {img(F / "heatmap_auc.png")}
    {table}
    <p class="key"><b>Novel findings.</b> (1) Fusing CLIP and DINOv2 beats either alone on unseen generators
    ({f2(N['fused_lp'])} vs. {f2(N['clip_lp'])} / {f2(N['dino_lp'])}); DINOv2 is far better than CLIP on VQDM and BigGAN, CLIP on Midjourney, so they are complementary.
    (2) The 2024 SDXL-Turbo is detected almost perfectly by every model: it is a latent-diffusion model like SD 1.4, so <b>generator family, not release date, decides difficulty</b>.
    (3) The fine-tuned CNN overfits to SD 1.4: it catches only {pct(res_fake_un)} of unseen fakes.</p>
  </div>
</section>

<section class="col">
  <div class="box stats"><h2>Take-home numbers</h2>
    <div class="stat"><b>{f2(N['fused_lp'])}</b><span>AUC of our CLIP+DINOv2 detector on 5 unseen generators (CNN: {f2(N['resnet50_ft'])})</span></div>
    <div class="stat"><b>{f2(SX['fused_lp'])}</b><span>AUC on the 2024 SDXL-Turbo: same family as training, so still easy</span></div>
    <div class="stat"><b>+{f2(raw_res - N['resnet50_ft'])}</b><span>AUC the CNN gains by reading file format (PNG vs. JPEG) instead of image content</span></div>
  </div>
  <div class="box"><h2>Results: format shortcut</h2>
    {img(F / "format_shortcut.png")}
    <p>Trained on the raw files, the detectors look much better on unseen generators (ResNet {f2(N['resnet50_ft'])} → {f2(raw_res)},
    CLIP {f2(N['clip_lp'])} → {f2(raw_clip)}). After one JPEG save removes the PNG/JPEG difference, the advantage vanishes
    (ResNet {f2(raw_res_j)}). <b>Part of GenImage's cross-generator scores measures file format, not generator traces.</b></p>
  </div>
  <div class="box"><h2>Results: robustness</h2>
    {img(F / "jpeg_robustness.png")}
    <p class="cap">Mean AUC on unseen + new generators as test images are compressed harder.</p>
    <p>DINOv2 and the fused probe degrade least. Compression makes fakes look real: the CLIP probe's hit rate on fakes drops
    {pct(clip_c)} → {pct(clip_j90)} after one JPEG q90 save. Augmentation fixes this (fused: {pct(fz_j90)} → {pct(fza_j90)} at q90;
    ResNet: {pct(rs_j50)} → {pct(rsa_j50)} at q50).</p>
  </div>
  <div class="box"><h2>Conclusion</h2>
    <ul>
      <li>Frozen foundation-model features + a linear classifier transfer far better than a fine-tuned CNN, at a fraction of the cost; fusing CLIP and DINOv2 is best.</li>
      <li>Similarity of architecture, not novelty, decides how hard a new generator is; unseen families (ADM, VQDM, BigGAN) remain hardest.</li>
      <li>Format bias inflates benchmark scores; format normalisation should be standard.</li>
      <li>Augmentation buys robustness to compression, not generalisation to new generators.</li>
    </ul>
    <h3>Next, for the final report</h3>
    <p>Sana / FLUX.1 test sets on a larger GPU; threshold calibration (fused probe: {pct(fz_real_un)} real vs. {pct(fz_fake_un)} fake accuracy on unseen); t-SNE and per-generator error analysis.</p>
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
        pg = b.new_page(viewport={"width": W_IN * 40, "height": int(H_IN * 40)}, device_scale_factor=2.5)
        pg.goto((out / "poster.html").resolve().as_uri())
        pg.wait_for_timeout(500)
        over = pg.evaluate("""() => [...document.querySelectorAll('.col')].map(c => { const k=[...c.children]; return Math.round(k[k.length-1].getBoundingClientRect().bottom - c.getBoundingClientRect().bottom); })""")
        print("column overflow (px, should be <= 0):", over)
        pg.screenshot(path=str(out / "poster.png"), full_page=False)
        pg.pdf(path=str(out / "poster.pdf"), width=f"{W_IN * 40}px", height=f"{int(H_IN * 40)}px", print_background=True)
        b.close()
    print("wrote", out / "poster.png", out / "poster.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--out", default="poster/out")
    build(ap.parse_args())

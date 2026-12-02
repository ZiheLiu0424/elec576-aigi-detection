# Detecting AI-generated images from next-generation generators

ELEC576 (Rice University, Fall 2026) final project. Zihe (Leo) Liu.

Fake-image detectors are trained on generators that are already a few years old. This
project measures how well they transfer to generators they have never seen, including
2024-25 models that no public benchmark covers, and which frozen pretrained features
(CLIP vs. DINOv2 vs. a fine-tuned CNN) transfer best.

## Protocol

* **Train** on one generator only: Stable Diffusion v1.4 from GenImage [Zhu et al., NeurIPS 2023]
  (10k real ImageNet photos + 10k fakes, 1k + 1k validation).
* **Test** (1k real + 1k fake each, never seen in training):
  * same family: SD v1.4 (held out), SD v1.5, Wukong
  * other GenImage generators: Midjourney v5, ADM, GLIDE, VQDM, BigGAN
  * **new generators we sampled ourselves**: SDXL-Turbo, Sana 0.6B (and FLUX.1-schnell on a large GPU),
    prompted with "photo of a &lt;ImageNet class&gt;" exactly like GenImage, and paired with held-out real photos.
* **Detectors**
  * `resnet50_ft`: ImageNet ResNet-50 fine-tuned end to end (Wang et al., CVPR 2020 recipe)
  * `clip_lp`: logistic regression on frozen CLIP ViT-L/14 image embeddings (Ojha et al., CVPR 2023)
  * `dino_lp`: logistic regression on frozen DINOv2 ViT-L/14 features (CLS + mean patch token)
  * `fused_lp`: logistic regression on concatenated, L2-normalised CLIP + DINOv2 features
  * each trained without and with blur / JPEG / resize augmentation (`+aug`)
* **Robustness**: every test set is also evaluated after JPEG q90/75/50/30, 0.5x resize, and Gaussian blur.
* **Format-shortcut control**: in GenImage, real photos are JPEGs of varying size while fakes are
  512x512 PNGs, so a detector can score well by recognising the file format instead of the
  generator (Grommelt et al., 2024). Every image is therefore resized to 256, center-cropped and
  re-encoded as JPEG q95 before any model sees it (`aigi.common.normalize_image`). The ablation
  `*_raw` trains on the original files to show the size of this shortcut.
* Duplicate real photos across GenImage folders are removed by hashing, so no real test photo
  appears in training.

## Layout

```
aigi/common.py           normalisation, distortions, augmentation, metrics
aigi/backbones.py        frozen CLIP / DINOv2 feature extractors
scripts/prepare_data.py  stream a balanced GenImage subset from the Hugging Face Hub
scripts/generate.py      sample the new-generator test set with diffusers
scripts/extract_features.py  cache frozen features for every split x distortion
scripts/train_probes.py  linear probes  -> results/probes.csv
scripts/train_resnet.py  ResNet-50 baseline -> results/resnet.csv
scripts/make_figures.py  all figures and tables -> figures/
configs/data.yaml        which generators / how many images
notebooks/run_colab.ipynb  one-click run on Google Colab
run_all.sh               the same pipeline as a shell script
```

## Running

On Colab: open `notebooks/run_colab.ipynb` ([open in Colab](https://colab.research.google.com/github/ZiheLiu0424/elec576-aigi-detection/blob/main/notebooks/run_colab.ipynb)), choose a GPU runtime, run all cells.
Locally (CUDA or Apple MPS):

```bash
pip install -r requirements.txt
bash run_all.sh sdxl_turbo sana          # add flux_schnell with >= 24 GB GPU memory
```

Every step skips outputs that already exist, so it can be re-run after an interruption.
Offline smoke test without any downloads: use `--backbone toy_r18` and `train_resnet.py --no-pretrained`.

## Data

GenImage is used through the Hugging Face mirror `nebula/GenImage-arrow` (CC BY-NC-SA 4.0,
non-commercial research use). Generated images are produced locally with the public model
weights of SDXL-Turbo, Sana and FLUX.1-schnell.

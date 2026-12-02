#!/usr/bin/env bash
# Full pipeline. Each step skips work that is already on disk, so it is safe to re-run
# after a disconnect.  Usage:  bash run_all.sh [new-generator ...]   (default: sdxl_turbo sana)
set -euo pipefail
cd "$(dirname "$0")"
GENS=("${@:-sdxl_turbo sana}")
GENS=(${GENS[@]})

echo "### 1. download GenImage subset";      python scripts/prepare_data.py build --config configs/data.yaml
for g in "${GENS[@]}"; do
  echo "### 2. generate $g";                 python scripts/generate.py --model "$g" --n 1000
done
python scripts/prepare_data.py build --config configs/data.yaml --pair-only
echo "### 3. frozen features";              python scripts/extract_features.py --backbone clip_l14 dinov2_l14
echo "### 3b. raw-file features (ablation)"; python scripts/extract_features.py --backbone clip_l14 --root data_raw --tag raw --distortions clean jpeg90
echo "### 4. linear probes";                 python scripts/train_probes.py
python scripts/train_probes.py --detectors clip --tag raw --variants clean
echo "### 5. ResNet-50 baseline";            python scripts/train_resnet.py
python scripts/train_resnet.py --aug
python scripts/train_resnet.py --root data_raw --tag raw --distortions clean jpeg90
echo "### 6. figures";                       python scripts/make_figures.py

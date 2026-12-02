"""Shared helpers: image I/O, the debiasing step, distortions, datasets and metrics."""
from __future__ import annotations

import io
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# --------------------------------------------------------------------------- #
# Image normalisation ("debias")
#
# In GenImage the real images are ImageNet JPEGs of varying size while the fake
# images are lossless PNGs of a fixed size (512x512 for SD).  A detector can
# reach ~100% accuracy just by spotting "is this a JPEG?" or "is this 512px?",
# which is a shortcut, not a fake-image detector (Grommelt et al., 2024).
# `normalize_image` removes both cues before any model sees the image: every
# image is resized so its short side is 256, center-cropped to 256x256 and
# re-encoded as JPEG with the same quality, real or fake.
# --------------------------------------------------------------------------- #

def load_rgb(path_or_img) -> Image.Image:
    img = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    return img.convert("RGB")


def resize_short_side(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    s = size / min(w, h)
    return img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)


def center_crop(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def normalize_image(img: Image.Image, size: int = 256, quality: int | None = 95) -> Image.Image:
    img = center_crop(resize_short_side(load_rgb(img), size), size)
    return jpeg(img, quality) if quality else img


# --------------------------------------------------------------------------- #
# Test-time distortions (robustness study) and train-time augmentation
# --------------------------------------------------------------------------- #

DISTORTIONS = {
    "clean": lambda im: im,
    "jpeg90": lambda im: jpeg(im, 90),
    "jpeg75": lambda im: jpeg(im, 75),
    "jpeg50": lambda im: jpeg(im, 50),
    "jpeg30": lambda im: jpeg(im, 30),
    "resize0.5": lambda im: im.resize((im.width // 2, im.height // 2), Image.BICUBIC),
    "blur1": lambda im: im.filter(ImageFilter.GaussianBlur(1.0)),
    "blur2": lambda im: im.filter(ImageFilter.GaussianBlur(2.0)),
}


def random_augment(im: Image.Image, rng: random.Random, p: float = 0.5) -> Image.Image:
    """Blur + JPEG augmentation in the style of Wang et al. (CVPR 2020)."""
    if rng.random() < p:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.0, 2.0)))
    if rng.random() < p:
        im = jpeg(im, rng.randint(30, 100))
    if rng.random() < p * 0.5:
        s = rng.uniform(0.5, 1.0)
        im = im.resize((max(32, int(im.width * s)), max(32, int(im.height * s))), Image.BICUBIC)
    return im


# --------------------------------------------------------------------------- #
# Dataset layout:  data/<split>/<generator>/{real,fake}/*.jpg
#   split in {train, val, test}
# --------------------------------------------------------------------------- #

def list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def gather(root: Path, split: str, generator: str) -> tuple[list[Path], np.ndarray]:
    d = Path(root) / split / generator
    real, fake = list_images(d / "real"), list_images(d / "fake")
    paths = real + fake
    labels = np.array([0] * len(real) + [1] * len(fake), dtype=np.int64)
    return paths, labels


def generators_in(root: Path, split: str) -> list[str]:
    d = Path(root) / split
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def metrics(labels: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict:
    """scores = P(fake). AUC/AP are threshold-free; acc uses `threshold`."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    out = {"n": int(len(labels)), "n_fake": int(labels.sum())}
    pred = (scores >= threshold).astype(int)
    out["acc"] = float((pred == labels).mean())
    if 0 < labels.sum() < len(labels):
        out["auc"] = float(roc_auc_score(labels, scores))
        out["ap"] = float(average_precision_score(labels, scores))
        out["real_acc"] = float((pred[labels == 0] == 0).mean())
        out["fake_acc"] = float((pred[labels == 1] == 1).mean())
    else:  # only one class present (e.g. a fake-only test set)
        out["auc"] = out["ap"] = float("nan")
        out["real_acc" if labels.sum() == 0 else "fake_acc"] = out["acc"]
    return out


def seed_everything(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def append_jsonl(path: Path, rows: list[dict]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

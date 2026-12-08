#!/usr/bin/env python
"""Download a balanced subset of GenImage (and other Hugging Face image sets)
into the folder layout used by the rest of the code:

    data/<split>/<generator>/{real,fake}/<id>.jpg        (normalised, see aigi.common)
    data_raw/<split>/<generator>/{real,fake}/<id>.<ext>  (original bytes, optional)

Everything streams from the Hub, so only the images we keep are downloaded.

    python scripts/prepare_data.py inspect --hf-id nebula/GenImage-arrow
    python scripts/prepare_data.py build --config configs/data.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import yaml
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aigi.common import normalize_image  # noqa: E402

REAL_WORDS = {"0", "real", "nature", "natural", "authentic", "human", "false"}
FAKE_WORDS = {"1", "fake", "ai", "synthetic", "generated", "true"}


def iter_shards(src: dict):
    """Fallback loader: download whole .arrow shards of a `save_to_disk` folder in
    random order and read them locally (works when streaming a config fails)."""
    import random as _r
    from datasets import Dataset
    from huggingface_hub import HfApi, hf_hub_download

    files = [f for f in HfApi().list_repo_files(src["hf_id"], repo_type="dataset")
             if f.startswith(src["data_dir"].rstrip("/") + "/") and f.endswith(".arrow")]
    if not files:
        raise FileNotFoundError(f"no .arrow files under {src['data_dir']}")
    _r.Random(src.get("seed", 0)).shuffle(files)
    for f in files:
        local = hf_hub_download(src["hf_id"], f, repo_type="dataset")
        ds = Dataset.from_file(local).shuffle(seed=src.get("seed", 0))
        for row in ds:
            yield row


def open_stream(src: dict):
    if src.get("loader") == "shards":
        return iter_shards(src)
    from datasets import load_dataset

    kw = {"streaming": True, "split": src.get("split", "train")}
    if src.get("data_files"):
        kw["data_files"] = src["data_files"]
    if src.get("data_dir") and not src.get("hf_config"):
        kw["data_dir"] = src["data_dir"]
    ds = load_dataset(src["hf_id"], src.get("hf_config"), **kw)
    if src.get("shuffle_buffer", 2000):
        ds = ds.shuffle(seed=src.get("seed", 0), buffer_size=src.get("shuffle_buffer", 2000))
    return ds


def find_image_col(row: dict, hint: str | None) -> str:
    if hint and hint != "auto":
        return hint
    for k, v in row.items():
        if isinstance(v, Image.Image) or (isinstance(v, dict) and "bytes" in v):
            return k
    for k in ("image", "img", "jpg", "png", "webp"):
        if k in row:
            return k
    raise KeyError(f"no image column found in {list(row)}")


def find_label_col(row: dict, hint: str | None) -> str | None:
    if hint and hint != "auto":
        return hint
    for k in ("label", "labels", "is_fake", "fake", "target", "class", "cls"):
        if k in row:
            return k
    return None


def to_pil(v) -> tuple[Image.Image, bytes | None, str]:
    if isinstance(v, Image.Image):
        fmt = (v.format or "PNG").lower()
        return v, None, fmt
    if isinstance(v, dict) and v.get("bytes") is not None:
        b = v["bytes"]
        im = Image.open(io.BytesIO(b))
        return im, b, (im.format or "png").lower()
    if isinstance(v, (bytes, bytearray)):
        im = Image.open(io.BytesIO(v))
        return im, bytes(v), (im.format or "png").lower()
    raise TypeError(f"cannot decode image of type {type(v)}")


def label_of(row: dict, src: dict, label_col: str | None) -> str | None:
    if src.get("fixed_label"):
        return src["fixed_label"]
    if label_col is None:
        raise KeyError("no label column; set label_col or fixed_label in the config")
    v = row[label_col]
    if src.get("fake_values") is not None:
        return "fake" if v in src["fake_values"] else "real"
    s = str(v).strip().lower()
    if s in FAKE_WORDS:
        return "fake"
    if s in REAL_WORDS:
        return "real"
    return None


def keep_row(row: dict, flt: dict | None) -> bool:
    if not flt:
        return True
    for k, want in flt.items():
        v = row.get(k)
        if isinstance(want, list):
            if v not in want:
                return False
        elif isinstance(want, str) and isinstance(v, str):
            if want.lower() not in v.lower():
                return False
        elif v != want:
            return False
    return True


def cmd_inspect(args):
    src = {"hf_id": args.hf_id, "hf_config": args.hf_config, "split": args.split,
           "data_dir": args.data_dir, "data_files": args.data_files, "shuffle_buffer": 0}
    if args.list_configs:
        from datasets import get_dataset_config_names
        print("configs:", get_dataset_config_names(args.hf_id))
    ds = open_stream(src)
    print("features:", getattr(ds, "features", None))
    counts = defaultdict(int)
    for i, row in enumerate(itertools.islice(ds, args.n)):
        small = {k: (type(v).__name__ if not isinstance(v, (str, int, float, bool)) else v)
                 for k, v in row.items()}
        if i < 5:
            print(small)
        for k, v in row.items():
            if isinstance(v, (str, int, bool)) and k not in ("text", "prompt", "caption"):
                counts[(k, v)] += 1
    print("\nvalue counts of scalar columns in the first", args.n, "rows:")
    for (k, v), c in sorted(counts.items(), key=lambda x: -x[1])[:40]:
        print(f"  {k}={v!r}: {c}")


def cmd_build(args):
    cfg = yaml.safe_load(open(args.config))
    out = Path(cfg.get("out_dir", "data"))
    raw_out = Path(cfg.get("raw_dir", "data_raw"))
    size, q = cfg.get("size", 256), cfg.get("jpeg_quality", 95)
    only = set(args.only.split(",")) if args.only else None
    # GenImage re-uses ImageNet photos as the "real" half of several generators'
    # folders.  Hash every kept image so no photo lands in two places (e.g. in
    # training and in a test set), which would inflate test scores.
    out.mkdir(parents=True, exist_ok=True)
    hash_file = out / "_hashes.txt"
    seen_hashes = set(hash_file.read_text().split()) if hash_file.exists() else set()
    hash_fh = open(hash_file, "a")
    failed = []

    for src in cfg["sources"]:
        name = src["name"]
        if only and name not in only:
            continue
        # quota[(split, label)] = how many images still needed
        quota = {(sp, lab): n for sp, d in src["take"].items() for lab, n in d.items()}
        have = {}
        for (sp, lab) in quota:
            d = out / sp / name / lab
            d.mkdir(parents=True, exist_ok=True)
            have[(sp, lab)] = len(list(d.glob("*.jpg")))
        need = {k: max(0, quota[k] - have[k]) for k in quota}
        if sum(need.values()) == 0:
            print(f"[{name}] already complete")
            continue
        print(f"[{name}] need {dict(need)} from {src['hf_id']}")
        attempts = [src]
        if src.get("loader") != "shards" and src.get("data_dir"):
            attempts.append({**src, "loader": "shards"})  # fallback: whole .arrow shards
        for att in attempts:
            try:
                fill(att, need, have, out, raw_out, size, q, cfg, seen_hashes, hash_fh)
            except Exception as e:  # one bad source must not stop the others
                print(f"[{name}] ERROR with loader={att.get('loader', 'stream')}: {type(e).__name__}: {e}")
            hash_fh.flush()
            if not any(need.values()):
                break
            print(f"[{name}] still missing {dict(need)}")
        if any(need.values()):
            failed.append(name)

    pair_reals(out, cfg)
    if failed:
        print("\nSOURCES WITH MISSING IMAGES:", ", ".join(failed))


def fill(src, need, have, out, raw_out, size, q, cfg, seen_hashes, hash_fh):
    name = src["name"]
    ds = open_stream(src)
    img_col = lab_col = None
    pbar = tqdm(total=sum(need.values()), desc=f"{name} [{src.get('loader', 'stream')}]")
    seen = 0
    for row in ds:
        seen += 1
        if src.get("max_rows") and seen > src["max_rows"]:
            break
        if img_col is None:
            img_col = find_image_col(row, src.get("image_col"))
            lab_col = find_label_col(row, src.get("label_col"))
            print(f"[{name}] image column={img_col!r} label column={lab_col!r}")
        if not keep_row(row, src.get("filter")):
            continue
        lab = label_of(row, src, lab_col)
        if lab is None:
            continue
        split = next((sp for (sp, l), n in need.items() if l == lab and n > 0), None)
        if split is None:
            if all(n == 0 for n in need.values()):
                break
            continue
        try:
            im, raw_bytes, fmt = to_pil(row[img_col])
            if min(im.size) < cfg.get("min_side", 128):
                continue
            h = hashlib.md5(im.convert("RGB").resize((64, 64)).tobytes()).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            hash_fh.write(h + "\n")
            idx = have[(split, lab)]
            normalize_image(im, size, q).save(out / split / name / lab / f"{idx:06d}.jpg", quality=100)
            if src.get("keep_raw", cfg.get("keep_raw", False)):
                rd = raw_out / split / name / lab
                rd.mkdir(parents=True, exist_ok=True)
                ext = "jpg" if fmt in ("jpeg", "jpg") else fmt
                if raw_bytes is not None:
                    (rd / f"{idx:06d}.{ext}").write_bytes(raw_bytes)
                else:
                    im.save(rd / f"{idx:06d}.{ext}")
        except Exception as e:  # a corrupt image should not kill a long download
            print(f"[{name}] skip: {e}")
            continue
        have[(split, lab)] += 1
        need[(split, lab)] -= 1
        pbar.update(1)
        if all(n == 0 for n in need.values()):
            break
    pbar.close()

def pair_reals(out: Path, cfg: dict):
    """Fake-only test generators (e.g. our SDXL-Turbo / FLUX sets) get real images
    from a held-out pool so that every test folder is balanced."""
    pool_name = cfg.get("real_pool")
    if not pool_name:
        return
    pool = sorted((out / "test" / pool_name / "real").glob("*.jpg"))
    if not pool:
        return
    start = 0
    for gdir in sorted((out / "test").iterdir()):
        if gdir.name == pool_name or not (gdir / "fake").exists():
            continue
        rdir = gdir / "real"
        if not any((gdir / "fake").iterdir()):
            continue
        if rdir.exists() and any(rdir.iterdir()):
            continue
        n = len(list((gdir / "fake").glob("*")))
        rdir.mkdir(exist_ok=True)
        chunk = pool[start:start + n] if start + n <= len(pool) else pool[:n]
        start = (start + n) if start + n <= len(pool) else 0
        for p in chunk:
            (rdir / p.name).write_bytes(p.read_bytes())
        print(f"[pair] test/{gdir.name}: added {len(chunk)} real images from {pool_name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("inspect")
    a.add_argument("--hf-id", required=True)
    a.add_argument("--hf-config")
    a.add_argument("--split", default="train")
    a.add_argument("--data-dir")
    a.add_argument("--data-files")
    a.add_argument("--n", type=int, default=200)
    a.add_argument("--list-configs", action="store_true")
    b = sub.add_parser("build")
    b.add_argument("--config", default="configs/data.yaml")
    b.add_argument("--only", help="comma-separated source names")
    b.add_argument("--pair-only", action="store_true")
    args = ap.parse_args()
    if args.cmd == "inspect":
        cmd_inspect(args)
    elif args.pair_only:
        cfg = yaml.safe_load(open(args.config))
        pair_reals(Path(cfg.get("out_dir", "data")), cfg)
    else:
        cmd_build(args)

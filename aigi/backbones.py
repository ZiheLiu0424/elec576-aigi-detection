"""Frozen pretrained feature extractors (CLIP, DINOv2) used for linear probes."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .common import load_rgb

CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

BACKBONES = {
    # name: (hub id, kind, mean, std)
    "clip_l14": ("openai/clip-vit-large-patch14", "clip", CLIP_MEAN, CLIP_STD),
    "clip_b16": ("openai/clip-vit-base-patch16", "clip", CLIP_MEAN, CLIP_STD),
    "dinov2_l14": ("facebook/dinov2-large", "dino", IMNET_MEAN, IMNET_STD),
    "dinov2_b14": ("facebook/dinov2-base", "dino", IMNET_MEAN, IMNET_STD),
    # offline smoke tests only: randomly initialised ResNet-18, no download
    "toy_r18": (None, "toy", IMNET_MEAN, IMNET_STD),
}


class ImageList(Dataset):
    def __init__(self, paths, labels, pil_fn=None, tensor_tf=None):
        self.paths, self.labels = list(paths), np.asarray(labels)
        self.pil_fn, self.tensor_tf = pil_fn, tensor_tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = load_rgb(self.paths[i])
        if self.pil_fn is not None:
            im = self.pil_fn(im, i)
        return self.tensor_tf(im), int(self.labels[i])


def eval_transform(mean, std, size=224):
    return T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC),
                      T.CenterCrop(size), T.ToTensor(), T.Normalize(mean, std)])


class FeatureExtractor(torch.nn.Module):
    def __init__(self, name: str, device):
        super().__init__()
        hub_id, kind, mean, std = BACKBONES[name]
        self.kind, self.device = kind, device
        if kind == "clip":
            from transformers import CLIPVisionModelWithProjection

            self.model = CLIPVisionModelWithProjection.from_pretrained(hub_id)
        elif kind == "toy":
            from torchvision.models import resnet18

            torch.manual_seed(0)
            self.model = resnet18(weights=None)
            self.model.fc = torch.nn.Identity()
        else:
            from transformers import AutoModel

            self.model = AutoModel.from_pretrained(hub_id)
        self.model.eval().to(device)
        self.tf = eval_transform(mean, std)

    @torch.no_grad()
    def forward(self, x):
        x = x.to(self.device)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        with torch.autocast(self.device.type, dtype=dtype, enabled=self.device.type == "cuda"):
            if self.kind == "toy":
                f = self.model(x)
            elif self.kind == "clip":
                f = self.model(pixel_values=x).image_embeds  # what Ojha et al. (2023) probe
            else:
                h = self.model(pixel_values=x).last_hidden_state
                f = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)  # CLS + mean patch token
        return f.float().cpu()

    def extract(self, paths, labels, pil_fn=None, batch_size=64, workers=4):
        dl = DataLoader(ImageList(paths, labels, pil_fn, self.tf), batch_size=batch_size,
                        num_workers=workers, shuffle=False)
        feats, labs = [], []
        for x, y in dl:
            feats.append(self(x).numpy())
            labs.append(y.numpy())
        return np.concatenate(feats).astype(np.float32), np.concatenate(labs)

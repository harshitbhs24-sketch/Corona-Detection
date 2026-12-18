"""Modality gate helpers: frozen ImageNet ResNet-18 features + synthetic 'other' (junk) image generator."""
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFilter
from torchvision import models
from .deep import to_tensor

CLASSES = ["chest_xray", "brain_mri", "malaria_cell", "other"]
DATASET_TO_MODALITY = {"chest_covid_radiography": "chest_xray", "chest_tb": "chest_xray",
                       "brain_mri": "brain_mri", "malaria_cells": "malaria_cell"}
SIZE = 96

_net = None


def imagenet_net():
    global _net
    if _net is None:
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        m.fc = torch.nn.Identity(); m.eval(); _net = m
    return _net


@torch.no_grad()
def features(T, bs=128):
    """T: normalized [N,3,96,96] tensor (see mlee.deep.to_tensor) -> [N,512] numpy."""
    net = imagenet_net(); out = []
    for i in range(0, len(T), bs):
        out.append(net(T[i:i + bs]))
    return torch.cat(out).numpy().astype(np.float64)


def features_uint8(X):
    return features(to_tensor(X))


# ------------------------------------------------------------------ synthetic junk
def _rc(r): return tuple(int(v) for v in r.randint(0, 256, 3))


def _one(r):
    S = int(r.choice([64, 96, 128, 200, 320, 480]))
    w, h = S, int(S * r.choice([0.5, 0.75, 1, 1, 1.5]))
    kind = r.randint(0, 11)
    if kind == 0:                                   # solid colour
        im = Image.new("RGB", (w, h), _rc(r))
    elif kind == 1:                                 # gradient
        a, b = np.array(_rc(r), float), np.array(_rc(r), float)
        t = np.linspace(0, 1, w if r.rand() < .5 else h)
        g = (a[None] * (1 - t)[:, None] + b[None] * t[:, None]).astype(np.uint8)
        arr = np.tile(g[None], (h, 1, 1)) if len(t) == w else np.tile(g[:, None], (1, w, 1))
        im = Image.fromarray(arr)
    elif kind == 2:                                 # noise
        im = Image.fromarray(r.randint(0, 256, (h, w, 3), dtype=np.uint8) if r.rand() < .5 else
                             np.clip(r.normal(r.randint(40, 215), r.randint(10, 70), (h, w, 3)), 0, 255).astype(np.uint8))
    elif kind in (3, 4):                            # rendered text screenshot
        bg = (255, 255, 255) if r.rand() < .6 else (30, 33, 40)
        fg = (0, 0, 0) if bg[0] > 128 else (230, 230, 230)
        im = Image.new("RGB", (w, h), bg); d = ImageDraw.Draw(im)
        if r.rand() < .5: d.rectangle([0, 0, w, max(4, h // 12)], fill=_rc(r))
        for k in range(int(r.randint(2, 18))):
            d.text((int(r.randint(2, 20)), 4 + k * int(r.randint(10, 22))), " ".join(r.choice(["scan", "result", "table", "Accuracy", "file", "0.93", "Chest", "MLEE", "submit", "menu"], int(r.randint(2, 7)))), fill=fg)
    elif kind == 5:                                 # random shapes
        im = Image.new("RGB", (w, h), _rc(r)); d = ImageDraw.Draw(im)
        for _ in range(int(r.randint(3, 15))):
            x0, y0 = int(r.randint(0, w)), int(r.randint(0, h)); x1, y1 = x0 + int(r.randint(5, w)), y0 + int(r.randint(5, h))
            (d.ellipse if r.rand() < .5 else d.rectangle)([x0, y0, x1, y1], fill=_rc(r))
    elif kind == 6:                                 # stripes / checkerboard
        yy, xx = np.mgrid[0:h, 0:w]; p = int(r.randint(3, 40))
        m = ((xx // p + yy // p) % 2) if r.rand() < .5 else ((xx // p) % 2)
        a, b = np.array(_rc(r)), np.array(_rc(r)); im = Image.fromarray(np.where(m[..., None] == 1, a, b).astype(np.uint8))
    elif kind == 7:                                 # smooth blobs
        base = r.rand(8, 8, 3) * 255
        im = Image.fromarray(base.astype(np.uint8)).resize((w, h), Image.BICUBIC)
    elif kind == 8:                                 # bars / UI-like
        im = Image.new("RGB", (w, h), (245, 246, 250)); d = ImageDraw.Draw(im)
        for k in range(int(r.randint(3, 9))):
            y = int(r.randint(0, h)); d.rectangle([int(r.randint(0, w // 2)), y, int(r.randint(w // 2, w)), y + int(r.randint(3, 20))], fill=_rc(r))
    elif kind == 9:                                 # grayscale texture (not anatomical)
        g = r.normal(128, 50, (h // 4 + 1, w // 4 + 1)).clip(0, 255).astype(np.uint8)
        im = Image.fromarray(g).resize((w, h), Image.BICUBIC).convert("RGB")
    else:                                           # circles on black (could mimic nothing real)
        im = Image.new("RGB", (w, h), (0, 0, 0)); d = ImageDraw.Draw(im)
        for _ in range(int(r.randint(1, 6))):
            x0, y0 = int(r.randint(0, w)), int(r.randint(0, h)); s = int(r.randint(4, w // 2 + 5)); d.ellipse([x0, y0, x0 + s, y0 + s], fill=_rc(r))
    mod = r.randint(0, 6)                           # degradations: blur / dark / bright
    if mod == 0: im = im.filter(ImageFilter.GaussianBlur(float(r.uniform(1, 6))))
    elif mod == 1: im = Image.fromarray((np.asarray(im).astype(float) * r.uniform(.03, .3)).astype(np.uint8))
    elif mod == 2: im = Image.fromarray((255 - (255 - np.asarray(im).astype(float)) * r.uniform(.03, .3)).astype(np.uint8))
    return np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR).convert("RGB"))


def make_junk(n, seed):
    r = np.random.RandomState(seed)
    return np.stack([_one(r) for _ in range(n)]).astype(np.uint8)

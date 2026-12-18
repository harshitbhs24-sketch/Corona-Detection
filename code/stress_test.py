"""Robustness stress test: apply corruptions to each dataset's TEST split and measure accuracy / macro-F1 / ECE.

  python stress_test.py --models-dir ../models --out ../results/stress_v1.json
  python stress_test.py --models-dir ../models/v2 --out ../results/stress_v2.json

Uses the cached 96 px arrays (results/_cache), the same test split as training, and ResNet-18 + SimpleCNN.
ECE here uses each model's raw softmax (no temperature scaling).  Also runs a cross-source check
(Normal chest X-rays of one dataset fed to the other chest model).
"""
import argparse, io, json, os, sys
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFilter
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from mlee.models import build
from mlee.deep import to_tensor, predict

DATASETS = ["chest_covid_radiography", "chest_tb", "brain_mri", "malaria_cells"]
GREY_OK = {"chest_covid_radiography", "chest_tb", "brain_mri"}      # greyscale-annotation test applies to X-ray / MRI only
NETS = ["simple_cnn", "resnet18"]


# ---------------------------------------------------------------- corruptions (uint8 HxWx3 -> uint8 HxWx3)
def blur(a, rng, r): return np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(r)))
def noise(a, rng, s): return np.clip(a.astype(float) + rng.normal(0, s, a.shape), 0, 255).astype(np.uint8)
def jpeg(a, rng, q):
    b = io.BytesIO(); Image.fromarray(a).save(b, "JPEG", quality=q); return np.asarray(Image.open(b).convert("RGB"))
def bc(a, rng, c, b): return np.clip((a.astype(float) - 128) * c + 128 + b, 0, 255).astype(np.uint8)
def down(a, rng, s):
    im = Image.fromarray(a); return np.asarray(im.resize((s, s), Image.BILINEAR).resize(im.size, Image.BILINEAR))
def rot(a, rng, deg):
    return np.asarray(Image.fromarray(a).rotate(float(rng.choice([-deg, deg])), resample=Image.BILINEAR))
def zoom(a, rng, f):
    h, w = a.shape[:2]; ch, cw = int(h * f), int(w * f); y, x = rng.randint(0, h - ch + 1), rng.randint(0, w - cw + 1)
    return np.asarray(Image.fromarray(a[y:y + ch, x:x + cw]).resize((w, h), Image.BILINEAR))


_COL = [(230, 30, 30), (30, 90, 230), (20, 170, 60), (240, 200, 20), (200, 40, 200), (20, 190, 200)]


def annotate(a, rng, n, grey=False):
    """Textbook-style annotations: coloured lines, arrows, circles and text labels (stress-test style)."""
    im = Image.fromarray(a); d = ImageDraw.Draw(im); h, w = a.shape[:2]
    for _ in range(n):
        c = _COL[rng.randint(len(_COL))]; k = rng.randint(4)
        x0, y0, x1, y1 = [int(v) for v in (rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0, w), rng.uniform(0, h))]
        if k == 0: d.line([x0, y0, x1, y1], fill=c, width=1 + rng.randint(2))
        elif k == 1:
            d.line([x0, y0, x1, y1], fill=c, width=1)
            ang = np.arctan2(y1 - y0, x1 - x0)
            for s in (-0.5, 0.5): d.line([x1, y1, x1 - 7 * np.cos(ang + s), y1 - 7 * np.sin(ang + s)], fill=c, width=1)
        elif k == 2: r = 4 + rng.randint(12); d.ellipse([x0 - r, y0 - r, x0 + r, y0 + r], outline=c, width=1 + rng.randint(2))
        else: d.text((x0, y0), str(rng.choice(["A", "R", "L", "LUNG", "HEART", "1", "2", "AORTA", "RIB"])), fill=c)
    out = np.asarray(im)
    if grey:
        g = np.asarray(Image.fromarray(out).convert("L")); out = np.stack([g, g, g], -1)
    return out


CORRUPTIONS = {
    "blur (r=1.5)": lambda a, r: blur(a, r, 1.5), "blur (r=3)": lambda a, r: blur(a, r, 3),
    "noise (s=15)": lambda a, r: noise(a, r, 15), "noise (s=40)": lambda a, r: noise(a, r, 40),
    "JPEG q30": lambda a, r: jpeg(a, r, 30), "JPEG q10": lambda a, r: jpeg(a, r, 10),
    "brightness/contrast mild": lambda a, r: bc(a, r, 0.7, 25), "brightness/contrast strong": lambda a, r: bc(a, r, 0.4, 55),
    "downscale 48": lambda a, r: down(a, r, 48), "downscale 32": lambda a, r: down(a, r, 32),
    "rotate 10": lambda a, r: rot(a, r, 10), "rotate 20": lambda a, r: rot(a, r, 20),
    "crop/zoom 0.8": lambda a, r: zoom(a, r, 0.8), "crop/zoom 0.6": lambda a, r: zoom(a, r, 0.6),
    "annotations (3 marks)": lambda a, r: annotate(a, r, 3), "annotations (8 marks)": lambda a, r: annotate(a, r, 8),
    "annotations grey (3)": lambda a, r: annotate(a, r, 3, True), "annotations grey (8)": lambda a, r: annotate(a, r, 8, True),
}


def ece(p, y, n=15):
    conf = p.max(1); ok = (p.argmax(1) == y).astype(float); e = 0.0
    edges = np.linspace(0, 1, n + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)


def score(model, X, y):
    p = predict(model, to_tensor(X), torch.device("cpu"))
    return dict(accuracy=float((p.argmax(1) == y).mean()), f1_macro=float(f1_score(y, p.argmax(1), average="macro")), ece=ece(p, y)), p


def load_model(path):
    ck = torch.load(path, map_location="cpu"); m = build(ck["net"], len(ck["classes"]), ck["size"])
    m.load_state_dict(ck["state"]); m.eval(); return m, ck["classes"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default=os.path.join(ROOT, "models"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "stress_v1.json"))
    ap.add_argument("--nets", nargs="*", default=NETS)
    a = ap.parse_args()
    res = {"corruptions": list(CORRUPTIONS), "datasets": {}, "cross_source": {}}
    cache = {}
    for ds in DATASETS:
        z = np.load(os.path.join(ROOT, "results", "_cache", f"{ds}_96_1500.npz"), allow_pickle=True)
        sp = np.array(z["split"]); X, y = z["X"][sp == "test"], z["y"][sp == "test"]
        cache[ds] = (X, y, json.load(open(os.path.join(ROOT, "results", "_cache", f"{ds}_96_1500.json")))["classes"])
        res["datasets"][ds] = {}
        for net in a.nets:
            path = os.path.join(a.models_dir, f"{ds}__{net}.pth")
            if not os.path.exists(path): continue
            model, _ = load_model(path)
            entry = {"clean": score(model, X, y)[0], "corrupted": {}}
            for cname, fn in CORRUPTIONS.items():
                if "grey" in cname and ds not in GREY_OK: continue
                rng = np.random.RandomState(1234)
                Xc = np.stack([fn(x, rng) for x in X])
                entry["corrupted"][cname] = score(model, Xc, y)[0]
            accs = [v["accuracy"] for v in entry["corrupted"].values()]
            entry["mean_corrupted_accuracy"] = float(np.mean(accs))
            entry["mean_drop"] = entry["clean"]["accuracy"] - entry["mean_corrupted_accuracy"]
            worst = min(entry["corrupted"].items(), key=lambda kv: kv[1]["accuracy"])
            entry["worst"] = dict(corruption=worst[0], accuracy=worst[1]["accuracy"])
            entry["mean_ece_corrupted"] = float(np.mean([v["ece"] for v in entry["corrupted"].values()]))
            res["datasets"][ds][net] = entry
            print(f"{ds:24s} {net:10s} clean {entry['clean']['accuracy']:.3f}  mean corrupted {entry['mean_corrupted_accuracy']:.3f}  worst {worst[0]} {worst[1]['accuracy']:.3f}", flush=True)
    # cross-source: normal chest X-rays of one dataset fed to the other chest model
    for src, tgt in [("chest_covid_radiography", "chest_tb"), ("chest_tb", "chest_covid_radiography")]:
        Xs, ys, cs = cache[src]; nid = cs.index("Normal"); Xn = Xs[ys == nid]
        for net in a.nets:
            path = os.path.join(a.models_dir, f"{tgt}__{net}.pth")
            if not os.path.exists(path): continue
            model, ct = load_model(path)
            p = predict(model, to_tensor(Xn), torch.device("cpu")).argmax(1)
            rate = float((np.array(ct)[p] == "Normal").mean())
            res["cross_source"][f"{src} Normal -> {tgt} {net}"] = dict(n=int(len(Xn)), predicted_normal=rate)
            print(f"cross-source: {src} Normal ({len(Xn)}) -> {tgt} {net}: predicted Normal {rate * 100:.1f}%", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)

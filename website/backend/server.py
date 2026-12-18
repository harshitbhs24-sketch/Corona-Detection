"""MLEE website backend (FastAPI). Start with:  python server.py   ->  http://localhost:8000

Serves the static frontend, the metrics JSON, sample images and /api/predict (ResNet-18 + Grad-CAM).
"""
import base64, io, json, os, re, sys
import numpy as np, torch, torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "code"))
from mlee.models import build
from mlee.deep import MEAN, STD

FRONT = os.path.join(os.path.dirname(HERE), "frontend")
SAMPLES = os.path.join(HERE, "samples")
VERSION = os.environ.get("MLEE_MODEL_VERSION", "v2")      # "v2" = robust models (default), "v1" = standard models
MDIR = os.path.join(ROOT, "models", "v2") if VERSION == "v2" else os.path.join(ROOT, "models")   # served model weights, calibration, OOD files
RDIR = os.path.join(ROOT, "results", "v2") if VERSION == "v2" else os.path.join(ROOT, "results")
DATASETS = {
    "chest_covid_radiography": "Chest X-ray: COVID-19 / Opacity / Normal / Viral Pneumonia",
    "chest_tb": "Chest X-ray: Tuberculosis",
    "brain_mri": "Brain MRI: tumor type",
    "malaria_cells": "Blood cells: malaria",
}
torch.set_num_threads(2)
app = FastAPI(title="MLEE image-classification demo")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://localhost:8000"],
                   allow_methods=["*"], allow_headers=["*"])
_models = {}


def get_model(ds):
    if ds not in _models:
        ck = torch.load(os.path.join(MDIR, f"{ds}__resnet18.pth"), map_location="cpu")
        m = build(ck["net"], len(ck["classes"]), ck["size"]); m.load_state_dict(ck["state"]); m.eval()
        _models[ds] = (m, ck["classes"], ck["size"])
    return _models[ds]


_ood = {}


def get_ood(ds):
    if ds not in _ood:
        z = np.load(os.path.join(MDIR, f"{ds}__resnet18_ood.npz"))
        _ood[ds] = dict(mean=z["mean"], prec=z["precision"], thr=float(z["threshold"]))
    return _ood[ds]


def feat_and_logits(model, x):
    store = {}
    h = model.avgpool.register_forward_hook(lambda m, i, o: store.__setitem__("f", o.flatten(1)))
    try:
        with torch.no_grad():
            model(x)
    finally:
        h.remove()
    return store["f"][0].numpy().astype(np.float64)


def ood_distance(ds, x):
    model = get_model(ds)[0]
    f = feat_and_logits(model, x); o = get_ood(ds); d = f - o["mean"]
    return float(np.sqrt(max(d @ o["prec"] @ d, 0.0))), o["thr"]


_gate = None
GATE_TITLES = {"chest_xray": "chest X-ray", "brain_mri": "brain MRI", "malaria_cell": "blood cells (malaria)", "other": "something that is not a known scan"}
GATE_TO_DATASETS = {"chest_xray": ["chest_covid_radiography", "chest_tb"], "brain_mri": ["brain_mri"], "malaria_cell": ["malaria_cells"]}


def get_gate():
    global _gate
    if _gate is None:
        import joblib
        _gate = joblib.load(os.path.join(ROOT, "models", "modality_gate.joblib"))
    return _gate


def check_input(dataset, x):
    """Gate (what kind of image is it?) first, then the Mahalanobis OOD check as a second guard."""
    from mlee.gate import features, DATASET_TO_MODALITY
    g = get_gate(); probs = g["clf"].predict_proba(features(x))[0]
    cls = g["classes"][int(probs.argmax())]; pmax = float(probs.max())
    gate = dict(predicted=cls, probability=round(pmax, 3), probabilities={c: round(float(v), 3) for c, v in zip(g["classes"], probs)})
    want = DATASET_TO_MODALITY[dataset]
    out = dict(flagged=True, reason=None, gate=gate, dist=None, thr=None, suggestions=[])
    if cls == "other" or pmax < 0.7:
        out["reason"] = "not_scan"; return out
    if cls != want:
        out["reason"] = "wrong_modality"
        out["suggestions"] = [dict(dataset=d, title=DATASETS[d]) for d in GATE_TO_DATASETS[cls]]
        return out
    dist, thr = ood_distance(dataset, x)
    out.update(dist=round(dist, 2), thr=round(thr, 2))
    if dist > thr:
        out["reason"] = "atypical"
    else:
        out["flagged"] = False
    return out


def jet(v):  # v in [0,1] -> RGB uint8, small dependency-free colormap
    v = np.clip(v, 0, 1)
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1); g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1); b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def b64png(im):
    buf = io.BytesIO(); im.save(buf, "PNG"); return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/api/meta")
def meta():
    return dict(datasets=[dict(id=k, title=v, classes=get_model(k)[1]) for k, v in DATASETS.items()],
                models=["pca_svm_rbf", "pca_logreg", "mlp", "simple_cnn", "resnet18"])


@app.get("/api/version")
def version():
    return dict(served=VERSION, available=[v for v, f in (("v1", "metrics_full.json"), ("v2", "metrics_full_v2.json")) if os.path.exists(os.path.join(ROOT, "results", f))])


def _vfile(version, v1name, v2name):
    version = version or VERSION
    name = v2name if version == "v2" else v1name
    return os.path.join(ROOT, "results", name)


@app.get("/api/metrics")
def metrics(version: str = ""):
    p = _vfile(version, "metrics_full.json", "metrics_full_v2.json")
    if not os.path.exists(p):
        raise HTTPException(404, "metrics file missing - run code/export_metrics.py (v1) or export_metrics_v2.py")
    return FileResponse(p, media_type="application/json")


@app.get("/api/calibration")
def calibration(version: str = ""):
    p = os.path.join(ROOT, "results", "v2", "calibration.json") if (version or VERSION) == "v2" else os.path.join(ROOT, "results", "calibration.json")
    return FileResponse(p, media_type="application/json")


@app.get("/api/stress")
def stress():
    out = {}
    for k in ("v1", "v2"):
        p = os.path.join(ROOT, "results", f"stress_{k}.json")
        if os.path.exists(p): out[k] = json.load(open(p))
    return out


@app.get("/api/samples")
def samples():
    idx = json.load(open(os.path.join(SAMPLES, "index.json")))
    return {ds: [dict(url=f"/samples/{s['file']}", true_class=s["true_class"], file=s["file"]) for s in items]
            for ds, items in idx.items()}


@app.get("/api/weights")
def weights():
    out = []
    for sub, label in (("v2", "v2/"), ("", "")):
        d = os.path.join(ROOT, "models", sub) if sub else os.path.join(ROOT, "models")
        if os.path.isdir(d):
            out += [dict(file=label + f, mb=round(os.path.getsize(os.path.join(d, f)) / 1e6, 2)) for f in sorted(os.listdir(d)) if f.endswith(".pth")]
    return out


@app.get("/api/weights/{name:path}")
def weight_file(name: str):
    m = re.fullmatch(r"(v2/)?([a-z_0-9]+__(mlp|simple_cnn|resnet18)\.pth)", name)
    path = os.path.join(ROOT, "models", "v2" if m and m.group(1) else "", m.group(2)) if m else None
    if not m or not os.path.exists(path):
        raise HTTPException(404)
    return FileResponse(path, filename=name.replace("/", "_"))


@app.get("/api/plot/{ds}/{name}")
def plot(ds: str, name: str, version: str = ""):
    if ds not in DATASETS or not re.fullmatch(r"(cm|curves|report)_[a-z_0-9]+\.png|pca_clusters\.png", name):
        raise HTTPException(404)
    p = os.path.join(ROOT, "results", "v2" if (version or VERSION) == "v2" and name != "pca_clusters.png" else "", ds, name)
    if not os.path.exists(p): raise HTTPException(404)
    return FileResponse(p)


@app.get("/api/comparison.png")
def comparison():
    return FileResponse(os.path.join(ROOT, "results", "comparison_f1.png"))


_cal = None
_cnn = {}


def temperature(ds, net):
    global _cal
    if _cal is None:
        _cal = json.load(open(os.path.join(MDIR, "calibration.json")))
    return float(_cal.get(f"{ds}__{net}", 1.0))


def get_cnn(ds):
    if ds not in _cnn:
        ck = torch.load(os.path.join(MDIR, f"{ds}__simple_cnn.pth"), map_location="cpu")
        m = build(ck["net"], len(ck["classes"]), ck["size"]); m.load_state_dict(ck["state"]); m.eval(); _cnn[ds] = m
    return _cnn[ds]


def tta_views(x):
    """8 views of a normalized [1,3,96,96] tensor: original, h-flip, 4 shifts, zoom-in, zoom-out."""
    v = [x, x.flip(3)] + [torch.roll(x, (dy, dx), (2, 3)) for dx, dy in [(4, 0), (-4, 0), (0, 4), (0, -4)]]
    S = x.shape[-1]; c = int(S / 1.1); o = (S - c) // 2
    v.append(F.interpolate(x[:, :, o:o + c, o:o + c], size=(S, S), mode="bilinear", align_corners=False))
    s = int(S * 0.9); xs = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False); p = S - s
    v.append(F.pad(xs, (p // 2, p - p // 2, p // 2, p - p // 2), mode="replicate"))
    return torch.cat(v)


def core_analyze(dataset, x):
    """Everything except Grad-CAM and file-level checks: input check, calibrated TTA probabilities, model agreement, verdict."""
    chk = check_input(dataset, x)
    model, classes, _ = get_model(dataset)
    with torch.no_grad():
        V = tta_views(x)
        pv = torch.softmax(model(V) / temperature(dataset, "resnet18"), 1)
        pc = torch.softmax(get_cnn(dataset)(V) / temperature(dataset, "simple_cnn"), 1).mean(0)
    mean = pv.mean(0); top = int(mean.argmax()); tops = pv[:, top]
    spread = float(tops.std()); cnn_top = int(pc.argmax()); agree = cnn_top == top
    mean_top = float(mean[top])
    reasons = []
    if chk["flagged"]:
        verdict = "Not reliable"
        reasons.append({"not_scan": "The image does not look like a medical scan the model knows.",
                        "wrong_modality": "The image looks like a different kind of scan than the selected dataset.",
                        "atypical": "The image is unusual compared with this dataset's training images."}[chk["reason"]])
    else:
        ok = mean_top >= 0.85 and spread <= 0.05 and agree
        verdict = "Confident" if ok else "Uncertain"
        if mean_top < 0.85: reasons.append(f"Average confidence is only {mean_top * 100:.0f}% (needs 85%+).")
        if spread > 0.05: reasons.append(f"The answer changes between slightly altered copies of the image (spread {spread * 100:.1f} points, limit 5).")
        if not agree: reasons.append(f"The simple CNN disagrees ({classes[cnn_top]}).")
    return dict(chk=chk, classes=classes, top=top, mean=mean.tolist(), mean_top=mean_top, low=float(tops.min()), high=float(tops.max()),
                spread=spread, agree=agree, cnn_top=classes[cnn_top], cnn_conf=float(pc[cnn_top]), verdict=verdict, reasons=reasons)


def image_warnings(im, fmt, nbytes, dataset):
    """File-level checks. Returns (list of downgrading warnings, list of soft notes)."""
    hard, soft = [], []
    w, h = im.size
    if dataset != "malaria_cells":    # X-rays and MRI are greyscale; coloured pixels mean labels / drawings
        a = np.asarray(im).astype(int); spread = a.max(2) - a.min(2)
        share = float((spread > 60).mean())
        # coloured marks on an otherwise grey image (labels, arrows, drawings). Images that are coloured everywhere
        # (some genuine TB scans are tinted) have a high median spread and are not flagged.
        if share > 0.01 and float(np.median(spread)) < 3:
            hard.append(f"This image has coloured labels or drawings ({share * 100:.1f}% strongly coloured pixels on an otherwise grey image), like a textbook or web image. The model was trained on clean hospital scans, so the result is not reliable.")
    if dataset == "malaria_cells":
        pass                          # blood-cell crops are naturally small (about 100-150 px)
    elif min(w, h) < 128:
        hard.append(f"The image is small ({w}x{h} px). The models were trained on scans of 150-512 px, so the result is not reliable.")
    elif min(w, h) < 224:
        soft.append(f"The image is smaller than 224 px ({w}x{h}).")
    q = None
    if fmt == "JPEG" and getattr(im, "quantization", None):
        t = im.quantization.get(0)
        if t is not None: q = float(np.mean(list(t)))
    if fmt == "JPEG" and q is not None and q > 40:
        hard.append("The image is heavily JPEG-compressed, which the models never saw in training.")
    elif fmt == "WEBP" and nbytes / (w * h) < 0.2:
        hard.append(f"The image is heavily compressed ({nbytes / (w * h):.2f} bytes per pixel).")
    return hard, soft


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), dataset: str = Form(...)):
    if dataset not in DATASETS:
        raise HTTPException(400, "unknown dataset")
    raw = await file.read()
    try:
        im0 = Image.open(io.BytesIO(raw)); fmt = im0.format; im = im0.convert("RGB")
        im.quantization = getattr(im0, "quantization", None)
    except Exception:
        raise HTTPException(400, "could not read image")
    if min(im.size) < 64:
        raise HTTPException(400, f"Image is only {im.size[0]}x{im.size[1]} px - far too small to be a scan. Upload a real X-ray / MRI / cell image (at least 64 px).")
    if np.asarray(im.convert("L")).std() < 8:
        raise HTTPException(400, "This image is almost blank (nearly one colour), so there is nothing to analyze. Upload a real X-ray / MRI / cell image.")
    model, classes, size = get_model(dataset)
    small = im.resize((size, size), Image.BILINEAR)
    x = ((torch.from_numpy(np.asarray(small).copy()).permute(2, 0, 1).float().unsqueeze(0) / 255) - MEAN) / STD
    r = core_analyze(dataset, x)
    hard, soft = image_warnings(im, fmt, len(raw), dataset)
    if r["chk"]["flagged"]:
        r["reasons"] = r["reasons"] + hard
    elif hard:
        r["verdict"] = "Not reliable"; r["reasons"] = hard
    # Grad-CAM on the original view for the (averaged) top class
    acts, grads = {}, {}
    h1 = model.layer4.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = model.layer4.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    try:
        model.zero_grad(); logits = model(x); logits[0, r["top"]].backward()
    finally:
        h1.remove(); h2.remove()
    wts = grads["g"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((wts * acts["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].detach().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    base = im.resize((224, 224), Image.BILINEAR)
    overlay = Image.blend(base, Image.fromarray(jet(cam)).convert("RGB"), 0.5)
    chk = r["chk"]; p = r["mean"]
    dedup = list(dict.fromkeys(r["reasons"]))
    return dict(dataset=dataset, classes=classes, probabilities=p, top_class=classes[r["top"]], confidence=r["mean_top"],
                confidence_low=r["low"], confidence_high=r["high"], spread=r["spread"], models_agree=r["agree"],
                cnn_top=r["cnn_top"], verdict=r["verdict"], reasons=dedup, notes=soft,
                uncertain=r["verdict"] != "Confident", in_distribution=not chk["flagged"], reason=chk["reason"], gate=chk["gate"],
                ood_distance=chk["dist"], ood_threshold=chk["thr"], suggestions=chk["suggestions"],
                original=b64png(base), heatmap=b64png(overlay))


app.mount("/samples", StaticFiles(directory=SAMPLES), name="samples")
app.mount("/", StaticFiles(directory=FRONT, html=True), name="front")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

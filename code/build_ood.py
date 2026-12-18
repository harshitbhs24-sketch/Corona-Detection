"""Fit an out-of-distribution detector per dataset on ResNet-18 penultimate (512-d) features.

Mahalanobis distance to the TRAIN-split feature distribution (mean + Ledoit-Wolf shrunk covariance).
Threshold = 99th percentile of the VALIDATION-split distances.  Saves models/<ds>__resnet18_ood.npz.
  python build_ood.py [models_dir]     # default ../models; use ../models/v2 for the robust models
"""
import json, os, sys
import numpy as np, torch
from sklearn.covariance import LedoitWolf

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from mlee.models import build
from mlee.deep import to_tensor

MODELS_DIR = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, "models")   # e.g. ../models/v2
DATASETS = ["chest_covid_radiography", "chest_tb", "brain_mri", "malaria_cells"]


@torch.no_grad()
def features(model, T, bs=128):
    store = {}
    h = model.avgpool.register_forward_hook(lambda m, i, o: store.__setitem__("f", o.flatten(1)))
    out = []
    for i in range(0, len(T), bs):
        model(T[i:i + bs]); out.append(store["f"].clone())
    h.remove()
    return torch.cat(out).numpy().astype(np.float64)


def mahalanobis(F, mu, prec):
    d = F - mu
    return np.sqrt(np.einsum("ij,jk,ik->i", d, prec, d).clip(0))


if __name__ == "__main__":
    for ds in DATASETS:
        z = np.load(os.path.join(ROOT, "results", "_cache", f"{ds}_96_1500.npz"), allow_pickle=True)
        X, split = z["X"], np.array(z["split"])
        ck = torch.load(os.path.join(MODELS_DIR, f"{ds}__resnet18.pth"), map_location="cpu")
        model = build(ck["net"], len(ck["classes"]), ck["size"]); model.load_state_dict(ck["state"]); model.eval()
        Ftr = features(model, to_tensor(X[split == "train"]))
        Fva = features(model, to_tensor(X[split == "val"]))
        Fte = features(model, to_tensor(X[split == "test"]))
        lw = LedoitWolf().fit(Ftr)
        mu, prec = Ftr.mean(0), lw.precision_
        dva, dte = mahalanobis(Fva, mu, prec), mahalanobis(Fte, mu, prec)
        thr = float(np.percentile(dva, 99))
        np.savez(os.path.join(MODELS_DIR, f"{ds}__resnet18_ood.npz"), mean=mu, precision=prec, threshold=thr,
                 p95=float(np.percentile(dva, 95)), p999=float(np.percentile(dva, 99.9)))
        print(f"{ds}: threshold(p99 val)={thr:.2f}  p95={np.percentile(dva,95):.2f}  val flagged={np.mean(dva>thr):.3%}  test flagged={np.mean(dte>thr):.3%}", flush=True)

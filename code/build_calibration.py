"""Temperature scaling for all 12 saved models.

Per model: fit one temperature T on the VALIDATION split (minimise NLL, LBFGS on log T), then report ECE (15 bins)
and NLL on the TEST split before and after.  Writes models/calibration.json (T per model) and
results/calibration.json (metrics + ResNet-18 reliability bins).
  python build_calibration.py [--models-dir ../models] [--tag ""]
"""
import json, os, sys, argparse
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from mlee.models import build
from mlee.deep import to_tensor

DATASETS = ["chest_covid_radiography", "chest_tb", "brain_mri", "malaria_cells"]
NETS = ["mlp", "simple_cnn", "resnet18"]
NBINS = 15


@torch.no_grad()
def logits_of(model, X, bs=128):
    T = to_tensor(X)
    return torch.cat([model(T[i:i + bs]) for i in range(0, len(T), bs)])


def ece_bins(p, y, n=NBINS):
    conf = p.max(1); ok = (p.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n + 1); out = []; ece = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.sum():
            out.append(dict(lo=round(a, 3), hi=round(b, 3), n=int(m.sum()), confidence=float(conf[m].mean()), accuracy=float(ok[m].mean())))
            ece += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(ece), out


def nll_np(p, y):
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())


def fit_temperature(lv, yv):
    logT = torch.zeros(1, requires_grad=True); opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200)
    def closure():
        opt.zero_grad(); l = torch.nn.functional.cross_entropy(lv / logT.exp(), yv); l.backward(); return l
    opt.step(closure)
    return float(logT.detach().exp())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default=os.path.join(ROOT, "models"))
    ap.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    ap.add_argument("--nets", nargs="*", default=NETS)
    a = ap.parse_args()
    temps, res = {}, {}
    for ds in DATASETS:
        z = np.load(os.path.join(ROOT, "results", "_cache", f"{ds}_96_1500.npz"), allow_pickle=True)
        X, y, sp = z["X"], z["y"], np.array(z["split"])
        for net in a.nets:
            path = os.path.join(a.models_dir, f"{ds}__{net}.pth")
            if not os.path.exists(path): continue
            ck = torch.load(path, map_location="cpu")
            m = build(ck["net"], len(ck["classes"]), ck["size"]); m.load_state_dict(ck["state"]); m.eval()
            lv, lt = logits_of(m, X[sp == "val"]), logits_of(m, X[sp == "test"])
            yv, yt = torch.from_numpy(y[sp == "val"]), y[sp == "test"]
            T = fit_temperature(lv, yv)
            pb, pa = torch.softmax(lt, 1).numpy(), torch.softmax(lt / T, 1).numpy()
            e0, b0 = ece_bins(pb, yt); e1, b1 = ece_bins(pa, yt)
            key = f"{ds}__{net}"; temps[key] = T
            res[key] = dict(dataset=ds, net=net, temperature=T, ece_before=e0, ece_after=e1, nll_before=nll_np(pb, yt), nll_after=nll_np(pa, yt),
                            accuracy=float((pb.argmax(1) == yt).mean()), mean_conf_before=float(pb.max(1).mean()), mean_conf_after=float(pa.max(1).mean()))
            if net == "resnet18":
                res[key]["reliability_before"], res[key]["reliability_after"] = b0, b1
            print(f"{key:36s} T={T:5.2f}  ECE {e0:.4f} -> {e1:.4f}   NLL {res[key]['nll_before']:.4f} -> {res[key]['nll_after']:.4f}", flush=True)
    json.dump(temps, open(os.path.join(a.models_dir, "calibration.json"), "w"), indent=1)
    json.dump(res, open(os.path.join(a.results_dir, "calibration.json"), "w"), indent=1)

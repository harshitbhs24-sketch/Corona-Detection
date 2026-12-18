"""Full test metrics for the robust v2 models -> results/metrics_full_v2.json (what the website shows for v2).

Starts from results/metrics_full.json (v1: classical methods + MLP are unchanged and are copied as they are) and replaces
simple_cnn and resnet18 with the v2 models in models/v2, using the same cached test split. Histories come from
results/v2/live.json.  Run:  python export_metrics_v2.py
"""
import copy, json, os, sys
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from sklearn.metrics import (confusion_matrix, roc_curve, roc_auc_score, accuracy_score, balanced_accuracy_score,
                             precision_recall_fscore_support)
from mlee.models import build
from mlee.deep import to_tensor, predict

CACHE = os.path.join(ROOT, "results", "_cache")
MD = os.path.join(ROOT, "models", "v2")
NETS = ["simple_cnn", "resnet18"]


def per_class(cm, classes, y, proba):
    out = []; total = cm.sum()
    for i, c in enumerate(classes):
        tp = int(cm[i, i]); fp = int(cm[:, i].sum() - tp); fn = int(cm[i, :].sum() - tp); tn = int(total - tp - fp - fn)
        prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0; f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        fpr, tpr, _ = roc_curve((y == i).astype(int), proba[:, i]); idx = np.unique(np.linspace(0, len(fpr) - 1, 50).astype(int))
        out.append(dict(name=c, TP=tp, FP=fp, FN=fn, TN=tn, precision=prec, recall=rec, specificity=spec, f1=f1, support=int(cm[i, :].sum()),
                        roc=dict(fpr=[round(float(v), 4) for v in fpr[idx]], tpr=[round(float(v), 4) for v in tpr[idx]],
                                 auc=float(roc_auc_score((y == i).astype(int), proba[:, i])))))
    return out


def summarize(y, proba, classes):
    pred = proba.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    auc = roc_auc_score(y, proba[:, 1] if proba.shape[1] == 2 else proba, multi_class="ovr", labels=list(range(proba.shape[1])))
    cm = confusion_matrix(y, pred, labels=range(len(classes)))
    return dict(accuracy=float(accuracy_score(y, pred)), balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                precision_macro=float(p), recall_macro=float(r), f1_macro=float(f), roc_auc_ovr=float(auc),
                confusion_matrix=cm.tolist(), per_class=per_class(cm, classes, y, proba))


out = json.load(open(os.path.join(ROOT, "results", "metrics_full.json")))
live = json.load(open(os.path.join(ROOT, "results", "v2", "live.json")))["d"]
out["setup"] = dict(out["setup"], epochs="10 (SimpleCNN, ResNet-18 v2); MLP and classical methods are unchanged v1 runs (6 epochs)",
                    weight_decay="5e-4 (v2 nets; v1 MLP 1e-4)", loss="class-weighted cross-entropy + label smoothing 0.1 + mixup (alpha 0.2)",
                    augmentation="v2 nets: random resized crop (75-100% area), rotation up to 10 deg, flip, brightness/contrast jitter, random blur, random JPEG recompression, random annotation overlays on 30% of images (30% of overlays coloured)",
                    version="v2 (robust training)")
for ds, d in out["datasets"].items():
    z = np.load(os.path.join(CACHE, f"{ds}_96_1500.npz"), allow_pickle=True)
    X, y, split = z["X"], z["y"], np.array(z["split"]); te = split == "test"
    summ = json.load(open(os.path.join(ROOT, "results", "v2", ds, "summary.json")))
    T = to_tensor(X[te])
    for net in NETS:
        ck = torch.load(os.path.join(MD, f"{ds}__{net}.pth"), map_location="cpu")
        m = build(ck["net"], len(ck["classes"]), ck["size"]); m.load_state_dict(ck["state"]); m.eval()
        proba = predict(m, T, torch.device("cpu"))
        e = summarize(y[te], proba, d["classes"]); e["kind"] = "neural"
        r = summ["results"][net]
        e.update(params=r["params"], train_seconds=r["train_seconds"], best_val_accuracy=r["best_val_accuracy"],
                 pretrained_weights=r["pretrained_weights"],
                 history=[dict(epoch=h[0], train_loss=h[1], train_acc=h[2], val_loss=h[3], val_acc=h[4]) for h in live[ds][net]["hist"]],
                 weights_file=f"models/v2/{ds}__{net}.pth", weights_mb=round(os.path.getsize(os.path.join(MD, f"{ds}__{net}.pth")) / 1e6, 2))
        d["models"][net] = e
        print(f"{ds:24s} {net:10s} acc {e['accuracy']:.4f} f1 {e['f1_macro']:.4f} auc {e['roc_auc_ovr']:.4f}", flush=True)
json.dump(out, open(os.path.join(ROOT, "results", "metrics_full_v2.json"), "w"), indent=1)
print("wrote results/metrics_full_v2.json")

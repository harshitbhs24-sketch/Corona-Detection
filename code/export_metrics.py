"""Recompute full test metrics for every dataset x model and write results/metrics_full.json.

Uses the cached arrays in results/_cache (same split as training) and the saved weights in models/.
  python export_metrics.py
"""
import json, os, sys
import numpy as np, torch
from sklearn.metrics import (confusion_matrix, roc_curve, roc_auc_score, accuracy_score,
                             balanced_accuracy_score, precision_recall_fscore_support)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from mlee.models import build
from mlee.deep import to_tensor, predict
from mlee.classical import run_classical

CACHE = os.path.join(ROOT, "results", "_cache")
SIZE, MAXPC = 96, 1500
DATASETS = ["chest_covid_radiography", "chest_tb", "brain_mri", "malaria_cells"]
NETS = ["mlp", "simple_cnn", "resnet18"]
OLD = json.load(open(os.path.join(ROOT, "results", "all_results.csv").replace("all_results.csv", "live.json")))["d"]


def per_class(cm, classes, y, proba):
    out = []
    total = cm.sum()
    for i, c in enumerate(classes):
        tp = int(cm[i, i]); fp = int(cm[:, i].sum() - tp); fn = int(cm[i, :].sum() - tp); tn = int(total - tp - fp - fn)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        fpr, tpr, _ = roc_curve((y == i).astype(int), proba[:, i])
        idx = np.unique(np.linspace(0, len(fpr) - 1, 50).astype(int))
        out.append(dict(name=c, TP=tp, FP=fp, FN=fn, TN=tn, precision=prec, recall=rec, specificity=spec, f1=f1,
                        support=int(cm[i, :].sum()),
                        roc=dict(fpr=[round(float(v), 4) for v in fpr[idx]], tpr=[round(float(v), 4) for v in tpr[idx]],
                                 auc=float(roc_auc_score((y == i).astype(int), proba[:, i])))))
    return out


def summarize(y, proba, classes):
    pred = proba.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(y, proba[:, 1] if proba.shape[1] == 2 else proba, multi_class="ovr", labels=list(range(proba.shape[1])))
    except ValueError:
        auc = float("nan")
    cm = confusion_matrix(y, pred, labels=range(len(classes)))
    return dict(accuracy=float(accuracy_score(y, pred)), balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                precision_macro=float(p), recall_macro=float(r), f1_macro=float(f), roc_auc_ovr=float(auc),
                confusion_matrix=cm.tolist(), per_class=per_class(cm, classes, y, proba))


out = dict(setup=dict(
    image_size=SIZE, epochs=6, max_per_class=MAXPC, split="70/15/15 stratified, seed 42", optimizer="Adam",
    learning_rate=1e-3, weight_decay=1e-4, lr_schedule="cosine annealing", batch_size=64,
    loss="class-weighted cross-entropy", augmentation="random horizontal flip + random shift (up to 4 px)",
    model_selection="best epoch by validation accuracy", device="CPU",
    normalization="ImageNet mean/std", classical_features="32x32x3 pixels -> standardize -> PCA(50)"),
    datasets={})
all_csv = {}
import csv
for r in csv.DictReader(open(os.path.join(ROOT, "results", "all_results.csv"))):
    all_csv[(r["dataset"], r["model"])] = r

for ds in DATASETS:
    print("==", ds, flush=True)
    z = np.load(os.path.join(CACHE, f"{ds}_{SIZE}_{MAXPC}.npz"), allow_pickle=True)
    X, y, split = z["X"], z["y"], np.array(z["split"])
    classes = json.load(open(os.path.join(CACHE, f"{ds}_{SIZE}_{MAXPC}.json")))["classes"]
    te = split == "test"
    summ = json.load(open(os.path.join(ROOT, "results", ds, "summary.json")))
    d = dict(task=summ["task"], classes=classes,
             split={s: int((split == s).sum()) for s in ["train", "val", "test"]},
             class_counts={c: int((y == i).sum()) for i, c in enumerate(classes)},
             test_class_counts={c: int(((y == i) & te).sum()) for i, c in enumerate(classes)},
             unsupervised=summ["unsupervised"], pca=summ["pca"], models={})
    # classical methods (same seeds as classical.py)
    res, preds, _, _ = run_classical(X, y, split, classes, out_dir=None)
    for m, (pred, proba) in preds.items():
        d["models"][m] = summarize(y[te], proba, classes)
        d["models"][m]["kind"] = "classical"
    # neural nets from saved weights
    T = to_tensor(X[te])
    for net in NETS:
        ck = torch.load(os.path.join(ROOT, "models", f"{ds}__{net}.pth"), map_location="cpu")
        model = build(ck["net"], len(ck["classes"]), ck["size"])
        model.load_state_dict(ck["state"]); model.eval()
        proba = predict(model, T, torch.device("cpu"))
        d["models"][net] = summarize(y[te], proba, classes)
        d["models"][net]["kind"] = "neural"
        r = summ["results"][net]
        d["models"][net].update(params=r["params"], train_seconds=r["train_seconds"],
                                best_val_accuracy=r["best_val_accuracy"], pretrained_weights=r["pretrained_weights"],
                                history=[dict(epoch=h[0], train_loss=h[1], train_acc=h[2], val_loss=h[3], val_acc=h[4])
                                         for h in OLD[ds][net]["hist"]],
                                weights_file=f"models/{ds}__{net}.pth",
                                weights_mb=round(os.path.getsize(os.path.join(ROOT, 'models', f'{ds}__{net}.pth')) / 1e6, 2))
    # check vs all_results.csv
    for m, v in d["models"].items():
        row = all_csv.get((ds, m))
        if row:
            diff = abs(float(row["accuracy"]) - v["accuracy"]); fd = abs(float(row["f1_macro"]) - v["f1_macro"])
            flag = "OK" if diff < 0.005 and fd < 0.005 else "MISMATCH"
            print(f"  {m:12s} acc {v['accuracy']:.4f} (csv {float(row['accuracy']):.4f}) f1 {v['f1_macro']:.4f} (csv {float(row['f1_macro']):.4f}) {flag}", flush=True)
    out["datasets"][ds] = d

json.dump(out, open(os.path.join(ROOT, "results", "metrics_full.json"), "w"), indent=1)
print("wrote results/metrics_full.json")

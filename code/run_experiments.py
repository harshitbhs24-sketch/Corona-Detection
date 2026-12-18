"""Run EVERY method on EVERY dataset with the same split and settings.

  python run_experiments.py --datasets-dir ../datasets --out ../results --models-dir ../models

Quick smoke test:  python run_experiments.py --max-per-class 100 --epochs 3 --size 64
"""
import argparse, json, os, time, torch, numpy as np, pandas as pd
from mlee.data import get_task, TASKS
from mlee.classical import run_classical
from mlee.deep import train_model, to_tensor, predict
from mlee.robust import train_model_robust
from mlee.live import Live
from mlee.evaluate import save_confusion, save_curves, report_text

ap = argparse.ArgumentParser()
ap.add_argument("--datasets-dir", default="../datasets")
ap.add_argument("--out", default="../results")
ap.add_argument("--models-dir", default="../models")
ap.add_argument("--only", nargs="*", help="dataset folder names to run (default: all found)")
ap.add_argument("--size", type=int, default=128, help="image size (use 224 on a GPU)")
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--batch-size", type=int, default=64)
ap.add_argument("--max-per-class", type=int, default=None, help="cap images per class (for CPU / quick runs)")
ap.add_argument("--nets", nargs="*", default=["mlp", "simple_cnn", "resnet18"])
ap.add_argument("--robust", action="store_true", help="strong augmentation, label smoothing 0.1, mixup 0.2, weight decay 5e-4 (v2)")
ap.add_argument("--tag", default="", help="save to <models-dir>/<tag> and <out>/<tag> so v1 is never overwritten")
ap.add_argument("--skip-classical", action="store_true", help="skip PCA/SVM/LogReg/k-means/GMM")
a = ap.parse_args()
CACHE = os.path.join(a.out, "_cache")      # always the shared cache of the untagged results folder
if a.tag:
    a.out = os.path.join(a.out, a.tag); a.models_dir = os.path.join(a.models_dir, a.tag)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", dev)
live = Live(a.out)
names = a.only or [d for d in sorted(os.listdir(a.datasets_dir)) if os.path.isdir(os.path.join(a.datasets_dir, d))]
rows = []
for name in names:
    print(f"\n=== {name} ===")
    out = os.path.join(a.out, name); os.makedirs(out, exist_ok=True); os.makedirs(a.models_dir, exist_ok=True)
    try:
        X, y, split, classes = get_task(a.datasets_dir, name, a.size, a.max_per_class, CACHE)
    except Exception as e:
        print("  SKIPPED:", e); continue
    counts = {s: int((split == s).sum()) for s in ["train", "val", "test"]}
    print("  classes:", classes, "| split:", counts)
    if all(os.path.exists(os.path.join(a.models_dir, f"{name}__{n}.pth")) for n in a.nets) and a.tag:
        print("  all requested models already exist in", a.models_dir, "-> skipping (resume)"); continue
    summary = dict(dataset=name, task=TASKS.get(name, name), classes=classes, split=counts, size=a.size,
                   epochs=a.epochs, device=str(dev), max_per_class=a.max_per_class, results={})
    te = split == "test"
    # --- classical ---
    if a.skip_classical:
        res, preds, unsup, info = {}, {}, {}, {}
    else:
        live.stage(name, 'classical (PCA / SVM / LogReg / k-means / GMM)')
        res, preds, unsup, info = run_classical(X, y, split, classes, out_dir=out)
    for m, r in res.items():
        summary["results"][m] = r
        live.done(name, m, r)
        save_confusion(y[te], preds[m][0], classes, f"{out}/cm_{m}.png", f"{name} - {m}")
        open(f"{out}/report_{m}.txt", "w").write(report_text(y[te], preds[m][0], classes))
    summary["unsupervised"] = unsup; summary["pca"] = info
    # --- neural nets ---
    for net in a.nets:
        size = a.size
        live.stage(name, net)
        trainer = train_model_robust if a.robust else train_model
        model, r, hist, proba = trainer(net, X, y, split, len(classes), size, a.epochs, a.lr, a.batch_size, dev, cb=lambda *c, _n=name, _m=net: live.epoch(_n, _m, *c))
        summary["results"][net] = r
        live.done(name, net, r)
        save_confusion(y[te], proba.argmax(1), classes, f"{out}/cm_{net}.png", f"{name} - {net}")
        save_curves(hist, f"{out}/curves_{net}.png", f"{name} - {net}")
        open(f"{out}/report_{net}.txt", "w").write(report_text(y[te], proba.argmax(1), classes))
        torch.save({"state": model.state_dict(), "classes": classes, "size": size, "net": net},
                   os.path.join(a.models_dir, f"{name}__{net}.pth"))
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    for m, r in summary["results"].items():
        rows.append(dict(dataset=name, model=m, **{k: r.get(k) for k in
                    ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr"]}))
if rows:
    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, "all_results.csv"), index=False)
    print("\n", df.round(3).to_string(index=False))
    try:
        import summarize; summarize.main(a.out)
    except Exception as e:
        print("summarize skipped:", e)
live.finish()

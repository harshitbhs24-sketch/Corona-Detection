"""Train the modality gate: chest_xray / brain_mri / malaria_cell / other.

Frozen ImageNet ResNet-18 features (512-d, 96 px) + logistic regression (class_weight balanced).
Fit on cached TRAIN splits (+ synthetic junk seed 0), validate on VAL (junk seed 1), report TEST (junk seed 2).
Saves models/modality_gate.joblib.
  python build_gate.py
"""
import os, sys, joblib, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from mlee.gate import CLASSES, DATASET_TO_MODALITY, features_uint8, make_junk

CACHE = os.path.join(ROOT, "results", "_cache")


def load(split):
    F, y = [], []
    for ds, mod in DATASET_TO_MODALITY.items():
        z = np.load(os.path.join(CACHE, f"{ds}_96_1500.npz"), allow_pickle=True)
        m = np.array(z["split"]) == split
        F.append(features_uint8(z["X"][m])); y += [CLASSES.index(mod)] * int(m.sum())
    return F, np.array(y)


def assemble(split, junk_seed, n_junk):
    F, y = load(split)
    Fj = features_uint8(make_junk(n_junk, junk_seed))
    return np.vstack(F + [Fj]), np.concatenate([y, np.full(n_junk, 3)])


if __name__ == "__main__":
    Xtr, ytr = assemble("train", 0, 3000)
    Xva, yva = assemble("val", 1, 700)
    Xte, yte = assemble("test", 2, 1000)
    best = None
    for C in [0.01, 0.1, 1.0]:
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xtr, ytr)
        a = accuracy_score(yva, clf.predict(Xva)); print(f"C={C}: val acc {a:.4f}", flush=True)
        if best is None or a > best[0]: best = (a, C, clf)
    _, C, clf = best
    pte = clf.predict(Xte)
    print(f"chosen C={C}  TEST accuracy {accuracy_score(yte, pte):.4f}")
    print(CLASSES); print(confusion_matrix(yte, pte)); print(classification_report(yte, pte, target_names=CLASSES, digits=4))
    joblib.dump(dict(clf=clf, classes=CLASSES, C=C, size=96), os.path.join(ROOT, "models", "modality_gate.joblib"))
    print("saved models/modality_gate.joblib")

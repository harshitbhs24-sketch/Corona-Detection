"""Metrics + plots shared by every method so comparisons are fair."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, confusion_matrix, classification_report)


def metrics(y, pred, proba=None, n_classes=None):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    out = dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
               precision_macro=p, recall_macro=r, f1_macro=f)
    if proba is not None:
        try:
            out["roc_auc_ovr"] = roc_auc_score(y, proba[:, 1] if proba.shape[1] == 2 else proba,
                                               multi_class="ovr", labels=list(range(proba.shape[1])))
        except ValueError:
            out["roc_auc_ovr"] = float("nan")
    return {k: float(v) for k, v in out.items()}


def save_confusion(y, pred, classes, path, title):
    cm = confusion_matrix(y, pred, labels=range(len(classes)))
    cmn = cm / cm.sum(1, keepdims=True).clip(1)
    fig, ax = plt.subplots(figsize=(1.2 * len(classes) + 3, 1.0 * len(classes) + 2.5))
    sns.heatmap(cmn, annot=cm, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax, cbar=False)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    plt.xticks(rotation=30, ha="right"); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def report_text(y, pred, classes):
    return classification_report(y, pred, target_names=classes, zero_division=0, digits=3)


def save_curves(hist, path, title):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(hist["train_loss"], label="train"); ax[0].plot(hist["val_loss"], label="val"); ax[0].set_title("Loss")
    ax[1].plot(hist["train_acc"], label="train"); ax[1].plot(hist["val_acc"], label="val"); ax[1].set_title("Accuracy")
    for a in ax: a.set_xlabel("epoch"); a.legend()
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)

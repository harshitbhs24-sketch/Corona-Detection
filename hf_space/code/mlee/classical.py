"""Classical ML from the syllabus: PCA, SVM, logistic regression, k-means, GMM (EM)."""
import warnings; warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, homogeneity_score
from .evaluate import metrics


def flat(X, size=32):
    """Downsample to size x size x 3 and flatten to a float vector in [0,1]."""
    import torch, torch.nn.functional as F
    t = torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255
    t = F.adaptive_avg_pool2d(t, size)
    return t.reshape(len(X), -1).numpy()


def run_classical(X, y, split, classes, n_comp=50, out_dir=None):
    F_ = flat(X)
    tr, va, te = (split == "train"), (split == "val"), (split == "test")
    sc = StandardScaler().fit(F_[tr])
    n_comp = min(n_comp, tr.sum() - 1, F_.shape[1])
    pca = PCA(n_components=n_comp, random_state=0).fit(sc.transform(F_[tr]))
    Z = pca.transform(sc.transform(F_))
    res, preds = {}, {}
    # --- supervised ---
    for name, clf in {"pca_svm_rbf": SVC(kernel="rbf", C=3, probability=True, class_weight="balanced", random_state=0),
                      "pca_logreg": LogisticRegression(max_iter=2000, class_weight="balanced")}.items():
        clf.fit(Z[tr], y[tr])
        proba = clf.predict_proba(Z[te]); pred = proba.argmax(1)
        res[name] = dict(metrics(y[te], pred, proba), val_accuracy=float((clf.predict(Z[va]) == y[va]).mean()))
        preds[name] = (pred, proba)
    # --- unsupervised (labels used ONLY to score cluster quality) ---
    k = len(classes)
    Z2 = Z[:, : min(10, Z.shape[1])]
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z2[tr])
    gm = GaussianMixture(n_components=k, covariance_type="diag", random_state=0, max_iter=200).fit(Z2[tr])
    unsup = {}
    for nm, lab in {"kmeans": km.predict(Z2[te]), "gmm_em": gm.predict(Z2[te])}.items():
        unsup[nm] = dict(ARI=float(adjusted_rand_score(y[te], lab)), NMI=float(normalized_mutual_info_score(y[te], lab)),
                         homogeneity=float(homogeneity_score(y[te], lab)))
    # --- PCA plots ---
    if out_dir:
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        ev = np.cumsum(pca.explained_variance_ratio_)
        ax[0].plot(ev); ax[0].set_title("PCA cumulative explained variance"); ax[0].set_xlabel("components")
        idx = np.random.RandomState(0).choice(np.where(te)[0], min(800, te.sum()), replace=False)
        for ci, c in enumerate(classes):
            m = y[idx] == ci; ax[1].scatter(Z[idx][m, 0], Z[idx][m, 1], s=8, label=c, alpha=.7)
        ax[1].set_title("PCA 2-D: true classes"); ax[1].legend(fontsize=6)
        lab = gm.predict(Z2[idx]); ax[2].scatter(Z[idx][:, 0], Z[idx][:, 1], c=lab, s=8, cmap="tab10", alpha=.7)
        ax[2].set_title("PCA 2-D: GMM (EM) clusters")
        fig.tight_layout(); fig.savefig(f"{out_dir}/pca_clusters.png", dpi=130); plt.close(fig)
    info = dict(pca_components=int(n_comp), variance_kept=float(pca.explained_variance_ratio_.sum()))
    return res, preds, unsup, info

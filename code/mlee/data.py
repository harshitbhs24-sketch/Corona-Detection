"""Dataset discovery, unified manifest, splits and image loading.

Every dataset lives in its own folder under datasets/. Each one is treated as
its own classification task (e.g. brain tumor types, skin lesion types ...).
Splits are stratified 70/15/15 with a fixed seed so every model sees the
same train / validation / test images.
"""
import os, glob, json
import numpy as np, pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SEED = 42

# Friendly names for known dataset folders (folder name -> task title)
TASKS = {
    "chest_covid_radiography": "Chest X-ray: COVID-19 / Pneumonia / Opacity",
    "chest_tb": "Chest X-ray: Tuberculosis",
    "brain_mri": "Brain MRI: Tumor type",
    "skin_ham10000": "Skin lesion type (HAM10000)",
    "eye_aptos": "Diabetic retinopathy grade (APTOS)",
    "malaria_cells": "Malaria blood cells",
}


def _images(root):
    out = []
    for d, _, fs in os.walk(root):
        for f in fs:
            if os.path.splitext(f)[1].lower() in IMG_EXT:
                out.append(os.path.join(d, f))
    return out


def _find_csv(root, *names):
    for p in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
        cols = set(pd.read_csv(p, nrows=1).columns.str.lower())
        if all(n in cols for n in names):
            return p
    return None


def build_manifest(ds_dir, name):
    """Return DataFrame[path, label] for one dataset folder."""
    root = os.path.join(ds_dir, name)
    imgs = _images(root)
    if not imgs:
        raise FileNotFoundError(f"no images found in {root}")
    by_stem = {os.path.splitext(os.path.basename(p))[0]: p for p in imgs}

    if name == "skin_ham10000":                       # labels in a csv (dx)
        csv = _find_csv(root, "image_id", "dx")
        df = pd.read_csv(csv)
        df["path"] = df["image_id"].map(by_stem)
        df = df.dropna(subset=["path"]).rename(columns={"dx": "label"})
        return df[["path", "label"]]
    if name == "eye_aptos":                           # labels in train.csv
        csv = _find_csv(root, "id_code", "diagnosis")
        df = pd.read_csv(csv)
        df["path"] = df["id_code"].map(by_stem)
        df = df.dropna(subset=["path"])
        df["label"] = df["diagnosis"].astype(str)
        return df[["path", "label"]]
    # default: class = name of the folder holding the image. Drop folders that
    # are just containers (train/test/val/images) by walking up if needed.
    generic = {"train", "test", "val", "valid", "validation", "images", "image", "data", "dataset", "png", "jpg"}
    labels = []
    for p in imgs:
        parent = os.path.basename(os.path.dirname(p))
        up = os.path.dirname(p)
        while parent.lower() in generic and os.path.abspath(up) != os.path.abspath(root):
            up = os.path.dirname(up); parent = os.path.basename(up)
        labels.append(parent)
    df = pd.DataFrame({"path": imgs, "label": labels})
    # keep only folders that look like classes (>= 20 images)
    keep = df["label"].value_counts()
    df = df[df["label"].isin(keep[keep >= 20].index)]
    # drop mask folders that some datasets ship next to images
    df = df[~df["label"].str.lower().str.contains("mask")]
    df = df.assign(_f=df["path"].map(os.path.basename)).drop_duplicates(["label", "_f"]).drop(columns="_f")  # nested duplicate copies (malaria)
    return df.reset_index(drop=True)


def make_split(df, max_per_class=None, seed=SEED):
    df = df.copy()
    if max_per_class:
        df = pd.concat([g.sample(min(len(g), max_per_class), random_state=seed)
                        for _, g in df.groupby("label")])
    classes = sorted(df["label"].unique())
    df["y"] = df["label"].map({c: i for i, c in enumerate(classes)})
    tr, rest = train_test_split(df, test_size=0.30, stratify=df["y"], random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=rest["y"], random_state=seed)
    df.loc[tr.index, "split"] = "train"; df.loc[va.index, "split"] = "val"; df.loc[te.index, "split"] = "test"
    return df.reset_index(drop=True), classes


def load_arrays(df, size):
    """Load all images as uint8 array [N, size, size, 3] (RGB)."""
    X = np.empty((len(df), size, size, 3), dtype=np.uint8)
    for i, p in enumerate(df["path"]):
        with Image.open(p) as im:
            X[i] = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR))
    return X


def get_task(ds_dir, name, size, max_per_class, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    key = os.path.join(cache_dir, f"{name}_{size}_{max_per_class}.npz")
    meta = key.replace(".npz", ".json")
    if os.path.exists(key):
        z = np.load(key, allow_pickle=True)
        info = json.load(open(meta))
        return z["X"], z["y"], np.array(z["split"]), info["classes"]
    mf = build_manifest(ds_dir, name)
    df, classes = make_split(mf, max_per_class)
    X = load_arrays(df, size)
    np.savez_compressed(key, X=X, y=df["y"].values, split=df["split"].values)
    json.dump({"classes": classes, "counts": df["label"].value_counts().to_dict()}, open(meta, "w"), indent=1)
    df.drop(columns=["path"]).to_csv(key.replace(".npz", "_manifest.csv"), index=False)
    return X, df["y"].values, df["split"].values, classes

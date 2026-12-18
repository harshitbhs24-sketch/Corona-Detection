# MLEE Project: multi-disease medical image classification

Classifies medical images (chest X-ray, brain MRI, blood cells) with classic machine learning and deep learning,
compares every method on identical data splits, and presents it all in a website you can click through.
Built on the earlier Corona-Detection project (github.com/harshitbhs24-sketch/Corona-Detection).

> **Served model: v2 (robust).** The website now predicts with the robust v2 SimpleCNN and ResNet-18 (`models\v2`, 10 epochs, strong augmentation incl. annotation overlays, label smoothing 0.1, mixup 0.2, weight decay 5e-4, temperature-scaled, own OOD statistics). v1 (standard training, 6 epochs) files and numbers are untouched and are shown for comparison on the Results page (version switch). To serve v1 instead, set the environment variable `MLEE_MODEL_VERSION=v1` before starting `website\backend\server.py` (default is `v2`). Public hosting: `hf_space\` is a ready-to-upload Hugging Face Space (see `hf_space\UPLOAD_STEPS.md`).

## Folder map

| Folder | What is inside |
|---|---|
| `code\` | The training pipeline (`run_experiments.py`), the `mlee` package, `export_metrics.py` for the website |
| `datasets\` | One folder per dataset + `_inventory.txt` (image counts) |
| `models\` | 12 trained weight files, `<dataset>__<net>.pth` |
| `results\` | Metrics, plots, logs. `metrics_full.json` feeds the website. `_cache\` = preprocessed 96 px arrays that make reruns fast |
| `website\` | The Scan Lab website (FastAPI backend + static frontend) |
| `hf_space\` | Upload-ready Hugging Face Space (website + v2 models + gate; see UPLOAD_STEPS.md) |
| `legacy_corona_app\` | The original chest-X-ray-only app, untouched |
| `report\` | Space for the written report |
| `.venv\` | Python 3.13 environment with PyTorch (CPU), scikit-learn, FastAPI, etc. |

## Quick start

Open the website (double-click, or run in a terminal):

    website\start_website.bat          # then open http://localhost:8000

Retrain everything (reduced CPU settings used so far; ~3.5 h on this laptop):

    cd code
    ..\.venv\Scripts\python.exe run_experiments.py --datasets-dir ..\datasets --out ..\results --models-dir ..\models ^
        --only chest_covid_radiography chest_tb brain_mri malaria_cells --size 96 --epochs 6 --max-per-class 1500
    # live progress page while it runs: results\live.html

Rebuild the website's metrics after retraining:

    cd code
    ..\.venv\Scripts\python.exe export_metrics.py      # writes results\metrics_full.json

## Datasets

| Folder | Dataset | Classes | Images on disk |
|---|---|---|---|
| `chest_covid_radiography` | COVID-19 Radiography Database | COVID, Lung_Opacity, Normal, Viral Pneumonia | 21,165 (+ masks) |
| `chest_tb` | Tuberculosis Chest X-ray Database | Normal, Tuberculosis | 4,200 |
| `brain_mri` | Brain Tumor MRI | glioma, meningioma, notumor, pituitary | 7,200 |
| `malaria_cells` | Cell Images for Detecting Malaria | Parasitized, Uninfected | 27,558 |
| `skin_ham10000` | HAM10000 | **not downloaded yet** | - |
| `eye_aptos` | APTOS 2019 Blindness Detection | **not downloaded yet** | - |

## Methods

PCA, SVM (RBF), logistic regression, k-means, Gaussian mixture (EM), MLP (backprop + gradient descent), a small CNN,
and ResNet-18 transfer learning. All use the same stratified 70/15/15 split (seed 42).

## Results so far (test set, reduced CPU run)

Accuracy / macro F1:

| Dataset | PCA+SVM | PCA+LogReg | MLP | Simple CNN | ResNet-18 |
|---|---|---|---|---|---|
| chest_covid_radiography | .849 / .853 | .702 / .705 | .718 / .719 | .751 / .756 | **.909 / .910** |
| chest_tb | .973 / .968 | .942 / .935 | .942 / .933 | .952 / .944 | **.994 / .993** |
| brain_mri | .891 / .890 | .753 / .752 | .701 / .694 | .797 / .793 | **.982 / .982** |
| malaria_cells | .718 / .718 | .678 / .678 | .658 / .657 | .853 / .853 | **.958 / .958** |

Full numbers (precision, recall, specificity, ROC-AUC, TP/FP/FN/TN per class, confusion matrices) are on the website's
Results page and in `results\metrics_full.json`.

## Model weights

`models\<dataset>__<net>.pth` for net in `mlp`, `simple_cnn`, `resnet18` (12 files). Each holds the state dict, class names,
image size and net name.

    import sys, torch; sys.path.insert(0, "code")
    from mlee.models import build
    ck = torch.load("models/brain_mri__simple_cnn.pth", map_location="cpu")
    model = build(ck["net"], len(ck["classes"]), ck["size"]); model.load_state_dict(ck["state"]); model.eval()
    # ck["classes"] -> class names; feed 96x96 RGB images normalized with ImageNet mean/std

## Honest caveats

- Reduced run: 96 px images, at most 1,500 images per class, 6 epochs, CPU only. Numbers will rise with a full run.
- Samples on the Analyze page are test-split images; uploads of other images are not guaranteed to work (the models only know these datasets).
- The malaria dataset shipped with every image twice (nested copy); the duplicate was removed.
- Research / coursework demo, not a medical diagnosis.

## Next steps

1. Download HAM10000 (skin) and APTOS 2019 (eye) into `datasets\skin_ham10000` and `datasets\eye_aptos`.
2. Full GPU run at 224 px on all images with more epochs (free Colab/Kaggle GPU works), then rerun `export_metrics.py`.
3. Write the report in `report\` using the tables and plots from the website.

## Out-of-distribution check (website)
A classifier always answers with one of its classes, so a screenshot can get '98% COVID'. The Analyze page therefore rejects tiny/blank images and compares the image's ResNet-18 features to the training features (code\build_ood.py -> models\*__resnet18_ood.npz, Mahalanobis distance, threshold = 99th percentile of validation). Genuine scans are wrongly flagged about 0.3-1.3% of the time. Detection of foreign images is strong for chest/brain models (~80-100%), but weak for the malaria model and between the two chest datasets (similar images). Confidence shown on the site is 'Model confidence', never accuracy.

## Modality gate (added after the OOD check)
`code\build_gate.py` trains a 4-way gate (chest_xray / brain_mri / malaria_cell / other) on frozen ImageNet ResNet-18 features + logistic regression, using the cached train splits plus synthetic junk (`code\mlee\gate.py`). Saved as `models\modality_gate.joblib`. /api/predict runs the gate first (other, <70% sure, or wrong kind -> flagged with a switch suggestion), then the Mahalanobis check, then the prediction. Test: gate 100% accurate on real test images and on new junk (optimistic: junk is easy to separate); wrong-kind and junk inputs 100% flagged; genuine images wrongly flagged 0.3-2.4%.

## Calibration and verdicts
Calibration (ECE 0.005-0.065 after temperature scaling) only holds for images like the test set; it cannot catch images from other sources. The website therefore shows a verdict (Confident / Uncertain / Not reliable) and a confidence range. On test images, accuracy in the Confident group is 98-100% vs 84-97% in the Uncertain group (see results\calibration.json and the Results page).

## Robust training v2 (not served yet)
`code\run_experiments.py --robust --tag v2 --skip-classical --nets simple_cnn resnet18 --epochs 10` trains with strong augmentation, label smoothing, mixup and weight decay 5e-4 into `models\v2` / `results\v2`. `code\stress_test.py` produces `results\stress_v1.json` / `stress_v2.json`; comparison in `results\robustness_v1_vs_v2.md`. The website's Results page has a Robustness tab; predictions still use v1 until v2 is reviewed and re-calibrated.

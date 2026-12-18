# MLEE code: multi-disease image classification

One pipeline, same split + settings for every method, on every dataset in ../datasets.

Methods (syllabus): PCA, SVM, logistic regression, k-means, GMM (EM), MLP (backprop + gradient descent),
SimpleCNN, ResNet-18 transfer learning.
Metrics: accuracy, balanced accuracy, macro precision / recall / F1, ROC-AUC, confusion matrix, per-class report,
training curves, PCA + cluster plots.

## Run
    pip install -r requirements.txt
    # quick check (CPU, a few minutes)
    python run_experiments.py --max-per-class 200 --epochs 5 --size 64
    # full run (GPU recommended, e.g. free Colab/Kaggle GPU)
    python run_experiments.py --size 224 --epochs 15

Outputs: ../results/<dataset>/ (plots, reports, summary.json), ../results/all_results.csv,
../results/comparison_f1.png, ../results/results_table.md, trained weights in ../models/.

Datasets are expected in ../datasets/<folder>: chest_covid_radiography, chest_tb, brain_mri,
skin_ham10000, eye_aptos, malaria_cells (see ../datasets/README.md). Use --only to run a subset.


## Extra
- export_metrics.py: recomputes full test metrics from models\ and the cache; writes results\metrics_full.json for the website.
- mlee\live.py: live progress page (results\live.html) during training.

- build_ood.py: Mahalanobis OOD detector per dataset (models\*__resnet18_ood.npz).
- build_gate.py + mlee\gate.py: modality gate (models\modality_gate.joblib).
- build_calibration.py: temperature scaling for all 12 models (models\calibration.json, results\calibration.json).
- stress_test.py: corruption stress test + cross-source check. mlee\robust.py: robust (v2) training.
- export_metrics_v2.py: metrics for the v2 models (results\metrics_full_v2.json). build_calibration.py / build_ood.py take a models dir (e.g. ..\models\v2).
- v2 (served) = run_experiments.py --robust --tag v2 --skip-classical --nets simple_cnn resnet18 --epochs 10 (weights in ..\models\v2).

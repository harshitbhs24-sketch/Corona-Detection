# models - trained weights

12 files named `<dataset>__<net>.pth`: datasets chest_covid_radiography, chest_tb, brain_mri, malaria_cells; nets
`mlp` (~28 MB), `simple_cnn` (~1.4 MB, the CNN), `resnet18` (~45 MB, ImageNet-pretrained then fine-tuned).
Each file is a dict: `state` (weights), `classes`, `size` (96), `net`. Load example is in the top-level README.
The best epoch (by validation accuracy) is what was saved. PCA/SVM/logistic regression are refit by `code\export_metrics.py` and not stored.

Also: *__resnet18_ood.npz (OOD detector parameters) and modality_gate.joblib (which-kind-of-image classifier), both used by the website.

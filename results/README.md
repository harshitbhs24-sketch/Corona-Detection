# results

- `all_results.csv`, `results_table.md`, `comparison_f1.png` - summary of the training run.
- `metrics_full.json` - everything the website shows (confusion matrices, TP/FP/FN/TN, ROC, histories). Made by `code\export_metrics.py`.
- `<dataset>\` - per-dataset confusion matrices (`cm_*.png`), learning curves (`curves_*.png`), `report_*.txt`, `pca_clusters.png`, `summary.json`.
- `train_log.txt`, `train_err.txt`, `live.html`/`live.json` - log and the live progress page of the last run.
- `_cache\` - preprocessed 96 px image arrays and manifests. Keep it: it makes reruns and `export_metrics.py` fast and guarantees the same split.

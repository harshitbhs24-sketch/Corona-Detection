---
title: MLEE Medical Image AI
emoji: 🩻
colorFrom: blue
colorTo: yellow
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Research demo for medical image AI, not a diagnosis
---

# MLEE Medical Image AI

> ## ⚠️ Research demo for coursework — **not a medical diagnosis**
> The models were trained on a few public datasets and can be confidently wrong on images from other sources.
> Do not use any result for a health decision, and do not upload real patient images you are not allowed to share.

A multi-disease image classifier (chest X-ray COVID-19 / TB, brain-tumor MRI, malaria blood cells) with:

- **Analyze**: upload an image or pick a sample → verdict (Confident / Uncertain / Not reliable), calibrated confidence range,
  second-model agreement, Grad-CAM heat-map. Inputs are checked by a modality gate and an out-of-distribution test.
- **Results / Training / Metrics explained / Methods**: every metric (accuracy, precision, recall, F1, ROC-AUC, TP/FP/FN/TN,
  confusion matrices), calibration, robustness stress test (v1 vs v2) and how the models were trained.

Served models: **v2 (robust)** — SimpleCNN and ResNet-18, 10 epochs, strong augmentation (crop, rotation, blur, JPEG, annotation overlays),
label smoothing 0.1, mixup 0.2, weight decay 5e-4, temperature-scaled. v1 numbers are shown for comparison on the Results page.
All inference runs on CPU. Source project: MLEE (coursework).



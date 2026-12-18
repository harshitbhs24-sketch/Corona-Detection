# Robustness: v1 (standard training) vs v2 (robust training)

v2 = strong augmentation (random resized crop, rotation, brightness/contrast, blur, JPEG, synthetic annotation overlays), label smoothing 0.1, mixup 0.2, weight decay 5e-4, 10 epochs. SimpleCNN and ResNet-18 only, same split, 96 px, <=1500 images per class.
Stress test: 18 corruptions (9 types at 2 strengths) on each dataset test split (96 px cached arrays). ECE = 15 bins, raw softmax. Annotation overlays used for training differ in shapes/colours/seeds from the stress-test overlays.

## chest_covid_radiography

| model | version | clean acc | clean macro-F1 | mean corrupted acc | worst corruption (acc) | ECE clean | mean ECE corrupted |
|---|---|---|---|---|---|---|---|
| resnet18 | v1 | 0.909 | 0.910 | 0.570 | noise (s=40) (0.257) | 0.024 | 0.336 |
| resnet18 | v2 | 0.902 | 0.904 | 0.812 | noise (s=40) (0.275) | 0.086 | 0.114 |
| simple_cnn | v1 | 0.751 | 0.756 | 0.595 | noise (s=40) (0.260) | 0.062 | 0.145 |
| simple_cnn | v2 | 0.733 | 0.731 | 0.647 | noise (s=40) (0.271) | 0.092 | 0.114 |

## chest_tb

| model | version | clean acc | clean macro-F1 | mean corrupted acc | worst corruption (acc) | ECE clean | mean ECE corrupted |
|---|---|---|---|---|---|---|---|
| resnet18 | v1 | 0.994 | 0.993 | 0.770 | annotations (8 marks) (0.324) | 0.011 | 0.180 |
| resnet18 | v2 | 0.982 | 0.979 | 0.927 | crop/zoom 0.6 (0.615) | 0.100 | 0.120 |
| simple_cnn | v1 | 0.952 | 0.944 | 0.858 | noise (s=40) (0.376) | 0.021 | 0.085 |
| simple_cnn | v2 | 0.930 | 0.919 | 0.873 | brightness/contrast strong (0.542) | 0.112 | 0.106 |

## brain_mri

| model | version | clean acc | clean macro-F1 | mean corrupted acc | worst corruption (acc) | ECE clean | mean ECE corrupted |
|---|---|---|---|---|---|---|---|
| resnet18 | v1 | 0.982 | 0.982 | 0.778 | annotations (8 marks) (0.371) | 0.006 | 0.121 |
| resnet18 | v2 | 0.973 | 0.973 | 0.909 | noise (s=40) (0.590) | 0.121 | 0.123 |
| simple_cnn | v1 | 0.797 | 0.793 | 0.566 | noise (s=40) (0.250) | 0.049 | 0.198 |
| simple_cnn | v2 | 0.737 | 0.741 | 0.650 | brightness/contrast strong (0.249) | 0.147 | 0.154 |

## malaria_cells

| model | version | clean acc | clean macro-F1 | mean corrupted acc | worst corruption (acc) | ECE clean | mean ECE corrupted |
|---|---|---|---|---|---|---|---|
| resnet18 | v1 | 0.958 | 0.958 | 0.837 | noise (s=40) (0.524) | 0.030 | 0.119 |
| resnet18 | v2 | 0.944 | 0.944 | 0.877 | noise (s=40) (0.538) | 0.099 | 0.087 |
| simple_cnn | v1 | 0.853 | 0.853 | 0.745 | brightness/contrast strong (0.500) | 0.073 | 0.135 |
| simple_cnn | v2 | 0.896 | 0.895 | 0.821 | brightness/contrast strong (0.500) | 0.090 | 0.105 |

## Cross-source check (Normal chest X-rays of one dataset fed to the other chest model; % predicted Normal)

| case | v1 | v2 |
|---|---|---|
| chest_covid_radiography Normal -> chest_tb simple_cnn | 88.9% | 86.7% |
| chest_covid_radiography Normal -> chest_tb resnet18 | 100.0% | 100.0% |
| chest_tb Normal -> chest_covid_radiography simple_cnn | 76.9% | 83.6% |
| chest_tb Normal -> chest_covid_radiography resnet18 | 80.0% | 90.7% |

## Anatomy image from the internet (204x195 px, coloured labels), top class and raw confidence

| model | image | v1 | v2 |
|---|---|---|---|
| COVID ResNet-18 | original | COVID 99% | Normal 75% |
| COVID ResNet-18 | greyscale | COVID 79% | Normal 71% |
| TB ResNet-18 | original | Normal 69% | Normal 85% |
| TB ResNet-18 | greyscale | Normal 100% | Normal 86% |
| COVID SimpleCNN | original | Normal 71% | Normal 83% |
| TB SimpleCNN | original | Normal 97% | Normal 82% |

## Honest summary

- v2 is slightly worse on clean test data for most models (ResNet-18 -0.7 to -1.2 points; SimpleCNN -1.8 to -6 points, except malaria +4.3), but much more robust: ResNet-18 mean corrupted accuracy rose from 0.57-0.84 to 0.81-0.93 (largest gains on annotations, blur, low resolution, strong brightness/contrast).
- Clean-image calibration got worse (ResNet-18 clean ECE ~0.01-0.03 -> ~0.09-0.12, expected with label smoothing and mixup); it would need re-calibration (temperature scaling) before v2 is served. ECE under corruption improved for COVID/TB-ResNet and malaria, and is about unchanged for brain MRI.
- Noise (sigma 40) and strong crop/zoom remain hard for all models. Cross-source Normal rate improved for TB->COVID (80% -> 91%) but COVID->TB ResNet was already 100% and the SimpleCNN fell slightly (88.9% -> 86.7%).
- The anatomy image is now called Normal (not COVID 99%) by both v2 COVID models. That is the plausible reading of a textbook normal chest radiograph, but one image is anecdotal.
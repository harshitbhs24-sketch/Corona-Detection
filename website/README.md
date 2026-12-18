# website - MLEE Scan Lab

One command starts everything: `start_website.bat`, then open http://localhost:8000.

- `backend\server.py` - FastAPI app. Endpoints: `/api/meta`, `/api/metrics`, `/api/samples`, `/api/predict` (ResNet-18 + Grad-CAM),
  `/api/weights` (+ download), `/api/plot/<dataset>/<file>`. Also serves the frontend and `backend\samples\` (24 test images).
- `frontend\` - plain HTML/CSS/JS (no Node needed): `index.html`, `style.css`, `app.js`. Chart.js and fonts load from a CDN, so you need internet.
- Pages: Home, Analyze (try the model), Results (all metrics, confusion matrices, ROC), Training, Metrics explained, Methods.
- Data comes from `..\results\metrics_full.json` (made by `code\export_metrics.py`) and `..\models\*.pth`.
- Palette: midnight black `#030407`, electric cobalt `#1558C9`, acid lime `#D4FF24` (the single accent).

## Safety checks on /api/predict
- Images under 64 px or almost blank are rejected with a friendly message.
- Out-of-distribution check: Mahalanobis distance of the ResNet-18 512-d features to the train-split features (fitted by code\build_ood.py, files models\*__resnet18_ood.npz); threshold = 99th percentile of validation distances. Over the limit -> amber warning, greyed-out result, and a suggestion if another dataset fits. Fires on ~1% of genuine scans by design; weak for the malaria model (see master README).

## Modality gate (added after the OOD check)
`code\build_gate.py` trains a 4-way gate (chest_xray / brain_mri / malaria_cell / other) on frozen ImageNet ResNet-18 features + logistic regression, using the cached train splits plus synthetic junk (`code\mlee\gate.py`). Saved as `models\modality_gate.joblib`. /api/predict runs the gate first (other, <70% sure, or wrong kind -> flagged with a switch suggestion), then the Mahalanobis check, then the prediction. Test: gate 100% accurate on real test images and on new junk (optimistic: junk is easy to separate); wrong-kind and junk inputs 100% flagged; genuine images wrongly flagged 0.3-2.4%.

## Confidence handling (verdict)
/api/predict returns a verdict instead of a single percentage: calibrated (temperature scaling, models\calibration.json from code\build_calibration.py) ResNet-18 probabilities averaged over 8 test-time-augmentation views; Confident = average >= 0.85, spread (std of top-class probability) <= 0.05 and the simple CNN agrees; otherwise Uncertain; Not reliable if the gate / Mahalanobis flags it or the file looks like a web image (coloured labels on X-ray/MRI > 1% of pixels, < 128 px, heavy JPEG/WebP compression; malaria crops are exempt from the size rule). Test images used for checks: backend\samples\_tests.

## Model version (v1 / v2)
The backend serves **v2** by default (robust SimpleCNN + ResNet-18 in `..\models\v2`: 10 epochs, strong augmentation, label smoothing 0.1, mixup 0.2, weight decay 5e-4; calibration `models\v2\calibration.json`; OOD stats `models\v2\*__resnet18_ood.npz`; modality gate shared). Switch back with `set MLEE_MODEL_VERSION=v1` before running `server.py`. The Results page has a v1/v2 switch (`/api/metrics?version=`, `/api/calibration?version=`) and a Robustness tab (`/api/stress`). v1 files are untouched.

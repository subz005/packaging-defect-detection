# Packaging Defect Detection

A quality-control web app for FMCG packaging lines. A YOLOv8 model finds eight kinds of packaging defects in images, recorded video and live camera feeds. A Flask dashboard turns those detections into inspection records, cost estimates, alerts and reports.

## What it does

- **Inspection**: upload an image or a video, or scan live from a laptop, Android or iPhone camera, or an IP/RTSP stream. Each item gets a PASS, FAIL or HOLD decision based on per-class confidence thresholds.
- **Explainability**: saliency heatmaps show which part of the image led to a detection.
- **Barcode and OCR**: reads barcodes and printed labels with pyzbar and Tesseract.
- **Analytics**: defect trends, statistical process control charts, forecasting, and loss and ROI estimates from editable cost profiles.
- **Review queue**: low-confidence detections wait for a person to label them, and those labels feed the next retraining run.
- **MLOps**: model versioning, scheduled retraining with promotion, drift monitoring, and a YOLO/RT-DETR benchmark runner.
- **AI agent**: explains inspection results through any OpenAI-compatible LLM endpoint, with an offline rule-based fallback.
- **Operations**: role-based access (admin, quality manager, operator), an audit trail, e-mail alerts for critical defects, PDF/Excel exports and a REST API.

## Defect classes

`bottle_label_defect` · `biscuit_packet_damage` · `carton_damage` · `metal_defect` · `steel_defect` · `wood_defect` · `plastic_defect` · `paper_cardboard_defect`

## Model results

YOLOv8n fine-tuned by transfer learning, evaluated on a held-out test set of 399 images (689 labelled defects):

| Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | CPU latency |
|---|---|---|---|---|
| 0.873 | 0.632 | 0.734 | 0.600 | 111 ms/image (about 9 FPS) |

| Class | Precision | Recall | mAP@0.5 |
|---|---|---|---|
| bottle_label_defect | 1.000 | 0.992 | 0.995 |
| biscuit_packet_damage | 0.996 | 1.000 | 0.995 |
| wood_defect | 0.993 | 1.000 | 0.995 |
| carton_damage | 0.841 | 0.737 | 0.860 |
| paper_cardboard_defect | 0.623 | 0.667 | 0.651 |
| plastic_defect | 0.807 | 0.500 | 0.568 |
| steel_defect | 0.724 | 0.157 | 0.551 |
| metal_defect | 1.000 | 0.000 | 0.261 |

**Known limitation:** the model rarely finds metal and steel defects (recall 0.00 and 0.16). Those classes have few training examples. `scripts/prepare_balanced_dataset.py` and `scripts/train_balanced_yolo.py` are there to rebalance and retrain them.

Confusion matrices, precision-recall curves and sample predictions are in [`artifacts/evaluation/`](artifacts/evaluation/).

## Getting started

### Requirements

- Python 3.11 or later
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) and the zbar library, for the barcode and OCR page

### Install and run

```bash
git clone https://github.com/subz005/packaging-defect-detection.git
cd packaging-defect-detection
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # then edit .env
python run_dashboard.py
```

Open http://127.0.0.1:5000. The trained model `models/best.pt` is included, so detection works straight away.

When `AUTH_ENABLED=true`, sign in as `admin`, `manager` or `operator` with the passwords you set in `.env`. A password you leave blank is replaced by a random one, printed in the terminal the first time the app starts. Set `FLASK_SECRET_KEY` to a long random value to stay signed in across restarts.

Without a `.env` file sign-in is off, and anyone on your network can use the app as an administrator.

### Docker

```bash
cp .env.example .env
docker compose up --build
```

### Phone cameras

Mobile browsers only allow camera access over HTTPS. On Windows, `RUN_UNIFIED_HTTPS_WINDOWS.bat` starts the app behind a temporary Cloudflare tunnel, so a phone can use the live inspection page.

## Training your own model

The dataset is not included in this repo. Put a YOLO-format dataset in `dataset/images/{train,val,test}` and `dataset/labels/{train,val,test}` with the class list in `data.yaml`, then run:

```bash
python validate_dataset.py
python train_transfer_updated.py --data data.yaml --model yolov8n.pt --epochs 80 --imgsz 640
python scripts/evaluate_model.py
```

`convert_roboflow_tf_to_yolo_8class.py`, `reduce_dataset_classes.py` and `split_dataset.py` convert, filter and split a dataset exported from Roboflow. The notebook in `notebooks/` covers the whole training and evaluation run.

## Project structure

```
app/          Flask app, detector, tracking, explainability, alerts, LLM agent, database
templates/    Dashboard pages
static/       CSS, JavaScript, images
scripts/      Evaluation, benchmarking, balanced retraining, scheduled retraining
models/       Trained YOLOv8 weights (best.pt)
artifacts/    Evaluation metrics and plots
config/       Class thresholds, cost profiles, ROI assumptions
notebooks/    Training and evaluation notebook
tests/        pytest suite (detector, routes, agent)
Test Images/  Sample packaging images for trying the app
```

## Tests

```bash
pytest -q
```

GitHub Actions runs the same tests on every push.

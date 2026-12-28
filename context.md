# Context - Intelligent Traffic Sign Detection and Recognition System

Compressed project handoff. Update this file after major milestones.

## 1. Objective

Build a two-stage traffic-sign pipeline:

```text
Image/video frame
  -> Stage 1: fine-tuned YOLOv8s detector (GTSDB)
  -> Stage 2: custom 43-class SignCNN (GTSRB)
  -> Annotated boxes, sign names, and confidences
```

## 2. Main decisions

- Detection label: one class, `"sign"`, so every GTSDB box remains usable.
- GTSDB is used for location and GTSRB for classification.
- GTSDB official 43 class IDs are shared with GTSRB.
- Detection training uses `imgsz=1280` because the median sign is only 38 px.
- GTSRB crops are split by physical track; train and val have zero track overlap.
- Classification crops are ROI-tight and resized to 48x48.
- The Stage 2 network is a custom CNN, not a pretrained classifier.
- Run commands from the repository root.

## 3. Datasets

### GTSDB detection

- 900 scenes, 1360x800 PPM images.
- 600 train images: 852 boxes.
- 120 validation images: 178 boxes.
- 300 held-out test images: 361 boxes.
- YOLO preparation produces `data/yolo/gtsdb/`.
- Converted labels use class 0 for every sign.

### GTSRB classification

- 39,209 training images and 12,630 official test images.
- 43 classes, filenames grouped into 30-frame tracks.
- ROI crops at 48x48:
  - 33,359 train
  - 5,850 val
  - 12,630 test
- Prepared under `data/gtsrb_cls/`.

## 4. Repository layout

```text
scripts/common/
  sign_classes.py       class names and label metadata
  sign_cnn.py           custom CNN and model loader
  check_environment.py  CUDA/weights smoke test

scripts/data_prep/
  prepare_gtsdb.py
  prepare_gtsrb.py
  preview_gtsdb.py

scripts/detector/
  train_detector.py     YOLO pilot
  train_gtsdb_cv.py     5-fold CV, final model, test evaluation

scripts/analysis/
  plot_metrics.py
  test_random.py
  evaluate_pipeline.py  combined detector/classifier evaluation

scripts/classifier/
  train_gtsrb_cnn.py
  evaluate_cnn.py
  plot_cls_metrics.py
  test_random_cls.py

scripts/inference/
  predict.py            image, video, and webcam pipeline

app.py                  Streamlit interface
requirements.txt
```

## 5. Environment

- Windows
- Python 3.13
- PyTorch 2.14.1+cu130
- CUDA available on the project machine
- Ultralytics 8.4.235
- OpenCV, pandas, matplotlib, and scikit-learn installed

The GTSDB and GTSRB `data/` directories are gitignored.

## 6. Stage 1 - Detection

The Stage 1 trainer uses:

- YOLOv8s pretrained on COCO.
- Stage A: 10 epochs, frozen backbone, AdamW, `lr0=0.002`.
- Stage B: unfrozen network, AdamW, `lr0=0.0006`, up to 90 epochs.
- Five-fold cross-validation, followed by a final model on all 600 images.
- Early stopping uses fitness = mAP50-95.

### Held-out test results

| Metric | Result |
|---|---:|
| Precision | 0.9835 |
| Recall | 0.9945 |
| mAP50 | 0.9990 |
| mAP50-95 | 0.9022 |

- Mean 5-fold mAP50-95: 0.8789.
- Final model: `runs/detect/final_B/weights/best.pt`.
- Stage 1 training state: `runs/detect/train_state.json`.

The training script is resumable. Rerunning
`python scripts/detector/train_gtsdb_cv.py --stage all` skips completed stages
and resumes interrupted stages from `last.pt`.

## 7. Stage 2 - Classification

Hand-built `SignCNN`:

```text
48x48 RGB
  -> Conv/BN/ReLU x2 + pool, repeated at 32/64/128/256 channels
  -> Global average pooling
  -> Dropout 0.4
  -> FC 256 -> ReLU -> FC 43
```

Training used CrossEntropy with label smoothing, AdamW, warmup/cosine
scheduling, no horizontal flip, batch 128, and AMP. Training ran 48 epochs;
the best checkpoint was epoch 37.

### Held-out test results

| Metric | Result |
|---|---:|
| Top-1 accuracy | 0.9956 |
| Macro-F1 | 0.9941 |

- Test-set images: 12,630.
- Deliverable: `runs/cls/full/best.pt`.
- Curves: `runs/cls/plots/training_curves.png`.
- Confusion matrix: `runs/cls/confusion_matrix.png`.
- Per-class metrics: `runs/cls/results.json`.

Weakest F1 values were concentrated in rare restriction/end-sign classes,
especially class 42 (0.947) and class 6 (0.962).

The Stage 2 trainer is resumable from
`runs/cls/<run>/train_state.json` and `last.pt`.

## 8. Combined evaluation

`scripts/analysis/evaluate_pipeline.py` runs both trained models on the 300-image
GTSDB held-out test split.

| Metric | Result |
|---|---:|
| Detection precision | 0.9377 |
| Detection recall | 1.0000 |
| Combined precision | 0.9377 |
| Combined recall | 1.0000 |
| Class accuracy given matched box | 1.0000 |
| Oracle accuracy on GT crops | 1.0000 |

- 361/361 ground-truth signs were detected.
- 361/361 matched signs were classified correctly.
- 24 false-positive background detections.
- 0 missed detections.
- 0 wrong classifications among matched boxes.
- Full details: `runs/combined/results.json`.

## 9. Streamlit interface

`app.py` exposes:

- image, webcam, and video modes
- detector confidence control
- optional labels on the annotated frame
- detected-sign crop gallery for images
- sign name, class ID, bounding box, and three confidence values
- Stage 1, Stage 2, and combined metrics
- confusion matrix and training curves

### Video workflow (session-memory cache)

- The first pass analyses every frame silently (progress bar only, no
  per-frame display) and saves per-frame detections in
  `st.session_state.video_state`, keyed by the upload's SHA-256.
- An "Analyse every frame" toggle ignores the frame-count slider and
  processes the whole video (slider is disabled while it is on); frames
  beyond a previous, smaller limit are queued as new targets.
- Saved results are rendered into an H.264 mp4 (ffmpeg pipe, OpenCV mp4v
  fallback) and shown in a native video player; boxes + class name +
  classifier confidence appear on signs during playback.
- A **Replay** button re-runs only frames where no sign was found (empty
  result list); frames that already have detections are never re-analysed.
  Each retry increments the pass counter and re-renders.
- Cache invalidation happens only when a different video is uploaded.
  Confidence slider changes apply to future passes only.
- Results live in session memory only (lost on browser/server restart).
  On-disk caching keyed by video hash is a noted future option.

Start it with:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 10. Reproduction commands

Run these from the repository root:

```bash
# Data preparation
python scripts/data_prep/prepare_gtsdb.py
python scripts/data_prep/prepare_gtsrb.py

# Stage 1
python scripts/detector/train_gtsdb_cv.py --stage all
python scripts/analysis/plot_metrics.py
python scripts/analysis/test_random.py

# Stage 2
python scripts/classifier/train_gtsrb_cnn.py --pilot
python scripts/classifier/train_gtsrb_cnn.py
python scripts/classifier/evaluate_cnn.py
python scripts/classifier/plot_cls_metrics.py --run full
python scripts/classifier/test_random_cls.py

# Combined and inference
python scripts/analysis/evaluate_pipeline.py
python scripts/inference/predict.py --source path/to/photo.jpg
python scripts/inference/predict.py --source video.mp4

# Streamlit
streamlit run app.py
```

Random-test scripts default to six images/crops.

## 11. Current status

- Stage 1 complete: trained, evaluated, resumable.
- Stage 2 complete: trained, evaluated, resumable.
- Combined evaluator complete.
- End-to-end CLI inference complete.
- Streamlit interface complete; video mode reworked to cached per-frame
  results + rendered player + replay of sign-less frames (session memory).
- Webcam needs a live camera test.
- A written final report and deeper failure analysis remain.
- Additional dataset escalation is optional; Stage 1 is already strong.

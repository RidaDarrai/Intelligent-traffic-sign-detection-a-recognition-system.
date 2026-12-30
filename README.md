# Intelligent Traffic Sign Detection and Recognition System

Two-stage computer-vision pipeline:

```
Input (image / video frame)
   │
   ▼
Stage 1 — Detection      YOLO fine-tuned on GTSDB, single class ("sign")
   │                     → bounding boxes
   ▼
Stage 2 — Classification Custom CNN on GTSRB, 43 classes
   │                     → category + confidence
   ▼
Output: boxes + labels + confidence scores
```

Rationale for the split: YOLO is good at *locating* objects, the CNN is good at
*telling closely related signs apart* (e.g. speed-limit 60 vs 70). Each stage is
trained and evaluated independently, so both get proper metrics.

## Datasets

| Stage | Dataset | Size | Split |
|---|---|---|---|
| Detection | **GTSDB** (IJCNN 2013) | 900 scenes 1360×800, 1,213 boxes | 480 train / 120 val / 300 test |
| Classification | **GTSRB** (IJCNN 2011) | 51,839 sign crops, 43 classes | 33,359 train / 5,850 val / 12,630 test |

Key data decisions:

- **Single detection class.** GTSRB class IDs are shared by both datasets, but
  GTSDB's official 3-group scheme (prohibitory / mandatory / danger) leaves 186
  of 852 training boxes unassigned — including stop and yield. Detecting one
  class ("sign") keeps every box and defers the categorisation to stage 2.
- **Leakage-free classification split.** GTSRB groups 30 consecutive frames of
  the same physical sign into a "track". The val split holds out whole tracks
  (verified: 0 track overlap), and the official test set is used untouched.
- **Crops are ROI-tight**, matching what stage 1 will hand over at inference.
- **Detection trains at `imgsz=1280`.** Median sign is 38 px; at 640 it would
  shrink to ~18 px (495 boxes under 16 px), at 1280 only 7 do.

## Repository layout

```
scripts/
  common/             shared modules (imported by other scripts)
    sign_classes.py     43 class names + GTSDB grouping tags
    sign_cnn.py         hand-built SignCNN model definition (stage 2)
    check_environment.py CUDA / GPU / weight-download smoke test
  data_prep/          dataset download, conversion, inspection
    peek_zip.py         list a remote zip via HTTP range requests
    prepare_gtsdb.py    GTSDB gt.txt -> YOLO labels + dataset yaml + stats
    prepare_gtsrb.py    GTSRB -> ROI crops, track-aware split, manifests
    preview_gtsdb.py    random images + GT boxes in a window
  detector/           Stage 1 training (YOLO on GTSDB)
    train_detector.py   3-epoch pilot: does it work at all?
    train_gtsdb_cv.py   5-fold CV + final model + test eval (resumable)
  analysis/           Stage 1 evaluation & visualisation
    plot_metrics.py     metrics/losses/lr over epochs -> windows + PNGs
    test_random.py      random-image predictions vs GT, TP/FP/FN readout
  classifier/          Stage 2 training & evaluation (43-class CNN)
    train_gtsrb_cnn.py  trainer: AdamW + warmup/cosine, resumable, --pilot
    evaluate_cnn.py     top-1 / per-class F1 / confusion matrix -> results.json
    plot_cls_metrics.py loss + accuracy + lr curves -> PNG
    test_random_cls.py  random crops: GT vs prediction + confidence grid
  inference/           end-to-end (both stages chained)
    predict.py          image / video / webcam -> boxes + labels + confidence
data/                 datasets (gitignored, see below)
```

## Reproducing the data

```bash
# 1. download (from the official ERDA archives)
#    GTSDB: https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/
#    GTSRB: https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/
#    -> data/raw/FullIJCNN2013.zip, GTSRB_Final_{Training,Test}_Images.zip,
#       GTSRB_Final_Test_GT.zip, gt.txt
# 2. extract
tar -xf data/raw/FullIJCNN2013.zip         -C data/gtsdb
tar -xf data/raw/GTSRB_Final_Training_Images.zip -C data/gtsrb
tar -xf data/raw/GTSRB_Final_Test_Images.zip     -C data/gtsrb
tar -xf data/raw/GTSRB_Final_Test_GT.zip         -C data/gtsrb
# 3. convert
python scripts/data_prep/prepare_gtsdb.py            # -> data/yolo/gtsdb/
python scripts/data_prep/prepare_gtsrb.py            # -> data/gtsrb_cls/
```

## Results

| Stage | Model | Split | Metric | Score |
|---|---|---|---|---|
| 1 — detection | YOLOv8s, single "sign" class | GTSDB held-out test (300 imgs) | P / R | **0.9835 / 0.9945** |
| | | | mAP50 / mAP50-95 | **0.999 / 0.9022** |
| 2 — classification | hand-built SignCNN (1.25M params) | GTSRB official test (12,630 imgs) | top-1 accuracy | **0.9956** |
| | | | macro-F1 | **0.9941** |

Stage 1: 5-fold CV mean mAP50-95 0.8789 (spread 2.1%), final model early-
stopped at epoch 77/90. Stage 2: 48 epochs, early-stopped (best epoch 37,
val acc 0.9993), ~15 min on an RTX 3060. Full details in `context.md`.

## Training & inference

```bash
# Stage 1 — detector (GTSDB YOLO): resumable, ~5 h for everything
python scripts/detector/train_gtsdb_cv.py --stage all
python scripts/analysis/plot_metrics.py          # metric curves -> PNGs
python scripts/analysis/test_random.py           # random images vs GT

# Stage 2 — classifier (GTSRB CNN): resumable, ~15 min
python scripts/classifier/train_gtsrb_cnn.py --pilot   # 2-epoch smoke test
python scripts/classifier/train_gtsrb_cnn.py           # full run
python scripts/classifier/evaluate_cnn.py              # test acc + F1 + matrix
python scripts/classifier/plot_cls_metrics.py          # loss/acc/lr curves

# End-to-end: detect -> crop -> classify -> overlay
python scripts/inference/predict.py --source path/to/photo.jpg
python scripts/inference/predict.py --source video.mp4
python scripts/inference/predict.py --source 0         # webcam, q to quit
```

## Streamlit demo

```bash
pip install -r requirements.txt
streamlit run app.py
```

Weights: `runs/detect/final_B/weights/best.pt` (stage 1) and
`runs/cls/full/best.pt` (stage 2). Both are committed.

`requirements.txt` installs CPU-only PyTorch. For GPU inference, install the
CUDA build of `torch` and `torchvision` first.

### Deploying to Streamlit Community Cloud

On [share.streamlit.io](https://share.streamlit.io), create an app from this
repository with `app.py` as the entrypoint and Python 3.13 (Advanced settings).
`packages.txt` lists the system packages it installs. Inference runs on CPU
there, so keep videos short.

## Citations

- Houben et al., *Detection of Traffic Signs in Real-World Images: The German
  Traffic Sign Detection Benchmark*, IJCNN 2013.
- Stallkamp et al., *The German Traffic Sign Recognition Benchmark*, IJCNN 2011.

The GTSDB `ReadMe.txt` states the data is free to use for any purpose (citation
requested). GTSRB is distributed for research and benchmarking use — check the
license notice in each archive before any commercial use.

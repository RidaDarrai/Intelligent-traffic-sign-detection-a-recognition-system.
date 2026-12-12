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
  sign_classes.py     43 class names + GTSDB grouping tags
  peek_zip.py         list a remote zip via HTTP range requests
  prepare_gtsdb.py    GTSDB gt.txt -> YOLO labels + dataset yaml + stats
  prepare_gtsrb.py    GTSRB -> ROI crops, track-aware split, manifests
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
python scripts/prepare_gtsdb.py            # -> data/yolo/gtsdb/
python scripts/prepare_gtsrb.py            # -> data/gtsrb_cls/
```

## Citations

- Houben et al., *Detection of Traffic Signs in Real-World Images: The German
  Traffic Sign Detection Benchmark*, IJCNN 2013.
- Stallkamp et al., *The German Traffic Sign Recognition Benchmark*, IJCNN 2011.

The GTSDB `ReadMe.txt` states the data is free to use for any purpose (citation
requested). GTSRB is distributed for research and benchmarking use — check the
license notice in each archive before any commercial use.

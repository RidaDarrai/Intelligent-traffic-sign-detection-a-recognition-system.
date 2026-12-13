# Context — Intelligent Traffic Sign Detection and Recognition System

Compressed record of the project setup session (Dec 12–13, 2026).
Read this to resume work without re-reading the whole conversation.

---

## 1. Project objective

Two-stage computer-vision pipeline that detects traffic signs in images/video,
identifies their category, and displays labels + confidence scores.

```
Input (image / video frame)
  → Stage 1: YOLO fine-tuned on GTSDB  → bounding boxes
  → Stage 2: own CNN trained on GTSRB  → class + confidence
  → Output: boxes + labels + confidences
```

Requirements: locate signs, classify them, show confidences, process video
frames continuously, evaluate with standard object-detection metrics.

## 2. Key decisions made

| Decision | Choice | Why |
|---|---|---|
| Architecture | Two-stage (detector → classifier) | Two separately gradeable components; YOLO locates, CNN separates near-identical signs (speed-limit 60 vs 70) |
| Detection label space | **Single class "sign"** (Option A) | GTSDB's official 3-group scheme (prohibitory/mandatory/danger) leaves 186 of 852 training boxes unassigned — including stop (14), yield (13), priority road (12), no entry (17), and all "restriction ends" signs. Single class keeps every box; categorisation belongs to stage 2 anyway. Also makes merging foreign datasets trivial (everything → class 0). |
| Datasets | GTSDB (detection) + GTSRB (classification) | Same authors, shared 43-class label space (GTSDB ClassIDs *are* GTSRB IDs), no mapping layer needed |
| Detection input size | `imgsz=1280` | Measured: median sign 38 px; at 640 → 17.9 px with 495 boxes below 16 px; at 1280 → 35.8 px with only 7 below 16 px |
| Classification split | **By track** (30 frames = one physical sign) | Prevents near-duplicate leakage; verified 0 track overlap |
| Classification input | ROI-tight crop, 48×48 | Matches the input stage 2 will receive at inference (detector's crop), not the padded dataset image |

## 3. Datasets — verified facts

### GTSDB (stage 1), IJCNN 2013
- Source: `https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/`
- 900 scenes, 1360×800 PPM (3.1 MB each), extracted to `data/gtsdb/FullIJCNN2013/`
- Annotation format (6 columns, **not** the 8-column format the docs claim):
  `00000.ppm;leftCol;topRow;rightCol;bottomRow;ClassID`
- Archive `gt.txt` = 1,213 annotations covering all 900 images; the standalone
  `gt.txt` download = first 852 lines = **train** GT (ERDA's page calls it
  "test dataset" — that wording is wrong/misleading)
- Split (verified by reading zip central directories remotely):
  - train `00000–00599` = 600 images, 852 boxes, 506 with signs, 94 negatives
  - test `00600–00899` = 300 images, 361 boxes, 235 with signs, 65 negatives
  - `TestIJCNN2013.zip` renumbers its images to `00000–00299` (irrelevant —
    `FullIJCNN2013` keeps one sequence)
- Contains 43 class folders with 1,213 pre-cropped sign images (bonus; `gt.txt`
  is the ground truth — one off-by-one: train zip has 853 crops vs 852 lines)
- Class distribution of the 852 train boxes: prohibitory 396, danger 156,
  mandatory 114, **unassigned 186** (IDs 6,12,13,14,17,32,41,42 = the "other"
  tag in the official ReadMe)
- `ReadMe.txt` says free to use for any purpose, citation requested

### GTSRB (stage 2), IJCNN 2011
- Source: `https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/`
- 39,209 train (43 class folders `00000`–`00042`) + 12,630 test, PPM, 15–250 px
- Per-class `GT-<id>.csv`: `Filename;Width;Height;Roi.X1;Roi.Y1;Roi.X2;Roi.Y2;ClassId`
- Test labels: `data/gtsrb/GT-final_test.csv` (has ClassId);
  `GT-final_test.test.csv` inside the images zip does **not**
- **Filename pattern is `<track>_<frame>.ppm`** (e.g. `00073_00029.ppm` = track
  73, frame 29) — track is the *first* field, and every class-folder count is a
  multiple of 30 (1,307 tracks total)

## 4. Repo & files

Git repo initialized; `data/` is gitignored (~4 GB of binaries).

```
e92d46e  Initial commit: project scaffolding and remote zip inspector
4499085  Add dataset preparation for GTSDB (stage 1) and GTSRB (stage 2)
```

Scripts (all in `scripts/`):
- **`sign_classes.py`** — 43 class names + GTSDB tags + superclass ID lists (imported, not run)
- **`peek_zip.py`** — list a remote zip's contents via HTTP range requests (used to confirm the GTSDB split without downloading 1.6 GB more)
- **`prepare_gtsdb.py`** — RUN: gt.txt → YOLO dataset + `gtsdb.yaml` + `manifest.csv` + `stats.json`
- **`prepare_gtsrb.py`** — RUN: ROI crops → 48×48 PNGs, track-aware split, `manifest.csv` + `class_names.json`

Plus `README.md` (design rationale + reproduction steps) and `.gitignore`.

## 5. Prep outputs (validated)

**`data/yolo/gtsdb/`** — 480 train / 120 val / 300 test images;
674 / 178 / 361 boxes = 1,213 total; all labels `class 0`, normalized, in [0,1].

**`data/gtsrb_cls/`** — 33,359 train / 5,850 val / 12,630 test crops at 48×48;
all 43 classes in every split; 0 track overlap between train and val.

## 6. Environment

- Windows, Python 3.13.14, PyTorch 2.14.1+cu130 (**CUDA available**), sklearn 1.9.1
- Installed this session: `ultralytics 8.4.235`, `opencv-python 5.1.0`, pandas 3.0.6, matplotlib 3.11.0
- Git identity already configured globally (RidaDarrai)
- Use `tar -xf` (bsdtar), **not** PowerShell `Expand-Archive` — the latter timed
  out on the 39k-file GTSRB archive
- A first download of `FullIJCNN2013.zip` died at 73.6 %; fixed with
  `curl -C - --retry-all-errors` resume

## 7. Open next steps (not started)

1. **Stage 1 training**: YOLOv8s COCO-pretrained, `imgsz=1280`, freeze backbone
   first ~10 epochs then unfreeze at low LR, keep the ~94 negative images,
   early stopping; **5-fold cross-validation** on the 600 train images (single
   split would hinge on ~12 images), final model on all 600.
2. Metrics: mAP@0.5, precision, recall on the held-out 300-image test set.
3. If mAP is weak, escalate data (in order): synthetic paste-up of GTSRB crops
   onto backgrounds → Tsinghua-Tencent 100K → Mapillary Traffic Sign Dataset
   (CC BY-NC). Always evaluate only on GTSDB's held-out split.
4. Stage 2: build and train the CNN (43-class), accuracy + per-class F1 +
   confusion matrix.
5. End-to-end inference module: image, video file, webcam; overlay boxes,
   labels, confidences.
6. Final evaluation report (per-stage + combined metrics) and failure analysis.

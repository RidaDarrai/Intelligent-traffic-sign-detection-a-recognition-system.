# Context — Intelligent Traffic Sign Detection and Recognition System

Compressed record of the project: setup session (Dec 12–13, 2026) and
Stage 1 completion (Dec 14–16, 2026).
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
d1a3c2d  Add context.md: compressed record of the project setup session
42e9e52  Add YOLO pilot: env check + 3-epoch smoke test, fix dataset YAML and torchvision CUDA
889665a  Add 5-fold CV Stage 1 training script (two-stage freeze/unfreeze, imgsz=1280)
e21ad0d  Make Stage 1 CV training resumable (state file + per-epoch last.pt resume)
```

Scripts — organised by pipeline stage in subfolders (reorganised Dec 17, 2026;
always run from the repo root):

`scripts/common/` (shared, imported — not run)
- **`sign_classes.py`** — 43 class names + GTSDB tags + superclass ID lists.
  Import with the shim used elsewhere:
  `sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))`
- **`check_environment.py`** — RUN-able exception: CUDA / GPU matmul /
  weight-download smoke test

`scripts/data_prep/` — dataset preparation & inspection
- **`peek_zip.py`** — list a remote zip's contents via HTTP range requests (used to confirm the GTSDB split without downloading 1.6 GB more)
- **`prepare_gtsdb.py`** — RUN: gt.txt → YOLO dataset + `gtsdb.yaml` + `manifest.csv` + `stats.json`
- **`prepare_gtsrb.py`** — RUN: ROI crops → 48×48 PNGs, track-aware split, `manifest.csv` + `class_names.json`
- **`preview_gtsdb.py`** — RUN: matplotlib window with 6 random images + GT boxes

`scripts/detector/` — Stage 1 training
- **`train_detector.py`** — RUN: 3-epoch YOLOv8n pilot (the "does it work at all" test)
- **`train_gtsdb_cv.py`** — RUN: the real Stage 1 trainer — 5-fold CV + final model + test eval,
  two-stage freeze/unfreeze, **resumable** (see §7)

`scripts/analysis/` — Stage 1 evaluation & visualisation
- **`plot_metrics.py`** — RUN: graphs evaluation metrics over time — 3 chart windows
  (CV metrics grid, final-model metrics/losses/lr, CV summary bars) + PNGs in
  `runs/detect/plots/`; `--no-show` = PNGs only
- **`test_random.py`** — RUN: tests the model on random dataset images — pops up a
  `preview_gtsdb.py`-style grid with prediction boxes + confidence (GT in green),
  matches against labels (IoU ≥ 0.5) and prints TP/FP/FN + precision/recall;
  saves annotated images + `random_test_summary.json` to `runs/detect/random_test/`;
  flags `--n --split {train,val,test,all} --seed --conf --weights --no-show`

`scripts/classifier/` — Stage 2 (not created yet; planned home for
`train_gtsrb_cnn.py`, its evaluation + curves, and the classifier `test_random.py`)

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

## 7. Stage 1 — TRAINING COMPLETE (Dec 14–15, 2026)

### Recipe as executed (`scripts/detector/train_gtsdb_cv.py`)

Per fold (×5) and again for the final model, two stages:

| Stage | Config | Purpose |
|---|---|---|
| A | COCO `yolov8s.pt`, `freeze=10`, 10 epochs, AdamW `lr0=0.002` | neck/head adapt to single "sign" class, backbone untouched |
| B | from stage A `last.pt`, `freeze=0`, AdamW `lr0=0.0006`, ≤90 epochs, `patience=20` | whole net fine-tunes gently; early stop picks best epoch (fitness = mAP50-95) |

Shared: `imgsz=1280`, `batch=4` (3.5 GB VRAM peak on 6 GB RTX 3060), **`workers=2`**
(was 4 — see ops notes), `seed=0`, single class `sign`, negatives kept.
Splits: `fold0-4.yaml` + `_{train,val}.txt` lists (stratified by has-sign, SEED=0),
`final.yaml` = all 600.

### Results

**5-fold CV** (best stage-B epoch per fold; mean mAP50-95 **0.8789**, min 0.869,
max 0.8872, relative spread 2.1 %, 160 min total):

| Fold | best ep | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| 0 | 34/54 | 0.979 | 0.952 | 0.987 | 0.874 |
| 1 | 36/56 | 0.994 | 0.974 | 0.998 | 0.884 |
| 2 | 66/86 | 0.982 | 0.993 | 1.000 | 0.880 |
| 3 | 40/60 | 0.983 | 0.978 | 0.986 | 0.869 |
| 4 | 73/90 | 0.973 | 0.999 | 0.996 | 0.887 |

**Final model** (all 600 imgs): best epoch 77/90, val P 0.9996 / R 1.0 /
mAP50 1.0 / mAP50-95 0.965, 112 min.

**Held-out test — the number to report** (300 imgs, 361 instances, 65 backgrounds):
**precision 0.9835, recall 0.9945, mAP50 0.999, mAP50-95 0.9022**
(`runs/detect/final_results.json`; CV in `runs/detect/cv_results.json`).

Deliverable weights: **`runs/detect/final_B/weights/best.pt`**.

### Resumability + ops notes (learned the hard way)

- Progress tracked in `runs/detect/train_state.json` (12 stages, all `done`);
  `last.pt` saves every epoch. **Any interruption → rerun
  `python scripts/detector/train_gtsdb_cv.py --stage all`** — finished stages skip,
  interrupted stage resumes from its last epoch. Never delete `runs/detect/`.
- Two crash causes hit during training, both RAM (16 GB machine), not GPU:
  1. native access violation `0xc0000005` in `cv2.pyd` (OpenCV 5.1.0 suspected;
     if it recurs → `pip install "opencv-python<5"`)
  2. `MemoryError` in a DataLoader worker → fixed by `workers 4→2`
    (an allowed ultralytics resume override)
- **Sleep/lid-close kills training** (CUDA dies; one sleep cost 6.6 h of frozen
  wall time). Keep plugged in + lid open; resume works if it dies anyway.
- Analysis tooling: `scripts/analysis/plot_metrics.py` (metrics over time, windows + PNGs)
  and `scripts/analysis/test_random.py` (random-image testing vs GT, grid window) — both
  verified working; see §4.

## 8. Open next steps

1. ~~Stage 1 training~~ — **done, see §7.** Optionally commit the analysis scripts.
2. **Stage 2**: build and train the 43-class CNN on `data/gtsrb_cls/`, accuracy +
   per-class F1 + confusion matrix (split already track-safe, §5).
3. End-to-end inference module: image, video file, webcam; Stage 1 box → Stage 2
   crop → class label + confidence overlay.
4. Final evaluation report (per-stage + combined metrics) and failure analysis.
5. Only if needed (Stage 1 was strong): escalate detection data — synthetic
   paste-up of GTSRB crops → Tsinghua-Tencent 100K → Mapillary (CC BY-NC).
   Always evaluate only on GTSDB's held-out split.

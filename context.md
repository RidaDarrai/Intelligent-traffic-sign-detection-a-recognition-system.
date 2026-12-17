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
e1c3c69  Add metrics-plotting and random-test scripts; record Stage 1 results in context.md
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

`scripts/classifier/` — Stage 2 (43-class CNN)
- **`sign_cnn.py`** lives in `common/` (model definition shared by all three below)
- **`train_gtsrb_cnn.py`** — RUN: the Stage 2 trainer — hand-built SignCNN,
  AdamW + warmup/cosine, no horizontal flip, **resumable** (`runs/cls/<run>/train_state.json`
  + per-epoch `last.pt`); `--pilot` = 2-epoch smoke test into `runs/cls/pilot/`
- **`evaluate_cnn.py`** — RUN: top-1 accuracy + per-class P/R/F1 + macro-F1 +
  43×43 confusion matrix (PNG) → `runs/cls/results.json` + `confusion_matrix.png`;
  flags `--weights --split {train,val,test} --out --no-show`
- **`plot_cls_metrics.py`** — RUN: train/val loss, accuracy + lr curves →
  `runs/cls/plots/training_curves.png`; flags `--run {full,pilot} --no-show`
- **`test_random_cls.py`** — RUN: random crops with GT vs predicted class +
  confidence (green/red grid) → `runs/cls/random_test/`;
  flags `--n --split --seed --weights --no-show`

`scripts/inference/` — end-to-end integration (both stages chained)
- **`predict.py`** — RUN: image / video file / webcam → YOLO boxes → ROI crop →
  SignCNN label + confidence overlay; flags `--source --det-weights --cls-weights
  --conf --save --show --no-show --no-save`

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

## 8. Status checklist

- [x] **Stage 1 training** — 5-fold CV + final model + held-out test, all done,
      results recorded in §7 (test: P 0.9835 / R 0.9945 / mAP50 0.999 /
      mAP50-95 **0.9022**)
- [x] **Analysis tooling** — `plot_metrics.py` + `test_random.py`, committed
      (`e1c3c69`), window display verified
- [x] **Stage 2** — trained Dec 17, 2026, results in §9 (test: top-1
      **0.9956**, macro-F1 **0.9941**); eval/plot/random tooling verified
- [x] **End-to-end inference module** — `scripts/inference/predict.py`
      (image + video tested with both trained models; webcam mode coded but
      needs a live check on a machine with a camera)
- [x] **Combined pipeline evaluator** — `scripts/analysis/evaluate_pipeline.py`
      measures detector localisation and detector + classifier correctness on
      the GTSDB held-out test split; results in `runs/combined/results.json`
- [x] **Streamlit wrapper** — `app.py` provides image, webcam, and video
      inference plus model metrics and detected-sign crop galleries
- [ ] Written final evaluation report and expanded failure analysis
- [ ] Data escalation (only if needed; Stage 1 was strong) — synthetic paste-up
      → Tsinghua-Tencent 100K → Mapillary (CC BY-NC); always evaluate only on
      GTSDB's held-out split

## 9. Stage 2 — 43-class CNN (planned Dec 17, TRAINED same day)

**Goal:** crop → one of 43 classes + confidence. The classifier must separate
near-identical signs (speed-limit 60 vs 70) that Stage 1 deliberately ignores.

**Data:** `data/gtsrb_cls/` — 33,359 train / 5,850 val / 12,630 test, 48×48
RGB PNG, all 43 classes in every split, **0 track overlap** (§5). Val set is
large and leak-free + there is an official test set → **no 5-fold CV needed**
here (unlike Stage 1's 600 images).

### Architecture — hand-built CNN (requirement: "own CNN")

```
48×48×3
  → Block1: Conv3×3 32 → BN → ReLU → Conv3×3 32 → BN → ReLU → MaxPool   (48→24)
  → Block2: Conv3×3 64 → BN → ReLU → Conv3×3 64 → BN → ReLU → MaxPool   (24→12)
  → Block3: Conv3×3 128 → BN → ReLU → Conv3×3 128 → BN → ReLU → MaxPool (12→6)
  → Block4: Conv3×3 256 → BN → ReLU → Conv3×3 256 → BN → ReLU → MaxPool (6→3)
  → Global Average Pooling → Dropout 0.4 → FC 256 → ReLU → FC 43 (logits)
```

<1M params — right-sized for 33k small images (a ResNet would be overkill;
YOLO's backbone would defeat "own CNN"). Trained from scratch.

### Training recipe

| Setting | Value | Note |
|---|---|---|
| Loss | CrossEntropy, label smoothing 0.1 | logits; smoothing dampens overconfidence |
| Optimizer | AdamW, `lr0=1e-3`, `wd=1e-4` | small inputs → larger LR is safe (no pretrained weights to protect, unlike Stage 1) |
| Schedule | 3-epoch warmup → cosine decay | |
| Epochs / batch | ≤60, batch 128 | 48×48 fits easily in 6 GB |
| Early stop | patience 10 on val accuracy | best checkpoint = `best.pt` |
| Augmentation (train only) | ±10° rotation, brightness/contrast jitter, small zoom/translate | **NO horizontal flip** — mirroring changes sign meaning (keep-left ↔ keep-right, one-way arrows) |
| Ops | `seed=0`, `workers=2`, per-epoch checkpoint + `train_state.json` | same resumability pattern as Stage 1; sleep still kills runs |

### Evaluation (the three required metrics)

1. **Top-1 accuracy** on the 12,630-image test set (headline number)
2. **Per-class precision / recall / F1 + macro-F1** (sklearn) — catches classes
   the model quietly fails on despite high overall accuracy
3. **43×43 confusion matrix** (PNG) — expect residual confusion among
   speed-limit variants; that's the interesting failure analysis

Plus loss/accuracy curves over epochs (reuse the `plot_metrics.py` style).

### Milestones

1. `scripts/classifier/train_gtsrb_cnn.py` + **2-epoch pilot** (verify pipeline / GPU /
   loss falls — same discipline as the Stage 1 pilot)
2. Full training + early stopping — expect **~15–30 min total** (tiny images;
   nothing like Stage 1's 1280-px runs)
3. Evaluation → `runs/cls/results.json` + confusion-matrix PNG + curves
4. Classifier version of `test_random.py`: window grid of random crops with
   GT vs predicted class + confidence
5. → integration (checklist §8): detector box → ROI crop → CNN → overlay

All five milestones done. Files: model in `scripts/common/sign_cnn.py`;
trainer / evaluator / curves / random-test in `scripts/classifier/`;
integration in `scripts/inference/predict.py`.

### Results (Dec 17, 2026)

**Recipe as executed** = the plan above, unchanged, plus AMP mixed precision
(`torch.autocast`), `persistent_workers`, pin_memory. Actual model size
**1,250,059 params** (the plan's "<1M" estimate was slightly off — two convs
per block at 256 channels cost ~1.17M of it; still tiny).

**Training:** pilot 2 epochs → then full run **48 epochs (0–47), early-stopped
at patience 10, best epoch 37, total ~15 min wall clock** (~18 s/epoch after a
35 s first epoch; matched the estimate). Val accuracy climbed 0.952 (ep 0) →
0.9993 (ep 37); train accuracy saturated at 1.0000 by ep 20 (label smoothing
keeps the loss falling).

**Held-out test (12,630 official GTSRB images) — the numbers to report:**
**top-1 accuracy 0.9956** (12,574/12,630), **macro-F1 0.9941**
(`runs/cls/results.json`; confusion matrix `runs/cls/confusion_matrix.png`).

| Worst classes by F1 | F1 | P | R | n |
|---|---|---|---|---|
| 42 End of no passing > 3.5 t | 0.947 | 0.900 | 1.000 | 90 |
| 6 End of speed limit 80 | 0.962 | 1.000 | 0.927 | 150 |
| 37 Go straight or left | 0.975 | 0.967 | 0.983 | 60 |
| 40 Roundabout mandatory | 0.978 | 0.978 | 0.978 | 90 |
| 5 Speed limit 80 | 0.982 | 0.965 | 1.000 | 630 |

Failure analysis is thin by design: the speed-limit-60-vs-70 confusion the
two-stage split was built for did **not** materialise — the worst classes are
rare "restriction ends" signs (n=90–150) and the mutual 80/end-of-80 pair.

**Deliverable weights:** `runs/cls/full/best.pt`.
Curves: `runs/cls/plots/training_curves.png`; random-sample grid:
`runs/cls/random_test/`.

## 10. Combined evaluation and Streamlit interface (Dec 17, 2026)

### Combined evaluator

`scripts/analysis/evaluate_pipeline.py` chains the exact detector and classifier
used by `scripts/inference/predict.py` over all 300 GTSDB held-out test images.
It reports localisation metrics, combined box + class correctness, oracle
accuracy on ground-truth crops, and false-positive details.

Held-out combined results:

| Metric | Result |
|---|---:|
| Detection precision | 0.9377 |
| Detection recall | 1.0000 |
| Combined precision | 0.9377 |
| Combined recall | 1.0000 |
| Class accuracy given matched box | 1.0000 |
| Oracle accuracy on GT crops | 1.0000 |
| Missed detections | 0 |
| False positives | 24 |
| Wrong matched classifications | 0 |

All 361 ground-truth signs were detected and classified correctly. The false
positives are 24 background detections, not misses or wrong matched classes.

### Streamlit app

`app.py` wraps both trained models in a local Streamlit interface. Run it with:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Features:
- image, webcam, and video source modes
- detector confidence threshold
- optional on-frame labels
- GPU/CPU device status
- crop gallery below image and completed video inference
- sign name, ClassID, box coordinates, detector confidence, classifier
  confidence, and combined confidence
- video de-duplication by class + IoU, retaining the strongest duplicate
- Stage 1, Stage 2, and combined metric panels
- classifier confusion matrix and training curves

Random-test scripts now default to six samples:
- `scripts/analysis/test_random.py`
- `scripts/classifier/test_random_cls.py`

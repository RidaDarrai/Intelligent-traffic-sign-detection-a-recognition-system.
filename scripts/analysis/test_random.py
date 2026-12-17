"""Sanity-test the final detector on random images from the GTSDB dataset.

Picks N random images (default: the held-out test split), runs the trained
YOLOv8s detector on them, pops up a grid window of the annotated results
(predictions with confidence, ground truth in green — like preview_gtsdb.py),
also saves annotated copies to runs/detect/random_test/, and compares each
prediction against the ground-truth label file with greedy IoU >= 0.5
matching so you get a TP / FP / FN precision-recall read at a glance.

Usage (from the repo root):
  python scripts/analysis/test_random.py                          # 12 random test images
  python scripts/analysis/test_random.py --n 20 --split train     # 20 from train
  python scripts/analysis/test_random.py --seed 7 --conf 0.25
  python scripts/analysis/test_random.py --no-show                # no window, save only
"""

import argparse
import json
import math
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "yolo" / "gtsdb"
RUNS = ROOT / "runs" / "detect"
DEFAULT_WEIGHTS = RUNS / "final_B" / "weights" / "best.pt"
IMGSZ = 1280
IOU_MATCH = 0.5


# ---------------------------------------------------------------- ground truth
def read_gt(label_path: Path, img_w: int, img_h: int) -> list[tuple[float, float, float, float]]:
    """YOLO label txt -> list of (x1, y1, x2, y2) in pixels. Empty if no file
    (negatives) or empty file."""
    if not label_path.exists():
        return []
    boxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        _, cx, cy, w, h = map(float, parts)
        boxes.append((
            (cx - w / 2) * img_w,
            (cy - h / 2) * img_h,
            (cx + w / 2) * img_w,
            (cy + h / 2) * img_h,
        ))
    return boxes


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter) if area_a + area_b - inter > 0 else 0.0


# ---------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Test the detector on random dataset images")
    p.add_argument("--n", type=int, default=12, help="number of random images")
    p.add_argument("--split", default="test", choices=["train", "val", "test", "all"],
                   help="which split to sample from (default: held-out test)")
    p.add_argument("--seed", type=int, default=None, help="random seed (default: random)")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS,
                   help="model weights to test")
    p.add_argument("--no-show", action="store_true",
                   help="only save annotated images, don't open a window")
    return p.parse_args()


def show_grid(display, totals: str) -> None:
    """Pop up a grid of the annotated predictions, like preview_gtsdb.py:
    boxes+conf from the detector, ground truth drawn in green."""
    cols = 3
    rows = math.ceil(len(display) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 3.4 * rows))
    axes = list(axes.flat) if hasattr(axes, "flat") else [axes]

    for ax, (path, res, gt, tp, fp, fn) in zip(axes, display):
        img = res.plot()  # detector's own annotation (BGR)
        for x1, y1, x2, y2 in gt:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)),
                          (0, 255, 0), 2)  # green = ground truth
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{path.name}   TP={tp} FP={fp} FN={fn}", fontsize=9)
        ax.axis("off")
    for ax in axes[len(display):]:
        ax.axis("off")

    fig.suptitle("Random test — boxes: predictions (with confidence)   "
                 "green: ground truth\n" + totals, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    plt.show()


def main() -> None:
    args = parse_args()

    if not args.weights.exists():
        raise SystemExit(f"weights not found: {args.weights}")

    # gather candidate images
    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    pool: list[Path] = []
    for s in splits:
        pool.extend(sorted((DATASET / "images" / s).glob("*.jpg")))
    if not pool:
        raise SystemExit(f"no images found under {DATASET / 'images'}")

    rng = random.Random(args.seed)
    picks = rng.sample(pool, min(args.n, len(pool)))

    print(f"model:     {args.weights.relative_to(ROOT)}")
    print(f"pool:      {len(pool)} images ({args.split}), sampling {len(picks)}")
    print(f"conf>={args.conf}, matching at IoU>={IOU_MATCH}")
    print()

    model = YOLO(str(args.weights))
    results = model.predict(
        source=[str(p) for p in picks],
        imgsz=IMGSZ,
        conf=args.conf,
        save=True,
        project=str(RUNS),
        name="random_test",
        exist_ok=True,
        verbose=False,
    )

    total_tp = total_fp = total_fn = 0
    display = []  # (path, result, gt boxes, tp, fp, fn) for the pop-up grid
    for path, res in zip(picks, results):
        h, w = res.orig_shape
        gt = read_gt(DATASET / "labels" / path.parts[-2] / f"{path.stem}.txt", w, h)

        # predicted boxes (pixels, xyxy) with confidence, best first
        preds = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for box, conf in zip(xyxy, confs):
                preds.append((tuple(map(float, box)), float(conf)))
        preds.sort(key=lambda p: -p[1])

        # greedy matching: each prediction takes the best unused GT box
        matched_gt: set[int] = set()
        tp = fp = 0
        for box, _ in preds:
            best_iou, best_j = 0.0, -1
            for j, g in enumerate(gt):
                if j in matched_gt:
                    continue
                v = iou(box, g)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou >= IOU_MATCH:
                matched_gt.add(best_j)
                tp += 1
            else:
                fp += 1
        fn = len(gt) - len(matched_gt)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        flag = "" if (fp == 0 and fn == 0) else "   <-- mismatch"
        display.append((path, res, gt, tp, fp, fn))
        print(f"{path.name:20s} pred={len(preds)} gt={len(gt)}  "
              f"TP={tp} FP={fp} FN={fn}{flag}")

    # annotated images are where ultralytics put them
    out_dir = next(iter(sorted(RUNS.glob("random_test*"))), RUNS / "random_test")
    print()
    print(f"annotated images -> {out_dir}")
    prec = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    rec = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    print(f"totals over {len(picks)} images: TP={total_tp} FP={total_fp} FN={total_fn}  "
          f"precision={prec:.3f} recall={rec:.3f}")

    summary = {
        "weights": str(args.weights),
        "split": args.split,
        "n": len(picks),
        "seed": args.seed,
        "conf": args.conf,
        "totals": {"tp": total_tp, "fp": total_fp, "fn": total_fn,
                   "precision": round(prec, 4), "recall": round(rec, 4)},
        "images": [d[0].name for d in display],
    }
    out_json = out_dir / "random_test_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"summary -> {out_json}")

    if not args.no_show:
        totals = (f"totals over {len(picks)} images: TP={total_tp} "
                  f"FP={total_fp} FN={total_fn}  precision={prec:.3f} recall={rec:.3f}")
        print("close the window to finish")
        show_grid(display, totals)


if __name__ == "__main__":
    main()

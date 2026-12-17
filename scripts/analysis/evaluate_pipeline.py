"""Combined end-to-end evaluation: Stage-1 detection AND Stage-2 classification.

Stage 1 and Stage 2 have their own metrics (context.md section 7 and 9), but
the system-level number was never measured: how often does the full pipeline
find a sign AND assign it the right class? This script measures both on the
GTSDB held-out test split (300 images, 361 boxes, 38 of 43 classes present),
using the exact inference code path of scripts/inference/predict.py.

Reported (matching = greedy IoU >= 0.5 by detector confidence):

  detection      precision / recall          (localisation only, as Stage 1)
  combined       precision / recall          (box matched AND class correct)
  conditional    class accuracy | matched    (classifier given a good box)
  oracle         class accuracy on GT crops  (classifier alone on GTSDB crops;
                 isolates GTSRB -> GTSDB transfer from detector errors)

Failure decomposition: correct | missed detection (FN) | false positive (FP)
| localised but wrong class.

Usage (from the repo root):
  python scripts/analysis/evaluate_pipeline.py                 # conf >= 0.25
  python scripts/analysis/evaluate_pipeline.py --conf 0.5
  python scripts/analysis/evaluate_pipeline.py --limit 20      # quick smoke run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "common"))
sys.path.insert(0, str(ROOT / "scripts" / "inference"))
from sign_cnn import load_sign_cnn                     # noqa: E402
from predict import classify_crops, process_frame      # noqa: E402

GT_TXT = ROOT / "data" / "gtsdb" / "FullIJCNN2013" / "gt.txt"
IMAGES = ROOT / "data" / "yolo" / "gtsdb" / "images" / "test"
DEFAULT_DET = ROOT / "runs" / "detect" / "final_B" / "weights" / "best.pt"
DEFAULT_CLS = ROOT / "runs" / "cls" / "full" / "best.pt"
OUT_DIR = ROOT / "runs" / "combined"
IOU_MATCH = 0.5
NUM_CLASSES = 43


def load_gt(test_stems: set[str]) -> dict[str, list[tuple[int, int, int, int, int]]]:
    """gt.txt (6 cols: file;x1;y1;x2;y2;ClassID) -> {stem: [(x1,y1,x2,y2,cls)]}."""
    gt: dict[str, list[tuple[int, int, int, int, int]]] = {}
    for line in GT_TXT.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        name, x1, y1, x2, y2, cls = line.split(";")
        stem = Path(name).stem
        if stem in test_stems:
            gt.setdefault(stem, []).append(
                (int(x1), int(y1), int(x2), int(y2), int(cls)))
    return gt


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def match(dets: list[dict], gts: list[tuple]) -> tuple[list[tuple], list, list]:
    """Greedy IoU matching, predictions sorted by detector confidence (desc).
    Returns [(det, gt)] matches, unmatched dets, unmatched gts."""
    unused = list(gts)
    matches, misses = [], []
    for d in sorted(dets, key=lambda d: d["det_conf"], reverse=True):
        box = d["box"]
        best, best_iou = None, 0.0
        for g in unused:
            v = iou(box, g[:4])
            if v > best_iou:
                best, best_iou = g, v
        if best is not None and best_iou >= IOU_MATCH:
            unused.remove(best)
            matches.append((d, best))
        else:
            misses.append(d)
    return matches, misses, unused


def main() -> None:
    ap = argparse.ArgumentParser(description="Combined detection + classification eval")
    ap.add_argument("--det-weights", type=Path, default=DEFAULT_DET)
    ap.add_argument("--cls-weights", type=Path, default=DEFAULT_CLS)
    ap.add_argument("--conf", type=float, default=0.25,
                    help="detector confidence threshold (app default)")
    ap.add_argument("--limit", type=int, default=0, help="only first N images")
    args = ap.parse_args()

    for attr in ("det_weights", "cls_weights"):
        p = getattr(args, attr)
        if not p.is_absolute():
            p = ROOT / p
        setattr(args, attr, p.resolve())

    images = sorted(IMAGES.glob("*.jpg"))
    if args.limit:
        images = images[: args.limit]
    stems = {p.stem for p in images}
    gt_by_stem = load_gt(stems)
    n_gt = sum(len(v) for v in gt_by_stem.values())
    print(f"images: {len(images)}  gt boxes: {n_gt}  "
          f"gt classes: {len({g[4] for v in gt_by_stem.values() for g in v})}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = YOLO(str(args.det_weights))
    cls_model = load_sign_cnn(str(args.cls_weights), device)

    tp = fp = fn = correct = 0
    oracle_ok = oracle_n = 0
    gt_per_class: dict[int, int] = {}
    correct_per_class: dict[int, int] = {}
    confusions: list[dict] = []
    fp_details: list[dict] = []
    t0 = time.time()

    for i, img_path in enumerate(images):
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise SystemExit(f"unreadable: {img_path}")
        gts = gt_by_stem.get(img_path.stem, [])
        for g in gts:
            gt_per_class[g[4]] = gt_per_class.get(g[4], 0) + 1

        dets = process_frame(detector, cls_model, frame, device, args.conf)
        matches, extra_dets, missed = match(dets, gts)
        tp += len(matches)
        fp += len(extra_dets)
        fn += len(missed)

        # what are the false positives actually? bucket by max IoU vs any GT
        for d in extra_dets:
            best = max((iou(d["box"], g[:4]) for g in gts), default=0.0)
            kind = ("duplicate" if best >= IOU_MATCH
                    else "overlap" if best >= 0.1 else "background")
            fp_details.append({
                "image": img_path.name,
                "box": [int(v) for v in d["box"]],
                "det_conf": round(float(d["det_conf"]), 3),
                "pred_class": int(d["class_id"]),
                "cls_conf": round(float(d["cls_conf"]), 3),
                "max_iou_vs_gt": round(best, 3),
                "kind": kind,
                "image_has_gt": bool(gts),
            })

        for d, g in matches:
            if d["class_id"] == g[4]:
                correct += 1
                correct_per_class[g[4]] = correct_per_class.get(g[4], 0) + 1
            else:
                confusions.append({
                    "image": img_path.name,
                    "true_class": g[4],
                    "pred_class": d["class_id"],
                    "det_conf": round(d["det_conf"], 3),
                    "cls_conf": round(d["cls_conf"], 3),
                })

        # oracle: classify the ground-truth crops themselves
        for g in gts:
            x1, y1, x2, y2 = g[:4]
            crop = frame[max(0, y1):y2, max(0, x1):x2]
            if crop.size == 0:
                continue
            pred_id, _ = classify_crops(cls_model, [crop], device)[0]
            oracle_n += 1
            oracle_ok += int(pred_id == g[4])

        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(images)} images "
                  f"({(i + 1) / (time.time() - t0):.1f} img/s)")

    preds_total = tp + fp
    det_p = tp / preds_total if preds_total else 0.0
    det_r = tp / n_gt if n_gt else 0.0
    comb_p = correct / preds_total if preds_total else 0.0
    comb_r = correct / n_gt if n_gt else 0.0
    cond_acc = correct / tp if tp else 0.0
    oracle_acc = oracle_ok / oracle_n if oracle_n else 0.0

    print("\n=== combined end-to-end evaluation (GTSDB held-out test) ===")
    print(f"images {len(images)}  gt boxes {n_gt}  predictions {preds_total}  "
          f"conf >= {args.conf}, IoU match >= {IOU_MATCH}")
    print(f"detection  : P {det_p:.4f}  R {det_r:.4f}   (localisation only)")
    print(f"COMBINED   : P {comb_p:.4f}  R {comb_r:.4f}   (box + correct class)  <-- system number")
    print(f"class|match : accuracy {cond_acc:.4f}  ({correct}/{tp} matched boxes classified right)")
    print(f"oracle     : accuracy {oracle_acc:.4f}  ({oracle_ok}/{oracle_n} GT crops classified right)")
    print(f"failures   : correct {correct} | missed {fn} | false positives {fp} | "
          f"wrong class {len(confusions)}")

    if confusions:
        print("\nlocalised but misclassified:")
        for c in confusions[:15]:
            print(f"  {c['image']}  true {c['true_class']:>2} -> pred {c['pred_class']:>2}  "
                  f"det {c['det_conf']} cls {c['cls_conf']}")
        if len(confusions) > 15:
            print(f"  ... and {len(confusions) - 15} more")

    if fp_details:
        buckets: dict[str, int] = {}
        for f in fp_details:
            buckets[f["kind"]] = buckets.get(f["kind"], 0) + 1
        print(f"\nfalse positives by kind: " +
              ", ".join(f"{k} {v}" for k, v in sorted(buckets.items())))
        mean_conf = sum(f["det_conf"] for f in fp_details) / len(fp_details)
        print(f"  mean detector conf of FPs: {mean_conf:.3f}")

    per_class = {}
    for cls_id in sorted(gt_per_class):
        per_class[str(cls_id)] = {
            "support": gt_per_class[cls_id],
            "correct": correct_per_class.get(cls_id, 0),
            "combined_recall": round(correct_per_class.get(cls_id, 0)
                                     / gt_per_class[cls_id], 4),
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {
        "stage": "combined",
        "split": "GTSDB held-out test",
        "n_images": len(images),
        "n_gt_boxes": n_gt,
        "conf_threshold": args.conf,
        "iou_match": IOU_MATCH,
        "weights": {"detector": str(args.det_weights.relative_to(ROOT)),
                    "classifier": str(args.cls_weights.relative_to(ROOT))},
        "detection": {"precision": round(det_p, 4), "recall": round(det_r, 4),
                      "tp": tp, "fp": fp, "fn": fn},
        "combined": {"precision": round(comb_p, 4), "recall": round(comb_r, 4),
                     "correct": correct},
        "class_accuracy_given_match": round(cond_acc, 4),
        "oracle_class_accuracy_gt_crops": round(oracle_acc, 4),
        "failures": {"correct": correct, "missed_detection": fn,
                     "false_positive": fp, "wrong_class": len(confusions)},
        "per_class": per_class,
        "class_confusions": confusions,
        "false_positives": fp_details,
        "false_positive_kinds": buckets if fp_details else {},
        "seconds": round(time.time() - t0, 1),
    }
    out = OUT_DIR / "results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nresults -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

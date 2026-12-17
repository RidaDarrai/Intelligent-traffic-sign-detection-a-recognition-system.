"""Convert GTSDB into a single-class YOLO detection dataset.

Reads the full 900-image GTSDB release (FullIJCNN2013) and produces:

    data/yolo/gtsdb/
    ├── images/{train,val,test}/*.jpg
    ├── labels/{train,val,test}/*.txt     # YOLO: "0 cx cy w h" (normalised)
    ├── gtsdb.yaml
    ├── manifest.csv
    └── stats.json                        # box-size analysis for the report

Split policy (verified against the official competition split):
  * test  = images 00600-00899  (official IJCNN-2013 test set, 300 images)
  * train = images 00000-00599  (official IJCNN-2013 train set, 600 images)
    -> further split 80/20 into train/val by image (seed 42)

Every detection is labelled class 0 ("sign"); the CNN in stage 2 decides the
specific category.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import yaml

SRC = Path("data/gtsdb/FullIJCNN2013")
OUT = Path("data/yolo/gtsdb")
CLASS_NAME = "sign"
JPEG_QUALITY = 95
SEED = 42
VAL_FRACTION = 0.20
TRAIN_POOL = range(0, 600)      # 00000-00599
TEST_POOL = range(600, 900)     # 00600-00899


def parse_gt(path: Path) -> dict[str, list[tuple[int, int, int, int, int]]]:
    """`ImgNo.ppm;leftCol;topRow;rightCol;bottomRow;ClassID` per line."""
    anns: dict[str, list[tuple[int, int, int, int, int]]] = defaultdict(list)
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        fn, x1, y1, x2, y2, cls = line.split(";")
        anns[fn].append((int(x1), int(y1), int(x2), int(y2), int(cls)))
    return anns


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    if not args.src.is_dir():
        raise SystemExit(f"missing source dir: {args.src}")

    anns = parse_gt(args.src / "gt.txt")

    # 80/20 split of the official training pool, fixed seed for reproducibility
    pool = list(TRAIN_POOL)
    random.Random(SEED).shuffle(pool)
    n_val = round(len(pool) * VAL_FRACTION)
    val_ids = set(pool[:n_val])
    split_of: dict[int, str] = {}
    for i in TRAIN_POOL:
        split_of[i] = "val" if i in val_ids else "train"
    for i in TEST_POOL:
        split_of[i] = "test"

    for split in ("train", "val", "test"):
        (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict] = []
    box_w, box_h, box_rel = [], [], []
    per_class = defaultdict(int)
    per_split_img = defaultdict(int)
    per_split_box = defaultdict(int)

    for idx in range(900):
        name = f"{idx:05d}.ppm"
        src_img = args.src / name
        if not src_img.is_file():
            raise SystemExit(f"missing image: {src_img}")

        split = split_of[idx]
        img = cv2.imread(str(src_img), cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit(f"unreadable image: {src_img}")
        h, w = img.shape[:2]

        stem = f"{idx:05d}"
        cv2.imwrite(
            str(args.out / "images" / split / f"{stem}.jpg"),
            img,
            [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
        )

        boxes = anns.get(name, [])
        label_path = args.out / "labels" / split / f"{stem}.txt"
        lines = []
        for x1, y1, x2, y2, cls in boxes:
            # clamp to image bounds before normalising
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            if x2 <= x1 or y2 <= y1:
                print(f"  ! degenerate box skipped in {name}: {x1},{y1},{x2},{y2}")
                continue
            cx = ((x1 + x2) / 2.0) / w
            cy = ((y1 + y2) / 2.0) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            box_w.append(x2 - x1)
            box_h.append(y2 - y1)
            box_rel.append((x2 - x1) / w)
            per_class[cls] += 1
            per_split_box[split] += 1
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""))
        per_split_img[split] += 1
        manifest_rows.append(
            {
                "image": f"images/{split}/{stem}.jpg",
                "split": split,
                "n_boxes": len(lines),
            }
        )

    # ---- stats -----------------------------------------------------------
    import statistics as st

    def pct(vals, p):
        vals = sorted(vals)
        return vals[min(len(vals) - 1, int(round((p / 100) * (len(vals) - 1))))]

    # GTSDB scenes are 1360x800; YOLO letterboxes to square, so the scale
    # factor for a given imgsz is imgsz / max(1360, 800).
    scale640 = 640 / 1360
    scale1280 = 1280 / 1360
    stats = {
        "images": dict(per_split_img),
        "boxes": dict(per_split_box),
        "boxes_total": sum(box_w),
        "box_width_px": {
            "min": min(box_w), "p25": pct(box_w, 25), "median": pct(box_w, 50),
            "p75": pct(box_w, 75), "max": max(box_w),
            "mean": round(st.mean(box_w), 1),
        },
        "box_height_px": {
            "min": min(box_h), "median": pct(box_h, 50), "max": max(box_h),
            "mean": round(st.mean(box_h), 1),
        },
        "boxes_under_32px": sum(1 for x in box_w if x < 32),
        "boxes_under_64px": sum(1 for x in box_w if x < 64),
        "after_resize_imgsz640": {
            "median_box_px": round(pct(box_w, 50) * scale640, 1),
            "boxes_under_16px": sum(1 for x in box_w if x * scale640 < 16),
        },
        "after_resize_imgsz1280": {
            "median_box_px": round(pct(box_w, 50) * scale1280, 1),
            "boxes_under_16px": sum(1 for x in box_w if x * scale1280 < 16),
        },
        "per_class_id": {str(k): v for k, v in sorted(per_class.items())},
        "negatives": {
            s: per_split_img[s] - sum(
                1 for r in manifest_rows if r["split"] == s and r["n_boxes"] > 0
            )
            for s in ("train", "val", "test")
        },
    }
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2))

    with (args.out / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "split", "n_boxes"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    # ---- ultralytics dataset yaml ---------------------------------------
    data_yaml = {
        # no 'path:' key — ultralytics then resolves train/val relative to this
        # YAML's own folder, so the dataset loads from any working directory
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: CLASS_NAME},
    }
    (args.out / "gtsdb.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))

    # ---- report ----------------------------------------------------------
    print(f"\nWrote YOLO dataset -> {args.out}")
    for s in ("train", "val", "test"):
        print(
            f"  {s:5s}: {per_split_img[s]:4d} images, "
            f"{per_split_box[s]:4d} boxes"
        )
    print(f"  total: {sum(per_split_img.values())} images, "
          f"{sum(per_split_box.values())} boxes")
    print(f"  box width  px: min {stats['box_width_px']['min']} | "
          f"median {stats['box_width_px']['median']} | "
          f"max {stats['box_width_px']['max']}")
    print(f"  boxes < 32px: {stats['boxes_under_32px']} | "
          f"< 64px: {stats['boxes_under_64px']}")
    print(f"  @imgsz 640  -> median {stats['after_resize_imgsz640']['median_box_px']}px, "
          f"{stats['after_resize_imgsz640']['boxes_under_16px']} boxes < 16px")
    print(f"  @imgsz 1280 -> median {stats['after_resize_imgsz1280']['median_box_px']}px, "
          f"{stats['after_resize_imgsz1280']['boxes_under_16px']} boxes < 16px")


if __name__ == "__main__":
    main()

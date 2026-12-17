"""Prepare GTSRB as fixed-size sign crops for the stage-2 CNN.

Reads the official GTSRB release and produces:

    data/gtsrb_cls/
    ├── train/<id>/<nnnnnn>.png     # ROI crop resized to SIZE x SIZE
    ├── val/<id>/...
    ├── test/<id>/...
    ├── manifest.csv                 # split, path, class, track, source size
    └── class_names.json             # id -> name (and tag) mapping

Design decisions
----------------
* Crops are taken around the annotated ROI before resizing, so the classifier
  sees the same kind of input it will get at inference time (a tight crop
  returned by the stage-1 detector), not the padded dataset image.
* Split is **by track** (30 consecutive frames of the same physical sign) so
  near-duplicate frames can never leak between train and val.
* The official GTSRB test set (12,630 images, separate physical signs) is used
  untouched as the test split.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from sign_classes import SIGN_NAMES, SIGN_TAGS

SRC = Path("data/gtsrb/GTSRB")
OUT = Path("data/gtsrb_cls")
SIZE = 48
JPEG_QUALITY = 95          # saved as .png below; kept for --jpg mode
VAL_TRACK_FRACTION = 0.15
SEED = 42
IMAGES_PER_TRACK = 30


def read_csv(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f, delimiter=";"):
            rows.append({k.strip(): v.strip() for k, v in row.items()})
    return rows


def track_of(filename: str) -> int:
    """`00073_00029.ppm` -> track 73 (each track = 30 frames of one sign).

    GTSRB filenames are `<track>_<frame>.ppm` *within* a per-class folder.
    """
    return int(filename.split("_")[0])


def load_train_records(src: Path) -> list[dict]:
    records = []
    images_root = src / "Final_Training" / "Images"
    for class_dir in sorted(images_root.iterdir()):
        if not class_dir.is_dir():
            continue
        class_id = int(class_dir.name)
        gt = class_dir / f"GT-{class_dir.name}.csv"
        if not gt.is_file():
            raise SystemExit(f"missing annotations: {gt}")
        for row in read_csv(gt):
            if int(row["ClassId"]) != class_id:
                raise SystemExit(
                    f"{gt}: ClassId {row['ClassId']} != folder {class_dir.name}"
                )
            records.append(
                {
                    "path": class_dir / row["Filename"],
                    "class_id": class_id,
                    "track": track_of(row["Filename"]),
                    "w": int(row["Width"]),
                    "h": int(row["Height"]),
                    "x1": int(row["Roi.X1"]),
                    "y1": int(row["Roi.Y1"]),
                    "x2": int(row["Roi.X2"]),
                    "y2": int(row["Roi.Y2"]),
                    "source": "gtsrb_train",
                }
            )
    return records


def load_test_records(src: Path, gt_path: Path) -> list[dict]:
    if not gt_path.is_file():
        raise SystemExit(f"missing test labels: {gt_path}")
    images_root = src / "Final_Test" / "Images"
    records = []
    for row in read_csv(gt_path):
        records.append(
            {
                "path": images_root / row["Filename"],
                "class_id": int(row["ClassId"]),
                "track": None,          # official test set, used as-is
                "w": int(row["Width"]),
                "h": int(row["Height"]),
                "x1": int(row["Roi.X1"]),
                "y1": int(row["Roi.Y1"]),
                "x2": int(row["Roi.X2"]),
                "y2": int(row["Roi.Y2"]),
                "source": "gtsrb_test",
            }
        )
    return records


def split_train_by_track(records: list[dict]) -> dict[str, list[dict]]:
    """Hold out VAL_TRACK_FRACTION of tracks per class (leakage-free)."""
    by_class_tracks: dict[int, dict[int, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in records:
        by_class_tracks[r["class_id"]][r["track"]].append(r)

    rng = random.Random(SEED)
    train, val = [], []
    for class_id in sorted(by_class_tracks):
        tracks = sorted(by_class_tracks[class_id])
        rng.shuffle(tracks)
        n_val = max(1, round(len(tracks) * VAL_TRACK_FRACTION))
        val_tracks = set(tracks[:n_val])
        for t in tracks:
            (val if t in val_tracks else train).extend(by_class_tracks[class_id][t])
    return {"train": train, "val": val}


def write_crop(record: dict, out_path: Path, size: int) -> None:
    img = cv2.imread(str(record["path"]), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"unreadable image: {record['path']}")
    h, w = img.shape[:2]
    x1 = max(0, min(record["x1"], w - 1))
    y1 = max(0, min(record["y1"], h - 1))
    x2 = max(x1 + 1, min(record["x2"], w))
    y2 = max(y1 + 1, min(record["y2"], h))
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        raise SystemExit(f"empty crop: {record['path']}")
    interp = cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_CUBIC
    out_path.parent.mkdir(parents=True, exist_ok=True)
    resized = cv2.resize(crop, (size, size), interpolation=interp)
    if not cv2.imwrite(str(out_path), resized, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise SystemExit(f"failed to write: {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument(
        "--test-gt", type=Path, default=Path("data/gtsrb/GT-final_test.csv"),
        help="CSV with ClassId for the official test set",
    )
    args = ap.parse_args()

    train_records = load_train_records(args.src)
    test_records = load_test_records(args.src, args.test_gt)
    splits = split_train_by_track(train_records)
    splits["test"] = test_records

    class_counts: dict[str, Counter] = {s: Counter() for s in splits}
    manifest: list[dict] = []

    for split, records in splits.items():
        for r in records:
            rel = f"{split}/{r['class_id']:02d}/{Path(r['path']).stem}.png"
            write_crop(r, args.out / rel, args.size)
            class_counts[split][r["class_id"]] += 1
            manifest.append(
                {
                    "split": split,
                    "path": rel,
                    "class_id": r["class_id"],
                    "class_name": SIGN_NAMES[r["class_id"]],
                    "track": "" if r["track"] is None else r["track"],
                    "src_width": r["w"],
                    "src_height": r["h"],
                    "source": r["source"],
                }
            )

    with (args.out / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)

    (args.out / "class_names.json").write_text(
        json.dumps(
            {
                str(i): {"name": SIGN_NAMES[i], "tag": SIGN_TAGS[i]}
                for i in range(43)
            },
            indent=2,
        )
    )

    print(f"\nWrote GTSRB classification dataset -> {args.out} "
          f"({args.size}x{args.size})")
    for split in ("train", "val", "test"):
        n = sum(class_counts[split].values())
        missing = [c for c in range(43) if class_counts[split][c] == 0]
        print(f"  {split:5s}: {n:6d} images, {len(class_counts[split]):2d}/43 classes"
              + (f"  MISSING {missing}" if missing else ""))
    n_tracks = len({(r['class_id'], r['track']) for r in splits['train']} |
                   {(r['class_id'], r['track']) for r in splits['val']})
    print(f"  tracks in train+val pool: {n_tracks} (leakage-free split, seed {SEED})")
    print(f"  manifest rows: {len(manifest)}")


if __name__ == "__main__":
    main()

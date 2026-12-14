"""Stage 1 real training: 5-fold cross-validated YOLOv8s on GTSDB, then a final run.

Per fold (and for the final model) training is two-stage:
  A) backbone frozen  (freeze=10, layers 0-9 = backbone through SPPF), 10 epochs
     so the neck/head adapt to the single "sign" class before the backbone moves
  B) unfrozen at low LR with early stopping (patience) to pick the best epoch

Splits are deterministic and stratified by "image contains a sign", written as
fold{i}_{train,val}.txt image lists at the dataset root. Lines start with './'
which ultralytics resolves relative to the txt file, so nothing is copied and
the dataset stays portable. Negatives (empty labels) are kept and spread across
folds.

Usage (from the repo root):
  python scripts/train_gtsdb_cv.py --stage cv      # 5 folds
  python scripts/train_gtsdb_cv.py --stage final    # final model on all 600 + test eval
  python scripts/train_gtsdb_cv.py --stage all      # everything
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "yolo" / "gtsdb"
RUNS = ROOT / "runs" / "detect"
N_FOLDS = 5
SEED = 0

# two-stage schedule (context.md: freeze ~10 epochs, then unfreeze at low LR)
STAGE_A_EPOCHS = 10
STAGE_A_LR = 0.002
STAGE_B_LR = 0.0006


# ---------------------------------------------------------------- split building
def has_sign(image: Path) -> bool:
    """True if the image's label file contains at least one box."""
    label = DATASET / "labels" / image.parent.name / f"{image.stem}.txt"
    return label.exists() and label.read_text(encoding="utf-8").strip() != ""


def rel_line(image: Path) -> str:
    """'./'-relative path; ultralytics resolves it against the txt file's folder."""
    return "./" + image.relative_to(DATASET).as_posix()


def build_folds() -> list[dict]:
    """Write fold{i}.yaml + fold{i}_{train,val}.txt. Idempotent. Returns fold info."""
    images = sorted((DATASET / "images").glob("*/*.jpg"))
    pool = [p for p in images if p.parent.name in {"train", "val"}]  # the 600
    assert len(pool) == 600, f"expected 600 train+val images, found {len(pool)}"

    # stratify: deal signs and negatives round-robin over shuffled groups
    rng = random.Random(SEED)
    groups = [[p for p in pool if has_sign(p)], [p for p in pool if not has_sign(p)]]
    folds: list[list[Path]] = [[] for _ in range(N_FOLDS)]
    for group in groups:
        rng.shuffle(group)
        for i, image in enumerate(group):
            folds[i % N_FOLDS].append(image)

    out = []
    for k, val_imgs in enumerate(folds):
        val_set = set(val_imgs)
        train_imgs = [p for p in pool if p not in val_set]
        (DATASET / f"fold{k}_train.txt").write_text(
            "\n".join(rel_line(p) for p in train_imgs) + "\n", encoding="utf-8"
        )
        (DATASET / f"fold{k}_val.txt").write_text(
            "\n".join(rel_line(p) for p in val_imgs) + "\n", encoding="utf-8"
        )
        yaml_text = (
            f"train: fold{k}_train.txt\n"
            f"val: fold{k}_val.txt\n"
            f"test: images/test\n"
            f"names:\n  0: sign\n"
        )
        (DATASET / f"fold{k}.yaml").write_text(yaml_text, encoding="utf-8")
        n_signs = sum(1 for p in val_imgs if has_sign(p))
        out.append({"fold": k, "val_images": len(val_imgs), "val_with_sign": n_signs})
        print(f"fold {k}: val {len(val_imgs)} images ({n_signs} with signs), "
              f"train {len(train_imgs)}")
    return out


def build_final_yaml() -> None:
    """final_train.txt = all 600 images; val = the 120 split (early stop / ckpt only)."""
    pool = sorted(
        p for p in (DATASET / "images").glob("*/*.jpg")
        if p.parent.name in {"train", "val"}
    )
    (DATASET / "final_train.txt").write_text(
        "\n".join(rel_line(p) for p in pool) + "\n", encoding="utf-8"
    )
    (DATASET / "final.yaml").write_text(
        "train: final_train.txt\n"
        "val: images/val\n"      # subset of the 600; monitoring only, never reported
        "test: images/test\n"
        "names:\n  0: sign\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------- training
def read_best(run_dir: Path) -> dict:
    """Best-epoch metrics from a run's results.csv (max fitness = mAP50-95)."""
    csv_path = run_dir / "results.csv"
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    return {
        "epoch": int(best["epoch"]),
        "epochs_run": len(rows),
        "precision": float(best["metrics/precision(B)"]),
        "recall": float(best["metrics/recall(B)"]),
        "mAP50": float(best["metrics/mAP50(B)"]),
        "mAP50_95": float(best["metrics/mAP50-95(B)"]),
    }


def train_two_stage(tag: str, data_yaml: Path, args) -> dict:
    """Stage A (frozen backbone) -> Stage B (unfrozen, low LR, early stop)."""
    common = dict(
        data=str(data_yaml),
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=4,
        optimizer="AdamW",
        plots=True,
        cache=False,
        seed=SEED,
    )

    t0 = time.time()
    print(f"\n=== {tag} | stage A: freeze=10, {STAGE_A_EPOCHS} epochs ===")
    model_a = YOLO("yolov8s.pt")
    model_a.train(
        epochs=STAGE_A_EPOCHS, freeze=10, lr0=STAGE_A_LR,
        name=f"{tag}_A", **common,
    )
    stage_a = read_best(model_a.trainer.save_dir)
    run_b = model_a.trainer.save_dir.parent / f"{tag}_B"

    print(f"\n=== {tag} | stage B: unfrozen, lr0={STAGE_B_LR}, "
          f"patience={args.patience} ===")
    model_b = YOLO(str(model_a.trainer.save_dir / "weights" / "last.pt"))
    model_b.train(
        epochs=args.epochs_b, freeze=0, lr0=STAGE_B_LR, patience=args.patience,
        name=f"{tag}_B", **common,
    )
    stage_b = read_best(model_b.trainer.save_dir)
    duration = round((time.time() - t0) / 60, 1)

    return {
        "tag": tag,
        "stage_a": stage_a,
        "stage_b": stage_b,
        "best_weights": str(model_b.trainer.save_dir / "weights" / "best.pt"),
        "duration_min": duration,
    }


def run_cv(args) -> list[dict]:
    folds = build_folds()
    results_path = RUNS / "cv_results.json"
    results = []
    for info in folds:
        k = info["fold"]
        print(f"\n########## fold {k}/{N_FOLDS - 1} ##########")
        result = train_two_stage(f"cv_fold{k}", DATASET / f"fold{k}.yaml", args)
        result["split"] = info
        results.append(result)
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"fold {k} done in {result['duration_min']} min -> "
              f"mAP50 {result['stage_b']['mAP50']:.3f}")

    maps = [r["stage_b"]["mAP50_95"] for r in results]
    mean = sum(maps) / len(maps)
    spread = (max(maps) - min(maps)) / mean if mean else 0.0
    summary = {
        "folds": len(maps),
        "mAP50_95_mean": round(mean, 4),
        "mAP50_95_min": round(min(maps), 4),
        "mAP50_95_max": round(max(maps), 4),
        "relative_spread": round(spread, 4),
        "total_min": round(sum(r["duration_min"] for r in results), 1),
    }
    print(f"\nCV summary: {json.dumps(summary, indent=2)}")
    results_path.write_text(
        json.dumps({"summary": summary, "folds": results}, indent=2),
        encoding="utf-8",
    )
    return results


def run_final(args) -> dict:
    build_final_yaml()
    print("\n########## final model: all 600 images ##########")
    result = train_two_stage("final", DATASET / "final.yaml", args)

    print("\n########## evaluation on held-out test set (300 images) ##########")
    model = YOLO(result["best_weights"])
    metrics = model.val(
        data=str(DATASET / "final.yaml"),  # has `test: images/test`
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=4,
        name="final_test",
    )
    rd = metrics.results_dict
    result["test"] = {
        "precision": round(rd["metrics/precision(B)"], 4),
        "recall": round(rd["metrics/recall(B)"], 4),
        "mAP50": round(rd["metrics/mAP50(B)"], 4),
        "mAP50_95": round(rd["metrics/mAP50-95(B)"], 4),
    }
    out = RUNS / "final_results.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"test metrics: {json.dumps(result['test'])}\nsaved -> {out}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["cv", "final", "all"], default="all")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--epochs-b", type=int, default=90,
                        help="max stage-B epochs (early stopped by --patience)")
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()

    RUNS.mkdir(parents=True, exist_ok=True)
    if args.stage in ("cv", "all"):
        run_cv(args)
    if args.stage in ("final", "all"):
        run_final(args)


if __name__ == "__main__":
    main()

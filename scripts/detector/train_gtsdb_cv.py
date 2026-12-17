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

RESUMABLE: progress is tracked in runs/detect/train_state.json after every
completed stage, and ultralytics saves last.pt every epoch. If the run dies
(crash, Ctrl+C, power loss), rerun the same command: finished stages are
skipped and an interrupted stage resumes from its last saved epoch.

Usage (from the repo root):
  python scripts/detector/train_gtsdb_cv.py --stage cv      # 5 folds
  python scripts/detector/train_gtsdb_cv.py --stage final    # final model on all 600 + test eval
  python scripts/detector/train_gtsdb_cv.py --stage all      # everything
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "yolo" / "gtsdb"
RUNS = ROOT / "runs" / "detect"
STATE_PATH = RUNS / "train_state.json"
N_FOLDS = 5
SEED = 0

# two-stage schedule (context.md: freeze ~10 epochs, then unfreeze at low LR)
STAGE_A_EPOCHS = 10
STAGE_A_LR = 0.002
STAGE_B_LR = 0.0006


# ---------------------------------------------------------------- state (resume)
def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {"stages": {}, "results": {}}


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(STATE_PATH)


def last_epoch(run_dir: Path) -> int:
    """Last epoch number recorded in a run's results.csv, or 0."""
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("epoch")]
    return int(rows[-1]["epoch"]) if rows else 0


def stage_done(state: dict, run_dir: Path, target_epochs: int) -> bool:
    """Done if marked complete, or if results.csv reached the target epoch
    (covers a crash between training finishing and the marker being written)."""
    if state["stages"].get(run_dir.name) == "done":
        return True
    return last_epoch(run_dir) >= target_epochs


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
    """Best-epoch metrics from a run's results.csv (max mAP50-95)."""
    with open(run_dir / "results.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("epoch")]
    best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    return {
        "epoch": int(best["epoch"]),
        "epochs_run": len(rows),
        "precision": float(best["metrics/precision(B)"]),
        "recall": float(best["metrics/recall(B)"]),
        "mAP50": float(best["metrics/mAP50(B)"]),
        "mAP50_95": float(best["metrics/mAP50-95(B)"]),
    }


def run_or_resume_stage(
    run_dir: Path,
    target_epochs: int,
    fresh_model: str,
    fresh_kwargs: dict,
    resume_data: Path,
    state: dict,
) -> None:
    """Run a training stage, resuming from run_dir's last.pt if it already exists.

    ultralytics saves last.pt (weights + optimizer + early-stopper) every epoch,
    so resume=True continues exactly where it stopped. resume=True restores all
    stored args; only data/workers/device/plots are passed through.
    fresh_model is used only when the stage has never produced a checkpoint.
    """
    if stage_done(state, run_dir, target_epochs):
        print(f"stage {run_dir.name}: already complete, skipping")
        return

    last = run_dir / "weights" / "last.pt"
    if last.exists():
        print(f"stage {run_dir.name}: resuming from {last}")
        YOLO(str(last)).train(
            resume=True, data=str(resume_data), workers=2, device=0, plots=True
        )
    else:
        YOLO(fresh_model).train(**fresh_kwargs)

    state["stages"][run_dir.name] = "done"
    save_state(state)


def train_two_stage(tag: str, data_yaml: Path, args, state: dict) -> dict:
    if tag in state["results"]:
        print(f"{tag}: already completed earlier, reusing recorded result")
        return state["results"][tag]

    t0 = time.time()
    common = dict(
        data=str(data_yaml),
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=2,
        optimizer="AdamW",
        plots=True,
        cache=False,
        seed=SEED,
    )

    print(f"\n=== {tag} | stage A: freeze=10, {STAGE_A_EPOCHS} epochs ===")
    run_or_resume_stage(
        run_dir=RUNS / f"{tag}_A",
        target_epochs=STAGE_A_EPOCHS,
        fresh_model="yolov8s.pt",
        fresh_kwargs=dict(
            epochs=STAGE_A_EPOCHS, freeze=10, lr0=STAGE_A_LR, name=f"{tag}_A",
            exist_ok=True, **common,
        ),
        resume_data=data_yaml,
        state=state,
    )

    # stage B continues from stage A's weights (fresh optimizer, as designed)
    stage_a_last = RUNS / f"{tag}_A" / "weights" / "last.pt"
    assert stage_a_last.exists(), f"stage A checkpoint missing: {stage_a_last}"

    print(f"\n=== {tag} | stage B: unfrozen, lr0={STAGE_B_LR}, "
          f"patience={args.patience} ===")
    run_or_resume_stage(
        run_dir=RUNS / f"{tag}_B",
        target_epochs=args.epochs_b,
        fresh_model=str(stage_a_last),
        fresh_kwargs=dict(
            epochs=args.epochs_b, freeze=0, lr0=STAGE_B_LR, patience=args.patience,
            name=f"{tag}_B", exist_ok=True, **common,
        ),
        resume_data=data_yaml,
        state=state,
    )

    # stage B must start from stage A's checkpoint when run fresh
    result = {
        "tag": tag,
        "stage_a": read_best(RUNS / f"{tag}_A"),
        "stage_b": read_best(RUNS / f"{tag}_B"),
        "best_weights": str(RUNS / f"{tag}_B" / "weights" / "best.pt"),
        "duration_min": round((time.time() - t0) / 60, 1),
    }
    state["results"][tag] = result
    save_state(state)
    return result


def run_cv(args) -> list[dict]:
    folds = build_folds()
    state = load_state()
    results = {}
    for info in folds:
        k = info["fold"]
        tag = f"cv_fold{k}"
        if tag in state["results"]:
            print(f"\n########## fold {k}: already done, skipping ##########")
        else:
            print(f"\n########## fold {k}/{N_FOLDS - 1} ##########")
        result = train_two_stage(tag, DATASET / f"fold{k}.yaml", args, state)
        result.setdefault("split", info)
        results[tag] = result
        _write_cv_results(state, results)
        print(f"fold {k}: mAP50 {result['stage_b']['mAP50']:.3f}, "
              f"mAP50-95 {result['stage_b']['mAP50_95']:.3f}")

    summary = _cv_summary(results)
    print(f"\nCV summary: {json.dumps(summary, indent=2)}")
    _write_cv_results(state, results, summary)
    return list(results.values())


def _cv_summary(results: dict) -> dict:
    maps = [r["stage_b"]["mAP50_95"] for r in results.values()]
    mean = sum(maps) / len(maps)
    spread = (max(maps) - min(maps)) / mean if mean else 0.0
    return {
        "folds": len(maps),
        "mAP50_95_mean": round(mean, 4),
        "mAP50_95_min": round(min(maps), 4),
        "mAP50_95_max": round(max(maps), 4),
        "relative_spread": round(spread, 4),
        "total_min": round(sum(r["duration_min"] for r in results.values()), 1),
    }


def _write_cv_results(state: dict, results: dict, summary: dict | None = None) -> None:
    payload = {"folds": list(results.values())}
    if summary:
        payload = {"summary": summary, **payload}
    (RUNS / "cv_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def run_final(args) -> dict:
    build_final_yaml()
    state = load_state()
    print("\n########## final model: all 600 images ##########")
    result = train_two_stage("final", DATASET / "final.yaml", args, state)

    if "test" in result:
        print(f"\ntest metrics already recorded: {json.dumps(result['test'])}")
        return result

    print("\n########## evaluation on held-out test set (300 images) ##########")
    model = YOLO(result["best_weights"])
    metrics = model.val(
        data=str(DATASET / "final.yaml"),  # has `test: images/test`
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=2,
        name="final_test",
    )
    rd = metrics.results_dict
    result["test"] = {
        "precision": round(rd["metrics/precision(B)"], 4),
        "recall": round(rd["metrics/recall(B)"], 4),
        "mAP50": round(rd["metrics/mAP50(B)"], 4),
        "mAP50_95": round(rd["metrics/mAP50-95(B)"], 4),
    }
    state["results"]["final"] = result
    save_state(state)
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
